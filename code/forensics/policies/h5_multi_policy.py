"""Public-only multi-column selection with one pose, budget and action space.

The present execution integration uses the P2 columns. The numerical selector
does not reset at component boundaries. All areas are normalized over the
registered work order, while each posterior remains component-scoped. The
additive local-risk heuristic is not a whole-bridge probability or global VOI.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from types import MappingProxyType

from forensics.policies.h5_feedback_policy import (
    PolicyInputError, PolicyNumericalError, json_sha256, pose_group_id,
    _identifier, _json, _keys, _number, _require, _vector,
)
from forensics.policies.h5_time_policy import local_expected_brier_reduction

CATALOG_VERSION='h5.multi_column.catalog.v1'
CONTEXT_VERSION='h5.multi_column.context.v1'
DECISION_VERSION='h5.multi_column.decision.v1'
POLICIES=('high_quality_area_cost_greedy','feedback_belief_greedy',
          'discovery_greedy','search_review_risk_greedy')
MAX_REQUESTS=864
MAX_BUDGET_S=1200.
POSE_CAP=3
REPORT_CAP=32
MIN_COMPLETE_COST_S=3.2
TOLERANCE=1e-9
COUNTER_FIELDS=('report_counts','informative_report_counts','cue_report_counts','negative_report_counts')


def _copy(value):
    _json(value)
    return json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))


def _integer(value,label,maximum=MAX_REQUESTS,minimum=0):
    _require(type(value) is int and minimum<=value<=maximum,label+': bounded integer required')
    return value


@dataclass(frozen=True,slots=True)
class _Action:
    action_id:str
    component_id:str
    local_action_id:str
    node_id:str
    pose_group_id:str
    support:tuple


def build_catalog(components,patches,actions):
    value=_copy(dict(schema_version=CATALOG_VERSION,components=components,patches=patches,actions=actions))
    for action in value['actions']:
        action['support'].sort(key=lambda x:x['patch_id'])
    value['actions'].sort(key=lambda x:x['action_id'])
    value['catalog_sha256']=json_sha256(value)
    CompiledMultiCatalog(value)
    return value


@dataclass(frozen=True,slots=True,init=False)
class CompiledMultiCatalog:
    catalog_sha256:str
    component_ids:tuple
    patch_ids:tuple
    patch_components:tuple
    area_fractions:tuple
    actions:tuple
    pose_groups:frozenset
    action_lookup:MappingProxyType

    def __init__(self,catalog):
        _json(catalog,'catalog')
        _keys(catalog,('schema_version','components','patches','actions','catalog_sha256'),'catalog')
        _require(catalog['schema_version']==CATALOG_VERSION,'unsupported multi-column catalog')
        unsigned={k:v for k,v in catalog.items() if k!='catalog_sha256'}
        _require(json_sha256(unsigned)==catalog['catalog_sha256'],'catalog hash differs')
        components=catalog['components'];patches=catalog['patches'];source=catalog['actions']
        _require(type(components) is dict and 1<=len(components)<=6,'one to six registered column components required')
        _require(type(patches) is dict and bool(patches),'complete global patch dictionary required')
        cids=tuple(sorted(components));pids=tuple(sorted(patches));index={p:i for i,p in enumerate(pids)}
        partition=set();declared_support=set()
        for cid in cids:
            _identifier(cid,'component id');c=components[cid]
            _keys(c,('patch_ids','supported_patch_ids'),'component scope')
            _require(type(c['patch_ids']) is list and 1<=len(c['patch_ids'])<=144,'bounded component scope required')
            ids=set(c['patch_ids']);support=set(c['supported_patch_ids'])
            _require(len(ids)==len(c['patch_ids']) and ids<=set(pids) and not(ids&partition),'component scopes must form a disjoint partition')
            _require(type(c['supported_patch_ids']) is list and len(support)==len(c['supported_patch_ids']) and support<=ids,'supported scope is invalid')
            _require(all(patches[p].get('component_id')==cid for p in ids),'patch/component binding differs')
            partition|=ids;declared_support|=support
        _require(partition==set(pids),'component registry omitted global scope')
        areas=[];fractions=[];owners=[]
        for pid in pids:
            _identifier(pid,'global patch id');row=patches[pid]
            _keys(row,('component_id','area_m2','area_fraction'),'global patch')
            _require(row['component_id'] in components,'unknown patch component')
            area=_number(row['area_m2'],'represented area',0.)
            fraction=_number(row['area_fraction'],'global area fraction',0.,1.)
            _require(area>0 and fraction>0,'area and fraction must be positive')
            areas.append(area);fractions.append(fraction);owners.append(row['component_id'])
        total=math.fsum(areas)
        _require(abs(math.fsum(fractions)-1.)<=1e-12,'fractions must sum over the whole registered work order')
        _require(all(abs(f-a/total)<=1e-12 for f,a in zip(fractions,areas)),'component-local area normalization cannot masquerade as global')
        _require(type(source) is list and 1<=len(source)<=402*len(cids),'bounded nonempty action list required')
        actions=[];seen=set();local_ids=set();groups=set();actual_support=set()
        for row in source:
            _keys(row,('action_id','component_id','local_action_id','node_id','pose_group_id','camera_position_m','forward','support'),'action')
            aid=_identifier(row['action_id'],'global action id');cid=row['component_id']
            _require(aid not in seen and cid in components,'duplicate action or unknown component')
            seen.add(aid);local=_identifier(row['local_action_id'],'local action id')
            _require((cid,local) not in local_ids,'duplicate component-local action')
            local_ids.add((cid,local));node=_identifier(row['node_id'],'global node id')
            pose=pose_group_id(row['camera_position_m'],row['forward'])
            _require(row['pose_group_id']==pose,'world-pose identity differs')
            groups.add(pose);support=[];support_ids=set()
            _require(type(row['support']) is list,'action support must be a list')
            for item in row['support']:
                _keys(item,('patch_id','quality'),'action support row')
                pid=item['patch_id']
                _require(pid in index and pid not in support_ids and patches[pid]['component_id']==cid,
                         'action support must be unique and belong to the declared target component')
                _number(item['quality'],'qualified quality',.8,1.)
                support_ids.add(pid);actual_support.add(pid);support.append(index[pid])
            actions.append(_Action(aid,cid,local,node,pose,tuple(sorted(support))))
        _require(actual_support==declared_support,'registered support and candidate union differ')
        actions=tuple(sorted(actions,key=lambda x:x.action_id))
        for key,value in dict(catalog_sha256=catalog['catalog_sha256'],component_ids=cids,patch_ids=pids,
            patch_components=tuple(owners),area_fractions=tuple(fractions),actions=actions,pose_groups=frozenset(groups),
            action_lookup=MappingProxyType({x.action_id:x for x in actions})).items():object.__setattr__(self,key,value)

    def _context(self,context):
        _json(context,'context')
        _keys(context,('schema_version','initial_belief','current_belief','components_ready','execution_ready','illumination',
            'remaining_budget_s','time_budget_s','remaining_requests','requests_used','max_requests','current_node',
            'current_position_m','report_counts','informative_report_counts','cue_report_counts','negative_report_counts',
            'pose_attempts','action_costs'),'context')
        _require(context['schema_version']==CONTEXT_VERSION,'unsupported multi context')
        cap=_integer(context['max_requests'],'request cap',minimum=1);used=_integer(context['requests_used'],'requests used',cap)
        remaining=_integer(context['remaining_requests'],'remaining requests',cap)
        _require(used+remaining==cap,'global request counters disagree')
        budget=_number(context['time_budget_s'],'global time budget',0.,MAX_BUDGET_S)
        _require(budget>0,'positive time budget required')
        left=_number(context['remaining_budget_s'],'remaining global time',-TOLERANCE,budget+TOLERANCE)
        _require(_number(context['illumination'],'illumination')==1.,'core g=1 required')
        ready=context['components_ready']
        _require(type(context['execution_ready']) is bool,'explicit execution readiness required')
        _require(type(ready) is dict and set(ready)==set(self.component_ids) and all(type(v) is bool for v in ready.values()),
                 'explicit component readiness required')
        initial=context['initial_belief'];current=context['current_belief']
        _require(type(initial) is dict and type(current) is dict and set(initial)==set(current)==set(self.patch_ids),'complete global beliefs required')
        p0=[];pt=[]
        for pid,cid in zip(self.patch_ids,self.patch_components):
            p0.append(_number(initial[pid],'initial belief',0.,1.))
            if ready[cid]:pt.append(_number(current[pid],'current component belief',0.,1.))
            else:
                _require(current[pid] is None,'blocked component cannot use a stale belief')
                pt.append(None)
        counts={}
        for field in COUNTER_FIELDS:
            value=context[field]
            _require(type(value) is dict and set(value)==set(self.patch_ids),'complete '+field+' required')
            counts[field]=tuple(_integer(value[p],field,min(used,REPORT_CAP)) for p in self.patch_ids)
        for n,info,cue,no in zip(*(counts[k] for k in COUNTER_FIELDS)):
            _require(cue+no==info<=n,'report outcome counters disagree')
        attempts=context['pose_attempts']
        _require(type(attempts) is dict and set(attempts)<=self.pose_groups,'unknown global pose')
        for n in attempts.values():_integer(n,'pose attempts',min(used,POSE_CAP))
        _require(sum(attempts.values())==used,'failed requests and component switches must keep global pose counts')
        costs=context['action_costs']
        _require(type(costs) is dict and set(costs)==set(self.action_lookup),'complete global nominal quotes required')
        costs={a:None if value is None else _number(value,'complete action cost',MIN_COMPLETE_COST_S) for a,value in costs.items()}
        node=context['current_node']
        if node is not None:_identifier(node,'current node')
        _vector(context['current_position_m'],'current position')
        return dict(cap=cap,used=used,remaining=remaining,budget=left,ready=dict(ready),initial=p0,current=pt,
                    counts=counts,attempts=dict(attempts),costs=costs,node=node,execution_ready=context['execution_ready'])

    def choose(self,context,policy):
        _require(type(policy) is str and policy in POLICIES,'undeclared multi policy')
        state=self._context(context);rows=[];gains={}
        high=policy==POLICIES[0];discovery=policy==POLICIES[2];risk=policy==POLICIES[3]
        early=('execution_not_ready' if not state['execution_ready'] else
               'no_current_node' if state['node'] is None else 'request_cap_reached' if state['remaining']==0 else None)
        for action in self.actions:
            cost=state['costs'][action.action_id];reasons=[]
            if early:reasons.append(early)
            if not state['ready'][action.component_id]:reasons.append('component_belief_not_ready')
            if cost is None:reasons.append('no_public_path')
            if not action.support:reasons.append('no_qualified_nominal_support')
            attempts=state['attempts'].get(action.pose_group_id,0)
            if attempts>=POSE_CAP:reasons.append('global_pose_request_cap')
            exhausted=[self.patch_ids[i] for i in action.support if state['counts']['report_counts'][i]>=REPORT_CAP]
            if exhausted:reasons.append('per_position_report_cap')
            if cost is not None and cost>state['budget']+TOLERANCE:reasons.append('global_nominal_budget_exceeded')
            row=dict(action_id=action.action_id,component_id=action.component_id,local_action_id=action.local_action_id,
                node_id=action.node_id,pose_group_id=action.pose_group_id,eligible=not reasons,reasons=reasons,
                nominal_cost_s=cost,pose_requests_used=attempts,report_cap_blocked_patch_ids=exhausted,
                numerator=None,score=None,search_numerator=None,review_numerator=None)
            if not reasons:
                terms=[];search=[];review=[]
                for i in action.support:
                    p=state['current'][i];info=state['counts']['informative_report_counts'][i];n=state['counts']['report_counts'][i]
                    if discovery:term=.98*.81*p if info==0 else 0.
                    elif risk:
                        if i not in gains:gains[i]=.98*local_expected_brier_reduction(p)
                        term=gains[i]
                    else:term=self.area_fractions[i]*(1. if high else p*(1-p))/(1+n)
                    if not math.isfinite(term) or term<0:raise PolicyNumericalError('invalid global objective term')
                    terms.append(term);(search if info==0 else review).append(term)
                numerator=math.fsum(terms);score=numerator/cost
                if not math.isfinite(score) or score<0 or (numerator>0 and score==0):raise PolicyNumericalError('invalid global objective score')
                row.update(numerator=numerator,score=score,search_numerator=math.fsum(search),review_numerator=math.fsum(review))
            rows.append(row)
        result=dict(schema_version=DECISION_VERSION,policy_id=policy,catalog_sha256=self.catalog_sha256,
            context_sha256=json_sha256(context),status=None,action_id=None,component_id=None,local_action_id=None,
            pose_group_id=None,termination_reason=None,decision_rows=rows,selected_score=None,selected_nominal_cost_s=None,
            global_budget=True,area_weight_basis='entire_registered_work_order',whole_bridge_probability_computed=False,
            whole_bridge_risk_guarantee=False,engineering_completion_claim=False,global_event_voi=False,
            predicted_reports_are_facts=False,request_cap=state['cap'],pose_request_cap=POSE_CAP,per_position_report_cap=REPORT_CAP,
            score_interpretation=('expected_new_true_cue_count_per_cost' if discovery else
                'additive_single_position_expected_brier_reduction_per_cost' if risk else
                'global_area_received_count_cost_heuristic' if high else 'global_area_uncertainty_received_count_cost_heuristic'))
        feasible=[r for r in rows if r['eligible']];result['eligible_candidates']=len(feasible)
        if early:
            result.update(status='terminated' if early=='request_cap_reached' else 'blocked',termination_reason=early);return result
        if not feasible:
            result.update(status='blocked' if not any(state['ready'].values()) else 'terminated',
                termination_reason='no_ready_component' if not any(state['ready'].values()) else 'no_feasible_candidate');return result
        best=max(x['score'] for x in feasible)
        if best==0 and (discovery or risk):
            result.update(status='terminated',termination_reason='no_positive_expected_discovery_gain' if discovery else 'no_positive_expected_local_risk_reduction');return result
        if best==0:
            low=min(x['nominal_cost_s'] for x in feasible);tied=[x for x in feasible if x['nominal_cost_s']==low]
            rule='all_zero_min_nominal_cost_then_global_action_id'
        else:tied=[x for x in feasible if x['score']==best];rule='max_score_then_global_action_id'
        chosen=min(tied,key=lambda x:x['action_id'])
        result.update(status='chosen',action_id=chosen['action_id'],component_id=chosen['component_id'],
            local_action_id=chosen['local_action_id'],pose_group_id=chosen['pose_group_id'],selected_score=chosen['score'],
            selected_nominal_cost_s=chosen['nominal_cost_s'],tie_break=dict(rule=rule,candidate_ids=sorted(x['action_id'] for x in tied)))
        return result


def build_public_catalog(geometry):
    total=math.fsum(float(x['area_m2']) for x in geometry.patches.values())
    owners={p:cid for cid,c in geometry.components.items() for p in c['patches']}
    _require(set(owners)==set(geometry.patches),'geometry component partition differs')
    patches={p:dict(component_id=owners[p],area_m2=float(v['area_m2']),area_fraction=float(v['area_m2'])/total)
             for p,v in geometry.patches.items()}
    components={cid:dict(patch_ids=sorted(c['patches']),supported_patch_ids=sorted(c['supported_patch_ids']))
                for cid,c in geometry.components.items()}
    actions=[]
    for aid,row in sorted(geometry.actions.items()):
        cid=row['component_id'];quality=geometry.quality_rows(aid)
        _require({x['patch_id'] for x in quality}==set(components[cid]['patch_ids']),'quality rows must describe precisely the processed component scope')
        actions.append(dict(action_id=aid,component_id=cid,local_action_id=row['local_action_id'],node_id=row['node_id'],
            camera_position_m=list(row['camera_position_m']),forward=list(row['forward']),
            pose_group_id=pose_group_id(row['camera_position_m'],row['forward']),
            support=[dict(patch_id=x['patch_id'],quality=x['quality_proxy']) for x in quality if x['model_scope_supported']]))
    return build_catalog(components,patches,actions)


def public_context(snapshot,initial_belief,*,geometry,catalog,compiled_catalog=None):
    """Whitelisted global state derived only from actual component snapshots."""
    _json(snapshot,'public snapshot')
    compiled=CompiledMultiCatalog(catalog) if compiled_catalog is None else compiled_catalog
    _require(type(compiled) is CompiledMultiCatalog,'compiled multi catalog required')
    _require(compiled.catalog_sha256==catalog['catalog_sha256'] and json_sha256({k:v for k,v in catalog.items() if k!='catalog_sha256'})==compiled.catalog_sha256,'catalog binding changed')
    components=snapshot.get('components')
    _require(type(components) is dict and set(components)==set(compiled.component_ids),'complete component snapshots required')
    current={};ready={};counters={k:dict.fromkeys(compiled.patch_ids,0) for k in COUNTER_FIELDS}
    for cid in compiled.component_ids:
        c=components[cid];ids=set(catalog['components'][cid]['patch_ids'])
        _require(c.get('component_id')==cid,'component snapshot identity differs')
        ready[cid]=c.get('status')=='ready' and c.get('current') is True and isinstance(c.get('posterior'),dict) and c['posterior'].get('status')=='ok'
        if ready[cid]:
            _require(set(c['posterior']['patches'])==ids,'component posterior omitted scope')
            current.update({pid:c['posterior']['patches'][pid]['event'] for pid in ids})
        else:current.update(dict.fromkeys(ids,None))
        reports=c.get('reports');_require(type(reports) is list,'actual component reports required')
        roots=set();rids=set()
        for report in reports:
            pid=report.get('patch_id');root=report.get('capture_root',report.get('acquisition_id'))
            _require(report.get('component_id')==cid and pid in ids,'report ownership differs')
            _require(isinstance(root,str) and root and isinstance(report.get('id'),str) and report['id'] not in rids,'capture root and distinct report id required')
            _require(report.get('source_group')=='visual_0' and report.get('repeat_group')=='visual_0:'+pid,'shared actual source/repeat identity required')
            _require(report.get('modality')=='visual','unsupported report modality')
            key=(root,pid,report['source_group']);_require(key not in roots,'same capture/location cannot count twice')
            roots.add(key);rids.add(report['id'])
            q=float(report['quality']);_require(math.isfinite(q) and .8<=q<=1.,'qualified report quality required')
            qualified,outcome=report.get('qualification'),report.get('outcome')
            _require(type(qualified) is bool and ((not qualified and outcome=='indeterminate') or
                (qualified and outcome in ('buckling_cue','suspected','local_no_detection'))),'inconsistent report R/Y')
            counters['report_counts'][pid]+=1
            if outcome=='buckling_cue':counters['cue_report_counts'][pid]+=1;counters['informative_report_counts'][pid]+=1
            elif outcome=='local_no_detection':counters['negative_report_counts'][pid]+=1;counters['informative_report_counts'][pid]+=1
        _require(c.get('report_counts')=={pid:counters['report_counts'][pid] for pid in ids},'component count summary differs from capture-root evidence')
    execution=snapshot.get('execution',{});agent=snapshot.get('agent',{})
    budget=_number(execution.get('time_budget_s'),'global time budget',0.,MAX_BUDGET_S)
    elapsed=_number(execution.get('elapsed_s'),'paid global time',0.,budget+TOLERANCE)
    cap=_integer(execution.get('max_requests'),'global request envelope',minimum=1)
    used=_integer(execution.get('requests_used'),'global requests',cap)
    _require(abs(float(execution.get('remaining_budget_s'))-max(0.,budget-elapsed))<=TOLERANCE,'remaining budget was reset')
    _require(execution.get('remaining_requests')==cap-used,'remaining requests were reset')
    node=agent.get('node_id');costs={}
    for action in catalog['actions']:
        quote=geometry.nominal_action_costs(action['action_id'],node) if node is not None else None
        costs[action['action_id']]=None if quote is None else quote['total']
    result=_copy(dict(schema_version=CONTEXT_VERSION,initial_belief=initial_belief,current_belief=current,
        components_ready=ready,execution_ready=snapshot.get('current') is True and snapshot.get('status')=='ready' and not bool(snapshot.get('execution_gate')),
        illumination=1.,time_budget_s=budget,remaining_budget_s=max(0.,budget-elapsed),
        max_requests=cap,requests_used=used,remaining_requests=cap-used,current_node=node,
        current_position_m=list(agent['actual_position_m']),pose_attempts=execution.get('pose_attempts'),action_costs=costs,**counters))
    compiled._context(result)
    return result


def select_action(catalog,context,policy):return CompiledMultiCatalog(catalog).choose(context,policy)
