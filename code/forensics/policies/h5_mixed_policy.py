"""Transparent round-robin reference scheduler for the mixed work order.

Different task numerators are never compared as a common risk. The public task
order chooses the next task with a positive reference gain; only within that
task is gain divided by the complete quoted execution cost. This is a functional
integration baseline, without an effectiveness or engineering-completion claim.
No simulator, private world, inference engine, file or network is consulted.
"""
from __future__ import annotations

from collections import Counter
import math

from forensics.policies.h5_feedback_policy import (
    _json,_require,_number,_identifier,_vector,json_sha256,pose_group_id,PolicyInputError,PolicyNumericalError,
)
from forensics.policies.h5_time_policy import local_expected_brier_reduction

VERSION='h5.mixed_reference_decision.v1'
POLICY_ID='mixed_round_robin_reference_v1'
DEFAULT_TASK_ORDER=(
    'severe:P2_C1','inventory:P2_C1','bearing:P2_B_G1','bearing:P2_B_G2',
    'severe:P2_C2','inventory:P2_C2','bearing:P2_B_G3','bearing:P2_B_G4',
)
TASK_KINDS=frozenset(('severe','inventory','bearing'))
PHASE_KEYS=frozenset(('request_checks','preparation','acquisition','processing'))
TIME_TOLERANCE=1e-9
PRIVATE_FIELDS=frozenset(('seed','world_seed','global_seed','global_world_seed','component_seed',
    'truth','truth_id','truth_ids','ground_truth','true_count','true_number','true_instance_count',
    'inventory_truth','bearing_truth','private_bias','private_bias_m','latent_bias','random_audits'))


def _reject_private(value):
    if type(value) is dict:
        _require(not(set(value)&PRIVATE_FIELDS),'public scheduler input contains a private world field')
        for item in value.values():_reject_private(item)
    elif type(value) is list:
        for item in value:_reject_private(item)


def _integer(value,label,minimum=0,maximum=None):
    _require(type(value) is int and value>=minimum and (maximum is None or value<=maximum),label+': bounded integer required')
    return value


def _registry(task):
    registry=task.get('registry',task.get('tasks'))
    _require(type(registry) is dict and bool(registry),'public task registry required')
    if 'registry' in task and 'tasks' in task:_require(task['registry']==task['tasks'],'public task registry aliases differ')
    for tid,entry in registry.items():
        _identifier(tid,'task id');_require(entry.get('task_id')==tid and entry.get('task_kind') in TASK_KINDS,'task identity or kind differs')
        _identifier(entry.get('component_id'),'component id');_identifier(entry.get('scope_ref'),'task scope')
        ids=entry.get('full_scope_patch_ids')
        _require(type(ids) is list and ids and all(type(p) is str and p for p in ids) and len(set(ids))==len(ids),'complete unique task scope required')
        support=entry.get('supported_patch_ids')
        _require(type(support) is list and len(set(support))==len(support) and set(support)<=set(ids),'task supported scope differs')
    return registry


def _order(task,registry):
    order=task.get('scheduler_task_order')
    if order is None:
        _require(set(registry)==set(DEFAULT_TASK_ORDER),'nondefault registry needs an explicit public scheduler_task_order')
        order=list(DEFAULT_TASK_ORDER)
    _require(type(order) is list and len(order)==len(registry) and len(set(order))==len(order) and set(order)==set(registry),
             'scheduler order must contain every registered task exactly once')
    return order


def _validate_severe_reference(task,registry):
    if not any(t['task_kind']=='severe' for t in registry.values()):return
    channel=task.get('severe_observation_contract',{});model=channel.get('model',{})
    _require(channel.get('eligibility')=='E1' and channel.get('mimic')=='M0' and
             channel.get('source')=='known_normal' and channel.get('illumination')==1.,
             'local severe-risk formula requires the declared reliable normal channel')
    _require(task.get('capture_contract',{}).get('capture_failure_probability')==.02,'severe capture-success reference changed')
    expected={'false_rejection':.10,'exposure_probability':1.,'column_mimic_probability':0.,'source_degraded_probability':0.}
    for key,value in expected.items():
        try:actual=float(model[key])
        except (KeyError,TypeError,ValueError) as exc:raise PolicyInputError('severe normal observation kernel is not declared') from exc
        _require(math.isfinite(actual) and actual==value,'severe reference kernel differs: '+key)
    normal=model.get('visual_table',{}).get('normal',{})
    for key,values in [('absent',(.02,.05,.93)),('present',(.90,.05,.05))]:
        try:actual=tuple(float(x) for x in normal[key])
        except (KeyError,TypeError,ValueError) as exc:raise PolicyInputError('severe visual kernel is not declared') from exc
        _require(actual==values,'severe visual risk reference differs')


def _public_context(task,snapshot,action_costs):
    for name,value in [('task',task),('snapshot',snapshot),('action costs',action_costs)]:
        _json(value,name);_reject_private(value)
    _require(type(task) is dict and type(snapshot) is dict and type(action_costs) is dict,'public JSON mappings required')
    _require(task.get('task_sha256')==json_sha256({k:v for k,v in task.items() if k!='task_sha256'}),'complete public task hash differs')
    registry=_registry(task);order=_order(task,registry);actions=task.get('actions')
    _require(type(actions) is dict and actions and set(action_costs)==set(actions),'complete action table and all public quotes required')
    _validate_severe_reference(task,registry)
    limits=task.get('request_caps',{})
    _require(limits.get('per_task_camera_pose')==3 and limits.get('severe_reports_per_patch')==32,'mixed request-cap contract differs')
    ex=snapshot.get('execution',{});agent=snapshot.get('agent',{})
    cap=_integer(task.get('max_actions'),'task request envelope',1,10000)
    _require(ex.get('max_requests')==cap,'snapshot request envelope differs from task')
    used=_integer(ex.get('requests_used'),'used requests',0,cap)
    _require(ex.get('remaining_requests')==cap-used,'remaining request count differs')
    budget=_number(task.get('time_budget_s'),'mixed time budget',0.,20000.)
    _require(budget>0 and ex.get('time_budget_s')==budget,'task/snapshot time budget differs')
    elapsed=_number(ex.get('elapsed_s'),'paid time',0.,budget+TIME_TOLERANCE)
    left=_number(ex.get('remaining_budget_s'),'remaining time',-TIME_TOLERANCE,budget+TIME_TOLERANCE)
    _require(abs(left-max(0.,budget-elapsed))<=TIME_TOLERANCE,'remaining budget has been reset')
    last=ex.get('last_task_id')
    _require((used==0 and last is None) or (used>0 and type(last) is str and last in registry),'actual last_task_id is required after execution')
    node=agent.get('node_id')
    if node is not None:_identifier(node,'current route node')
    _vector(agent.get('actual_position_m'),'actual position')
    _require(type(snapshot.get('current')) is bool and type(snapshot.get('execution_ready')) is bool,'explicit global execution readiness required')
    blocked=snapshot.get('blocked_task_ids',[])
    _require(type(blocked) is list and set(blocked)<=set(registry),'blocked task set differs')
    poses=set();task_poses={};by_task={tid:[] for tid in registry};prepared_actions={}
    for aid,action in sorted(actions.items()):
        _identifier(aid,'action id');tid=action.get('task_id')
        _require(action.get('action_id')==aid and tid in registry,'action identity or task binding differs')
        entry=registry[tid]
        _require(action.get('task_kind')==entry['task_kind'] and action.get('component_id')==entry['component_id'],'action task ownership differs')
        pose=pose_group_id(action.get('camera_position_m'),action.get('forward'))
        _require(action.get('pose_group_id')==pose,'action world-pose identity differs')
        phases=action.get('phase_costs');_require(type(phases) is dict and set(phases)==PHASE_KEYS,'complete fixed phase costs required')
        minimum=math.fsum(_number(v,'fixed phase cost',0.) for v in phases.values());_require(minimum>0,'positive complete action cost required')
        cost=action_costs[aid]
        if cost is not None:
            cost=_number(cost,'complete nominal quote',0.)
            _require(cost+TIME_TOLERANCE>=minimum,'quote omits fixed acquisition/processing costs')
        support=action.get('support');_require(type(support) is list,'public action support required')
        ids=[]
        for row in support:
            pid=_identifier(row.get('patch_id'),'supported patch');_require(pid in entry['full_scope_patch_ids'],'action support outside task scope')
            _number(row.get('quality'),'qualified public quality',0.,1.);ids.append(pid)
        _require(len(set(ids))==len(ids) and set(ids)==set(action.get('qualified_patch_ids',[])),'action support is duplicated or disagrees with qualified IDs')
        poses.add(pose);task_poses[tid+'|'+pose]=pose
        prepared_actions[aid]=dict(action=action,task_id=tid,support=tuple(sorted(ids)),pose=pose,cost=cost)
        by_task[tid].append(aid)
    for tid,entry in registry.items():
        _require(set(entry.get('action_ids',[]))==set(by_task[tid]),'task omitted or added candidate actions')
        _require(set(entry['supported_patch_ids'])=={p for aid in by_task[tid] for p in prepared_actions[aid]['support']},'task opportunity union differs')
    counters=ex.get('task_pose_attempts');global_counts=ex.get('pose_attempts')
    _require(type(counters) is dict and set(counters)<=set(task_poses),'per-task pose counters contain unknown identities')
    _require(type(global_counts) is dict and set(global_counts)<=poses,'global pose counters contain unknown identities')
    aggregate=Counter()
    for key,count in counters.items():aggregate[task_poses[key]]+=_integer(count,'per-task pose requests',0,3)
    for count in global_counts.values():_integer(count,'global physical pose requests',0,used)
    _require(sum(counters.values())==used==sum(global_counts.values()),'pose request counts omitted failures or reset at task switch')
    _require({k:v for k,v in aggregate.items() if v}=={k:v for k,v in global_counts.items() if v},'global and per-task physical pose counters differ')
    return registry,order,prepared_actions,by_task,dict(cap=cap,used=used,left=left,last=last,node=node,
        current=snapshot['current'] and snapshot.get('status')=='ready',
        execution_ready=snapshot['execution_ready'] and not bool(snapshot.get('execution_gate')),
        blocked=set(blocked),task_poses=counters)


def _task_state(entry,snapshot,blocked):
    tid=entry['task_id'];kind=entry['task_kind'];ids=set(entry['full_scope_patch_ids'])
    if kind=='severe':
        state=snapshot.get('components',{}).get(entry['component_id'])
        _require(type(state) is dict and state.get('task_id')==tid and state.get('scope_ref')==entry['scope_ref'],'severe state binding differs')
        current=state.get('current') is True and state.get('status')=='ready' and tid not in blocked
        counts=state.get('report_counts');_require(type(counts) is dict and set(counts)==ids,'severe scope counts missing')
        for value in counts.values():_integer(value,'severe report count',0,32)
        reports=state.get('reports');_require(type(reports) is list,'actual severe reports required')
        actual=Counter();seen=set();captures=set()
        for report in reports:
            pid=report.get('patch_id');rid=report.get('id');root=report.get('capture_root')
            _require(pid in ids and report.get('component_id')==entry['component_id'] and report.get('scope_ref')==entry['scope_ref'],'severe report ownership differs')
            _identifier(rid,'report identity');_identifier(root,'capture root')
            _require(rid not in seen and (root,pid) not in captures,'severe capture/report alias counted twice')
            seen.add(rid);captures.add((root,pid));actual[pid]+=1
        _require(counts=={pid:actual[pid] for pid in ids},'severe counters differ from actual received reports')
        values={}
        if current:
            posterior=state.get('posterior');_require(type(posterior) is dict and posterior.get('status')=='ok','current severe posterior required')
            _require(set(posterior.get('patches',{}))==ids,'severe posterior scope differs')
            values={p:_number(posterior['patches'][p]['event'],'public severe probability',0.,1.) for p in ids}
        return current,dict(counts=counts,probabilities=values,
            unreported_positions=sum(value==0 for value in counts.values()),
            observed_positions=sum(value>0 for value in counts.values())),state
    state=snapshot.get('typed_state',{}).get('tasks',{}).get(tid)
    _require(type(state) is dict and state.get('component_id')==entry['component_id'] and state.get('scope_ref')==entry['scope_ref']
             and state.get('task_kind')==kind,'typed task state binding differs')
    current=state.get('current') is True and state.get('status')=='ready' and tid not in blocked
    coverage=state.get('coverage');_require(type(coverage) is dict and set(coverage)==ids,'typed coverage scope missing')
    observed={}
    for pid,cell in coverage.items():
        _require(type(cell.get('has_observed_report')) is bool,'actual observed-scope flag required')
        observed[pid]=cell['has_observed_report']
        if 'observed_report_count' in cell:_require(observed[pid]==(_integer(cell['observed_report_count'],'observed report count')>0),'coverage flag/count differs')
    data=dict(observed=observed,unreported_positions=sum(not v for v in observed.values()),observed_positions=sum(observed.values()))
    if kind=='bearing':
        properties=state.get('properties');required=entry.get('required_properties')
        _require(type(required) is list and type(properties) is dict and set(properties)==set(required),'all bearing property states required')
        unavailable=[]
        for name,record in properties.items():
            _require(type(record.get('current')) is bool,'explicit property currency required')
            usable=record['current'] and record.get('status')=='estimated' and isinstance(record.get('best_single'),dict)
            if record['current']:_require(usable,'current property lacks an actual best-single estimate')
            if not record['current']:_require(record.get('best_single') is None,'noncurrent property exposes historical best as current')
            if not usable:unavailable.append(name)
        data['unavailable_properties']=sorted(unavailable)
    return current,data,state


def choose_mixed_action(task,snapshot,action_costs):
    registry,order,actions,by_task,global_state=_public_context(task,snapshot,action_costs)
    context_hash=json_sha256(dict(task=task,snapshot=snapshot,action_costs=action_costs))
    early=('request_cap_reached' if global_state['used']==global_state['cap'] else
           'global_budget_exhausted' if global_state['left']<=TIME_TOLERANCE else
           'execution_not_ready' if not global_state['current'] or not global_state['execution_ready'] or global_state['node'] is None else None)
    start=0 if global_state['last'] is None else (order.index(global_state['last'])+1)%len(order)
    scan=order[start:]+order[:start];summaries=[];by_id={};remaining=[];severe_read=False
    for tid in order:
        entry=registry[tid];kind=entry['task_kind'];current,data,state=_task_state(entry,snapshot,global_state['blocked'])
        reasons=Counter();feasible=positive=zero=0;best=None;risk_terms={}
        if kind=='severe' and current and not early:
            risk_terms={p:.98*local_expected_brier_reduction(v) for p,v in data['probabilities'].items()};severe_read=True
        for aid in by_task[tid]:
            record=actions[aid];a=record['action'];cost=record['cost'];support=record['support'];blocked=[]
            if early:blocked.append(early)
            if not current:blocked.append('task_not_current')
            if cost is None:blocked.append('no_public_path')
            if not support:blocked.append('no_qualified_nominal_support')
            if global_state['task_poses'].get(tid+'|'+record['pose'],0)>=3:blocked.append('per_task_pose_cap')
            if cost is not None and cost>global_state['left']+TIME_TOLERANCE:blocked.append('complete_action_exceeds_remaining_budget')
            if kind=='severe' and any(data['counts'][p]>=32 for p in support):blocked.append('severe_report_cap')
            if kind=='bearing':
                visibility=a.get('reference_visibility');_require(type(visibility) is dict,'bearing nominal reference visibility required')
                _require(type(visibility.get('target_qualified')) is bool and type(visibility.get('reference_qualified')) is bool and
                         type(visibility.get('measurement_qualified')) is bool,'explicit nominal target/reference qualification required')
                _require(visibility.get('reference_id')==entry.get('reference_id') and
                         visibility['measurement_qualified']==(visibility['target_qualified'] and visibility['reference_qualified']),
                         'bearing reference binding/qualification differs')
                if not visibility['measurement_qualified']:blocked.append('nominal_target_or_reference_not_qualified')
            if blocked:reasons.update(blocked);continue
            feasible+=1
            numerator=(math.fsum(risk_terms[p] for p in support) if kind=='severe' else
                       float(sum(not data['observed'][p] for p in support)) if kind=='inventory' else
                       float(len(data['unavailable_properties'])))
            score=numerator/cost
            if not math.isfinite(score) or score<0:raise PolicyNumericalError('invalid mixed reference score')
            if score==0:zero+=1;continue
            positive+=1
            candidate=dict(action_id=aid,task_id=tid,component_id=entry['component_id'],task_kind=kind,
                pose_group_id=record['pose'],numerator=numerator,score=score,nominal_cost_s=cost)
            if best is None or score>best['score'] or (score==best['score'] and aid<best['action_id']):best=candidate
        objective=('sum_of_frozen_single_position_expected_brier_reduction_times_capture_success_per_cost' if kind=='severe' else
                   'not_yet_observed_registered_position_count_per_cost' if kind=='inventory' else
                   'properties_without_current_best_single_count_per_cost')
        summary=dict(task_id=tid,task_kind=kind,current=current,registered_candidates=len(by_task[tid]),
            feasible_candidates=feasible,positive_gain_candidates=positive,zero_gain_candidates=zero,
            blocked_candidate_reason_counts=dict(reasons),best=best,reference_objective=objective,
            within_task_severe_belief_used=kind=='severe' and current and not early)
        summaries.append(summary);by_id[tid]=summary
        gap=dict(task_id=tid,task_kind=kind,current=current,observed_scope_positions=data['observed_positions'],
            without_observed_scope_positions=data['unreported_positions'],
            supported_positions=len(entry['supported_patch_ids']),full_positions=len(entry['full_scope_patch_ids']),
            engineering_completion_assessed=False,full_task_complete=False)
        if kind=='severe':gap.update(reason='severe_confirmation_and_stopping_not_calibrated')
        elif kind=='inventory':
            tracks=state.get('tracks',[]);ambiguities=state.get('ambiguous_detections',[])
            _require(type(tracks) is list and type(ambiguities) is list,'inventory track/ambiguity lists required')
            gap.update(reason='inventory_completeness_not_assessed',reported_tracks=len(tracks),
                tracks_pending_review=len(tracks),association_ambiguities=len(ambiguities),
                reported_track_attribute_gaps=sum(len(t.get('attribute_gaps',[])) for t in tracks),
                observed_scope_does_not_prove_inventory_complete=True)
        else:gap.update(reason='numeric_availability_does_not_establish_required_precision',
            properties_without_current_estimate=data['unavailable_properties'],
            current_estimated_properties=len(entry['required_properties'])-len(data['unavailable_properties']),
            required_properties=len(entry['required_properties']),engineering_precision_assessed=False,
            measurement_values_or_std_magnitude_used_for_ranking=False)
        remaining.append(gap)
    selected=None
    if not early:
        for tid in scan:
            if by_id[tid]['best'] is not None:selected=by_id[tid]['best'];break
    result=dict(schema_version=VERSION,policy_id=POLICY_ID,context_sha256=context_hash,
        context_hash_basis='complete public task, snapshot and complete nominal action-cost mapping',
        task_sha256=task['task_sha256'],geometry_catalog_sha256=task.get('geometry_catalog_sha256'),
        status='chosen' if selected else 'blocked' if early=='execution_not_ready' else 'terminated',
        action_id=None if selected is None else selected['action_id'],task_id=None if selected is None else selected['task_id'],
        task_kind=None if selected is None else selected['task_kind'],component_id=None if selected is None else selected['component_id'],
        selected_nominal_cost_s=None if selected is None else selected['nominal_cost_s'],
        selected_score=None if selected is None else selected['score'],selected_numerator=None if selected is None else selected['numerator'],
        reason='first_task_with_positive_reference_gain_in_public_round_robin' if selected else early or 'no_feasible_positive_reference_gain',
        termination_reason=None if selected else early or 'no_feasible_positive_reference_gain',
        last_task_id=global_state['last'],task_order=list(order),scan_order=scan,task_summaries=summaries,
        remaining_obligations=remaining,severe_belief_used_for_any_score=severe_read,
        selected_task_score_uses_severe_belief=selected is not None and selected['task_kind']=='severe',
        scores_compared_across_different_tasks=False,reference_scheduler_only=True,formal_effectiveness_claim=False,
        global_event_voi=False,bridge_probability_computed=False,engineering_completion_claim=False,
        full_task_complete=False,predicted_reports_are_facts=False,
        request_limits=dict(max_requests=global_state['cap'],per_task_pose=3,severe_reports_per_patch=32),
        tie_break='within-task maximum score then stable action ID; task choice follows public rotation')
    return result
