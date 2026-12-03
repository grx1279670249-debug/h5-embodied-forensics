"""Task-compiled equivalent of the frozen inventory search/review reference.

Only immutable public task validation/encoding is cached. Every dynamic input
still receives the original public JSON, source, clock, counter and opportunity
checks. Scoring and review selection below are local copies of the frozen pure
reference functions; no old module globals are replaced or monkeypatched.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib,json,math

from forensics.policies.h5_feedback_policy import (
    _json,_require,_number,_identifier,_vector,json_sha256,pose_group_id,PolicyNumericalError,
)
from forensics.policies.h5_mixed_policy import (
    VERSION as BASE_VERSION,POLICY_ID as BASE_POLICY_ID,PHASE_KEYS,TIME_TOLERANCE,
    _reject_private,_integer,_registry,_order,_validate_severe_reference,_task_state,
)
from forensics.policies.h5_time_policy import local_expected_brier_reduction
from forensics.policies.h5_inventory_review_policy import VERSION,POLICY_ID
from forensics.state.h5_mixed_state import public_copy
from forensics.state.h5_inventory_review import (
    VERSION as REVIEW_STATE_VERSION,OPPORTUNITY_VERSION,OPPORTUNITY_FIELDS,
    freeze_public_target,_check_points,_qualified,need,
)


def _update_nested_json(hashers,value):
    """Stream a value at depth one in the exact old indent=2 JSON convention."""
    encoder=json.JSONEncoder(sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)
    parts=[];size=0
    for part in encoder.iterencode(value):
        parts.append(part);size+=len(part)
        if size>=65536:
            data=''.join(parts).replace('\n','\n  ').encode()
            for h in hashers:h.update(data)
            parts=[];size=0
    if parts:
        data=''.join(parts).replace('\n','\n  ').encode()
        for h in hashers:h.update(data)


def _context_hashes(task_fragment,snapshot,quotes,review,opportunities):
    """Return both original context hashes without re-encoding static task.

    The outer dictionaries' sorted orders are respectively action_costs,
    snapshot, task and action_costs, review_opportunities, review_state,
    snapshot, task. Each nested value receives two extra indent spaces after
    every line break, including the closing brace; final newline is retained.
    """
    base=hashlib.sha256();full=hashlib.sha256()
    for h in (base,full):h.update(b'{\n  "action_costs": ')
    _update_nested_json((base,full),quotes)
    full.update(b',\n  "review_opportunities": ');_update_nested_json((full,),opportunities)
    full.update(b',\n  "review_state": ');_update_nested_json((full,),review)
    for h in (base,full):h.update(b',\n  "snapshot": ')
    _update_nested_json((base,full),snapshot)
    for h in (base,full):h.update(b',\n  "task": ');h.update(task_fragment);h.update(b'\n}\n')
    return base.hexdigest(),full.hexdigest()


class CompiledInventoryReviewPolicy:
    """Own a detached task once; choose has no mutable task argument or cache.

    The caller's task and returned decisions cannot mutate the private task.
    Dynamic quotes retain their original JSON types for the review branch and
    context hashes; normalized float costs are used only by the old base rule.
    """
    __slots__=('__task','__registry','__order','__actions','__by_task','__poses',
               '__task_poses','__cap','__budget','__task_fragment')

    def __init__(self,task):
        _json(task,'task');_reject_private(task)
        _require(type(task) is dict,'public JSON mappings required')
        _require(task.get('task_sha256')==json_sha256({k:v for k,v in task.items() if k!='task_sha256'}),
                 'complete public task hash differs')
        task=deepcopy(task);registry=_registry(task);order=_order(task,registry);actions=task.get('actions')
        _require(type(actions) is dict and actions,'complete action table and all public quotes required')
        _validate_severe_reference(task,registry)
        limits=task.get('request_caps',{})
        _require(limits.get('per_task_camera_pose')==3 and limits.get('severe_reports_per_patch')==32,'mixed request-cap contract differs')
        cap=_integer(task.get('max_actions'),'task request envelope',1,10000)
        budget=_number(task.get('time_budget_s'),'mixed time budget',0.,20000.)
        _require(budget>0,'task/snapshot time budget differs')
        poses=set();task_poses={};by_task={tid:[] for tid in registry};prepared={}
        for aid,action in sorted(actions.items()):
            _identifier(aid,'action id');tid=action.get('task_id')
            _require(action.get('action_id')==aid and tid in registry,'action identity or task binding differs')
            entry=registry[tid]
            _require(action.get('task_kind')==entry['task_kind'] and action.get('component_id')==entry['component_id'],'action task ownership differs')
            pose=pose_group_id(action.get('camera_position_m'),action.get('forward'))
            _require(action.get('pose_group_id')==pose,'action world-pose identity differs')
            phases=action.get('phase_costs')
            _require(type(phases) is dict and set(phases)==PHASE_KEYS,'complete fixed phase costs required')
            minimum=math.fsum(_number(v,'fixed phase cost',0.) for v in phases.values())
            _require(minimum>0,'positive complete action cost required')
            support=action.get('support');_require(type(support) is list,'public action support required');ids=[]
            for row in support:
                pid=_identifier(row.get('patch_id'),'supported patch')
                _require(pid in entry['full_scope_patch_ids'],'action support outside task scope')
                _number(row.get('quality'),'qualified public quality',0.,1.);ids.append(pid)
            _require(len(set(ids))==len(ids) and set(ids)==set(action.get('qualified_patch_ids',[])),
                     'action support is duplicated or disagrees with qualified IDs')
            # These are static checks formerly repeated for every bearing
            # candidate on each prefix, including blocked execution prefixes.
            if entry['task_kind']=='bearing':
                visibility=action.get('reference_visibility')
                _require(type(visibility) is dict,'bearing nominal reference visibility required')
                _require(type(visibility.get('target_qualified')) is bool and type(visibility.get('reference_qualified')) is bool and
                    type(visibility.get('measurement_qualified')) is bool,'explicit nominal target/reference qualification required')
                _require(visibility.get('reference_id')==entry.get('reference_id') and
                    visibility['measurement_qualified']==(visibility['target_qualified'] and visibility['reference_qualified']),
                    'bearing reference binding/qualification differs')
            poses.add(pose);task_poses[tid+'|'+pose]=pose
            prepared[aid]=dict(action=action,task_id=tid,support=tuple(sorted(ids)),pose=pose,minimum=minimum)
            by_task[tid].append(aid)
        for tid,entry in registry.items():
            _require(set(entry.get('action_ids',[]))==set(by_task[tid]),'task omitted or added candidate actions')
            _require(set(entry['supported_patch_ids'])=={p for aid in by_task[tid] for p in prepared[aid]['support']},'task opportunity union differs')
        self.__task=task;self.__registry=registry;self.__order=order;self.__actions=prepared
        self.__by_task=by_task;self.__poses=poses;self.__task_poses=task_poses;self.__cap=cap;self.__budget=budget
        self.__task_fragment=json.dumps(task,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False).replace('\n','\n  ').encode()

    def __dynamic_context(self,snapshot,action_costs):
        for name,value in [('snapshot',snapshot),('action costs',action_costs)]:_json(value,name);_reject_private(value)
        _require(type(snapshot) is dict and type(action_costs) is dict,'public JSON mappings required')
        _require(set(action_costs)==set(self.__actions),'complete action table and all public quotes required')
        ex=snapshot.get('execution',{});agent=snapshot.get('agent',{});cap=self.__cap;budget=self.__budget;registry=self.__registry
        _require(ex.get('max_requests')==cap,'snapshot request envelope differs from task')
        used=_integer(ex.get('requests_used'),'used requests',0,cap)
        _require(ex.get('remaining_requests')==cap-used,'remaining request count differs')
        _require(ex.get('time_budget_s')==budget,'task/snapshot time budget differs')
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
        actions={}
        for aid,record in self.__actions.items():
            cost=action_costs[aid]
            if cost is not None:
                cost=_number(cost,'complete nominal quote',0.)
                _require(cost+TIME_TOLERANCE>=record['minimum'],'quote omits fixed acquisition/processing costs')
            actions[aid]=dict(record,cost=cost)
        counters=ex.get('task_pose_attempts');global_counts=ex.get('pose_attempts')
        _require(type(counters) is dict and set(counters)<=set(self.__task_poses),'per-task pose counters contain unknown identities')
        _require(type(global_counts) is dict and set(global_counts)<=self.__poses,'global pose counters contain unknown identities')
        aggregate=Counter()
        for key,count in counters.items():aggregate[self.__task_poses[key]]+=_integer(count,'per-task pose requests',0,3)
        for count in global_counts.values():_integer(count,'global physical pose requests',0,used)
        _require(sum(counters.values())==used==sum(global_counts.values()),'pose request counts omitted failures or reset at task switch')
        _require({k:v for k,v in aggregate.items() if v}=={k:v for k,v in global_counts.items() if v},'global and per-task physical pose counters differ')
        return actions,dict(cap=cap,used=used,left=left,last=last,node=node,
            current=snapshot['current'] and snapshot.get('status')=='ready',
            execution_ready=snapshot['execution_ready'] and not bool(snapshot.get('execution_gate')),
            blocked=set(blocked),task_poses=counters)

    def choose(self,snapshot,action_costs,review_state,review_opportunities):
        actions,global_state=self.__dynamic_context(snapshot,action_costs)
        review=public_copy(review_state);opportunities=public_copy(review_opportunities)
        base_hash,full_hash=_context_hashes(self.__task_fragment,snapshot,action_costs,review,opportunities)
        base=_base_decision(self.__task,snapshot,action_costs,self.__registry,self.__order,actions,
            self.__by_task,global_state,base_hash)
        return _review_decision(self.__task,snapshot,action_costs,review,opportunities,base,full_hash)

def _base_decision(task,snapshot,action_costs,registry,order,actions,by_task,global_state,context_hash):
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
                visibility=a['reference_visibility']  # Fully checked once during construction.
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
    result=dict(schema_version=BASE_VERSION,policy_id=BASE_POLICY_ID,context_sha256=context_hash,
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


def _review_decision(task,snapshot,action_costs,review_state,review_opportunities,base,full_context_hash):
    """Use a flat public [{target_track_id,target_snapshot_id,opportunity}] list.

    Each inventory task alternates desired search/review mode after actual
    executions, including failed captures. Missing desired actions fall back to
    the other mode. Eligible targets are ordered by fewest actual review tries,
    then stable track ID. For that target, full nominal finite-template support
    is preferred, then least complete quote, then action ID. Every target has
    the sidecar's declared finite attempt limit.
    """
    review=review_state;opportunities=review_opportunities
    need(review.get('schema_version')==REVIEW_STATE_VERSION,'declared review sidecar state required')
    need(type(opportunities) is list,'flat public review opportunity list required')
    limit=review.get('max_attempts_per_track');need(type(limit) is int and 1<=limit<=3,'bounded review attempt limit required')
    registry=task.get('registry',task.get('tasks'));actions=task['actions'];states=snapshot['typed_state']['tasks']
    inventory_ids={tid for tid,r in registry.items() if r['task_kind']=='inventory'}
    need(set(review.get('tasks',{}))==inventory_ids,'review scheduler omitted or added an inventory task')
    summaries=deepcopy(base['task_summaries']);by_id={s['task_id']:s for s in summaries}
    early=base['reason'] if base['reason'] in ('execution_not_ready','request_cap_reached','global_budget_exhausted') else None
    grouped={tid:{} for tid in inventory_ids};target_cache={};seen_pairs=set()
    for item in opportunities:
        need(type(item) is dict and set(item)=={'target_track_id','target_snapshot_id','opportunity'},'public review opportunity binding differs')
        op=item['opportunity'];need(type(op) is dict and set(op)==OPPORTUNITY_FIELDS and op['schema_version']==OPPORTUNITY_VERSION,
                                'nominal review opportunity schema differs')
        tid=op['task_id'];aid=op['action_id'];track_id=item['target_track_id']
        need(tid in inventory_ids and aid in actions and actions[aid]['task_id']==tid and actions[aid]['task_kind']=='inventory',
             'review opportunity assigned to another action/task')
        pair=(tid,track_id,aid);need(pair not in seen_pairs,'duplicate target/action opportunity');seen_pairs.add(pair)
        if early or not by_id[tid]['current']:continue
        if (tid,track_id) not in target_cache:target_cache[tid,track_id]=freeze_public_target(snapshot,tid,track_id)
        target=target_cache[tid,track_id]
        need(item['target_snapshot_id']==target['target_snapshot_id'],'nominal opportunity uses a stale public target')
        need(actions[aid]['surface_id']==target['surface_id'] and
             actions[aid]['component_id']==target['component_id'] and registry[tid]['scope_ref']==target['scope_ref'],
             'review estimate/action ownership differs')
        need(op['quality_min']==registry[tid]['quality_min_inclusive'],'review opportunity quality contract differs')
        surface=task['surfaces'][target['surface_id']]
        _check_points(op,target,surface,op['quality_min'])
        need(_qualified(op['centre'],op['quality_min']),'opportunity list may only contain nominally qualified target centres')
        record=review['tasks'][tid]['candidates'].get(track_id,{})
        attempts=record.get('actual_review_attempts',0)
        need(type(attempts) is int and 0<=attempts<=limit,'review attempt count differs from declared limit')
        if attempts>=limit or record.get('current',True) is not True:continue
        action=actions[aid];cost=action_costs[aid]
        if cost is None or cost>snapshot['execution']['remaining_budget_s']+1e-9:continue
        if snapshot['execution']['task_pose_attempts'].get(tid+'|'+action['pose_group_id'],0)>=3:continue
        # Continuous-instance qualification may deliberately replace the old
        # grid-coupling condition; do not silently reintroduce that old gate.
        if registry[tid].get('registered_support_required',True) and not action['qualified_patch_ids']:continue
        candidate=dict(action_id=aid,task_id=tid,task_kind='inventory',component_id=action['component_id'],
            pose_group_id=action['pose_group_id'],nominal_cost_s=cost,numerator=1.,score=1./cost,
            target_track_id=track_id,target_snapshot_id=target['target_snapshot_id'],
            nominal_opportunity=op,actual_review_attempts=attempts,
            nominal_refutation_template_qualified=op['template_all_qualified'])
        grouped[tid].setdefault(track_id,[]).append(candidate)
    for tid in inventory_ids:
        original=by_id[tid];schedule=review['tasks'][tid]
        preferred=schedule.get('preferred_next_mode')
        need(preferred in ('search','review'),'declared alternating reference phase required')
        search=deepcopy(original['best']);review_best=None
        if grouped[tid]:
            target_id=min(grouped[tid],key=lambda t:(grouped[tid][t][0]['actual_review_attempts'],t))
            choices=grouped[tid][target_id]
            review_best=min(choices,key=lambda r:(not r['nominal_refutation_template_qualified'],r['nominal_cost_s'],r['action_id']))
        modes={'search':search,'review':review_best};mode=preferred if modes[preferred] is not None else ('search' if preferred=='review' else 'review')
        best=modes[mode]
        original['base_search_best']=search;original['best']=deepcopy(best)
        original['candidate_count_scope']='registered search candidates; review target/action pairs are counted separately in inventory_review'
        original['inventory_mode']=mode if best is not None else None
        original['inventory_review']=dict(preferred_mode=preferred,selected_mode=mode if best is not None else None,
            desired_mode_unavailable_fallback=best is not None and mode!=preferred,
            eligible_targets=len(grouped[tid]),eligible_action_target_pairs=sum(len(v) for v in grouped[tid].values()),
            best=review_best,max_actual_attempts_per_track=limit,
            target_order='fewest actual review attempts, then stable public track ID',
            action_order='nominal finite-template qualification, then complete cost, then action ID',
            calibrated_candidate_value_or_probability_used=False)
        original['reference_objective']=('one requested candidate review per cost inside the explicitly ordered target queue' if mode=='review' and best else
            'not_yet_observed_registered_position_count_per_cost')
    selected=None
    if not early:
        for tid in base['scan_order']:
            if by_id[tid]['best'] is not None:selected=by_id[tid]['best'];break
    mode=None if selected is None else by_id[selected['task_id']].get('inventory_mode','task_default')
    result=deepcopy(base)
    result.update(schema_version=VERSION,policy_id=POLICY_ID,base_policy_id=base['policy_id'],base_context_sha256=base['context_sha256'],
        context_sha256=full_context_hash,
        context_hash_basis='complete public task, snapshot, quotes, review state and explicit nominal target/action opportunities',
        task_summaries=summaries,status='chosen' if selected else 'blocked' if early=='execution_not_ready' else 'terminated',
        action_id=None if selected is None else selected['action_id'],task_id=None if selected is None else selected['task_id'],
        task_kind=None if selected is None else selected['task_kind'],component_id=None if selected is None else selected['component_id'],
        selected_nominal_cost_s=None if selected is None else selected['nominal_cost_s'],selected_score=None if selected is None else selected['score'],
        selected_numerator=None if selected is None else selected['numerator'],request_mode=mode,
        review_target_track_id=selected.get('target_track_id') if selected is not None and mode=='review' else None,
        review_target_snapshot_id=selected.get('target_snapshot_id') if selected is not None and mode=='review' else None,
        nominal_review_opportunity=selected.get('nominal_opportunity') if selected is not None and mode=='review' else None,
        reason='public_task_rotation_with_inventory_search_review_alternation' if selected else early or 'no_feasible_search_or_review_reference_action',
        termination_reason=None if selected else early or 'no_feasible_search_or_review_reference_action',
        selected_task_score_uses_severe_belief=selected is not None and selected['task_kind']=='severe',
        inventory_review_is_not_calibrated_confirmation=True,base_candidates_never_deleted_by_this_scheduler=True)
    for obligation in result['remaining_obligations']:
        if obligation['task_kind']=='inventory':
            obligation['review_state']=deepcopy(review['tasks'][obligation['task_id']])
            obligation['review_attempt_limit_is_not_a_stopping_guarantee']=True
    return result

