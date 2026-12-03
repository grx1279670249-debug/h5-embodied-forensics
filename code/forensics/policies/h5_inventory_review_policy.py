"""Public search/review alternation inside the existing mixed task rotation.

This is a bounded functional reference, not a learned existence model or a
cross-task risk optimizer. Review opportunities are supplied explicitly from
public track estimates and geometry; no world or private instance is consulted.
"""
from __future__ import annotations

from copy import deepcopy

from forensics.policies.h5_feedback_policy import json_sha256
from forensics.policies.h5_mixed_policy import choose_mixed_action
from forensics.state.h5_mixed_state import public_copy
from forensics.state.h5_inventory_review import (
    VERSION as REVIEW_STATE_VERSION,OPPORTUNITY_VERSION,OPPORTUNITY_FIELDS,
    freeze_public_target,_check_points,_qualified,need,
)

VERSION='h5.inventory_search_review_reference.v1'
POLICY_ID='mixed_round_robin_inventory_search_review_v1'


def choose_with_inventory_review(task,snapshot,action_costs,review_state,review_opportunities):
    """Use a flat public [{target_track_id,target_snapshot_id,opportunity}] list.

    Each inventory task alternates desired search/review mode after actual
    executions, including failed captures. Missing desired actions fall back to
    the other mode. Eligible targets are ordered by fewest actual review tries,
    then stable track ID. For that target, full nominal finite-template support
    is preferred, then least complete quote, then action ID. Every target has
    the sidecar's declared finite attempt limit.
    """
    base=choose_mixed_action(task,snapshot,action_costs)
    review=public_copy(review_state);opportunities=public_copy(review_opportunities)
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
        context_sha256=json_sha256(dict(task=task,snapshot=snapshot,action_costs=action_costs,review_state=review,review_opportunities=opportunities)),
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


choose_inventory_review_action=choose_with_inventory_review
