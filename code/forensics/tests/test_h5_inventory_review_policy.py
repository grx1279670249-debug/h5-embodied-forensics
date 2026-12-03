"""Public toy actions test reference scheduling without world/RNG execution."""
from copy import deepcopy

import pytest

from forensics.tests.test_h5_mixed_policy import fixture as mixed_fixture,advance,seal,summary
from forensics.policies.h5_mixed_policy import choose_mixed_action
from forensics.policies.h5_inventory_review_policy import choose_with_inventory_review,POLICY_ID
from forensics.state.h5_inventory_review import (
    InventoryReviewState,ReviewInputError,freeze_public_target,review_template_points,OPPORTUNITY_VERSION,
)

TID='inventory:P2_C1';TRACK=TID+':track0'


def fixture():
    task,snap,quotes=mixed_fixture();task['surfaces']={};snap['episode_id']='reference_fixture'
    for tid,r in task['registry'].items():
        if r['task_kind']!='inventory':continue
        sid=r['component_id']+':shell';r.update(quality_min_inclusive=.75,registered_support_required=False)
        task['surfaces'][sid]=dict(surface_id=sid,kind='cylinder',width_m=2.,height_m=3.,periodic_u=True)
        for aid in r['action_ids']:task['actions'][aid]['surface_id']=sid
    track=dict(track_id=TRACK,current=True,status='clue_pending_review',surface_id='P2_C1:shell',category='crack',
        uv_m=[.5,1.],position_std_m=[.01,.01],attribute_gaps=['width_m'],
        observation_refs=[dict(observation_id='obs0',capture_root='capture0',source_id='visual_0',detection_id='capture0:d0')])
    snap['typed_state']['tasks'][TID]['tracks']=[track]
    state=InventoryReviewState(task['registry'],task['actions'],task['surfaces']).snapshot()
    seal(task)
    return task,snap,quotes,state


def opportunities(task,snap,track_id=TRACK):
    target=freeze_public_target(snap,TID,track_id);surface=task['surfaces'][target['surface_id']]
    rows=[dict(uv_m=uv,status='observed',quality=.85) for uv in review_template_points(target,surface)]
    return [dict(target_track_id=track_id,target_snapshot_id=target['target_snapshot_id'],
        opportunity=dict(schema_version=OPPORTUNITY_VERSION,task_id=TID,action_id=aid,quality_min=.75,
            centre=deepcopy(rows[0]),template_points=deepcopy(rows),template_all_qualified=True))
        for aid in task['registry'][TID]['action_ids']]


def choose(task,snap,quotes,state,ops=None):
    return choose_with_inventory_review(task,snap,quotes,state,opportunities(task,snap) if ops is None else ops)


def all_base_gains_zero(task,snap):
    for component in snap['components'].values():
        for p in component['posterior']['patches'].values():p['event']=0.
    for tid,st in snap['typed_state']['tasks'].items():
        for cell in st['coverage'].values():cell.update(has_observed_report=True,observed_report_count=1)
        if st['task_kind']=='bearing':
            for p in st['properties']:
                st['properties'][p]=dict(current=True,status='estimated',best_single={'value':0.,'std':.001,'status':'estimated','unit':'m'})


def test_original_round_robin_keeps_severe_choice_then_inventory_search_default():
    task,snap,quotes,state=fixture();base=choose_mixed_action(task,snap,quotes);out=choose(task,snap,quotes,state)
    assert out['action_id']==base['action_id'] and out['selected_score']==base['selected_score']
    assert out['request_mode']=='task_default' and out['selected_task_score_uses_severe_belief']
    advance(task,snap,out['action_id']);out=choose(task,snap,quotes,state)
    assert out['task_id']==TID and out['request_mode']=='search' and out['review_target_track_id'] is None
    assert not out['scores_compared_across_different_tasks'] and out['policy_id']==POLICY_ID


def test_explicit_search_then_review_phase_then_search_phase():
    task,snap,quotes,state=fixture();advance(task,snap,'severe:P2_C1:view0')
    state['tasks'][TID].update(preferred_next_mode='review',last_mode='search',search_requests=1)
    out=choose(task,snap,quotes,state)
    assert out['request_mode']=='review' and out['review_target_track_id']==TRACK
    assert out['selected_numerator']==1. and not out['selected_task_score_uses_severe_belief']
    state['tasks'][TID].update(preferred_next_mode='search',last_mode='review',review_requests=1)
    assert choose(task,snap,quotes,state)['request_mode']=='search'


def test_review_can_rescue_base_termination_without_fabricating_new_coverage_gain():
    task,snap,quotes,state=fixture();all_base_gains_zero(task,snap)
    assert choose_mixed_action(task,snap,quotes)['status']=='terminated'
    out=choose(task,snap,quotes,state)
    assert out['status']=='chosen' and out['task_id']==TID and out['request_mode']=='review'
    s=summary(out,TID)
    assert s['base_search_best'] is None and s['positive_gain_candidates']==0
    assert s['inventory_review']['eligible_targets']==1 and s['inventory_review']['eligible_action_target_pairs']==2
    assert s['inventory_review']['desired_mode_unavailable_fallback']
    assert not out['full_task_complete'] and not out['engineering_completion_claim']


def test_no_review_opportunity_falls_back_to_public_search():
    task,snap,quotes,state=fixture();advance(task,snap,'severe:P2_C1:view0')
    state['tasks'][TID]['preferred_next_mode']='review'
    out=choose(task,snap,quotes,state,[])
    assert out['request_mode']=='search' and summary(out,TID)['inventory_review']['desired_mode_unavailable_fallback']


def test_attempt_limit_blocks_review_even_with_perfect_nominal_quality():
    task,snap,quotes,state=fixture();all_base_gains_zero(task,snap)
    state['tasks'][TID]['candidates'][TRACK]=dict(actual_review_attempts=2,current=True)
    out=choose(task,snap,quotes,state)
    assert out['status']=='terminated' and out['action_id'] is None
    assert not out['full_task_complete']


def test_unresolved_identity_conflict_blocks_review_but_not_other_task_search():
    task,snap,quotes,state=fixture();advance(task,snap,'severe:P2_C1:view0')
    state['tasks'][TID]['preferred_next_mode']='review'
    state['tasks'][TID]['candidates'][TRACK]=dict(actual_review_attempts=1,current=False)
    out=choose(task,snap,quotes,state)
    assert out['request_mode']=='search' and summary(out,TID)['inventory_review']['eligible_targets']==0


def test_review_on_continuous_target_does_not_need_old_registered_grid_support():
    task,snap,quotes,state=fixture();all_base_gains_zero(task,snap)
    for aid in task['registry'][TID]['action_ids']:
        task['actions'][aid].update(support=[],qualified_patch_ids=[])
    task['registry'][TID]['supported_patch_ids']=[]
    task['registry'][TID]['unsupported_patch_ids']=list(task['registry'][TID]['full_scope_patch_ids']);seal(task)
    out=choose(task,snap,quotes,state)
    assert out['request_mode']=='review'
    task['registry'][TID]['registered_support_required']=True;seal(task)
    assert choose(task,snap,quotes,state)['status']=='terminated'


def test_review_respects_complete_budget_pose_cap_and_no_path_quotes():
    task,snap,quotes,state=fixture();all_base_gains_zero(task,snap)
    a0,a1=task['registry'][TID]['action_ids']
    for _ in range(3):advance(task,snap,a0)
    quotes[a1]=None
    assert choose(task,snap,quotes,state)['status']=='terminated'
    task,snap,quotes,state=fixture();all_base_gains_zero(task,snap)
    snap['execution'].update(elapsed_s=3995.,remaining_budget_s=5.)
    assert choose(task,snap,quotes,state)['status']=='terminated'


def test_full_nominal_template_precedes_cost_and_cost_precedes_action_id():
    task,snap,quotes,state=fixture();all_base_gains_zero(task,snap)
    ops=opportunities(task,snap);a0,a1=task['registry'][TID]['action_ids'];quotes[a0]=4.;quotes[a1]=10.
    op=ops[0]['opportunity'];op['template_points'][1].update(status='occluded',quality=None);op['template_all_qualified']=False
    assert choose(task,snap,quotes,state,ops)['action_id']==a1
    ops=opportunities(task,snap)
    assert choose(task,snap,quotes,state,ops)['action_id']==a0


def test_fewest_actual_attempts_precedes_stable_target_id():
    task,snap,quotes,state=fixture();all_base_gains_zero(task,snap)
    track=deepcopy(snap['typed_state']['tasks'][TID]['tracks'][0]);track['track_id']='z-track'
    snap['typed_state']['tasks'][TID]['tracks'].append(track)
    state['tasks'][TID]['candidates'][TRACK]=dict(actual_review_attempts=1,current=True)
    ops=opportunities(task,snap)+opportunities(task,snap,'z-track')
    assert choose(task,snap,quotes,state,ops)['review_target_track_id']=='z-track'


@pytest.mark.parametrize('bad',('stale_target','wrong_surface','duplicate'))
def test_opportunity_identity_and_ownership_are_checked(bad):
    task,snap,quotes,state=fixture();ops=opportunities(task,snap)
    if bad=='stale_target':ops[0]['target_snapshot_id']='future_target'
    elif bad=='wrong_surface':task['actions'][ops[0]['opportunity']['action_id']]['surface_id']='another_surface';seal(task)
    else:ops.append(deepcopy(ops[0]))
    with pytest.raises(ReviewInputError):choose(task,snap,quotes,state,ops)


def test_execution_gate_blocks_review_and_public_inputs_remain_unchanged():
    task,snap,quotes,state=fixture();ops=opportunities(task,snap);before=deepcopy((task,snap,quotes,state,ops))
    out=choose(task,snap,quotes,state,ops)
    assert (task,snap,quotes,state,ops)==before
    assert choose(task,snap,quotes,state,ops)==out
    snap['execution_ready']=False;snap['execution_gate']={'status':'processing_pending'}
    blocked=choose(task,snap,quotes,state,ops)
    assert blocked['status']=='blocked' and blocked['action_id'] is None
