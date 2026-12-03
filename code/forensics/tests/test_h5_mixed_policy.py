"""Public toy work orders for the transparent mixed functional scheduler."""
from copy import deepcopy
from decimal import Decimal

import pytest

from forensics.policies.h5_feedback_policy import PolicyInputError,json_sha256,pose_group_id
from forensics.policies.h5_mixed_policy import choose_mixed_action,DEFAULT_TASK_ORDER


def seal(task):
    task['task_sha256']=json_sha256({k:v for k,v in task.items() if k!='task_sha256'})


def fixture():
    registry={};actions={};components={};typed={}
    for tid in DEFAULT_TASK_ORDER:
        kind,cid=tid.split(':',1);ids=[cid+':p0',cid+':p1'] if kind!='bearing' else [cid+':p0']
        registry[tid]=dict(task_id=tid,task_kind=kind,component_id=cid,scope_ref=tid+':scope',
            full_scope_patch_ids=ids,supported_patch_ids=list(ids),unsupported_patch_ids=[],action_ids=[],
            required_properties=['offset_m','gap_m'] if kind=='bearing' else {'crack':['length_m','width_m']} if kind=='inventory' else ['buckling_presence'])
        entry=registry[tid]
        if kind=='bearing':entry['reference_id']=cid+'_PED:front'
        for i in range(2):
            aid=tid+f':view{i}'
            x=0. if cid=='P2_C1' else 10. if cid=='P2_C2' else 20.+int(cid[-1])*5
            position=[x,float(i),1.];forward=[1.,0.,0.]
            support=ids if kind=='inventory' and i==0 else [ids[min(i,len(ids)-1)]]
            action=dict(action_id=aid,task_id=tid,task_kind=kind,component_id=cid,node_id=cid+f':node{i}',
                camera_position_m=position,forward=forward,pose_group_id=pose_group_id(position,forward),
                phase_costs=dict(request_checks=.5,preparation=.3,acquisition=4. if kind=='bearing' else 2.,processing=.8 if kind=='bearing' else .4),
                support=[dict(patch_id=p,quality=.9) for p in support],qualified_patch_ids=list(support))
            if kind=='bearing':action['reference_visibility']=dict(reference_id=entry['reference_id'],target_qualified=True,reference_qualified=True,measurement_qualified=True)
            actions[aid]=action;entry['action_ids'].append(aid)
        if kind=='severe':
            components[cid]=dict(task_id=tid,component_id=cid,scope_ref=entry['scope_ref'],current=True,status='ready',
                report_counts=dict.fromkeys(ids,0),reports=[],
                posterior={'status':'ok','patches':{pid:{'event':.1+.1*i} for i,pid in enumerate(ids)},'global':{'any_event':.5}})
        else:
            typed[tid]=dict(task_id=tid,task_kind=kind,component_id=cid,scope_ref=entry['scope_ref'],current=True,status='ready',
                coverage={pid:dict(has_observed_report=False,observed_report_count=0) for pid in ids},tracks=[],ambiguous_detections=[],
                properties={p:dict(current=False,status='unobserved',best_single=None) for p in entry['required_properties']} if kind=='bearing' else {})
    task=dict(schema_version='h5.p2_mixed_execution.v1.task',registry=registry,actions=actions,
        scheduler_task_order=list(DEFAULT_TASK_ORDER),geometry_catalog_sha256='public_geometry',
        max_actions=1000,time_budget_s=4000.,
        request_caps=dict(per_task_camera_pose=3,severe_reports_per_patch=32,global_camera_pose_counts_retained=True),
        capture_contract=dict(capture_failure_probability=.02),
        severe_observation_contract=dict(eligibility='E1',mimic='M0',source='known_normal',illumination=1.,
            model=dict(false_rejection='.10',exposure_probability='1',column_mimic_probability='0',source_degraded_probability='0',
                visual_table={'normal':{'absent':['.02','.05','.93'],'present':['.90','.05','.05']}})))
    seal(task)
    snapshot=dict(status='ready',current=True,execution_ready=True,execution_gate=None,blocked_task_ids=[],
        agent=dict(node_id='start',actual_position_m=[-1.,0.,1.]),
        execution=dict(requests_used=0,elapsed_s=0.,time_budget_s=4000.,remaining_budget_s=4000.,max_requests=1000,
            remaining_requests=1000,pose_attempts={},task_pose_attempts={},last_task_id=None),
        components=components,typed_state={'tasks':typed})
    quotes={aid:10. for aid in actions}
    return task,snapshot,quotes


def advance(task,snapshot,aid,*,paid_s=10.):
    action=task['actions'][aid];ex=snapshot['execution'];pose=action['pose_group_id'];tid=action['task_id']
    ex['requests_used']+=1;ex['remaining_requests']-=1;ex['elapsed_s']+=paid_s;ex['remaining_budget_s']-=paid_s
    ex['last_task_id']=tid;ex['pose_attempts'][pose]=ex['pose_attempts'].get(pose,0)+1
    key=tid+'|'+pose;ex['task_pose_attempts'][key]=ex['task_pose_attempts'].get(key,0)+1
    snapshot['agent'].update(node_id=action['node_id'],actual_position_m=list(action['camera_position_m']))


def summary(result,tid):return next(x for x in result['task_summaries'] if x['task_id']==tid)


def gap(result,tid):return next(x for x in result['remaining_obligations'] if x['task_id']==tid)


def test_public_round_robin_visits_all_eight_tasks_and_keeps_mixed_budget_above_old_1200():
    task,snap,quotes=fixture();selected=[]
    for tid in DEFAULT_TASK_ORDER:
        result=choose_mixed_action(task,snap,quotes)
        assert result['status']=='chosen' and result['task_id']==tid
        assert len(result['task_summaries'])==len(result['remaining_obligations'])==8
        assert 'decision_rows' not in result and result['scores_compared_across_different_tasks'] is False
        selected.append(tid);advance(task,snap,result['action_id'],paid_s=9.6)
    assert selected==list(DEFAULT_TASK_ORDER)
    assert choose_mixed_action(task,snap,quotes)['task_id']==DEFAULT_TASK_ORDER[0]


def test_severe_score_matches_independent_decimal_bayes_variance():
    task,snap,quotes=fixture();out=choose_mixed_action(task,snap,quotes)
    p=Decimal('.2');gain=Decimal(0)
    for a,b in zip(map(Decimal,('.10','.018','.045','.837')),map(Decimal,('.10','.810','.045','.045'))):
        mass=(1-p)*a+p*b;posterior=p*b/mass;gain+=mass*(posterior-p)**2
    assert out['action_id']=='severe:P2_C1:view1'
    assert out['selected_score']==pytest.approx(float(Decimal('.98')*gain/Decimal(10)),abs=1e-14)
    assert out['selected_task_score_uses_severe_belief'] is True
    assert out['severe_belief_used_for_any_score'] is True


def test_inventory_uses_new_observed_scope_count_per_cost_and_not_severe_probabilities():
    task,snap,quotes=fixture();advance(task,snap,'severe:P2_C1:view0')
    quotes['inventory:P2_C1:view0']=10.;quotes['inventory:P2_C1:view1']=3.2
    first=choose_mixed_action(task,snap,quotes)
    assert first['task_id']=='inventory:P2_C1' and first['action_id']=='inventory:P2_C1:view1'
    assert first['selected_numerator']==1. and first['selected_score']==pytest.approx(1/3.2)
    assert first['selected_task_score_uses_severe_belief'] is False
    changed=deepcopy(snap)
    for c in changed['components'].values():
        for p in c['posterior']['patches'].values():p['event']=.9
    second=choose_mixed_action(task,changed,quotes)
    assert second['action_id']==first['action_id'] and second['selected_score']==first['selected_score']


def test_observed_inventory_with_tracks_remains_unfinished_even_when_scheduler_skips_it():
    task,snap,quotes=fixture();tid='inventory:P2_C1'
    advance(task,snap,tid+':view0')
    state=snap['typed_state']['tasks'][tid]
    for c in state['coverage'].values():c.update(has_observed_report=True,observed_report_count=1)
    state['tracks']=[{'track_id':'candidate','attribute_gaps':['width_m']}]
    advance(task,snap,'severe:P2_C1:view0')
    out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']=='bearing:P2_B_G1' and summary(out,tid)['positive_gain_candidates']==0
    obligation=gap(out,tid)
    assert obligation['without_observed_scope_positions']==0 and obligation['tracks_pending_review']==1
    assert obligation['reported_track_attribute_gaps']==1 and obligation['full_task_complete'] is False


def test_zero_bearing_estimate_is_available_but_does_not_declare_precision_or_completion():
    task,snap,quotes=fixture();tid='bearing:P2_B_G1'
    advance(task,snap,tid+':view0')
    state=snap['typed_state']['tasks'][tid]
    for name in state['properties']:
        state['properties'][name]=dict(current=True,status='estimated',best_single={'status':'estimated','value':0.,'std':.001,'unit':'m'})
    advance(task,snap,'inventory:P2_C1:view0')
    out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']=='bearing:P2_B_G2' and summary(out,tid)['positive_gain_candidates']==0
    obligation=gap(out,tid)
    assert obligation['current_estimated_properties']==2 and obligation['properties_without_current_estimate']==[]
    assert obligation['engineering_precision_assessed'] is False and obligation['full_task_complete'] is False


def test_bearing_conflict_counts_as_missing_current_value_without_using_historical_answer():
    task,snap,quotes=fixture();advance(task,snap,'inventory:P2_C1:view0');tid='bearing:P2_B_G1'
    props=snap['typed_state']['tasks'][tid]['properties']
    props['offset_m'].update(status='conflict',historical_best_single={'value':100.,'std':.00001})
    props['gap_m']=dict(current=True,status='estimated',best_single={'status':'estimated','value':-.001,'std':.001,'unit':'m'})
    out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']==tid and out['selected_numerator']==1.
    assert gap(out,tid)['properties_without_current_estimate']==['offset_m']
    changed=deepcopy(snap);changed['typed_state']['tasks'][tid]['properties']['gap_m']['best_single']['value']=999.
    assert choose_mixed_action(task,changed,quotes)['action_id']==out['action_id']


def test_nominally_missing_reference_is_not_selected_just_because_properties_are_missing():
    task,snap,quotes=fixture();advance(task,snap,'inventory:P2_C1:view0');tid='bearing:P2_B_G1'
    for aid in task['registry'][tid]['action_ids']:
        task['actions'][aid]['reference_visibility'].update(reference_qualified=False,measurement_qualified=False)
    seal(task);out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']=='bearing:P2_B_G2'
    assert summary(out,tid)['blocked_candidate_reason_counts']['nominal_target_or_reference_not_qualified']==2
    assert gap(out,tid)['properties_without_current_estimate']==['gap_m','offset_m']


def test_same_physical_pose_can_have_separate_task_caps_but_global_counts_do_not_reset():
    task,snap,quotes=fixture()
    for _ in range(3):advance(task,snap,'severe:P2_C1:view0',paid_s=9.6)
    pose=task['actions']['severe:P2_C1:view0']['pose_group_id']
    assert task['actions']['inventory:P2_C1:view0']['pose_group_id']==pose
    out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']=='inventory:P2_C1' and out['action_id']=='inventory:P2_C1:view0'
    assert summary(out,'severe:P2_C1')['blocked_candidate_reason_counts']['per_task_pose_cap']==1
    bad=deepcopy(snap);bad['execution']['pose_attempts']={}
    with pytest.raises(PolicyInputError):choose_mixed_action(task,bad,quotes)


def test_all_incident_severe_actions_respect_report_cap_including_mixed_new_support():
    task,snap,quotes=fixture();tid='severe:P2_C1';template=task['actions'][tid+':view0'];extra=[]
    for i in range(11):
        aid=tid+f':extra{i:02d}';action=deepcopy(template);position=[0.,float(i+2),1.]
        action.update(action_id=aid,node_id='extra_node'+str(i),camera_position_m=position,
                      pose_group_id=pose_group_id(position,action['forward']))
        task['actions'][aid]=action;task['registry'][tid]['action_ids'].append(aid);quotes[aid]=10.;extra.append(aid)
    task['actions'][tid+':view0']['support'].append({'patch_id':'P2_C1:p1','quality':.9})
    task['actions'][tid+':view0']['qualified_patch_ids'].append('P2_C1:p1');seal(task)
    component=snap['components']['P2_C1']
    for i in range(32):
        advance(task,snap,extra[i//3]);component['report_counts']['P2_C1:p0']+=1
        component['reports'].append(dict(id='report'+str(i),capture_root='capture'+str(i),patch_id='P2_C1:p0',
            component_id='P2_C1',scope_ref=component['scope_ref']))
    advance(task,snap,'bearing:P2_B_G4:view0')
    out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']==tid and out['action_id']==tid+':view1'
    assert summary(out,tid)['blocked_candidate_reason_counts']['severe_report_cap']==12


def test_blocked_task_is_skipped_and_kept_in_remaining_obligations():
    task,snap,quotes=fixture();tid='severe:P2_C1'
    snap['blocked_task_ids']=[tid];snap['components']['P2_C1'].update(current=False,status='pending_or_provenance_conflict',posterior=None)
    out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']=='inventory:P2_C1' and gap(out,tid)['current'] is False
    assert summary(out,tid)['blocked_candidate_reason_counts']['task_not_current']==2


def test_budget_and_request_exhaustion_never_become_engineering_completion():
    task,snap,quotes=fixture();snap['execution'].update(elapsed_s=3997.,remaining_budget_s=3.)
    out=choose_mixed_action(task,snap,quotes)
    assert out['status']=='terminated' and out['action_id'] is None
    assert len(out['remaining_obligations'])==8 and out['full_task_complete'] is False
    assert out['engineering_completion_claim'] is False
    task['max_actions']=1;seal(task);snap['execution'].update(max_requests=1,remaining_requests=1)
    snap['execution'].update(elapsed_s=0.,remaining_budget_s=4000.)
    advance(task,snap,'severe:P2_C1:view0')
    out=choose_mixed_action(task,snap,quotes)
    assert out['status']=='terminated' and out['termination_reason']=='request_cap_reached'


def test_execution_gate_blocks_selection_without_erasing_task_obligations():
    task,snap,quotes=fixture();snap['execution_ready']=False;snap['execution_gate']={'status':'processing_pending'}
    out=choose_mixed_action(task,snap,quotes)
    assert out['status']=='blocked' and out['action_id'] is None and len(out['task_summaries'])==8


def test_last_task_is_required_after_a_failed_or_successful_attempt():
    task,snap,quotes=fixture();advance(task,snap,'severe:P2_C1:view0',paid_s=9.6)
    snap['execution'].pop('last_task_id')
    with pytest.raises(PolicyInputError):choose_mixed_action(task,snap,quotes)


def test_no_cross_task_score_competition_and_input_hash_is_complete_and_deterministic():
    task,snap,quotes=fixture();before=deepcopy((task,snap,quotes))
    quotes['inventory:P2_C1:view0']=3.2;expected=json_sha256(dict(task=task,snapshot=snap,action_costs=quotes))
    out=choose_mixed_action(task,snap,quotes)
    assert out['task_id']=='severe:P2_C1' and out['context_sha256']==expected
    assert out['scores_compared_across_different_tasks'] is False
    assert task==before[0] and snap==before[1]
    assert choose_mixed_action(task,snap,quotes)==out


@pytest.mark.parametrize('field',('seed','global_world_seed','truth','truth_ids','private_bias','inventory_truth','random_audits'))
def test_private_fields_are_rejected_even_inside_a_public_looking_snapshot(field):
    task,snap,quotes=fixture();snap['typed_state'][field]={}
    with pytest.raises(PolicyInputError):choose_mixed_action(task,snap,quotes)


def test_changed_task_or_unavailable_quote_cannot_silently_change_contract():
    task,snap,quotes=fixture();task['time_budget_s']=5000.
    with pytest.raises(PolicyInputError):choose_mixed_action(task,snap,quotes)
    task,snap,quotes=fixture();quotes.pop(next(iter(quotes)))
    with pytest.raises(PolicyInputError):choose_mixed_action(task,snap,quotes)


def test_reference_kernel_changes_require_a_new_severe_rule():
    task,snap,quotes=fixture();task['severe_observation_contract']['model']['false_rejection']='.2';seal(task)
    with pytest.raises(PolicyInputError):choose_mixed_action(task,snap,quotes)
