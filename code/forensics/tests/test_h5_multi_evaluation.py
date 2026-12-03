"""Hand-constructed multi-component tapes; no simulation or inference runs."""
from copy import deepcopy
import math
import pytest

from forensics.policies.h5_feedback_policy import pose_group_id
from forensics.policies.h5_multi_policy import build_catalog
from forensics.evaluation.h5_multi_evaluation import score_snapshot,score_episode,EvaluationError


def catalog():
    patches={f'{cid}:p{i}':dict(component_id=cid,area_m2=1.,area_fraction=.25) for cid in ('A','B') for i in (0,1)}
    components={cid:dict(patch_ids=[cid+':p0',cid+':p1'],supported_patch_ids=[cid+':p0']) for cid in ('A','B')}
    actions=[]
    for cid,x in [('A',0.),('B',10.)]:
        point=[x,0.,1.];forward=[1.,0.,0.]
        actions.append(dict(action_id=cid+':view',component_id=cid,local_action_id='view',node_id=cid+':node',
            camera_position_m=point,forward=forward,pose_group_id=pose_group_id(point,forward),
            support=[dict(patch_id=cid+':p0',quality=.9)]))
    return build_catalog(components,patches,actions)


def posterior(values):
    # Fixture-only independent local model; no whole-bridge probability exists.
    return dict(status='ok',patches={p:dict(event=v,eligible=1.,mimic=0.) for p,v in values.items()},
                global_ignored=None,**{'global':{'any_event':1-math.prod(1-v for v in values.values())}})


def fresh(cat):
    states={}
    for cid,component in cat['components'].items():
        values={p:(.1 if cid=='A' else .2) for p in component['patch_ids']}
        states[cid]=dict(component_id=cid,status='ready',current=True,reports=[],
            report_counts=dict.fromkeys(values,0),posterior=posterior(values),projection={'payload':{'prior':{'frozen':'assumption_'+cid}}})
    return dict(episode_id='toy',status='ready',current=True,
        agent=dict(node_id='start',actual_position_m=[-2.,0.,1.]),
        execution=dict(requests_used=0,max_requests=864,elapsed_s=0.,time_budget_s=60.,remaining_budget_s=60.,remaining_requests=864,pose_attempts={}),
        components=states,task_status=dict(full_task_complete=False,engineering_completion_assessed=False))


def truth():
    return {cid:dict(component_id=cid,branch='S',source_degraded=False,**{'lambda':None},
        cells={f'{cid}:p{i}':dict(b=cid=='A' and i==0,e=True,m=False) for i in (0,1)}) for cid in ('A','B')}


def tape(failure_at=None):
    cat=catalog();state=fresh(cat);start=dict(episode_id='toy',snapshot=deepcopy(state),
        task={'execution_parameters':{'speed_m_s':1.5,'time_multiplier':1.5}})
    events=[]
    for index,cid in enumerate(('A','B','A'),1):
        a=next(x for x in cat['actions'] if x['component_id']==cid)
        previous=state['agent']['actual_position_m'];position=a['camera_position_m']
        distance=math.dist(previous,position)
        failed=index==failure_at
        costs=dict(request_checks=.5,movement=distance,preparation=.3,acquisition=2.,processing=0. if failed else .4)
        delta=math.fsum(costs.values());elapsed=state['execution']['elapsed_s']+delta
        state['agent']=dict(node_id=a['node_id'],actual_position_m=list(position))
        pose=a['pose_group_id'];attempts=state['execution']['pose_attempts'];attempts[pose]=attempts.get(pose,0)+1
        state['execution'].update(requests_used=index,elapsed_s=elapsed,remaining_budget_s=60.-elapsed,remaining_requests=864-index)
        reports=[];root='execution_'+str(index)+':capture'
        if not failed:
            report=dict(id='report_'+str(index),component_id=cid,patch_id=cid+':p0',capture_root=root,
                source_group='visual_0',repeat_group='visual_0:'+cid+':p0',modality='visual',
                quality='.9',qualification=True,outcome='buckling_cue' if cid=='A' else 'local_no_detection')
            reports=[report];component=state['components'][cid]
            component['reports'].append(deepcopy(report));component['report_counts'][cid+':p0']+=1
            values={p:r['event'] for p,r in component['posterior']['patches'].items()}
            values[cid+':p0']=(.8 if index==1 else .95) if cid=='A' else .02
            component['posterior']=posterior(values)
        ex=dict(id='execution_'+str(index),episode_id='toy',step_index=index,action_id=a['action_id'],component_id=cid,
            actual_node=a['node_id'],actual_position_m=list(position),travelled_distance_m=distance,
            nominal_camera_pose=dict(position_m=list(a['camera_position_m']),forward=list(a['forward'])),
            acquisition_success=not failed,processing_completed=not failed,
            failure_reason='acquisition_failure' if failed else None,cost_s=costs,elapsed_s=delta,cumulative_s=elapsed)
        events.append(dict(execution=ex,reports=reports,snapshot=deepcopy(state),
            acquisition=dict(id=root,status='failed' if failed else 'captured')))
    end=dict(episode_id='toy',snapshot=deepcopy(state),completion_claim=None,full_task_complete=False)
    public=dict(episode_id='toy',run_status='PASS',start=start,actions=events,end=end)
    return cat,public,dict(worlds=truth())


def test_per_component_scores_and_global_area_weighting_have_no_bridge_probability():
    cat,public,private=tape();score=score_episode(public,private,cat,time_grid=(5.,10.,20.,40.,60.))
    terminal=score['terminal'];a=terminal['components']['A'];b=terminal['components']['B']
    assert a['full_scope']['area_brier']==pytest.approx(((.95-1)**2+.1**2)/2)
    assert b['full_scope']['area_brier']==pytest.approx((.02**2+.2**2)/2)
    assert terminal['overall']['full_scope']['area_brier']==pytest.approx(((.95-1)**2+.1**2+.02**2+.2**2)/4)
    assert terminal['overall']['bridge_any_probability'] is None
    assert terminal['overall']['bridge_any_brier'] is None
    assert score['bridge_probability_evaluated'] is False
    assert score['component_switches']==2
    assert score['cross_component_movement_cost_s']==20.
    assert score['total_cost_s']==pytest.approx(31.6)
    assert score['cost_by_stage_s']['movement']==22.
    assert score['first_true_b_evidence_cost_s']['A']['cue']==pytest.approx(5.2)


def test_unvisited_component_preserves_initial_prior_and_history_across_switches():
    cat,public,private=tape();points=score_episode(public,private,cat)['checkpoints']
    assert points[1]['components']['B']==points[0]['components']['B']
    assert points[2]['components']['A']==points[1]['components']['A']
    assert points[3]['components']['B']==points[2]['components']['B']


def test_time_curve_uses_only_last_completed_evidence_and_labels_end_extension():
    cat,public,private=tape();score=score_episode(public,private,cat,time_grid=(5.,10.,20.,40.))
    points=score['time_points']
    assert [x['source_prefix'] for x in points]==[0,1,2,3]
    assert [x['action_in_progress'] for x in points]==[True,True,True,False]
    assert points[-1]['post_termination_extension'] is True
    assert all(not x['new_evidence_imputed'] for x in points)


def test_failed_capture_has_paid_cost_but_no_new_component_evidence():
    cat,public,private=tape(failure_at=2);score=score_episode(public,private,cat)
    assert score['total_cost_s']==pytest.approx(31.2)
    assert score['action_failure_counts']=={'acquisition_failure':1}
    assert score['terminal']['components']['B']['report_count']==0
    assert score['terminal']['components']['B']['evidence_funnel']['targeted_without_report_true_b']==0
    assert score['action_diagnostics'][1]['new_reports']==0


@pytest.mark.parametrize('mutation',['time_reset','duplicate_execution','free_teleport','untargeted_belief','lost_history','invented_report','raw_report_changed','pose_counter_reset'])
def test_invalid_cross_component_tape_is_rejected(mutation):
    cat,public,private=tape();a=public['actions'][1]
    if mutation=='time_reset':a['snapshot']['execution']['elapsed_s']=a['execution']['elapsed_s']
    elif mutation=='duplicate_execution':a['execution']['id']=public['actions'][0]['execution']['id']
    elif mutation=='free_teleport':
        a['execution']['travelled_distance_m']=0.
        a['execution']['cost_s']['movement']=0.
        a['execution']['elapsed_s']-=10.;a['execution']['cumulative_s']-=10.
        a['snapshot']['execution']['elapsed_s']-=10.;a['snapshot']['execution']['remaining_budget_s']+=10.
    elif mutation=='untargeted_belief':a['snapshot']['components']['A']['posterior']['patches']['A:p0']['event']=.7
    elif mutation=='lost_history':
        a['snapshot']['components']['A']['reports']=[];a['snapshot']['components']['A']['report_counts']['A:p0']=0
    elif mutation=='invented_report':a['reports']=[]
    elif mutation=='raw_report_changed':a['reports'][0]['outcome']='suspected'
    else:a['snapshot']['execution']['pose_attempts']={cat['actions'][1]['pose_group_id']:2}
    with pytest.raises(EvaluationError):score_episode(public,private,cat)


def test_false_healthy_label_or_terminal_evidence_cannot_be_invented():
    cat,public,private=tape();public['end']['full_task_complete']=True
    with pytest.raises(EvaluationError):score_episode(public,private,cat)


def test_missing_positive_denominator_remains_undefined():
    cat,public,private=tape();private['worlds']['A']['cells']['A:p0']['b']=False
    s=score_episode(public,private,cat)
    assert s['terminal']['overall']['truth_positive']['area_brier'] is None
    assert s['terminal']['components']['A']['truth_positive']['area_brier'] is None


def test_capture_aliases_cannot_count_twice_in_component_snapshot():
    cat,public,private=tape();state=deepcopy(public['end']['snapshot']);c=state['components']['A']
    c['reports'].append(dict(c['reports'][0],id='duplicate_alias'));c['report_counts']['A:p0']+=1
    with pytest.raises(EvaluationError):score_snapshot(state,private['worlds'],cat)
