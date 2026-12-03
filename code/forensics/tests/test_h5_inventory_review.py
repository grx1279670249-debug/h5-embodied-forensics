"""Hand-authored public evidence tapes; no geometry engine/world is executed."""
from copy import deepcopy

import pytest

from forensics.state.h5_inventory_review import (
    InventoryReviewState,ReviewInputError,freeze_public_target,review_template_points,
    OPPORTUNITY_VERSION,OBSERVABILITY_VERSION,
)

TID='inventory:C1';AID=TID+':view';TRACK=TID+':track0';SID='C1:shell'


def fixture(*,registered_support_required=False):
    entry=dict(task_id=TID,task_kind='inventory',component_id='C1',scope_ref=TID+':scope',
        quality_min_inclusive=.75,registered_support_required=registered_support_required)
    action=dict(action_id=AID,task_id=TID,task_kind='inventory',component_id='C1',surface_id=SID,
        node_id='n1',camera_position_m=[0.,0.,1.],forward=[1.,0.,0.],pose_group_id='pose1',
        phase_costs=dict(request_checks=.5,preparation=.3,acquisition=2.,processing=.4))
    surface=dict(surface_id=SID,kind='cylinder',width_m=2.,height_m=3.,periodic_u=True)
    ref=dict(observation_id='obs0',capture_root='capture0',source_id='visual_0',detection_id='capture0:d0')
    track=dict(track_id=TRACK,current=True,status='clue_pending_review',surface_id=SID,category='crack',
        uv_m=[.5,1.],position_std_m=[.01,.01],observation_refs=[ref])
    pre=dict(episode_id='episode',current=True,execution=dict(requests_used=1,elapsed_s=3.2),
        typed_state=dict(tasks={TID:dict(task_id=TID,task_kind='inventory',component_id='C1',scope_ref=entry['scope_ref'],
            current=True,status='ready',tracks=[track],accepted_observation_ids=['obs0'])}),
        factual_projection=dict(accepted_observation_ids=['obs0']))
    sidecar=InventoryReviewState({TID:entry},{AID:action},{SID:surface})
    return sidecar,pre,action,surface


def opportunity(pre,surface):
    target=freeze_public_target(pre,TID,TRACK)
    rows=[dict(uv_m=p,status='observed',quality=.85) for p in review_template_points(target,surface)]
    return dict(schema_version=OPPORTUNITY_VERSION,task_id=TID,action_id=AID,quality_min=.75,
        centre=rows[0],template_points=rows,template_all_qualified=True)


def attempt(sidecar,pre,action,surface,mode='absence'):
    intent=sidecar.register_intent(pre,TID,TRACK,AID,opportunity(pre,surface))
    n=intent['expected_step_index'];eid='exec'+str(n);cap='capture'+str(n);oid='obs'+str(n);proc='processing'+str(n)
    success=mode!='failed';processed=mode not in ('failed','pending')
    costs=dict(action['phase_costs'],movement=0.)
    if not processed:costs['processing']=0.
    elapsed=sum(costs.values())
    ex=dict(id=eid,episode_id='episode',step_index=n,task_id=TID,task_kind='inventory',action_id=AID,
        cost_s=costs,elapsed_s=elapsed,cumulative_s=pre['execution']['elapsed_s']+elapsed,
        acquisition_success=success,processing_completed=processed,processing_profile='inventory_reference',
        nominal_camera_pose=dict(position_m=action['camera_position_m'],forward=action['forward']))
    acq=dict(id=cap,execution_ref=eid,task_id=TID,status='captured' if success else 'failed',
        pose=dict(position=action['camera_position_m'],forward=action['forward']))
    obs=dict(schema_version='h5.mixed_observation.v1',id=oid,task_id=TID,task_kind='inventory',component_id='C1',
        scope_ref=pre['typed_state']['tasks'][TID]['scope_ref'],source_id='visual_0',execution_id=eid,capture_root=cap,
        processing_id=proc,processing_profile='inventory_reference',status='completed',coverage=[],detections=[],measurements={},reports=[])
    post=deepcopy(pre);post['execution']=dict(requests_used=n,elapsed_s=ex['cumulative_s'])
    if processed:
        post['typed_state']['tasks'][TID]['accepted_observation_ids'].append(oid)
        post['factual_projection']['accepted_observation_ids'].append(oid)
    if mode in ('support','other_track','other_category','multiple'):
        d=dict(id=cap+':d0',surface_id=SID,uv_m=[.5,1.],category='rust' if mode=='other_category' else 'crack',
            position_std_m=[.01,.01],attributes={})
        obs['detections']=[d]
        if mode=='multiple':obs['detections'].append(dict(d,id=cap+':d1'))
        if mode in ('support','multiple'):
            post['typed_state']['tasks'][TID]['tracks'][0]['observation_refs'].append(
                dict(observation_id=oid,capture_root=cap,source_id='visual_0',detection_id=d['id']))
    meta=dict(schema_version=OBSERVABILITY_VERSION,intent_id=intent['intent_id'],target_snapshot_id=intent['target_snapshot_id'],
        task_id=TID,action_id=AID,execution_id=eid,capture_root=cap,processing_id=proc if processed else None,
        source_id='visual_0' if processed else None,status='available' if processed else 'unavailable',quality_min=.75,
        centre=deepcopy(intent['nominal_opportunity']['centre']) if processed else None,
        template_points=deepcopy(intent['nominal_opportunity']['template_points']) if processed else [],
        template_all_qualified=processed)
    step=dict(execution=ex,acquisition=acq,observations=[obs] if processed else [],reports=[],
        request_intent=intent,review_observability=meta)
    return intent,step,post


def candidate(sidecar):return sidecar.snapshot()['tasks'][TID]['candidates'][TRACK]


def test_register_and_cancel_do_not_count_an_execution_or_fabricate_evidence():
    sidecar,pre,a,s=fixture();intent=sidecar.register_intent(pre,TID,TRACK,AID,opportunity(pre,s))
    assert candidate(sidecar)['actual_review_attempts']==0
    assert sidecar.register_intent(pre,TID,TRACK,AID,opportunity(pre,s))==intent
    sidecar.cancel_intent(intent['intent_id'])
    assert candidate(sidecar)['outcome_counts']=={} and candidate(sidecar)['actual_review_attempts']==0


def test_new_linked_support_then_qualified_absence_keeps_both_sources_and_conflict():
    sidecar,pre,a,s=fixture()
    first,step,post=attempt(sidecar,pre,a,s,'support');out=sidecar.consume(first['intent_id'],step,post)
    assert out['outcome']=='support' and out['actual_observation_admitted'] is True
    second,step2,post2=attempt(sidecar,post,a,s);out2=sidecar.consume(second['intent_id'],step2,post2)
    c=candidate(sidecar)
    assert out2['outcome']=='refutation' and c['review_evidence_status']=='conflict'
    assert c['actual_review_attempts']==2 and c['outcome_counts']=={'support':1,'refutation':1}
    assert c['calibrated_existence_probability'] is None and not c['candidate_rejected_or_deleted']
    assert not c['existence_confirmed'] and c['review_limit_reached_unresolved']
    assert c['original_clue_refs']==pre['typed_state']['tasks'][TID]['tracks'][0]['observation_refs']
    with pytest.raises(ReviewInputError,match='attempt limit'):sidecar.register_intent(post2,TID,TRACK,AID,opportunity(post2,s))


@pytest.mark.parametrize('mode,reason',[
    ('failed','execution_or_processing_unavailable'),('pending','execution_or_processing_unavailable'),
    ('other_track','nearby_detection_or_track_association_ambiguous'),
    ('other_category','nearby_detection_or_track_association_ambiguous'),
    ('multiple','nearby_detection_or_track_association_ambiguous'),
])
def test_failed_unfinished_or_ambiguous_requests_count_attempts_but_never_refute(mode,reason):
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s,mode)
    out=sidecar.consume(intent['intent_id'],step,post)
    assert out['outcome']=='unknown' and out['reason']==reason and not out['new_target_presence_evidence']
    assert candidate(sidecar)['actual_review_attempts']==1


@pytest.mark.parametrize('index,reason',[(0,'actual_target_centre_not_qualified'),(1,'finite_uncertainty_template_not_fully_qualified')])
def test_actual_occlusion_overrides_nominally_good_opportunity(index,reason):
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s)
    meta=step['review_observability'];meta['template_points'][index].update(status='occluded',quality=None)
    meta['centre']=deepcopy(meta['template_points'][0]);meta['template_all_qualified']=False
    out=sidecar.consume(intent['intent_id'],step,post)
    assert out['outcome']=='unknown' and out['reason']==reason


def test_completed_but_unavailable_actual_target_geometry_does_not_borrow_nominal_quality():
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s)
    step['review_observability'].update(status='unavailable',centre=None,template_points=[],template_all_qualified=False)
    out=sidecar.consume(intent['intent_id'],step,post)
    assert out['actual_observation_admitted'] and out['outcome']=='unknown'


def test_duplicate_final_archive_after_receipt_and_snapshot_fill_does_not_add_evidence():
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s)
    receipt=sidecar.consume(intent['intent_id'],step,post)
    step['snapshot']=dict(post,review_state=sidecar.snapshot());step['review_receipt']=receipt
    out=sidecar.consume(intent['intent_id'],step,step['snapshot'])
    assert out['status']=='duplicate' and candidate(sidecar)['actual_review_attempts']==1
    step['review_observability']['quality_min']=.70
    out=sidecar.consume(intent['intent_id'],step,post)
    assert out['status']=='conflict' and candidate(sidecar)['actual_review_attempts']==1
    assert candidate(sidecar)['current'] is False


@pytest.mark.parametrize('stage',('request_checks','preparation','acquisition','processing'))
def test_completed_processing_must_pay_every_required_phase(stage):
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s)
    ex=step['execution'];ex['cost_s'][stage]=0.;ex['elapsed_s']=sum(ex['cost_s'].values())
    ex['cumulative_s']=pre['execution']['elapsed_s']+ex['elapsed_s'];post['execution']['elapsed_s']=ex['cumulative_s']
    with pytest.raises(ReviewInputError,match='paid'):sidecar.consume(intent['intent_id'],step,post)
    assert candidate(sidecar)['actual_review_attempts']==0


@pytest.mark.parametrize('field,value',(('target_snapshot_id','future_target'),('capture_root','capture0'),('source_id','another_source')))
def test_actual_source_and_target_bindings_cannot_be_substituted(field,value):
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s)
    step['review_observability'][field]=value
    with pytest.raises(ReviewInputError):sidecar.consume(intent['intent_id'],step,post)


@pytest.mark.parametrize('projection',('typed','factual'))
def test_report_not_admitted_to_both_public_ledgers_is_not_negative_evidence(projection):
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s)
    obj=post['typed_state']['tasks'][TID] if projection=='typed' else post['factual_projection']
    obj['accepted_observation_ids'].remove(step['observations'][0]['id'])
    out=sidecar.consume(intent['intent_id'],step,post)
    assert out['outcome']=='unknown' and not out['actual_observation_admitted']


def test_old_observation_id_and_old_capture_are_not_new_review_evidence():
    for field in ('id','capture_root'):
        sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s)
        obs=step['observations'][0]
        if field=='id':obs['id']='obs0'
        else:
            obs['capture_root']='capture0';step['acquisition']['id']='capture0';step['review_observability']['capture_root']='capture0'
        with pytest.raises(ReviewInputError):sidecar.consume(intent['intent_id'],step,post)


def test_continuous_contract_does_not_reintroduce_registered_grid_coupling():
    for required,expected in ((False,'refutation'),(True,'unknown')):
        sidecar,pre,a,s=fixture(registered_support_required=required)
        intent,step,post=attempt(sidecar,pre,a,s)
        assert step['observations'][0]['coverage']==[]
        out=sidecar.consume(intent['intent_id'],step,post)
        assert out['outcome']==expected


def test_target_must_exist_before_action_and_track_private_fields_stay_rejected():
    sidecar,pre,a,s=fixture()
    with pytest.raises(ReviewInputError):freeze_public_target(pre,TID,'future_track')
    pre['typed_state']['tasks'][TID]['tracks'][0]['private_bias']=.01
    with pytest.raises(ValueError):freeze_public_target(pre,TID,TRACK)


def test_target_freezer_does_not_copy_unrelated_large_snapshot_members():
    sidecar,pre,a,s=fixture();before=freeze_public_target(pre,TID,TRACK)
    class NeverCopy:
        def __deepcopy__(self,memo):raise AssertionError('unrelated table was copied')
    pre['unrelated_large_table']=NeverCopy()
    assert freeze_public_target(pre,TID,TRACK)==before


def test_template_wraps_and_clips_but_is_only_a_finite_stencil():
    sidecar,pre,a,s=fixture();target=freeze_public_target(pre,TID,TRACK)
    target.update(uv_m=[.01,0.],position_std_m=[.01,.01])
    points=review_template_points(target,s)
    assert points[0]==[.01,0.] and [1.98,0.] in points
    assert len(points)==6 and all(0<=p[0]<2. and 0<=p[1]<=3. for p in points)
    target['position_std_m']=[0.,0.]
    assert review_template_points(target,s)==[[.01,0.]]


def test_search_mode_updates_only_from_real_execution_and_is_idempotent():
    sidecar,pre,a,s=fixture();intent,step,post=attempt(sidecar,pre,a,s,'failed')
    sidecar.cancel_intent(intent['intent_id']);step['request_intent']=None;step['review_observability']=None
    assert sidecar.record_search_execution(step,post)['status']=='recorded_search'
    assert sidecar.record_search_execution(step,post)['status']=='duplicate'
    schedule=sidecar.snapshot()['tasks'][TID]
    assert schedule['search_requests']==1 and schedule['review_requests']==0 and schedule['preferred_next_mode']=='review'
