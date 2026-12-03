"""Analytic review tapes; no world, RNG, inference or simulator is created."""
from copy import deepcopy
import pytest

from forensics.state.h5_inventory_review import InventoryReviewState,freeze_public_target,review_template_points
from forensics.evaluation.h5_inventory_review_evaluation import score_review_episode,ReviewEvaluationError,_sha


class FixtureGeometry:
    """Fixed ray outcomes for source-binding tests, not physical validation."""
    def inventory_point_quality(self,action_id,uv,occluders=()):
        if occluders and uv[0]>.51 and uv[1]>1.01:return 'occluded',None
        return 'observed',.85


def review_tape(outcomes=('support','refutation'),*,limit=2):
    tid='inventory:C1';aid='inventory:C1::view';sid='C1:shell';track_id='inventory:C1:track0'
    surface=dict(surface_id=sid,kind='cylinder',periodic_u=True,width_m=2.,height_m=3.)
    entry=dict(task_id=tid,task_kind='inventory',component_id='C1',scope_ref=tid+':scope',
        surface_id=sid,quality_min_inclusive=.75,registered_support_required=False)
    action=dict(action_id=aid,task_id=tid,task_kind='inventory',component_id='C1',surface_id=sid,
        node_id='n0',platform_position_m=[0.,0.,0.],camera_position_m=[0.,0.,1.],forward=[1.,0.,0.],pose_group_id='fixture_pose',
        phase_costs=dict(request_checks=.5,preparation=.3,acquisition=2.,processing=.4))
    task=dict(registry={tid:entry},actions={aid:action},surfaces={sid:surface},
        candidate_review_contract=dict(max_attempts_per_track=limit,match_radius_m=.04,
            finite_template_std_multiplier=3.,observation_reused=False,reference_rule_only=True,
            calibrated_existence_probability=False,engineering_confirmation=False))
    sidecar=InventoryReviewState(task['registry'],task['actions'],task['surfaces'],max_attempts_per_track=limit)
    geometry=FixtureGeometry();accepted=[];tracks=[];elapsed=0.;step_index=0;current=True;geo_audits=[];steps=[]

    def snapshot():
        value=dict(episode_id='review_fixture',current=True,
            execution=dict(requests_used=step_index,elapsed_s=elapsed),
            typed_state=dict(tasks={tid:dict(task_id=tid,task_kind='inventory',component_id='C1',scope_ref=entry['scope_ref'],
                status='ready' if current else 'pending_or_provenance_conflict',current=current,
                tracks=deepcopy(tracks),accepted_observation_ids=list(accepted))}),
            factual_projection=dict(accepted_observation_ids=list(accepted)),review_state=sidecar.snapshot())
        value['snapshot_id']='fixture_snapshot:'+_sha(value);return value

    initial=snapshot()
    def points(target,boxes=()):
        rows=[]
        for uv in review_template_points(target,surface):
            status,q=geometry.inventory_point_quality(aid,uv,boxes)
            rows.append(dict(uv_m=uv,status=status,quality=q))
        return rows

    def execute(mode):
        nonlocal elapsed,step_index,current
        pre=snapshot();intent=None
        if mode!='search':
            target=freeze_public_target(pre,tid,track_id);rows=points(target)
            opportunity=dict(schema_version='h5.inventory_review_opportunity.v1',task_id=tid,action_id=aid,
                quality_min=.75,centre=rows[0],template_points=rows,template_all_qualified=True)
            intent=sidecar.register_intent(pre,tid,track_id,aid,opportunity)
        step_index+=1;eid='review_fixture:exec'+str(step_index);capture=eid+':capture';processing=capture+':processing'
        success=mode!='failed';processed=mode not in ('failed','pending')
        costs=dict(action['phase_costs'],movement=0.)
        if not processed:costs['processing']=0.
        elapsed+=sum(costs.values())
        detections=[]
        if mode in ('search','support','ambiguous'):
            category='rust' if mode=='ambiguous' else 'crack'
            detections=[dict(id=capture+':d000',surface_id=sid,uv_m=[.5,1.],category=category,
                position_std_m=[.01,.01],attributes={})]
        obs=None
        if processed:
            obs=dict(schema_version='h5.mixed_observation.v1',id=processing+':observation',task_id=tid,task_kind='inventory',
                component_id='C1',scope_ref=entry['scope_ref'],source_id='visual_0',execution_id=eid,capture_root=capture,
                processing_id=processing,processing_profile='fixture_profile',status='completed',coverage=[],detections=detections,
                measurements={},reports=[])
            accepted.append(obs['id'])
            for d in detections:
                ref=dict(observation_id=obs['id'],capture_root=capture,source_id='visual_0',detection_id=d['id'])
                if mode=='search':tracks.append(dict(track_id=track_id,surface_id=sid,category='crack',uv_m=[.5,1.],
                    position_std_m=[.01,.01],observation_refs=[ref],status='clue_pending_review',current=True))
                elif mode=='support':tracks[0]['observation_refs'].append(ref)
                elif mode=='ambiguous':tracks.append(dict(track_id='other_track',surface_id=sid,category='rust',uv_m=[.5,1.],
                    position_std_m=[.01,.01],observation_refs=[ref],status='clue_pending_review',current=True))
        if mode=='pending':current=False
        acquisition=dict(id=capture,execution_ref=eid,task_id=tid,status='captured' if success else 'failed',
            pose=dict(frame_id='world',position=action['camera_position_m'],forward=action['forward']))
        execution=dict(id=eid,episode_id='review_fixture',step_index=step_index,action_id=aid,task_id=tid,task_kind='inventory',
            component_id='C1',acquisition_success=success,processing_completed=processed,processing_profile='fixture_profile',
            actual_node='n0',actual_position_m=[0.,0.,0.],
            nominal_camera_pose=dict(position_m=action['camera_position_m'],forward=action['forward']),
            cost_s=costs,elapsed_s=sum(costs.values()),cumulative_s=elapsed)
        step=dict(execution=execution,acquisition=acquisition,observations=[] if obs is None else [obs],reports=[],
            request_intent=intent,review_observability=None,review_receipt=None,snapshot=snapshot())
        if intent is None:step['review_receipt']=sidecar.record_search_execution(step,step['snapshot'])
        else:
            meta=dict(schema_version='h5.inventory_review_observability.v1',intent_id=intent['intent_id'],
                target_snapshot_id=intent['target_snapshot_id'],task_id=tid,action_id=aid,execution_id=eid,capture_root=capture,
                processing_id=None if obs is None else obs['processing_id'],source_id=None if obs is None else 'visual_0',
                status='available' if processed else 'unavailable',quality_min=.75,centre=None,template_points=[],template_all_qualified=False)
            boxes=[dict(lower_m=[0.,0.,0.],upper_m=[1.,1.,1.])] if mode=='partial_template' else []
            if processed:
                rows=points(intent['target_snapshot'],boxes)
                meta.update(centre=rows[0],template_points=rows,template_all_qualified=all(r['status']=='observed' and r['quality']>=.75 for r in rows))
            step['review_observability']=meta
            geo_audits.append(dict(intent_id=intent['intent_id'],execution_id=eid,action_id=aid,target_snapshot_id=intent['target_snapshot_id'],
                actual_observability=deepcopy(meta),observability_sha256=_sha(meta),occluders=boxes))
            step['review_receipt']=sidecar.consume(intent['intent_id'],step,step['snapshot'])
        step['snapshot']=snapshot();steps.append(step)
    execute('search')
    for outcome in outcomes:execute(outcome)
    public=dict(run_status='PASS',episode_id='review_fixture',start=dict(task=task,snapshot=initial),actions=steps,
                end=dict(snapshot=snapshot()),external_events=[])
    return public,sidecar.audit(),geometry,geo_audits


def test_support_and_refutation_keep_original_candidate_and_form_unresolved_conflict():
    public,audit,geometry,records=review_tape()
    result=score_review_episode(public,audit,geometry=geometry,geometry_audits=records)
    assert result['outcome_counts']=={'support':1,'refutation':1}
    assert result['review_requests']==2 and result['search_requests']==1 and result['conflicted_candidate_statuses']==1
    assert result['actual_geometry_recomputed'] and result['production_sidecar_replay_match']
    assert len(public['end']['snapshot']['typed_state']['tasks']['inventory:C1']['tracks'])==1
    target=public['end']['snapshot']['review_state']['tasks']['inventory:C1']['candidates']['inventory:C1:track0']
    assert not target['existence_confirmed'] and not target['candidate_rejected_or_deleted']


@pytest.mark.parametrize('mode,reason',[('failed','execution_or_processing_unavailable'),
    ('pending','execution_or_processing_unavailable'),('partial_template','finite_uncertainty_template_not_fully_qualified'),
    ('ambiguous','nearby_detection_or_track_association_ambiguous')])
def test_unavailable_or_ambiguous_review_is_not_negative_evidence(mode,reason):
    public,audit,geometry,records=review_tape((mode,))
    result=score_review_episode(public,audit,geometry=geometry,geometry_audits=records)
    assert result['outcome_counts']=={'unknown':1}
    assert result['independent_source_outcome_checks'][0]['reason']==reason


def test_no_geometry_callback_is_explicitly_only_a_source_and_sidecar_replay_check():
    public,audit,_,_=review_tape(('support',))
    result=score_review_episode(public,audit)
    assert result['actual_geometry_recomputed'] is False
    assert result['base_three_track_evaluation_required_separately'] is True


@pytest.mark.parametrize('fault',['future_target','old_capture','unpaid_processing','wrong_actual_target','invented_quality',
    'missing_geometry_record','forged_private_geometry','unadmitted_observation','forged_receipt','deleted_audit_event',
    'forged_completion','new_independence','changed_source_identity','wrong_actual_pose'])
def test_review_audit_rejects_forged_target_source_payment_and_outcome(fault):
    public,audit,geometry,records=review_tape(('support',));step=public['actions'][1]
    if fault=='future_target':step['request_intent']['target_snapshot']['uv_m']=[1.,1.]
    elif fault=='old_capture':step['acquisition']['id']=public['actions'][0]['acquisition']['id']
    elif fault=='unpaid_processing':step['execution']['cost_s']['processing']=0.
    elif fault=='wrong_actual_target':step['review_observability']['centre']['uv_m']=[1.,1.]
    elif fault=='invented_quality':
        step['review_observability']['template_points'][0]['quality']=.99
        records[0]['actual_observability']=deepcopy(step['review_observability']);records[0]['observability_sha256']=_sha(step['review_observability'])
    elif fault=='missing_geometry_record':records=[]
    elif fault=='forged_private_geometry':records[0]['occluders']=[dict(lower_m=[0.,0.,0.],upper_m=[1.,1.,1.])]
    elif fault=='unadmitted_observation':step['snapshot']['factual_projection']['accepted_observation_ids']=[]
    elif fault=='forged_receipt':step['review_receipt']['outcome']='refutation'
    elif fault=='deleted_audit_event':audit['events']=[]
    elif fault=='forged_completion':step['snapshot']['review_state']['full_task_complete']=True
    elif fault=='new_independence':step['review_receipt']['independent_evidence_assumed']=True
    elif fault=='changed_source_identity':step['review_observability']['execution_id']=None
    elif fault=='wrong_actual_pose':step['execution']['actual_node']='unreached'
    with pytest.raises(ReviewEvaluationError):score_review_episode(public,audit,geometry=geometry,geometry_audits=records)


def test_three_actual_review_attempts_are_outside_this_approved_interface_limit():
    public,audit,geometry,records=review_tape(('support','support','support'),limit=3)
    with pytest.raises(ReviewEvaluationError,match='at most two'):
        score_review_episode(public,audit,geometry=geometry,geometry_audits=records)


def test_current_record_has_no_private_truth_labels_in_review_target():
    public,audit,geometry,records=review_tape(('support',))
    public['actions'][1]['request_intent']['target_snapshot']['truth_id']='hidden_target'
    with pytest.raises(ReviewEvaluationError,match='private evaluator field'):
        score_review_episode(public,audit,geometry=geometry,geometry_audits=records)
