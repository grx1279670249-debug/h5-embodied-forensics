"""Analytic evaluator contracts; no world sampling or simulator calls."""
from copy import deepcopy
import pytest

from forensics.evaluation.h5_mixed_evaluation import (
    EvaluationError, _canonical_hash, _observation_contract as legacy_contract,
    score_episode as legacy_score_episode,
)
from forensics.evaluation.h5_inventory_evaluation_v2 import (
    CONTINUOUS_QUALIFICATION, _observation_contract, score_episode,
)


def continuous_fixture(*,threshold=.75,q=.82,detected=True,classification_correct=True):
    tid='inventory:C1';cid='C1';sid='C1:shell';pid='C1:p0';eid='fixture:exec0001'
    capture=eid+':capture';processing=capture+':processing'
    entry=dict(task_id=tid,task_kind='inventory',component_id=cid,scope_ref=tid+':scope',
        surface_id=sid,patches={pid:dict(id=pid,uv_m=[.8,1.],area_m2=1.)},quality_min_inclusive=threshold,
        qualification_basis=CONTINUOUS_QUALIFICATION)
    action=dict(action_id='inventory:C1::continuous',qualified_patch_ids=[])
    coverage=[dict(patch_id=pid,status='no_information',quality=.6)]
    category='crack' if classification_correct else 'rust'
    attributes=({'length_m':dict(status='estimated',value=.2,std=.005,unit='m'),
                 'width_m':dict(status='estimated',value=.001,std=.00015,unit='m')} if category=='crack' else
                {'area_m2':dict(status='estimated',value=.02,std=.002,unit='m2')})
    detection=dict(id=capture+':d000',surface_id=sid,uv_m=[.5,1.],category=category,
                   position_std_m=[.007,.007],attributes=attributes)
    obs=dict(schema_version='h5.mixed_observation.v1',id=processing+':observation',task_id=tid,
        task_kind='inventory',component_id=cid,scope_ref=entry['scope_ref'],source_id='visual_0',
        execution_id=eid,capture_root=capture,processing_id=processing,processing_profile='fixed_profile',
        status='completed',coverage=coverage,detections=[detection] if detected else [],measurements={},reports=[])
    ex=dict(id=eid,step_index=1,processing_profile='fixed_profile',frozen_coverage=deepcopy(coverage))
    acquisition=dict(id=capture)
    truth=dict(truth_id='private_truth',component_id=cid,surface_id=sid,uv_m=[.5,1.],
               category='crack',attributes=dict(length_m=.2,width_m=.001))
    qualified=q>=threshold
    draw=dict(truth_id=truth['truth_id'],geometric_status='observed',quality=q,qualified=qualified,
              detected=detected)
    if qualified:draw['detection_uniform']=.2 if detected else .999
    if detected:draw.update(classification_correct=classification_correct,
                           classification_uniform=.1 if classification_correct else .999)
    binding=dict(detection_id=detection['id'],truth_id=truth['truth_id'],is_false_positive=False,
        true_uv_m=truth['uv_m'],reported_uv_m=detection['uv_m'],reported_category=category,
        attribute_truth_applies=classification_correct)
    audit=dict(task_id=tid,capture_root=capture,component_id=cid,task_kind='inventory',
        action_id=action['action_id'],slot_index=1,source_id='visual_0',qualified_patch_ids=[],
        instance_draws=[draw],eligible_truth_ids=[truth['truth_id']] if qualified else [],
        detection_bindings=[binding] if detected else [],false_instance_generated=False,false_instance_uniform=.99)
    private=dict(inventory={cid:dict(instances=[truth])},mixed_world=dict(config=dict(
        inventory_quality_min=threshold,detection_probability=.95,classification_correct_probability=.97,
        false_instance_probability_per_capture=.02)))
    audit['public_body_sha256']=_canonical_hash({k:obs[k] for k in ('status','coverage','detections','measurements')})
    return [obs,ex,acquisition,action,entry,{(tid,capture):audit},private]


def audit_of(parts):return next(iter(parts[5].values()))
def refresh_body(parts):
    audit_of(parts)['public_body_sha256']=_canonical_hash({k:parts[0][k] for k in ('status','coverage','detections','measurements')})
def check(parts):
    ids=set();captures={};processing=set()
    _observation_contract(*parts,ids,captures,processing)
    return ids,captures,processing


def test_direct_qualified_detection_needs_no_fabricated_observed_sample():
    parts=continuous_fixture();ids,captures,processing=check(parts)
    assert ids=={parts[0]['id']} and captures=={parts[0]['capture_root']:'inventory:C1'}
    assert processing=={parts[0]['processing_id']}
    assert parts[0]['coverage'][0]['status']=='no_information'
    with pytest.raises(EvaluationError,match='observed scope'):
        legacy_contract(*parts,set(),{},set())


def test_no_marker_does_not_silently_relax_the_frozen_legacy_contract():
    parts=continuous_fixture();parts[4].pop('qualification_basis')
    with pytest.raises(EvaluationError,match='observed scope'):check(parts)


@pytest.mark.parametrize('threshold,q',[(.6,.61),(.7,.73),(.75,.79),(.8,.81)])
def test_declared_task_threshold_is_read_instead_of_hard_coding_point_eight(threshold,q):
    check(continuous_fixture(threshold=threshold,q=q))


def test_unqualified_non_detection_is_retained_without_any_synthetic_answer():
    parts=continuous_fixture(q=.74,detected=False);check(parts)
    assert parts[0]['detections']==[] and audit_of(parts)['eligible_truth_ids']==[]


def test_qualified_random_miss_does_not_invent_detection():
    parts=continuous_fixture(detected=False);check(parts)
    assert audit_of(parts)['eligible_truth_ids']==['private_truth']


def test_declared_classification_error_is_scored_as_its_reported_category():
    parts=continuous_fixture(classification_correct=False);check(parts)
    assert parts[0]['detections'][0]['category']=='rust'


@pytest.mark.parametrize('fault',['wrong_gate','wrong_eligible_set','private_instance_omitted','wrong_threshold',
    'detection_draw','classification_draw','unqualified_detection','unbound_detection','duplicate_real_source',
    'invented_sample_coverage','private_output_field','wrong_body','unknown_basis'])
def test_forged_continuous_qualification_or_source_is_rejected(fault):
    parts=continuous_fixture();obs=parts[0];audit=audit_of(parts)
    if fault=='wrong_gate':audit['instance_draws'][0]['qualified']=False
    elif fault=='wrong_eligible_set':audit['eligible_truth_ids']=[]
    elif fault=='private_instance_omitted':audit['instance_draws']=[]
    elif fault=='wrong_threshold':parts[6]['mixed_world']['config']['inventory_quality_min']=.8
    elif fault=='detection_draw':audit['instance_draws'][0]['detection_uniform']=.99
    elif fault=='classification_draw':audit['instance_draws'][0]['classification_uniform']=.99
    elif fault=='unqualified_detection':
        audit['instance_draws'][0].update(quality=.7,qualified=False);audit['eligible_truth_ids']=[]
    elif fault=='unbound_detection':audit['detection_bindings'][0]['truth_id']='invented_private_source'
    elif fault=='duplicate_real_source':
        extra=deepcopy(obs['detections'][0]);extra['id']=obs['capture_root']+':d001';obs['detections'].append(extra)
        binding=deepcopy(audit['detection_bindings'][0]);binding['detection_id']=extra['id'];audit['detection_bindings'].append(binding)
    elif fault=='invented_sample_coverage':
        obs['coverage'][0].update(status='observed',quality=.6);parts[1]['frozen_coverage']=deepcopy(obs['coverage']);audit['qualified_patch_ids']=['C1:p0']
    elif fault=='private_output_field':obs['detections'][0]['truth_id']='private_truth'
    elif fault=='wrong_body':audit['public_body_sha256']='wrong'
    elif fault=='unknown_basis':parts[4]['qualification_basis']='unregistered_relaxation'
    if fault!='wrong_body':refresh_body(parts)
    with pytest.raises(EvaluationError):check(parts)


def test_capture_cannot_be_counted_twice_after_continuous_gate_relaxation():
    parts=continuous_fixture();ids,captures,processing=check(parts)
    with pytest.raises(EvaluationError):_observation_contract(*parts,ids,captures,processing)


def test_false_instance_stays_a_private_binding_not_a_public_truth_label():
    parts=continuous_fixture(detected=False);obs=parts[0];audit=audit_of(parts)
    obs['coverage'][0].update(status='observed',quality=.8)
    parts[1]['frozen_coverage']=deepcopy(obs['coverage']);parts[3]['qualified_patch_ids']=['C1:p0'];audit['qualified_patch_ids']=['C1:p0']
    detection=dict(id=obs['capture_root']+':d000',surface_id='C1:shell',uv_m=[.8,1.],category='rust',
        position_std_m=[.007,.007],attributes={'area_m2':dict(status='estimated',value=.01,std=.002,unit='m2')})
    obs['detections']=[detection];audit.update(false_instance_generated=True,false_instance_uniform=.001,
        detection_bindings=[dict(detection_id=detection['id'],truth_id=None,is_false_positive=True,
            true_uv_m=[.8,1.],reported_category='rust',reported_uv_m=detection['uv_m'],attribute_truth_applies=False)])
    refresh_body(parts);check(parts)
    assert 'is_false_positive' not in obs['detections'][0]
    audit['false_instance_uniform']=.99
    with pytest.raises(EvaluationError):check(parts)


def test_no_registered_support_suppresses_only_the_false_generator():
    parts=continuous_fixture();audit_of(parts)['false_instance_uniform']=.001
    check(parts)
    assert len(parts[0]['detections'])==1 and audit_of(parts)['false_instance_generated'] is False


def test_legacy_three_track_episode_scores_are_unchanged_except_version_tag():
    from forensics.tests.test_h5_mixed_evaluation import mixed_fixture,crack_detection,bearing_readings
    _,append,finish=mixed_fixture()
    append('severe:C1');append('inventory:C1',detections=[crack_detection()]);append('bearing:B1',measurements=bearing_readings())
    public,private=finish();old=legacy_score_episode(public,private);new=score_episode(public,private)
    assert new['schema_version']!=old['schema_version']
    new['schema_version']=old['schema_version'];assert new==old
