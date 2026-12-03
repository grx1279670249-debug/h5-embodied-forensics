"""Typed public-evidence state tests; no world, policy, executor or inference."""
from copy import deepcopy
import json

import pytest

from forensics.state.h5_mixed_state import MixedEvidenceState,MixedStateError,ATTRIBUTE_REQUIREMENTS,surface_distance


def registry():
    tasks={}
    for cid in ('A','C'):
        sid=cid+':shell';patches={cid+':p'+str(i):dict(id=cid+':p'+str(i),uv_m=[u,.5],area_m2=.2,region_id=cid+':region')
                                 for i,u in enumerate((.02,.5,.98))}
        tasks['inventory:'+cid]=dict(task_id='inventory:'+cid,task_kind='inventory',component_id=cid,
            scope_ref=cid+':inventory.v1',semantic_declaration='public bounded inventory task',
            required_properties={k:list(v) for k,v in ATTRIBUTE_REQUIREMENTS.items()},reference_id=None,
            surface=dict(surface_id=sid,kind='cylinder',width_m=1.,height_m=1.,periodic_u=True),
            patches=patches,full_scope_patch_ids=list(patches),supported_patch_ids=list(patches),unsupported_patch_ids=[])
    ref='K_PED:front'
    contracts={name:dict(axis=axis,reference_id=ref,nominal_value=0.,unit='m') for name,axis in
               [('offset_m','world_y_positive'),('gap_m','world_z_positive')]}
    tasks['bearing:K']=dict(task_id='bearing:K',task_kind='bearing',component_id='K',scope_ref='K:relative.v1',
        semantic_declaration='public relative measurement',required_properties=['offset_m','gap_m'],reference_id=ref,
        property_contracts=contracts,surface=dict(surface_id='K:front',kind='plane',width_m=1.,height_m=1.,periodic_u=False),
        patches={'K:p0':dict(id='K:p0',uv_m=[.5,.5],area_m2=1.,region_id='K:region')},full_scope_patch_ids=['K:p0'],
        supported_patch_ids=['K:p0'],unsupported_patch_ids=[])
    tasks['severe:A']=dict(task_id='severe:A',task_kind='severe',component_id='A',scope_ref='A:grid.v1')
    return tasks


def reading(value=.1,std=.01,unit='m',status='estimated'):
    return dict(status=status,value=value,std=std,unit=unit)


def detection(local_id='d0',u=.5,*,sid='A:shell',category='crack',std=(.01,.01)):
    if category=='crack':attrs=dict(length_m=reading(),width_m=reading(.001,.0001))
    elif category=='spall':attrs=dict(area_m2=reading(.1,.01,'m2'),exposed_rebar=reading(False,None,'bool'))
    else:attrs=dict(area_m2=reading(.1,.01,'m2'))
    return dict(id=local_id,surface_id=sid,uv_m=[u,.5],category=category,position_std_m=list(std),attributes=attrs)


def observation(tid='inventory:A',n=1):
    task=registry()[tid]
    return dict(schema_version='h5.mixed_observation.v1',id=f'obs{n}',task_id=tid,task_kind=task['task_kind'],
        component_id=task['component_id'],scope_ref=task['scope_ref'],source_id='visual_0',execution_id=f'ex{n}',
        capture_root=f'cap{n}',processing_id=f'proc{n}',processing_profile='public_proxy.v1',
        status='completed',coverage=[dict(patch_id=p,status='observed',quality=.95) for p in task['full_scope_patch_ids']],
        detections=[],measurements={},reports=[])


def bearing(n=1,offset=0.,gap=0.,std=.001):
    obs=observation('bearing:K',n);task=registry()['bearing:K']
    obs['measurements']={name:dict(status='estimated',value=value,std=std,unit='m',reference_id=task['reference_id'],
        reference_observed=True,reason=None,axis=task['property_contracts'][name]['axis'],nominal_value=0.)
        for name,value in [('offset_m',offset),('gap_m',gap)]}
    return obs


def task(state,tid='inventory:A'):return state.snapshot()['tasks'][tid]


def test_registry_is_generic_and_severe_remains_separate():
    state=MixedEvidenceState(registry());snap=state.snapshot()
    assert set(snap['tasks'])=={'inventory:A','inventory:C','bearing:K'}
    assert snap['unmanaged_severe_task_ids']==['severe:A']
    assert task(state)['evidence_status']=='unsearched' and task(state)['unsearched_patch_ids']==['A:p0','A:p1','A:p2']
    assert snap['full_task_complete'] is False and snap['completion_claim'] is None
    assert snap['costs_charged_by_state'] is False


def test_zero_detection_is_actual_observation_and_no_information_is_not_negative():
    state=MixedEvidenceState(registry());obs=observation()
    obs['coverage'][1].update(status='no_information',quality=.2)
    obs['coverage'][2].update(status='not_observed',quality=None)
    state.apply(obs);s=task(state)
    assert s['coverage']['A:p0']['status']=='observed_zero_detection'
    assert s['coverage']['A:p0']['has_zero_detection_evidence'] is True
    assert s['coverage']['A:p1']['status']=='no_information' and not s['coverage']['A:p1']['has_observed_report']
    assert s['coverage']['A:p2']['status']=='unsearched'
    assert s['observed_patch_ids']==['A:p0'] and s['unsearched_patch_ids']==['A:p1','A:p2']
    later=observation(n=2)
    for row in later['coverage']:row.update(status='no_information',quality=.1)
    state.apply(later)
    assert task(state)['coverage']['A:p0']['has_observed_report'] is True
    assert task(state)['coverage']['A:p0']['best_observed_quality']==.95


def test_empty_unobserved_processing_does_not_fill_coverage_or_instances():
    state=MixedEvidenceState(registry());obs=observation();obs['coverage']=[]
    state.apply(obs);s=task(state)
    assert s['evidence_status']=='no_information' and s['observed_patch_ids']==[] and s['tracks']==[]
    assert not any(c['has_zero_detection_evidence'] for c in s['coverage'].values())


def test_periodic_uv_association_uses_only_public_locations_and_keeps_single_precision():
    state=MixedEvidenceState(registry());first=observation();first['detections']=[detection(u=.99)]
    state.apply(first);second=observation(n=2);second['detections']=[detection(u=.01)]
    state.apply(second);s=task(state)
    assert len(s['tracks'])==1;track=s['tracks'][0]
    assert track['observation_count']==2 and track['position_std_m']==[.01,.01]
    assert track['uv_m']==[.99,.5] and track['track_id'].startswith('inventory:A:track:')
    assert track['capture_roots']==['cap1','cap2'] and track['attribute_gaps']==[]
    assert track['status']=='clue_pending_review' and s['needs_review'] is True
    assert track['attributes']['length_m']['best_single']['std']==.01
    assert surface_distance(registry()['inventory:A']['surface'],[.99,.5],[.01,.5])==pytest.approx(.02)


def test_capture_local_detection_ids_can_repeat_in_later_captures_without_becoming_truth_ids():
    state=MixedEvidenceState(registry());a=observation();a['detections']=[detection('same-local')]
    b=observation(n=2);b['detections']=[detection('same-local')]
    state.apply(a);state.apply(b)
    t=task(state)['tracks'][0]
    assert t['observation_count']==2 and [r['detection_id'] for r in t['observation_refs']]==['same-local','same-local']
    assert t['track_identity_source']=='consumer_assigned_from_public_detections'


def test_multiple_nearby_candidates_remain_ambiguous_without_forced_merge():
    state=MixedEvidenceState(registry());a=observation();a['detections']=[detection('left',.48),detection('right',.52)]
    state.apply(a);b=observation(n=2);b['detections']=[detection('middle',.50)]
    state.apply(b);s=task(state)
    assert len(s['tracks'])==2 and all(t['observation_count']==1 for t in s['tracks'])
    assert len(s['ambiguous_detections'])==1 and len(s['ambiguous_detections'][0]['candidate_tracks'])==2
    assert s['evidence_status']=='association_conflict' and s['current'] is True
    assert all(t['status']=='association_conflict' for t in s['tracks'])


def test_same_capture_competing_detections_do_not_each_increment_one_track():
    state=MixedEvidenceState(registry());a=observation();a['detections']=[detection('initial')];state.apply(a)
    b=observation(n=2);b['detections']=[detection('a',.49),detection('b',.51)];state.apply(b);s=task(state)
    assert len(s['tracks'])==1 and s['tracks'][0]['observation_count']==1
    assert len(s['ambiguous_detections'])==2
    assert {v['kind'] for v in s['ambiguous_detections']}=={'same_capture_track_contention'}


def test_surface_and_category_partition_prevents_cross_object_merging():
    state=MixedEvidenceState(registry());a=observation();a['detections']=[detection('crack')];state.apply(a)
    b=observation(n=2);b['detections']=[detection('rust',category='rust')];state.apply(b)
    c=observation('inventory:C',3);c['detections']=[detection('crack',sid='C:shell')];state.apply(c)
    assert len(task(state)['tracks'])==2 and len(task(state,'inventory:C')['tracks'])==1


def test_first_report_and_alias_do_not_duplicate_tracks_coverage_or_attribute_precision():
    state=MixedEvidenceState(registry());obs=observation();obs['detections']=[detection()]
    assert state.apply(obs)['status']=='accepted'
    assert state.apply(deepcopy(obs))['status']=='duplicate'
    alias=deepcopy(obs);alias['id']='delivery-alias';alias['coverage'].reverse()
    assert state.apply(alias)['status']=='duplicate';s=task(state)
    assert s['accepted_observation_count']==1 and s['accepted_capture_roots']==['cap1']
    assert s['tracks'][0]['observation_count']==1
    assert s['tracks'][0]['attributes']['length_m']['estimate_count']==1
    assert all(c['observed_report_count']==1 for c in s['coverage'].values())
    assert len(state.audit()['deliveries'])==3


@pytest.mark.parametrize('change',('same_id','same_capture'))
def test_identity_or_same_capture_changed_content_freezes_affected_task_only(change):
    state=MixedEvidenceState(registry());obs=bearing(offset=.001);state.apply(obs)
    changed=deepcopy(obs);changed['measurements']['offset_m']['value']=.1
    if change=='same_capture':changed['id']='new-observation-id'
    receipt=state.apply(changed)
    assert receipt['status']=='conflict' and receipt['frozen_task_ids']==['bearing:K']
    s=task(state,'bearing:K')
    assert not s['current'] and s['properties']['offset_m']['best_single'] is None
    assert s['properties']['offset_m']['historical_best_single']['value']==.001
    assert s['accepted_observation_count']==1
    assert task(state,'inventory:A')['current'] is True
    assert state.apply(bearing(2))['status']=='blocked'


def test_single_capture_cannot_silently_service_two_tasks():
    state=MixedEvidenceState(registry());a=observation();state.apply(a)
    b=bearing(2);b['capture_root']=a['capture_root']
    receipt=state.apply(b)
    assert receipt['status']=='conflict' and set(receipt['frozen_task_ids'])=={'inventory:A','bearing:K'}
    assert task(state,'inventory:C')['current'] is True
    assert task(state,'bearing:K')['accepted_observation_count']==0


def test_same_observation_identity_cannot_be_reassigned_to_another_registered_task():
    state=MixedEvidenceState(registry());state.apply(observation())
    other=bearing(2);other['id']='obs1'
    receipt=state.apply(other)
    assert receipt['status']=='conflict' and set(receipt['frozen_task_ids'])=={'inventory:A','bearing:K'}
    assert task(state,'inventory:C')['current'] is True


def test_observed_flag_cannot_bypass_a_declared_task_quality_gate():
    reg=registry();reg['inventory:A']['quality_min_inclusive']=.8
    state=MixedEvidenceState(reg);obs=observation();obs['coverage'][0]['quality']=.2
    with pytest.raises(MixedStateError,match='quality gate'):state.apply(obs)
    assert task(state)['accepted_observation_count']==0


@pytest.mark.parametrize('version',('h5.mixed_observation.v0','h5.mixed_observation.v2','unknown'))
def test_only_the_declared_typed_observation_version_is_admitted(version):
    state=MixedEvidenceState(registry());obs=observation();obs['schema_version']=version
    with pytest.raises(MixedStateError,match='unsupported typed observation version'):state.apply(obs)
    assert task(state)['accepted_observation_count']==0 and state.snapshot()['received_observation_ids']==[]


@pytest.mark.parametrize('profile',('', ' padded ', {}, None))
def test_processing_profile_must_be_an_identifiable_public_string(profile):
    state=MixedEvidenceState(registry());obs=observation();obs['processing_profile']=profile
    with pytest.raises(MixedStateError,match='processing profile'):state.apply(obs)
    assert task(state)['accepted_observation_count']==0


def test_zero_and_negative_bearing_estimates_are_real_values_and_do_not_get_clipped():
    state=MixedEvidenceState(registry());state.apply(bearing(offset=0.,gap=-.001))
    s=task(state,'bearing:K')
    assert s['properties']['offset_m']['best_single']['value']==0.
    assert s['properties']['gap_m']['best_single']['value']==-.001
    assert s['properties']['gap_m']['best_single']['axis']=='world_z_positive'
    assert s['property_contracts']==registry()['bearing:K']['property_contracts']
    assert s['missing_required_properties']==[] and s['full_task_complete'] is False


def test_missing_reference_is_unavailable_not_zero_and_does_not_erase_older_evidence():
    state=MixedEvidenceState(registry());unknown=bearing()
    for value in unknown['measurements'].values():value.update(status='not_observable',value=None,std=None,reference_observed=False,reason='reference_missing')
    state.apply(unknown);s=task(state,'bearing:K')
    assert set(s['missing_required_properties'])=={'offset_m','gap_m'}
    assert all(p['best_single'] is None and p['status']=='unavailable' for p in s['properties'].values())
    state.apply(bearing(2,offset=.002));later=deepcopy(unknown);later.update(id='obs3',capture_root='cap3',execution_id='ex3',processing_id='proc3')
    state.apply(later)
    s=task(state,'bearing:K')['properties']['offset_m']
    assert s['best_single']['value']==.002 and s['latest_status']=='not_observable'
    assert s['estimate_count']==3 and s['valid_estimate_count']==1


def test_best_single_std_never_shrinks_from_count_and_all_estimates_remain_in_audit():
    state=MixedEvidenceState(registry())
    state.apply(bearing(1,offset=.001,std=.003));state.apply(bearing(2,offset=.002,std=.002));state.apply(bearing(3,offset=.002,std=.002))
    prop=task(state,'bearing:K')['properties']['offset_m']
    assert prop['best_single']['std']==.002 and prop['best_single']['observation_id']=='obs2'
    assert prop['estimate_count']==3 and len(prop['estimate_refs'])==3 and 'estimates' not in prop
    full=state.audit()['tasks']['bearing:K']['properties']['offset_m']
    assert len(full['estimates'])==3 and [r['value'] for r in full['estimates']]==[.001,.002,.002]


def test_inconsistent_measurements_keep_conflict_and_do_not_silently_replace_with_precise_later_value():
    state=MixedEvidenceState(registry())
    state.apply(bearing(1,offset=0.,std=.001));state.apply(bearing(2,offset=.02,std=.001))
    s=task(state,'bearing:K')
    assert s['current'] is True and s['evidence_status']=='measurement_conflict'
    assert s['properties']['offset_m']['status']=='conflict' and s['properties']['offset_m']['best_single'] is None
    assert s['properties']['gap_m']['status']=='estimated'
    state.apply(bearing(3,offset=0.,std=.0001));prop=task(state,'bearing:K')['properties']['offset_m']
    assert prop['best_single'] is None and prop['valid_estimate_count']==3 and prop['historical_best_single']['std']==.0001
    assert state.snapshot()['uncertainty']['conflict_std_multiplier']==3.


def test_touching_synthetic_three_std_intervals_are_not_disagreement():
    state=MixedEvidenceState(registry());state.apply(bearing(1,offset=0.,std=.001));state.apply(bearing(2,offset=.006,std=.001))
    assert task(state,'bearing:K')['properties']['offset_m']['conflicts']==[]


def test_boolean_false_attribute_is_retained_and_disagreement_is_not_gaussian_precision():
    state=MixedEvidenceState(registry());a=observation();a['detections']=[detection(category='spall')];state.apply(a)
    attr=task(state)['tracks'][0]['attributes']['exposed_rebar']
    assert attr['best_single']['value'] is False and attr['best_single']['std'] is None
    b=observation(n=2);b['detections']=[detection(category='spall')]
    b['detections'][0]['attributes']['exposed_rebar']['value']=True;state.apply(b)
    attr=task(state)['tracks'][0]['attributes']['exposed_rebar']
    assert attr['best_single'] is None and attr['status']=='conflict'
    assert attr['conflicts'][0]['kind']=='categorical_disagreement'


def test_missing_required_attribute_remains_a_gap_without_invented_reading():
    state=MixedEvidenceState(registry());obs=observation();d=detection();d['attributes'].pop('width_m');obs['detections']=[d]
    state.apply(obs);track=task(state)['tracks'][0]
    assert track['attribute_gaps']==['width_m']
    assert track['attributes']['width_m']['estimate_count']==0 and track['attributes']['width_m']['best_single'] is None


@pytest.mark.parametrize('fault',('unobserved_value','missing_reference_estimate','wrong_reference','wrong_axis','wrong_nominal','wrong_unit','private_seed','private_truth_id','private_bias'))
def test_invalid_or_private_measurement_data_cannot_enter_state(fault):
    state=MixedEvidenceState(registry());obs=bearing();r=obs['measurements']['offset_m']
    if fault=='unobserved_value':r['status']='unknown'
    elif fault=='missing_reference_estimate':r['reference_observed']=False
    elif fault=='wrong_reference':r['reference_id']='other-reference'
    elif fault=='wrong_axis':r['axis']='world_x_positive'
    elif fault=='wrong_nominal':r['nominal_value']=1.
    elif fault=='wrong_unit':r['unit']='mm'
    elif fault=='private_seed':obs['seed']=42
    elif fault=='private_truth_id':r['truth_id']='hidden'
    else:r['private_bias']=.01
    with pytest.raises(MixedStateError):state.apply(obs)
    assert task(state,'bearing:K')['accepted_observation_count']==0


@pytest.mark.parametrize('fault',('wrong_surface','no_observed_scope','duplicate_detection','wrong_category','wrong_attribute','unknown_with_value'))
def test_invalid_inventory_source_or_scope_cannot_create_tracks(fault):
    state=MixedEvidenceState(registry());obs=observation();obs['detections']=[detection()];d=obs['detections'][0]
    if fault=='wrong_surface':d['surface_id']='C:shell'
    elif fault=='no_observed_scope':
        for row in obs['coverage']:row['status']='no_information'
    elif fault=='duplicate_detection':obs['detections'].append(deepcopy(d))
    elif fault=='wrong_category':d['category']='buckling'
    elif fault=='wrong_attribute':d['attributes']['gap_m']=reading()
    else:d['attributes']['length_m']['status']='unknown'
    with pytest.raises(MixedStateError):state.apply(obs)
    assert task(state)['tracks']==[] and task(state)['accepted_observation_count']==0


def test_snapshots_are_detached_compact_and_full_original_evidence_is_archivable():
    state=MixedEvidenceState(registry());obs=observation();obs['detections']=[detection()];original=deepcopy(obs)
    state.apply(obs);obs['detections'][0]['uv_m'][0]=.8
    snap=state.snapshot();s=snap['tasks']['inventory:A']
    assert 'accepted_observations' not in s and s['accepted_observation_ids']==['obs1']
    assert 'events' not in s['coverage']['A:p0'] and 'observations' not in s['tracks'][0]
    s['tracks'][0]['uv_m'][0]=.2
    assert task(state)['tracks'][0]['uv_m']==[.5,.5]
    archive=state.audit();full=archive['tasks']['inventory:A']
    assert full['accepted_observations']==[original] and len(full['coverage']['A:p0']['events'])==1
    assert len(full['tracks'][0]['observations'])==1 and len(archive['deliveries'])==1
    assert archive['audit_records_are_not_additional_evidence'] is True
    json.dumps(snap,allow_nan=False)


def test_configuration_is_detached_and_cannot_change_mid_state():
    reg=registry();state=MixedEvidenceState(reg);reg['inventory:A']['surface']['width_m']=7.
    assert state.snapshot()['association']['periodic_u_from_registered_surface'] is True
    state.registry['inventory:A']['scope_ref']='changed'
    with pytest.raises(MixedStateError):state.snapshot()
