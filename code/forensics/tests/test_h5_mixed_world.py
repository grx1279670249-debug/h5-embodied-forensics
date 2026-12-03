from copy import deepcopy
import math
import pytest

from forensics.sim.h5_mixed_geometry import MixedGeometry,BEARING_IDS
from forensics.sim.h5_mixed_world import MixedWorld,MixedWorldConfig,INVENTORY_PROPERTIES,public_observation_contract
from forensics.sim.h5_model_a_geometry import AxisAlignedBox


@pytest.fixture(scope='module')
def g():
    value=MixedGeometry()
    yield value
    value.clear_route_cache()


def action_and_instance(g):
    aid=next(a for a,r in sorted(g.actions.items()) if r['task_kind']=='inventory' and r['component_id']=='P2_C1' and r['qualified_patch_ids'])
    pid=g.actions[aid]['qualified_patch_ids'][0]
    instance=dict(truth_id='private_secret_instance',category='crack',uv_m=list(g.patches[pid]['uv_m']),
                  attributes=dict(length_m=.2,width_m=.001))
    return aid,instance


def blank_bias():
    return dict(inventory_position=[0.,0.],inventory_attributes=dict(length_m=0.,width_m=0.,area_m2=0.),
                bearing=dict(offset_m=0.,gap_m=0.))


def world(g,instances=None,seed=731,**kwargs):
    return MixedWorld(g,seed,inventory_overrides={'P2_C1':[] if instances is None else instances,'P2_C2':[]},
        bearing_overrides={cid:dict(offset_m=0.,gap_m=0.) for cid in BEARING_IDS},fixed_bias_overrides=blank_bias(),**kwargs)


def clean_controls(identity='private_secret_instance'):
    return dict(uniform_overrides={'detection':{identity:0.},'classification':{identity:0.},'false_positive':.999},
                normal_overrides={'position':{identity:[0.,0.]},'attributes':{identity:{'length_m':0.,'width_m':0.,'area_m2':0.}}})


def test_qualified_inventory_reports_only_local_identity_and_public_uncertainty(g):
    aid,truth=action_and_instance(g);w=world(g,[truth])
    observed=w.observe(aid,'capture_one',slot_index=1,**clean_controls())
    assert observed['status']=='completed' and observed['measurements']=={}
    assert observed['coverage']==g.coverage_rows(aid)
    assert len(observed['detections'])==1
    d=observed['detections'][0]
    assert set(d)=={'id','surface_id','uv_m','category','position_std_m','attributes'}
    assert d['id']=='capture_one:d000' and truth['truth_id'] not in d['id']
    assert d['uv_m']==truth['uv_m'] and d['category']=='crack'
    assert d['position_std_m']==pytest.approx([math.hypot(.005,.005)]*2)
    assert d['attributes']['width_m']==dict(status='estimated',value=.001,std=.00015,unit='m')
    audit=w.private_snapshot()['observation_audits'][0]
    assert audit['detection_bindings'][0]['truth_id']==truth['truth_id']
    assert audit['eligible_truth_ids']==[truth['truth_id']]


def test_report_standard_deviation_does_not_encode_true_attribute_magnitude(g):
    aid,truth=action_and_instance(g);other=deepcopy(truth);other['attributes']['width_m']=.002
    a=world(g,[truth]).observe(aid,'capture',slot_index=1,**clean_controls())
    b=world(g,[other]).observe(aid,'capture',slot_index=1,**clean_controls())
    assert a['detections'][0]['attributes']['width_m']['std']==b['detections'][0]['attributes']['width_m']['std']==.00015
    assert a['detections'][0]['attributes']['width_m']['value']!=b['detections'][0]['attributes']['width_m']['value']


def test_misclassification_does_not_expose_true_category_through_attribute_names(g):
    aid,truth=action_and_instance(g);w=world(g,[truth]);controls=clean_controls()
    controls['uniform_overrides']['classification'][truth['truth_id']]=.999
    controls['uniform_overrides']['classification_choice']={truth['truth_id']:0.}
    observed=w.observe_inventory(aid,'capture_wrong_class',slot_index=2,**controls)
    d=observed['detections'][0]
    assert d['category']=='spall' and set(d['attributes'])==set(INVENTORY_PROPERTIES['spall'])
    assert not {'length_m','width_m'}&set(d['attributes'])
    assert w.private_snapshot()['observation_audits'][0]['detection_bindings'][0]['attribute_truth_applies'] is False


def test_missed_instance_and_false_instance_have_separate_private_audit(g):
    aid,truth=action_and_instance(g);w=world(g,[truth])
    observed=w.observe(aid,'capture_false',slot_index=1,
        uniform_overrides={'detection':{truth['truth_id']:.999},'false_positive':0.})
    assert len(observed['detections'])==1
    assert set(observed['detections'][0])=={'id','surface_id','uv_m','category','position_std_m','attributes'}
    private=w.private_snapshot()['observation_audits'][0]
    assert private['instance_draws'][0]['detected'] is False
    assert private['detection_bindings'][0]['truth_id'] is None
    assert private['detection_bindings'][0]['is_false_positive'] is True


def test_no_registered_qualified_sample_means_no_detection_or_false_negative_scope(g):
    aid,truth=action_and_instance(g);w=world(g,[truth])
    unqualified=next(a for a,r in g.actions.items() if r['task_kind']=='inventory' and r['component_id']=='P2_C1' and not r['qualified_patch_ids'])
    observed=w.observe(unqualified,'unqualified_capture',slot_index=1,uniform_overrides={'false_positive':0.})
    assert observed['detections']==[] and not any(r['status']=='observed' for r in observed['coverage'])
    assert w.private_snapshot()['observation_audits'][0]['qualified_patch_ids']==[]


def test_capture_retransmission_is_idempotent_and_cross_task_reuse_is_rejected(g):
    aid,truth=action_and_instance(g);w=world(g,[truth]);controls=clean_controls()
    first=w.observe(aid,'same_capture',slot_index=1,**controls)
    assert first==w.observe(aid,'same_capture',slot_index=1,**controls)
    assert len(w.private_snapshot()['observation_audits'])==1
    bearing=g.tasks['bearing:P2_B_G1']['action_ids'][0]
    with pytest.raises(ValueError):w.observe(bearing,'same_capture',slot_index=1)
    first['detections'].clear()
    assert w.observe(aid,'same_capture',slot_index=1,**controls)['detections']


def test_slot_stream_is_independent_of_episode_capture_names(g):
    aid,truth=action_and_instance(g);a=world(g,[truth]);b=world(g,[truth])
    first=a.observe(aid,'episode_a:capture',slot_index=9,**clean_controls())
    second=b.observe(aid,'episode_b:capture',slot_index=9,**clean_controls())
    for item in first['detections']:item.pop('id')
    for item in second['detections']:item.pop('id')
    assert first==second


def test_bearing_reports_share_declared_bias_and_keep_negative_gap_estimate(g):
    bias=blank_bias();bias['bearing']={'offset_m':.003,'gap_m':-.001}
    w=MixedWorld(g,123,inventory_overrides={'P2_C1':[],'P2_C2':[]},
        bearing_overrides={cid:dict(offset_m=0.,gap_m=0.) for cid in BEARING_IDS},fixed_bias_overrides=bias)
    values=[]
    for slot,cid in enumerate(BEARING_IDS[:2],1):
        aid=g.tasks['bearing:'+cid]['action_ids'][0]
        body=w.observe_bearing(aid,f'capture_{slot}',slot_index=slot,normal_overrides={'bearing':{'offset_m':0.,'gap_m':0.}})
        assert body['detections']==[] and body['status']=='completed'
        assert body['measurements']['offset_m']['value']==pytest.approx(.003)
        assert body['measurements']['gap_m']['value']==pytest.approx(-.001)
        assert body['measurements']['offset_m']['std']==pytest.approx(math.hypot(.001,.0015))
        assert body['measurements']['offset_m']['reference_observed'] is True
        assert body['measurements']['offset_m']['axis']=='world_y_positive'
        assert body['measurements']['gap_m']['axis']=='world_z_positive'
        values.append(body['measurements']['offset_m']['std'])
    assert values[0]==values[1]


def test_missing_reference_returns_two_explicit_unavailable_properties(g):
    w=world(g);aid=g.tasks['bearing:P2_B_G1']['action_ids'][0]
    ref=g.bearing_reference_visibility(aid)['reference_marker_world_m']
    box=AxisAlignedBox(tuple(x-.003 for x in ref),tuple(x+.003 for x in ref))
    observed=w.observe(aid,'missing_reference',slot_index=1,occluders=(box,))
    assert set(observed['measurements'])=={'offset_m','gap_m'}
    for prop in observed['measurements'].values():
        assert prop['status']=='not_observable' and prop['value'] is None and prop['std'] is None
        assert prop['reference_observed'] is False and prop['reason']=='reference_not_visible'
    assert w.private_snapshot()['observation_audits'][0]['reference_visibility']['target_qualified'] is True


def test_natural_world_reproducibility_and_private_count_contract(g):
    a=MixedWorld(g,4711);b=MixedWorld(g,4711)
    assert a.private_snapshot()==b.private_snapshot()
    private=a.private_snapshot()
    for cid,row in private['inventory'].items():
        assert 0<=len(row['instances'])<=4
        surface=g.geometry.surface(cid+':shell')
        for i,item in enumerate(row['instances']):
            assert 0<=item['uv_m'][0]<surface.width and 0<=item['uv_m'][1]<=surface.height
            for other in row['instances'][i+1:]:assert surface.distance_uv(item['uv_m'],other['uv_m'])>=.12
        assert row['generation']['positive_rate_is_not_the_truncated_conditional_mean']
    assert all(r['gap_m']>=0 for r in private['bearings'].values())


def test_public_contract_and_body_do_not_contain_realized_truth_or_bias(g):
    aid,truth=action_and_instance(g);w=world(g,[truth])
    body=w.observe(aid,'public',slot_index=1,**clean_controls())
    forbidden={'truth_id','global_world_seed','instances','fixed_bias','true_count','is_false_positive'}
    def walk(value):
        if isinstance(value,dict):
            assert not set(value)&forbidden
            for v in value.values():walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    walk(body);walk(w.public_observation_contract())
    contract=w.public_observation_contract()['noise_contract']
    assert contract['inventory_position']['reported_std_is_before_boundary_projection']
    assert contract['bearing']['negative_estimates_retained']
    assert contract['bearing']['repeated_observations_do_not_remove_fixed_bias']


def test_public_contract_is_available_before_any_world_or_rng(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('public contract created a world/RNG')
    monkeypatch.setattr(MixedWorld,'__init__',forbidden)
    monkeypatch.setattr(MixedWorld,'_rng',forbidden)
    value=public_observation_contract(MixedWorldConfig())
    assert value['source_id']=='visual_0' and value['noise_contract']['bearing']['negative_estimates_retained']


def test_negative_inventory_attribute_projection_is_declared(g):
    aid,truth=action_and_instance(g);w=world(g,[truth]);controls=clean_controls()
    controls['normal_overrides']['attributes'][truth['truth_id']]['width_m']=-100.
    body=w.observe(aid,'attribute_projection',slot_index=1,**controls)
    assert body['detections'][0]['attributes']['width_m']['value']==0.
    assert w.public_observation_contract()['noise_contract']['inventory_attributes']['width_m']['nonnegative_estimate_projection']=='clamp at zero'


def test_severe_world_cannot_be_implicitly_called_through_mixed_observer(g):
    w=world(g);aid=next(a for a,r in g.actions.items() if r['task_kind']=='severe')
    with pytest.raises(ValueError):w.observe(aid,'bad_kind',slot_index=1)
    with pytest.raises(ValueError):world(g,config=MixedWorldConfig(inventory_quality_min=.6))


@pytest.mark.parametrize('invalid',[True,-1.,float('nan'),1.])
def test_invalid_private_uniform_is_rejected(g,invalid):
    aid,_=action_and_instance(g);w=world(g)
    with pytest.raises(ValueError):w.observe(aid,'bad_uniform',slot_index=1,uniform_overrides={'false_positive':invalid})
