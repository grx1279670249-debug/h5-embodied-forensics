"""Small contract tests; physical delivery is checked separately by its runner."""
from copy import deepcopy
import math
import pytest

from forensics.sim.h5_bearing_x import (
    X,YZ,BearingXEnv,BearingXWorld,WholeBridgeEnv,WholeBridgeWorld,
    x_qualification,action_property_gain,finite,
)


def action(depth=True,registration=True):
    return dict(task_id='bearing:test',mode='measure_x',supported_measurement_properties=[X],
        reference_visibility=dict(target_qualified=True,reference_qualified=True,measurement_qualified=True),
        x_measurement_profile=dict(depth_capable=depth,registration_valid=registration))


def test_exact_physical_executor_is_inherited():
    assert BearingXEnv.step is WholeBridgeEnv.step
    assert BearingXEnv.receive_observation is WholeBridgeEnv.receive_observation
    assert BearingXEnv.snapshot is WholeBridgeEnv.snapshot
    assert WholeBridgeEnv.reset.__globals__['WholeBridgeWorld'] is WholeBridgeWorld


@pytest.mark.parametrize('field,reason',[
    ('target_qualified','target_not_qualified'),('reference_qualified','reference_not_qualified')])
def test_missing_target_or_reference_cannot_qualify(field,reason):
    a=action();v=deepcopy(a['reference_visibility']);v[field]=False
    assert x_qualification(a,v)==(False,reason)


@pytest.mark.parametrize('depth,registration,expected',[
    (False,True,'three_dimensional_capability_unavailable'),
    (True,False,'registered_feature_transform_unavailable'),
    (True,True,'ideal_registered_3d_target_and_reference')])
def test_public_x_profile_required(depth,registration,expected):
    a=action(depth,registration)
    assert x_qualification(a,a['reference_visibility'])==(depth and registration,expected)


def test_gain_counts_supported_missing_properties_only():
    a=action();yz=dict(a,mode='measure',supported_measurement_properties=list(YZ))
    task=dict(actions={'x':a,'yz':yz},registry={'bearing:test':{'task_kind':'bearing'}})
    state=dict(typed_state=dict(tasks={'bearing:test':dict(properties={p:{'current':False} for p in (*YZ,X)})}))
    assert action_property_gain(task,state,'x')==1
    assert action_property_gain(task,state,'yz')==2
    state['typed_state']['tasks']['bearing:test']['properties'][X]['current']=True
    assert action_property_gain(task,state,'x')==0
    assert action_property_gain(task,state,'yz')==2
    state['typed_state']['tasks']['bearing:test']['properties'][X]['current']=False
    task['actions']['x']=action(False)
    assert action_property_gain(task,state,'x')==0


@pytest.mark.parametrize('value',[float('nan'),float('inf'),True,'0.01'])
def test_invalid_private_fixture_is_rejected(value):
    with pytest.raises(ValueError):finite(value)


def test_main_seeds_are_refused_before_world_creation():
    env=BearingXEnv.__new__(BearingXEnv)
    with pytest.raises(ValueError,match='main-trial seeds'):
        env.reset(2026111201,x_values={})


def test_signed_zero_and_negative_x_remain_allowed():
    assert finite(0.)==0.
    assert finite(-.01)==-.01
    assert finite(.01)==.01
