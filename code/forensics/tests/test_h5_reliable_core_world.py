"""Independent core-channel probabilities, private ownership and B replay."""
from collections import Counter
from copy import deepcopy
from decimal import Decimal as D, localcontext, ROUND_DOWN
import json

import pytest

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.inference.h5_spatial_prior_controls import build_variant
from forensics.scripts.h5_model_a_design import base_payload
from forensics.sim.h5_reference_world import ReferenceWorld
from forensics.sim.h5_reliable_core_world import (
    CONTRACT_VERSION, JOINT_OUTCOMES, ReliableCoreWorld,
    joint_probabilities, make_reliable_payload, validate_reliable_payload,
)


@pytest.fixture(scope='module')
def base():
    return make_reliable_payload()


def target(base):
    return sorted(base['prior']['structural_probabilities'])[0]


def make_world(base, *, b=True, seed=9921):
    return ReliableCoreWorld(base, seed, cell_overrides={target(base): {'b': b}})


def test_helper_only_changes_declared_conditions_and_known_light():
    old = base_payload('0.20','center')
    original = deepcopy(old)
    new = make_reliable_payload(old)
    expected = deepcopy(old)
    expected['model'].update(exposure_probability='1', column_mimic_probability='0',
                             source_degraded_probability='0')
    expected['observation_model']['illumination'] = '1'
    assert new == expected and old == original
    new['prior']['mixture_weight'] = '.1'
    assert old == original


@pytest.mark.parametrize('seed',[0,1,7,42,9921,20261031])
def test_same_seed_preserves_old_B_branch_lambda(base,seed):
    original=base_payload()
    original.pop('observation_model')
    original['schema_version']='h5.offline.v1'
    old=ReferenceWorld(original,seed).snapshot()
    current=ReliableCoreWorld(base,seed).snapshot()
    assert current['branch']==old['branch'] and current['lambda']==old['lambda']
    assert {p:(r['b'],r['area_share'],r['event_probability']) for p,r in current['cells'].items()} == {
        p:(r['b'],r['area_share'],r['event_probability']) for p,r in old['cells'].items()}
    assert all(r['e'] and not r['m'] and r['mimic_probability']==0 for r in current['cells'].values())
    assert current['source_degraded'] is False and current['contract_version']==CONTRACT_VERSION
    assert all(r['e']['status']=='declared_core_condition' and r['m']['status']=='declared_core_condition'
               for r in current['world_draw_audit']['cells'].values())


def test_agent_prior_controls_do_not_silently_become_world_prior(base):
    for variant in ('area_neutral','risk_reversed'):
        agent,_=build_variant(base,variant)
        validate_reliable_payload(agent)
        with pytest.raises(OutOfScope):
            validate_reliable_payload(agent,world=True)
        with pytest.raises(OutOfScope):
            ReliableCoreWorld(agent,9921)


def test_joint_probability_values_are_exact_and_context_independent(base):
    expected={False:(D('.1'),D('.018'),D('.045'),D('.837')),
              True:(D('.1'),D('.81'),D('.045'),D('.045'))}
    for b in (False,True):
        assert joint_probabilities(base['model'],b=b)==expected[b]
        with localcontext() as context:
            context.prec=2;context.rounding=ROUND_DOWN
            assert joint_probabilities(base['model'],b=b)==expected[b]
    with pytest.raises(InputError):joint_probabilities(base['model'],b=1)


@pytest.mark.parametrize('b',[False,True])
def test_two_stage_sampler_grid_matches_independent_joint_table(base,b):
    # Exact 10x100 midpoint grid, not a stochastic performance estimate.
    world=make_world(base,b=b)
    counts=Counter()
    for qi in range(10):
        for yi in range(100):
            k=qi*100+yi+1
            report=world.observe('grid_'+str(k),target(base),'.8',slot_index=k,
                uniform_overrides={'qualification':str((D(qi)+D('.5'))/10),
                                   'classification':str((D(yi)+D('.5'))/100)})
            assert set(report)=={'qualification','outcome'}
            counts[(report['qualification'],report['outcome'])]+=1
    expected=(100,810,45,45) if b else (100,18,45,837)
    assert tuple(counts[outcome] for outcome in JOINT_OUTCOMES)==expected
    assert len(world.snapshot()['observation_audits'])==1000


@pytest.mark.parametrize('b,u,expected',[
    (True,'.899999','buckling_cue'),(True,'.90','suspected'),(True,'.95','local_no_detection'),
    (False,'.019999','buckling_cue'),(False,'.02','suspected'),(False,'.07','local_no_detection')])
def test_classification_boundaries(base,b,u,expected):
    report=make_world(base,b=b).observe('a',target(base),'.8',slot_index=1,
        uniform_overrides={'qualification':'.1','classification':u})
    assert report=={'qualification':True,'outcome':expected}


def test_rejection_is_not_negative_report(base):
    world=make_world(base,b=True)
    result=world.observe('a',target(base),1,slot_index=1,
        uniform_overrides={'qualification':'.09999','classification':'0'})
    assert result=={'qualification':False,'outcome':'indeterminate'}
    audit=world.snapshot()['observation_audits'][0]
    assert audit['stages']['classification']['status']=='not_executed'
    assert audit['reference_path_weight']=='1' and audit['extra_noise_weight']=='0'


def test_retransmission_reuses_result_and_does_not_create_evidence(base):
    world=make_world(base)
    controls={'qualification':'.4','classification':'.2'}
    first=world.observe('a',target(base),'.8',slot_index=1,uniform_overrides=controls)
    first['outcome']='tampered'
    again=world.observe('a',target(base),.8,slot_index=1,uniform_overrides=controls)
    assert again=={'qualification':True,'outcome':'buckling_cue'}
    assert len(world.snapshot()['observation_audits'])==1
    for q,slot,override in [('.9',1,controls),('.8',2,controls),('.8',1,{'qualification':'.4'})]:
        with pytest.raises(InputError):
            world.observe('a',target(base),q,slot_index=slot,uniform_overrides=override)
    assert len(world.snapshot()['observation_audits'])==1


def test_request_slot_and_acquisition_bindings_are_consistent(base):
    world=make_world(base)
    pids=sorted(base['prior']['structural_probabilities'])
    world.observe('a',pids[0],'.8',slot_index=1)
    world.observe('a',pids[1],'.8',slot_index=1)
    with pytest.raises(InputError):world.observe('different_capture',pids[2],'.8',slot_index=1)
    with pytest.raises(InputError):world.observe('a',pids[2],'.8',slot_index=2)
    assert len(world.snapshot()['observation_audits'])==2


def test_slot_pairing_does_not_depend_on_public_capture_alias(base):
    left,right=make_world(base),make_world(base)
    for slot in range(1,17):
        a=left.observe('left_'+str(slot),target(base),'.9',slot_index=slot)
        b=right.observe('right_'+str(slot),target(base),'.9',slot_index=slot)
        assert a==b


def test_private_inputs_and_snapshots_are_not_live_aliases(base):
    payload=deepcopy(base);pid=target(base);overrides={pid:{'b':True}}
    world=ReliableCoreWorld(payload,9921,cell_overrides=overrides)
    payload['model']['false_rejection']='1';overrides[pid]['b']=False
    snapshot=world.snapshot();snapshot['cells'][pid]['b']=False
    assert world.snapshot()['cells'][pid]['b'] is True
    result=world.observe('capture',pid,'.8',slot_index=1,
                         uniform_overrides={'qualification':'.5','classification':'.5'})
    assert result=={'qualification':True,'outcome':'buckling_cue'}
    json.dumps(world.snapshot(),allow_nan=False)


@pytest.mark.parametrize('override',[{'e':False},{'m':True},{'b':1},{'b':True,'e':True},{}])
def test_only_explicit_private_B_fixtures_allowed(base,override):
    with pytest.raises(InputError):ReliableCoreWorld(base,9921,cell_overrides={target(base):override})


@pytest.mark.parametrize('q',['.799999',0,-1,'NaN','Infinity',True,1.1])
def test_unqualified_or_invalid_quality_never_emits_report(base,q):
    world=make_world(base)
    with pytest.raises((InputError,OutOfScope)):world.observe('a',target(base),q)
    assert world.snapshot()['observation_audits']==[]


@pytest.mark.parametrize('overrides',[{'mixture':'.2'},{'noise':'.1'},{'outcome':'buckling_cue'},
    {'qualification':1},{'classification':-1},{'qualification':'NaN'}, {'classification':True}])
def test_invalid_or_report_injection_controls_fail_closed(base,overrides):
    world=make_world(base)
    with pytest.raises(InputError):world.observe('a',target(base),'.8',uniform_overrides=overrides)
    assert world.snapshot()['observation_audits']==[]


@pytest.mark.parametrize('slot',[0,-1,True,1.5,'1'])
def test_slot_type_and_domain(base,slot):
    with pytest.raises(InputError):make_world(base).observe('a',target(base),'.8',slot_index=slot)


@pytest.mark.parametrize('change',['exposure','mimic','source','errors','light','noise','scope','private'])
def test_core_contract_rejects_unannounced_changes(base,change):
    value=deepcopy(base)
    if change=='exposure':value['model']['exposure_probability']='.9'
    elif change=='mimic':value['model']['column_mimic_probability']='.1'
    elif change=='source':value['model']['source_degraded_probability']='.1'
    elif change=='errors':value['model']['false_rejection']='.05'
    elif change=='light':value['observation_model']['illumination']='.20'
    elif change=='noise':value['observation_model']['noise_distribution']=['.25']*4
    elif change=='scope':value['scope']['patches'][0]['area_m2']='999'
    else:value['private_B']=True
    with pytest.raises((InputError,OutOfScope)):validate_reliable_payload(value)


def test_helper_rejects_unrelated_error_changes_or_unsupported_light():
    changed=base_payload();changed['model']['false_rejection']='.05'
    with pytest.raises(OutOfScope):make_reliable_payload(changed)
    with pytest.raises(OutOfScope):make_reliable_payload(illumination='.2')
