"""Public execution boundaries for the approved two-action condition pilot."""
import copy
import json
from pathlib import Path

import pytest

from forensics.sim.h5_condition_env import ConditionSequentialEnv, ConditionSequentialConfig
from forensics.sim.h5_condition_world import ConditionWorld, DEFAULT_MODEL
from forensics.inference.h5_contract import InputError, OutOfScope

V = 'visual_action_0004'
Q = 'condition_action_0004'
P = 'P2_C1:shell:r00:s1_1'
P2 = 'P2_C1:shell:r00:s2_1'
SUCCESS = {1: {'route': .999, 'acquisition': .999}, 2: {'route': .999, 'acquisition': .999}}


def base():
    p = Path(__file__).resolve().parents[1]/'fixtures/h5_offline_v1/public/case_0001.json'
    result = json.loads(p.read_text())
    result['reports'] = []
    return result


def env(**kwargs):
    instance = ConditionSequentialEnv(base(), **kwargs)
    instance.reset(29000, episode_id='test', execution_uniform_overrides=SUCCESS)
    return instance


def step(instance, action):
    return instance.step({'action_id': action})


def test_two_branches_share_first_observation_and_world_but_not_public_ids():
    a, b = ConditionSequentialEnv(base()), ConditionSequentialEnv(base())
    a.reset(21000, episode_id='arm_a', execution_uniform_overrides=SUCCESS)
    b.reset(21000, episode_id='arm_b', execution_uniform_overrides=SUCCESS)
    av, bv = step(a, V), step(b, V)
    fields = lambda row: [{k:v for k,v in r.items() if k not in {'id','processing_id'}} for r in row['reports']]
    assert fields(av) == fields(bv)
    assert av['acquisition']['id'] != bv['acquisition']['id']
    assert av['provenance_snapshot']['posterior']['global'] == bv['provenance_snapshot']['posterior']['global']
    assert a.private_snapshot()['world']['cells'] == b.private_snapshot()['world']['cells']
    aa, bq = step(a, V), step(b, Q)
    assert aa['end_reason'] == bq['end_reason'] == 'sequence_exhausted'
    assert a.finish()['simulated_s'] == pytest.approx(15.775)
    assert b.finish()['simulated_s'] == pytest.approx(16.175)
    assert len(bq['reports']) == 2
    assert all('condition_outcome' in r and 'qualification' not in r for r in bq['reports'])
    projection = bq['provenance_snapshot']['projection']['payload']
    assert len(projection['visual']['reports']) == len(projection['condition_reports']) == 2
    stages = bq['stages']
    selected = [s['sequence'] for s in stages if s['type']=='provenance_delivered' and s['record_kind']=='selection']
    sampled = next(s['sequence'] for s in stages if s['type']=='observation_sample_started')
    assert max(selected) < sampled


def test_condition_budget_retains_capture_without_partial_q_or_new_posterior():
    instance = env(config=ConditionSequentialConfig(time_budget_s=15.775))
    step(instance, V)
    result = step(instance, Q)
    assert result['acquisition']['status'] == 'captured'
    assert result['reports'] == []
    assert result['execution']['cost_s']['processing'] == 0
    assert result['execution']['cumulative_s'] == pytest.approx(15.375)
    assert result['provenance_snapshot']['status'] == 'pending'
    assert result['provenance_snapshot']['posterior'] is None
    assert result['end_reason'] == 'budget_exhausted'


def test_zero_target_q_capture_charges_processing_without_q_measurement():
    instance = env()
    result = step(instance, 'condition_action_0001')
    assert result['acquisition']['status'] == 'captured'
    assert result['target_ids'] == result['reports'] == []
    assert len(result['quality_rows']) == 144
    assert result['execution']['cost_s']['processing'] == .8
    assert result['provenance_snapshot']['status'] == 'ready'
    assert instance.private_snapshot()['world']['condition_observations'] == []


def test_first_visual_failure_does_not_change_second_script_slot_or_create_v():
    instance = ConditionSequentialEnv(base())
    controls = copy.deepcopy(SUCCESS); controls[1]['route'] = 0
    instance.reset(29001, episode_id='failure', execution_uniform_overrides=controls)
    first = step(instance, V)
    assert first['acquisition'] is None and not first['ended']
    second = step(instance, Q)
    payload = second['provenance_snapshot']['projection']['payload']
    assert payload['visual']['reports'] == [] and len(payload['condition_reports']) == 2
    assert set(second['model_view']['reported_patch_ids']) == {P,P2}
    assert len(second['model_view']['never_reported_patch_ids']) == 142
    assert second['model_view']['visual_reported_patch_ids'] == []
    assert second['end_reason'] == 'sequence_exhausted'


def test_condition_sampler_keeps_static_state_and_reprocessing_cache():
    world = ConditionWorld(base(), 29002, cell_overrides={P:{'b':False,'e':False,'m':True}},
                           source_degraded_override=False)
    controls = {'mimic_trigger': .25, 'classification': .4}
    first = world.observe_condition('cap', P, '.81', uniform_overrides=controls)
    assert first == {'condition_outcome':'supports_condition'}
    assert world.observe_condition('cap', P, '.81', uniform_overrides=controls) == first
    assert len(world.snapshot()['condition_observations']) == 1
    with pytest.raises(InputError):
        world.observe_condition('cap', P, '.82', uniform_overrides=controls)
    with pytest.raises(OutOfScope):
        world.observe_condition('cap2', P, '.79')
    assert {k:world.snapshot()['cells'][P][k] for k in ('b','e','m')} == {'b':False,'e':False,'m':True}


@pytest.mark.parametrize('e',[False,True])
@pytest.mark.parametrize('m',[False,True])
@pytest.mark.parametrize('c',[False,True])
def test_independent_sampler_probability_intervals(e,m,c):
    # Exactly integrate the private sampling intervals, independently of the
    # inference function; each rectangular interval has a known probability.
    from forensics.inference.h5_condition import condition_probability, Q_OUTCOMES
    model = copy.deepcopy(DEFAULT_MODEL)
    world = ConditionWorld(base(), 29003, cell_overrides={P:{'b':False,'e':e,'m':m}},
                           source_degraded_override=c)
    row = [float(x) for x in model['base_table']['degraded' if c else 'normal']['eligible' if e else 'ineligible']]
    actual = dict.fromkeys(Q_OUTCOMES,0.0)
    trigger_intervals = [(0,.5),(.5,1)] if m else [(0,1)]
    edges = [0,row[0],row[0]+row[1],1]
    index = 0
    for lo,hi in trigger_intervals:
        for left,right in zip(edges,edges[1:]):
            if right==left: continue
            index+=1
            out = world.observe_condition(str(index),P,'.81',uniform_overrides={
                'mimic_trigger':(lo+hi)/2, 'classification':(left+right)/2})['condition_outcome']
            actual[out] += (hi-lo)*(right-left)
    for outcome,value in actual.items():
        assert value == pytest.approx(condition_probability(model,e=int(e),m=int(m),c=int(c),outcome=outcome),abs=1e-12)


def test_q_mid_processing_exception_publishes_no_half_capture(monkeypatch):
    instance=env(); step(instance,V)
    original=ConditionWorld.observe_condition
    def faulty(self,acq,pid,quality,**kw):
        if pid==P2: raise RuntimeError('PRIVATE DIAGNOSTIC')
        return original(self,acq,pid,quality,**kw)
    monkeypatch.setattr(ConditionWorld,'observe_condition',faulty)
    result=step(instance,Q)
    assert result['end_reason']=='execution_error'
    assert result['reports']==[] and result['provenance_snapshot']['posterior'] is None
    assert result['execution']['cost_s']['processing']==.8
    assert 'PRIVATE DIAGNOSTIC' not in json.dumps(result)


def test_report_publication_exception_returns_only_delivered_records(monkeypatch):
    instance=env();step(instance,V)
    original=instance.deliver
    def faulty(record,message_id=None):
        if record['kind']=='report' and record['patch_id']==P2:
            raise RuntimeError('PRIVATE publish failure')
        return original(record,message_id)
    monkeypatch.setattr(instance,'deliver',faulty)
    result=step(instance,Q)
    assert result['end_reason']=='execution_error'
    assert len(result['reports'])==1 and result['reports'][0]['patch_id']==P
    assert result['provenance_snapshot']['status']=='pending'
    assert result['provenance_snapshot']['posterior'] is None
    assert result['execution']['processing_completed'] is True
    assert result['execution']['report_delivery_complete'] is False
    assert 'PRIVATE publish failure' not in json.dumps(result)
