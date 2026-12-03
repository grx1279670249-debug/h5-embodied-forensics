"""Actual new-world/reset/step boundary checks; executed by the root test budget."""
from copy import deepcopy
import json
import math

import pytest

from forensics.inference.h5_contract import InputError
from forensics.inference.h5_engineering_prior import build_engineering_priors
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_reliable_core_world import ReliableCoreWorld, make_reliable_payload, B_RNG_NAMESPACE
from forensics.sim.h5_reliable_core_env import ReliableCoreGeometry
from forensics.sim.h5_engineering_core_world import EngineeringCoreWorld
from forensics.sim.h5_engineering_core_env import EngineeringCoreEnv, EngineeringCoreConfig, VERSION


@pytest.fixture(scope='module')
def setup():
    g=ReliableCoreGeometry()
    return g,build_engineering_priors(g)


def new_env(setup,variant='structural',max_actions=8,budget=600.):
    g,c=setup
    return EngineeringCoreEnv(world_base_payload=c['world_payload'],
        agent_base_payload=c['agent_payloads'][variant],geometry=g,
        config=EngineeringCoreConfig(max_actions=max_actions,time_budget_s=budget))


def choice(g):
    pid=g.supported_patch_ids[0]
    options=[(r['quality_proxy'],aid) for aid in sorted(g.actions) for r in g.quality_rows(aid)
             if r['patch_id']==pid and r['model_scope_supported']]
    q=max(x[0] for x in options)
    return pid,min(aid for quality,aid in options if quality==q)


@pytest.mark.parametrize('seed',[0,1,2,3])
def test_private_world_sampling_uses_frozen_prior_and_unchanged_random_draws(setup,seed):
    _,c=setup;p=c['world_payload'];w=EngineeringCoreWorld(p,seed).snapshot()
    structural=rng_for(seed,B_RNG_NAMESPACE,'world','branch').random()<.5
    assert w['branch']==('S' if structural else 'F')
    if structural:
        assert w['lambda'] is None
    else:
        expected=-math.log1p(-rng_for(seed,B_RNG_NAMESPACE,'world','lambda').random())
        assert w['lambda']==expected
        old=ReliableCoreWorld(make_reliable_payload(),seed).snapshot()
        assert old['branch']=='F' and old['cells']==w['cells']
    for pid,cell in w['cells'].items():
        expected=(float(p['prior']['structural_probabilities'][pid]) if structural else
                  -math.expm1(-w['lambda']*cell['area_share']))
        assert cell['event_probability']==expected
        assert cell['b']==(rng_for(seed,B_RNG_NAMESPACE,'world','b',pid).random()<expected)
        assert cell['e'] is True and cell['m'] is False
    assert w['source_degraded'] is False


def test_actual_fixed_action_world_and_reports_independent_of_agent_prior(setup):
    g,c=setup;pid,aid=choice(g);runs=[]
    for variant in ('structural','area_neutral','same_area_misaligned'):
        env=new_env(setup,variant,max_actions=1)
        start=env.reset(8711,episode_id='same_public_alias',
            execution_uniform_overrides={1:{'acquisition':.999}})
        step=env.step({'action_id':aid});end=env.finish();private=env.private_snapshot()
        runs.append((start,step,end,private))
        assert start['schema_version']==VERSION and end['completion_claim'] is None
        assert end['full_task_complete'] is False
        assert private['separation']['world_base_payload']==c['world_payload']
        assert private['separation']['agent_base_payload']==c['agent_payloads'][variant]
    for a,b in zip(runs,runs[1:]):
        assert a[3]['world']==b[3]['world']
        for name in ('execution','reports','quality_rows','target_ids'):
            assert a[1][name]==b[1][name]
        assert a[3]['separation']['world_state_sha256']==b[3]['separation']['world_state_sha256']
        assert a[3]['separation']['agent_config_sha256']!=b[3]['separation']['agent_config_sha256']
    assert runs[0][0]['provenance_snapshot']['posterior']['patches']!=runs[1][0]['provenance_snapshot']['posterior']['patches']


@pytest.mark.parametrize('b',[False,True])
def test_new_world_preserves_three_qualified_report_update_and_capture_identity(setup,b):
    g,_=setup;pid,aid=choice(g);env=new_env(setup,max_actions=3)
    start=env.reset(8711,episode_id='fixed_channel',cell_overrides={p:{'b':p==pid and b} for p in g.patches},
        execution_uniform_overrides={i:{'acquisition':.999} for i in (1,2,3)},
        observation_uniform_overrides={i:{pid:{'qualification':.999,'classification':0. if b else .999}} for i in (1,2,3)})
    p0=start['provenance_snapshot']['posterior']['patches'][pid]['event']
    for _ in range(3):step=env.step({'action_id':aid})
    p1=step['provenance_snapshot']['posterior']['patches'][pid]['event']
    assert p1>p0 if b else p1<p0
    before=deepcopy(step['provenance_snapshot'])
    env.deliver(step['reports'][0],message_id='explicit_retransmission')
    after=env._snapshot()
    assert after['posterior']['patches']==before['posterior']['patches']
    assert after['projection']['payload']['reports']==before['projection']['payload']['reports']
    env.finish()


def test_new_world_observer_cache_keeps_capture_slot_and_quality_boundaries(setup):
    g,c=setup;pid,_=choice(g);world=EngineeringCoreWorld(c['world_payload'],8711,cell_overrides={pid:{'b':True}})
    a=world.observe('capture',pid,'.8',slot_index=1,uniform_overrides={'qualification':.99,'classification':0.})
    assert a=={'qualification':True,'outcome':'buckling_cue'}
    assert world.observe('capture',pid,'.8',slot_index=1,uniform_overrides={'qualification':.99,'classification':0.})==a
    assert len(world.snapshot()['observation_audits'])==1
    with pytest.raises(InputError):world.observe('second_capture',pid,'.8',slot_index=1)
    with pytest.raises(InputError):world.observe('capture',pid,'.9',slot_index=1)


def test_new_env_low_quality_is_missing_information_not_negative(setup):
    g,_=setup;aid=next(a for a in sorted(g.actions) if not any(r['model_scope_supported'] for r in g.quality_rows(a)))
    env=new_env(setup,max_actions=1);start=env.reset(8711,execution_uniform_overrides={1:{'acquisition':.999}})
    step=env.step({'action_id':aid})
    assert step['reports']==[] and step['target_ids']==[]
    assert step['provenance_snapshot']['posterior']['patches']==start['provenance_snapshot']['posterior']['patches']
    env.finish()


def test_extended_requests_beyond_32_retain_pose_caps_and_paid_capture_failures(setup):
    g,_=setup;groups={}
    for aid in sorted(g.actions):
        action=g.actions[aid];pose=(tuple(action['camera_position_m']),tuple(action['forward']))
        if any(r['model_scope_supported'] for r in g.quality_rows(aid)):groups.setdefault(pose,aid)
    plan=[aid for aid in list(groups.values())[:11] for _ in range(3)]
    assert len(plan)==33
    env=new_env(setup,max_actions=33)
    start=env.reset(8711,execution_uniform_overrides={i:{'acquisition':0.} for i in range(1,34)})
    for i,aid in enumerate(plan,1):
        step=env.step({'action_id':aid})
        assert step['execution']['step_index']==i
        assert step['execution']['failure_reason']=='acquisition_failure'
        assert step['execution']['elapsed_s']>0 and step['reports']==[]
    assert step['ended'] and step['end_reason']=='action_cap_reached'
    assert step['provenance_snapshot']['posterior']['patches']==start['provenance_snapshot']['posterior']['patches']
    env.finish()


def test_new_env_pending_handoff_does_not_manufacture_evidence(setup):
    g,_=setup;_,aid=choice(g);budget=g.nominal_action_costs(aid)['total']-.2
    env=new_env(setup,budget=budget);env.reset(8711,execution_uniform_overrides={1:{'acquisition':.999}})
    step=env.step({'action_id':aid});assert step['end_reason']=='processing_pending'
    assert not step['provenance_snapshot']['current'] and step['reports']==[]
    end=env.request_handoff('budget_or_evidence_gap')
    assert end['handoff']['status']=='requested_not_executed'
    assert end['handoff']['new_reports']==0 and end['simulated_s']==step['execution']['cumulative_s']
    assert len(end['scope_status']['channel_unsupported_patch_ids'])==12


def test_plain_public_boundary_excludes_seed_and_world_bindings(setup):
    g,_=setup;_,aid=choice(g);env=new_env(setup,max_actions=1)
    start=env.reset(34981374271,episode_id='neutral_alias');step=env.step({'action_id':aid});end=env.finish()
    forbidden={'seed','world_config_sha256','world_state_sha256','world_group_sha256','world_draw_audit','cell_overrides'}
    def visit(value):
        assert value is None or type(value) in (dict,list,str,int,float,bool)
        if isinstance(value,dict):
            assert not (set(value)&forbidden)
            for child in value.values():visit(child)
        elif isinstance(value,list):
            for child in value:visit(child)
    for record in (start,step,end,env.public_task(),env.public_history()):
        visit(record);assert json.loads(json.dumps(record,allow_nan=False))==record
    assert env.private_snapshot()['seed']==34981374271


def test_new_configuration_binding_rejects_mutation(setup):
    env=new_env(setup);env.reset(8711)
    env._base['prior']['structural_probabilities'].clear()
    with pytest.raises(InputError):env.public_task()
