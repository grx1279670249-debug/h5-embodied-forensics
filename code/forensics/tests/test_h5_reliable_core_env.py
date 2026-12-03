"""Reliable core boundary checks with actual movement, ledger and SH snapshots."""
from copy import deepcopy
import json

import pytest

from forensics.inference.h5_contract import InputError
from forensics.inference.h5_spatial_prior_controls import build_variant
from forensics.sim.h5_model_a_env import ModelAConfig
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_reliable_core_env import (
    ReliableCoreEnv, ReliableCoreConfig, ReliableCoreGeometry, VERSION,
)
from forensics.sim.h5_reliable_core_world import make_reliable_payload


@pytest.fixture(scope='module')
def geometry():
    return ReliableCoreGeometry()


def chosen(geometry):
    # Public geometry only; fixed before private B fixtures.
    target=geometry.supported_patch_ids[0]
    choices=[]
    for aid in sorted(geometry.actions):
        row=next(r for r in geometry.quality_rows(aid) if r['patch_id']==target)
        if row['model_scope_supported']:
            choices.append((row['quality_proxy'],aid))
    quality=max(q for q,_ in choices)
    aid=min(a for q,a in choices if q==quality)
    return target,aid


def new_env(geometry, *, agent=None, max_actions=8, budget=600.):
    base=make_reliable_payload()
    return ReliableCoreEnv(world_base_payload=base,
        agent_base_payload=base if agent is None else agent,geometry=geometry,
        config=ReliableCoreConfig(max_actions=max_actions,time_budget_s=budget))


def controls(geometry,target,b):
    return dict(cell_overrides={p:{'b':p==target and b} for p in geometry.patches},
        execution_uniform_overrides={i:{'acquisition':.999} for i in range(1,4)},
        observation_uniform_overrides={i:{target:{'qualification':.999,
            'classification':0. if b else .999}} for i in range(1,4)})


@pytest.mark.parametrize('b',[False,True])
def test_three_actual_qualified_reports_update_belief_in_correct_direction(geometry,b):
    target,aid=chosen(geometry)
    env=new_env(geometry,max_actions=3)
    start=env.reset(9921,episode_id='core_boundary',**controls(geometry,target,b))
    p0=start['provenance_snapshot']['posterior']['patches'][target]['event']
    for i in range(3):
        step=env.step({'action_id':aid})
        assert step['provenance_snapshot']['current']
        report=next(r for r in step['reports'] if r['patch_id']==target)
        assert float(report['quality'])>=.8 and report['qualification']
        assert report['outcome']==('buckling_cue' if b else 'local_no_detection')
    p1=step['provenance_snapshot']['posterior']['patches'][target]['event']
    assert p1>p0 if b else p1<p0
    final=env.finish()
    assert final['completion_claim'] is None and not final['full_task_complete']
    assert len(final['scope_status']['unresolved_scope_patch_ids'])==12
    assert env.private_snapshot()['world']['cells'][target]['b'] is b


def test_geometry_gate_is_versioned_and_does_not_mutate_original_rows(geometry):
    original=get_geometry()
    before={aid:original.quality_rows(aid) for aid in original.actions}
    assert len(geometry.actions)==402 and len(geometry.patches)==144
    assert len(geometry.supported_patch_ids)==132
    assert len(geometry.unsupported_patch_ids)==12
    for aid in geometry.actions:
        rows=geometry.quality_rows(aid)
        assert len(rows)==144
        for row in rows:
            expected=(row['geometric_status']=='observed' and row['quality_proxy'] is not None
                      and row['quality_proxy']>=.8)
            assert row['model_scope_supported']==expected
            if not expected:assert row['assessment']=='not_assessed'
    assert before=={aid:original.quality_rows(aid) for aid in original.actions}
    task=geometry.public_task_geometry()
    assert task['model_quality_min_inclusive']==.8
    assert 'model_quality_lower_exclusive' not in task
    assert task['unsupported_scope_retained']


def test_low_quality_capture_returns_no_report_not_a_negative(geometry):
    low=next(aid for aid in sorted(geometry.actions)
        if any(r['model_scope_supported'] for r in get_geometry().quality_rows(aid))
        and not any(r['model_scope_supported'] for r in geometry.quality_rows(aid)))
    env=new_env(geometry)
    start=env.reset(9921,execution_uniform_overrides={1:{'acquisition':.999}})
    step=env.step({'action_id':low})
    assert step['execution']['acquisition_success']
    assert step['reports']==[] and step['target_ids']==[]
    assert step['execution']['elapsed_s']>0
    assert step['provenance_snapshot']['posterior']['patches']==start['provenance_snapshot']['posterior']['patches']
    assert all(r['assessment']=='not_assessed' for r in step['quality_rows'])
    assert env.private_snapshot()['world']['observation_audits']==[]
    env.finish()


def test_capture_failure_pays_cost_has_no_report_and_counts_pose_attempt(geometry):
    _,aid=chosen(geometry)
    env=new_env(geometry)
    start=env.reset(9921,execution_uniform_overrides={i:{'acquisition':0.} for i in (1,2,3)})
    for _ in range(3):
        step=env.step({'action_id':aid})
        assert step['execution']['failure_reason']=='acquisition_failure'
        assert step['reports']==[] and step['quality_rows']==[]
        assert step['execution']['elapsed_s']>0
    before=env.private_snapshot()
    with pytest.raises(InputError):env.step({'action_id':aid})
    assert env.private_snapshot()==before
    assert step['provenance_snapshot']['posterior']['patches']==start['provenance_snapshot']['posterior']['patches']
    env.finish()


def test_processing_pending_is_not_filled_with_old_posterior(geometry):
    _,aid=chosen(geometry)
    budget=geometry.nominal_action_costs(aid)['total']-.2
    env=new_env(geometry,budget=budget)
    env.reset(9921,execution_uniform_overrides={1:{'acquisition':.999}})
    step=env.step({'action_id':aid})
    assert step['end_reason']=='processing_pending'
    assert step['execution']['acquisition_success'] and not step['execution']['processing_completed']
    assert not step['provenance_snapshot']['current']
    assert step['provenance_snapshot']['posterior'] is None
    assert not step['reports']
    paid=step['execution']['cumulative_s']
    end=env.request_handoff('budget_or_evidence_gap')
    assert end['end_reason']=='processing_pending'
    assert end['handoff']['prior_end_reason']=='processing_pending'
    assert end['simulated_s']==paid
    assert not end['provenance_snapshot']['current']


def test_handoff_preserves_evidence_cost_and_full_scope_without_new_measurement(geometry):
    target,aid=chosen(geometry)
    env=new_env(geometry)
    env.reset(9921,episode_id='handoff',**controls(geometry,target,True))
    step=env.step({'action_id':aid})
    before=deepcopy(step['provenance_snapshot']['projection']['payload']['reports'])
    end=env.request_handoff()
    assert end['schema_version']==VERSION
    assert end['end_reason']=='handoff_requested'
    assert end['actions']==1 and end['simulated_s']==step['execution']['cumulative_s']
    assert end['provenance_snapshot']['projection']['payload']['reports']==before
    assert end['handoff']['status']=='requested_not_executed'
    assert end['handoff']['new_reports']==0 and end['handoff']['added_simulated_cost_s']==0
    assert len(end['handoff']['scope_patch_ids'])==144
    assert len(end['handoff']['unsupported_patch_ids'])==12
    assert end['completion_claim'] is None and end['full_task_complete'] is False
    assert end['scope_status']['external_review_executed'] is False
    with pytest.raises(RuntimeError):env.step({'action_id':aid})
    with pytest.raises(RuntimeError):env.finish()
    with pytest.raises(RuntimeError):env.request_handoff()


def test_source_retransmission_does_not_create_a_second_observation(geometry):
    target,aid=chosen(geometry)
    env=new_env(geometry)
    env.reset(9921,**controls(geometry,target,True))
    step=env.step({'action_id':aid})
    before=deepcopy(step['provenance_snapshot'])
    env.deliver(step['reports'][0],message_id='neutral_retransmission')
    after=env._snapshot()
    assert after['projection']['payload']['reports']==before['projection']['payload']['reports']
    assert after['posterior']['patches']==before['posterior']['patches']
    assert after['posterior']['global']==before['posterior']['global']
    env.finish()


@pytest.mark.parametrize('variant',['area_neutral','risk_reversed'])
def test_agent_prior_does_not_change_fixed_action_truth_or_reports(geometry,variant):
    target,aid=chosen(geometry)
    world=make_reliable_payload();changed,_=build_variant(world,variant)
    runs=[]
    for agent in (world,changed):
        env=new_env(geometry,agent=agent)
        start=env.reset(9921,episode_id='same_public_alias',**controls(geometry,target,True))
        step=env.step({'action_id':aid})
        runs.append((start,step,env.private_snapshot()))
        env.finish()
    a,b=runs
    assert a[2]['world']==b[2]['world']
    assert a[1]['execution']==b[1]['execution']
    for name in ('quality_rows','target_ids','reports'):
        # Report processing IDs remain the same; content cannot depend on prior.
        assert a[1][name]==b[1][name]
    assert a[2]['separation']['world_state_sha256']==b[2]['separation']['world_state_sha256']
    assert a[2]['separation']['agent_config_sha256']!=b[2]['separation']['agent_config_sha256']
    assert a[0]['provenance_snapshot']['posterior']['patches']!=b[0]['provenance_snapshot']['posterior']['patches']


def test_no_private_world_identity_in_public_returns(geometry):
    _,aid=chosen(geometry)
    env=new_env(geometry)
    start=env.reset(34981374271,episode_id='neutral_public')
    step=env.step({'action_id':aid});end=env.finish()
    private=env.private_snapshot()
    forbidden={'seed','world_config_sha256','agent_config_sha256','world_group_sha256',
               'world_state_sha256','world_draw_audit','cell_overrides','source_degraded_override'}
    def visit(value):
        if isinstance(value,dict):
            assert not (set(value)&forbidden)
            for child in value.values():visit(child)
        elif isinstance(value,(list,tuple)):
            for child in value:visit(child)
    for record in (start,step,end,env.public_task(),env.public_history()):visit(record)
    assert private['seed']==34981374271


def test_actual_public_returns_are_plain_json_without_changing_ledger_numbers(geometry):
    target,aid=chosen(geometry)
    env=new_env(geometry)
    start=env.reset(9921,**controls(geometry,target,True))
    step=env.step({'action_id':aid})
    # Test the actual after-capture projection where internal source units use
    # tuples, not a hand-built JSON-only mock snapshot.
    raw=env._snapshot()
    assert step['provenance_snapshot']['posterior']==raw['posterior']
    assert step['provenance_snapshot']['projection']['payload']['reports']==raw['projection']['payload']['reports']
    end=env.request_handoff()
    def plain(value):
        assert value is None or type(value) in (str,bool,int,float,list,dict)
        if type(value) is dict:
            assert all(type(k) is str for k in value)
            for child in value.values():plain(child)
        elif type(value) is list:
            for child in value:plain(child)
    for value in (start,step,end,env.public_task(),env.public_history()):
        plain(value)
        assert json.loads(json.dumps(value,allow_nan=False))==value


@pytest.mark.parametrize('count,budget',[(0,600),(433,600),(True,600),(8,0),(8,7201),(8,float('nan'))])
def test_config_rejects_undefined_envelope(count,budget):
    with pytest.raises(InputError):ReliableCoreConfig(max_actions=count,time_budget_s=budget)


def test_config_accepts_full_scope_three_attempt_software_envelope():
    config=ReliableCoreConfig(max_actions=3*144,time_budget_s=7200.)
    assert config.max_actions==432 and config.time_budget_s==7200.
    with pytest.raises(InputError):ReliableCoreConfig(max_actions=433,time_budget_s=7200.)


def test_extended_cap_requires_explicit_config_and_preserves_old_limit(geometry):
    with pytest.raises(InputError):ModelAConfig(max_actions=9)
    actions=[aid for aid in sorted(geometry.actions)
             if not any(r['model_scope_supported'] for r in geometry.quality_rows(aid))][:9]
    assert len(actions)==9
    env=new_env(geometry,max_actions=9,budget=1000.)
    env.reset(9921,execution_uniform_overrides={i:{'acquisition':.999} for i in range(1,10)})
    for i,aid in enumerate(actions,1):
        step=env.step({'action_id':aid})
        assert step['execution']['step_index']==i
        assert step['ended']==(i==9)
        assert step['reports']==[]
    assert step['end_reason']=='action_cap_reached'
    env.finish()


def test_frozen_configuration_cannot_be_modified_via_public_return_or_input(geometry):
    world=make_reliable_payload();agent=deepcopy(world)
    env=ReliableCoreEnv(world_base_payload=world,agent_base_payload=agent,geometry=geometry)
    start=env.reset(9921)
    agent['prior']['structural_probabilities'].clear()
    start['base_payload']['prior']['structural_probabilities'].clear()
    assert len(env.public_task()['full_scope_patch_ids'])==144
    env._base['prior']['structural_probabilities'].clear()
    with pytest.raises(InputError):env.public_task()


@pytest.mark.parametrize('bad',['truth','quality','illumination'])
def test_action_cannot_supply_truth_or_report_parameters(geometry,bad):
    _,aid=chosen(geometry)
    env=new_env(geometry);env.reset(9921)
    with pytest.raises(InputError):env.step({'action_id':aid,bad:1})
    assert env.public_history()==[]
    env.finish()
