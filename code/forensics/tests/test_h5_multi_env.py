from copy import deepcopy
from decimal import Decimal
import math
import pytest

from forensics.inference.h5_contract import InputError
from forensics.sim.h5_multi_geometry import P2MultiGeometry
from forensics.sim.h5_multi_env import P2MultiEnv,MultiConfig
from forensics.policies.h5_multi_policy import build_public_catalog,public_context,CompiledMultiCatalog
from forensics.evaluation.h5_multi_evaluation import score_episode


@pytest.fixture(scope='module')
def g():return P2MultiGeometry()


def chosen(g,cid):
    return min((aid for aid,a in g.actions.items() if a['component_id']==cid
                and any(r['model_scope_supported'] for r in g.quality_rows(aid))),
               key=lambda aid:(g.nominal_action_costs(aid,g.start)['total'],aid))


def new(g,cap=12,budget=300.):return P2MultiEnv(geometry=g,config=MultiConfig(cap,budget))


def reset(env,seed=302011):
    return env.reset(seed,episode_id='public_episode',execution_uniform_overrides={i:{'acquisition':.999} for i in range(1,env.config.max_actions+1)})


def test_cross_column_continues_pose_budget_and_each_component_history(g):
    env=new(g);start=reset(env);a=chosen(g,'P2_C1');b=chosen(g,'P2_C2')
    first=env.step({'action_id':a});snap=first['snapshot']
    assert snap['components']['P2_C2']['posterior']==start['snapshot']['components']['P2_C2']['posterior']
    assert snap['components']['P2_C2']['reports']==[]
    quote=g.nominal_action_costs(b,snap['agent']['node_id'])
    previous=deepcopy(snap['components']['P2_C1'])
    second=env.step({'action_id':b});state=second['snapshot'];ex=second['execution']
    assert ex['travelled_distance_m']>0
    assert ex['travelled_distance_m']>=math.dist(snap['agent']['actual_position_m'],ex['actual_position_m'])-1e-9
    assert ex['elapsed_s']==pytest.approx(quote['total'])
    assert ex['cumulative_s']==pytest.approx(first['execution']['cumulative_s']+quote['total'])
    assert state['components']['P2_C1']['posterior']==previous['posterior']
    assert state['components']['P2_C1']['reports']==previous['reports']
    assert state['components']['P2_C2']['reports']
    assert {r['component_id'] for r in first['reports']}=={'P2_C1'}
    assert {r['scope_ref'] for r in second['reports']}=={'P2_C2:grid.v1'}
    assert first['acquisition']['producer_id']==second['acquisition']['producer_id']
    back=env.step({'action_id':a})
    assert back['snapshot']['execution']['requests_used']==3
    assert back['snapshot']['components']['P2_C2']['reports']==state['components']['P2_C2']['reports']
    ledger=env.ledger.project()
    assert ledger['counts']['global_executions']==3
    assert float(ledger['counts']['known_execution_cost_s'])==pytest.approx(back['execution']['cumulative_s'])
    end=env.finish()
    assert not end['full_task_complete'] and end['completion_claim'] is None
    assert end['snapshot']['task_status']['bridge_event_probability'] is None


def test_draining_public_archive_preserves_every_execution_and_belief(g):
    normal,drained=new(g),new(g)
    assert reset(normal)==reset(drained)
    archived=[]
    for cid in ('P2_C1','P2_C2','P2_C1'):
        action={'action_id':chosen(g,cid)}
        expected=normal.step(action);actual=drained.step(action)
        assert actual==expected
        taken=drained.take_public_history()
        assert taken==[actual] and drained.public_history()==[]
        assert drained.take_public_history()==[]
        archived.extend(taken)
        assert drained.ledger.audit()==normal.ledger.audit()
        assert drained.private_snapshot()==normal.private_snapshot()
    assert archived==normal.public_history()
    assert drained.finish()==normal.finish()


def test_cross_column_move_uses_remaining_global_budget_without_teleport(g):
    a=chosen(g,'P2_C1');b=chosen(g,'P2_C2')
    first_cost=g.nominal_action_costs(a,g.start)['total']
    budget=first_cost+.5+1.
    env=new(g,budget=budget);reset(env);first=env.step({'action_id':a});second=env.step({'action_id':b})
    assert second['end_reason']=='budget_exhausted'
    assert second['execution']['cumulative_s']==pytest.approx(budget)
    assert second['execution']['travelled_distance_m']==pytest.approx(1.)
    assert second['execution']['actual_position_m']!=g.actions[b]['platform_position_m']
    assert second['reports']==[] and second['snapshot']['components']['P2_C2']['reports']==[]
    assert second['snapshot']['components']['P2_C1']['reports']==first['snapshot']['components']['P2_C1']['reports']
    env.finish()


def test_one_capture_failure_costs_once_and_does_not_reset_other_column(g):
    env=new(g);a=chosen(g,'P2_C1');b=chosen(g,'P2_C2')
    env.reset(302011,execution_uniform_overrides={1:{'acquisition':.999},2:{'acquisition':0.}})
    first=env.step({'action_id':a});quote=g.nominal_action_costs(b,first['snapshot']['agent']['node_id'])
    second=env.step({'action_id':b})
    assert second['execution']['failure_reason']=='acquisition_failure'
    assert second['execution']['elapsed_s']==pytest.approx(quote['total']-.4)
    assert second['reports']==[] and second['snapshot']['components']['P2_C2']['reports']==[]
    assert second['snapshot']['components']['P2_C1']['posterior']==first['snapshot']['components']['P2_C1']['posterior']
    assert second['snapshot']['execution']['requests_used']==2
    env.finish()


def test_pending_processing_does_not_publish_a_negative_or_stale_current_belief(g):
    aid=chosen(g,'P2_C1');env=new(g,budget=g.nominal_action_costs(aid,g.start)['total']-.2)
    reset(env);step=env.step({'action_id':aid})
    assert step['end_reason']=='processing_pending'
    assert not step['snapshot']['components']['P2_C1']['current']
    assert step['snapshot']['components']['P2_C1']['posterior'] is None
    assert step['snapshot']['components']['P2_C2']['current']
    assert step['reports']==[]
    env.finish()


def test_retransmission_and_conflict_are_component_scoped(g):
    env=new(g);reset(env);first=env.step({'action_id':chosen(g,'P2_C1')})
    before=first['snapshot'];report=deepcopy(first['reports'][0])
    env.deliver(report,message_id='repeat_message')
    repeat=env._snapshot()
    assert repeat['components']['P2_C1']['report_counts']==before['components']['P2_C1']['report_counts']
    changed=deepcopy(report);changed['qualification']=True
    changed['outcome']='buckling_cue' if report['outcome']!='buckling_cue' else 'local_no_detection'
    env.deliver(changed,message_id='conflicting_message')
    state=env._snapshot()
    assert state['current'] and not state['components']['P2_C1']['current']
    assert state['components']['P2_C1']['posterior'] is None and state['components']['P2_C2']['current']
    catalog=build_public_catalog(g);initial={p:r['event'] for c in before['components'].values() for p,r in c['posterior']['patches'].items()}
    context=public_context(state,initial,geometry=g,catalog=catalog)
    decision=CompiledMultiCatalog(catalog).choose(context,'discovery_greedy')
    assert decision['component_id']=='P2_C2'
    second=env.step({'action_id':decision['action_id']})
    assert second['snapshot']['components']['P2_C2']['reports']
    assert not second['snapshot']['components']['P2_C1']['current']
    env.finish()


def test_no_live_reset_or_private_action_fields_and_shared_handoff(g):
    env=new(g);start=reset(env)
    with pytest.raises(RuntimeError):env.reset(99)
    with pytest.raises(InputError):env.step({'action_id':chosen(g,'P2_C1'),'true_b':True})
    assert env._step==0
    end=env.request_handoff(['P2_C2'])
    assert end['snapshot']['task_status']['handoff']['status']=='requested_not_executed'
    assert end['snapshot']['task_status']['handoff']['new_reports']==0
    assert not end['full_task_complete'] and end['simulated_s']==0


def test_no_private_world_or_fixture_data_in_public_boundary(g):
    env=new(g);start=reset(env,928381762123)
    step=env.step({'action_id':chosen(g,'P2_C2')});end=env.finish()
    forbidden={'seed','global_world_seed','component_seed','world_draw_audit','fixture_overrides','cell_overrides','agent_prior_variants'}
    def visit(v):
        if isinstance(v,dict):
            assert not(set(v)&forbidden)
            for x in v.values():visit(x)
        elif isinstance(v,(list,tuple)):
            for x in v:visit(x)
    for value in (start,step,end,env.public_task(),env.public_history()):visit(value)
    assert env.private_snapshot()['global_world_seed']==928381762123


def test_independent_evaluator_accepts_real_cross_component_tape(g):
    env=new(g);start=reset(env);actions=[]
    for cid in ['P2_C1','P2_C2','P2_C1']:
        actions.append(env.step({'action_id':chosen(g,cid)}))
    end=env.finish()
    public=dict(run_status='PASS',episode_id=start['episode_id'],start=start,actions=actions,end=end)
    score=score_episode(public,env.private_snapshot(),build_public_catalog(g))
    assert score['status']=='PASS'


def test_a_second_capture_cannot_reuse_one_paid_execution(g):
    env=new(g);reset(env);first=env.step({'action_id':chosen(g,'P2_C1')})
    old=first['acquisition']['id'];newroot=old+':forged'
    records=[x['record'] for x in env.ledger.audit()['records']
             if x['record']['kind'] not in {'execution','execution_receipt'}]
    def replace(v):
        if isinstance(v,str):return v.replace(old,newroot)
        if isinstance(v,list):return [replace(x) for x in v]
        if isinstance(v,dict):return {k:replace(x) for k,x in v.items()}
        return v
    for i,r in enumerate(records):env.deliver(replace(r),message_id='forged'+str(i))
    state=env._snapshot()
    assert not state['current']
    assert state['execution_gate']['status']=='global_execution_conflict'
    assert state['factual_projection']['counts']['global_executions']==1
    assert state['execution']['elapsed_s']==first['execution']['cumulative_s']
    assert state['components']['P2_C1']['posterior'] is None
    env.finish()


def test_movement_cost_cannot_be_used_as_proof_of_processing_payment(g):
    aid=chosen(g,'P2_C1');quote=g.nominal_action_costs(aid,g.start)
    assert quote['total']>3.4
    env=new(g,budget=quote['total']-.2);reset(env);step=env.step({'action_id':aid})
    assert step['execution']['cost_s']['processing']==0
    assert step['execution']['elapsed_s']>3.2
    acq=step['acquisition']['id'];processing=acq+':primary'
    env.deliver(dict(kind='processing_result',id=processing+':result',component_id='P2_C1',
        processing_id=processing,status='completed',completed_at=None),message_id='fake_completion')
    pid=step['target_ids'][0];q=next(x['quality_proxy'] for x in step['quality_rows'] if x['patch_id']==pid)
    env.deliver(dict(kind='report',id=processing+':fake_report',component_id='P2_C1',processing_id=processing,
        scope_ref='P2_C1:grid.v1',patch_id=pid,property_id='buckling_presence',source_group='visual_0',
        repeat_group='visual_0:'+pid,modality='visual',quality=str(q),assessment='assessed',
        qualification=True,outcome='buckling_cue',capture_root=acq),message_id='fake_report')
    state=env._snapshot()
    assert not state['components']['P2_C1']['current']
    assert state['components']['P2_C1']['posterior'] is None
    assert state['components']['P2_C1']['reports']==[]
    assert state['execution']['elapsed_s']==step['execution']['elapsed_s']
    env.finish()


@pytest.mark.parametrize('kind',['data','processing_request','target_manifest'])
def test_orphan_factual_dependencies_block_only_the_affected_component(g,kind):
    env=new(g);reset(env)
    if kind=='data':
        r=dict(kind=kind,id='orphan_data',component_id='P2_C1',acquisition_id='not_received_capture',parents=[],digest=None)
    elif kind=='processing_request':
        pid=sorted(g.components['P2_C1']['patches'])[0]
        r=dict(kind=kind,id='orphan_processing',component_id='P2_C1',inputs=['not_received_data'],
            profile=deepcopy(env.profile),requested_at=None,targets=[dict(component_id='P2_C1',
                scope_ref='P2_C1:grid.v1',patch_id=pid,property_id='buckling_presence')])
    else:r=dict(kind=kind,id='orphan_targets',component_id='P2_C1',acquisition_id='not_received_capture',patch_quality={})
    env.deliver(r,message_id='orphan')
    state=env._snapshot()
    assert state['current'] and not state['components']['P2_C1']['current']
    assert state['components']['P2_C1']['posterior'] is None
    assert state['components']['P2_C2']['current']
    env.finish()


def test_external_receipts_or_wrong_component_are_not_silently_repaired(g):
    env=new(g);reset(env);step=env.step({'action_id':chosen(g,'P2_C1')})
    r=deepcopy(step['reports'][0]);r['component_id']='P2_C2'
    with pytest.raises(InputError):env.deliver(r,message_id='wrong_owner')
    with pytest.raises(InputError):env.deliver({'kind':'execution_receipt'},message_id='fake_paid')
    env.finish()


def test_multiple_physical_receipts_do_not_overwrite_execution_authority(g):
    env=new(g);reset(env);env.step({'action_id':chosen(g,'P2_C1')})
    receipt=next(e['record'] for e in env.ledger.audit()['records'] if e['record']['kind']=='execution_receipt')
    altered=deepcopy(receipt);altered['id']+=':second'
    env.ledger.freeze_execution('invalid_second_authority',altered)
    state=env._snapshot()
    assert not state['current'] and state['execution_gate']['status']=='global_execution_conflict'
    env.finish()


def test_capture_pose_is_bound_to_the_executed_view(g):
    class WrongPose(P2MultiEnv):
        def _normalize_fact(self,record):
            r=super()._normalize_fact(record)
            if r['kind']=='acquisition':r['pose']['position'][0]+=1.
            return r
    env=WrongPose(geometry=g,config=MultiConfig(12,300.));reset(env)
    step=env.step({'action_id':chosen(g,'P2_C1')})
    assert step['end_reason']=='analysis_blocked'
    assert not step['snapshot']['current']
    assert step['snapshot']['components']['P2_C1']['posterior'] is None
    env.finish()


def test_unqualified_view_does_not_create_reports_for_either_column(g):
    aid=next(a for a in sorted(g.actions) if not any(r['model_scope_supported'] for r in g.quality_rows(a)))
    env=new(g);start=reset(env);step=env.step({'action_id':aid})
    assert step['execution']['acquisition_success'] and step['reports']==[]
    for cid in g.components:
        assert step['snapshot']['components'][cid]['reports']==[]
        assert step['snapshot']['components'][cid]['posterior']==start['snapshot']['components'][cid]['posterior']
    env.finish()


def test_handoff_after_budget_exhaustion_preserves_reason_pose_and_paid_cost(g):
    a=chosen(g,'P2_C1');b=chosen(g,'P2_C2');budget=g.nominal_action_costs(a,g.start)['total']+1.5
    env=new(g,budget=budget);reset(env);env.step({'action_id':a});last=env.step({'action_id':b})
    assert last['end_reason']=='budget_exhausted'
    end=env.request_handoff(['P2_C2'])
    assert end['end_reason']=='budget_exhausted'
    assert end['simulated_s']==last['execution']['cumulative_s']
    assert end['snapshot']['agent']==last['snapshot']['agent']
    assert end['snapshot']['task_status']['handoff']['prior_end_reason']=='budget_exhausted'
    assert end['snapshot']['task_status']['handoff']['new_reports']==0


@pytest.mark.parametrize('actions,budget',[(0,600),(865,600),(True,600),(12,0),(12,1201)])
def test_config_rejects_undeclared_shared_envelope(actions,budget):
    with pytest.raises(InputError):MultiConfig(actions,budget)
