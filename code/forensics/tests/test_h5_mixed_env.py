from copy import deepcopy
import math
import pytest
from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_mixed_env import MixedEnv,MixedConfig
from forensics.sim.h5_multi_env import P2MultiEnv,MultiConfig
from forensics.evaluation.h5_mixed_evaluation import score_episode

@pytest.fixture(scope='module')
def g():return MixedGeometry()

def choose(g,tid,node=None):
    ids=[a for a in g.tasks[tid]['action_ids'] if g.actions[a]['qualified_patch_ids'] and
         (g.actions[a]['task_kind']!='bearing' or g.actions[a]['reference_visibility']['measurement_qualified'])]
    return min(ids,key=lambda a:(g.nominal_action_costs(a,g.start if node is None else node)['total'],a))

def setup(g,budget=5000.,cap=100,**kwargs):
    env=MixedEnv(config=MixedConfig(budget,cap),geometry=g)
    start=env.reset(2026110450,episode_id='mixed_test',execution_uniform_overrides={i:{'acquisition':.999} for i in range(1,cap+1)},**kwargs)
    return env,start

def test_all_task_kinds_share_cost_position_and_severe_history(g):
    env,start=setup(g);node=g.start;public=[];cost=0.;last=start['snapshot']
    order=['severe:P2_C1','inventory:P2_C1','bearing:P2_B_G1','severe:P2_C2','inventory:P2_C2','bearing:P2_B_G2','bearing:P2_B_G3','bearing:P2_B_G4']
    for i,tid in enumerate(order,1):
        aid=choose(g,tid,node);quote=g.nominal_action_costs(aid,node);result=env.step({'action_id':aid})
        assert result['execution']['processing_completed'] and result['execution']['failure_reason'] is None
        assert len(result['observations'])==1
        cost+=quote['total'];assert result['execution']['cumulative_s']==pytest.approx(cost)
        assert result['execution']['step_index']==i
        if g.tasks[tid]['task_kind']!='severe':assert result['snapshot']['components']==last['components']
        node=result['snapshot']['agent']['node_id'];last=result['snapshot'];public.append(result)
    end=env.finish();assert end['simulated_s']==pytest.approx(cost)
    assert env.ledger.public_projection()['executions']==8 and env.ledger.cost_s==pytest.approx(cost)
    assert not end['full_task_complete'] and end['completion_claim'] is None
    assert len(end['snapshot']['typed_state']['tasks'])==6
    assert all(len(t['properties'])==2 and all(p['current'] for p in t['properties'].values()) for t in end['snapshot']['typed_state']['tasks'].values() if t['task_kind']=='bearing')
    scores=score_episode(dict(run_status='PASS',start=start,actions=public,end=end),env.private_snapshot())
    assert scores['action_count']==8 and scores['status']=='PASS'

def test_severe_only_scientific_behavior_matches_original(g):
    new=MixedEnv(config=MixedConfig(1200.,4),geometry=g);old=P2MultiEnv(geometry=g.column_geometry,config=MultiConfig(4,1200.))
    controls={i:{'acquisition':.999} for i in range(1,5)}
    a=new.reset(2026110329,episode_id='same',execution_uniform_overrides=controls)
    b=old.reset(2026110329,episode_id='same',execution_uniform_overrides=controls)
    for cid in ('P2_C1','P2_C2'):assert a['snapshot']['components'][cid]['posterior']==b['snapshot']['components'][cid]['posterior']
    for cid in ('P2_C1','P2_C2','P2_C1','P2_C2'):
        aid=choose(g,'severe:'+cid)
        a=new.step({'action_id':aid});b=old.step({'action_id':aid})
        for field in ('cost_s','actual_position_m','travelled_distance_m','cumulative_s','acquisition_success','processing_completed'):
            assert a['execution'][field]==b['execution'][field]
        for c in ('P2_C1','P2_C2'):assert a['snapshot']['components'][c]['posterior']==b['snapshot']['components'][c]['posterior']
        assert [(r['patch_id'],r['quality'],r['qualification'],r['outcome']) for r in a['reports']]==[(r['patch_id'],r['quality'],r['qualification'],r['outcome']) for r in b['reports']]
    new.finish();old.finish()

def test_capture_failure_does_not_invent_measurement(g):
    aid=choose(g,'bearing:P2_B_G1');env=MixedEnv(config=MixedConfig(500.,10),geometry=g)
    env.reset(71,execution_uniform_overrides={1:{'acquisition':0.}});r=env.step({'action_id':aid})
    assert r['observations']==[] and not r['execution']['processing_completed']
    assert r['execution']['cost_s']['acquisition']==4 and r['execution']['cost_s']['processing']==0
    assert not any(p['current'] for p in r['snapshot']['typed_state']['tasks']['bearing:P2_B_G1']['properties'].values())
    assert env.private_snapshot()['observation_audits']==[]

def test_processing_pending_keeps_paid_capture_and_no_values(g):
    aid=choose(g,'bearing:P2_B_G1');budget=g.nominal_action_costs(aid,g.start)['total']-.4
    env,_=setup(g,budget=budget);r=env.step({'action_id':aid})
    assert r['end_reason']=='processing_pending' and r['acquisition']['status']=='captured' and r['observations']==[]
    assert r['execution']['cost_s']['processing']==0 and env.ledger.cost_s==r['execution']['cumulative_s']
    t=r['snapshot']['typed_state']['tasks']['bearing:P2_B_G1'];assert not t['current']
    assert all(p['best_single'] is None for p in t['properties'].values())

def test_partial_movement_cannot_teleport_or_create_evidence(g):
    aid=choose(g,'bearing:P2_B_G1');q=g.nominal_action_costs(aid,g.start);budget=.5+q['movement']/2
    env,_=setup(g,budget=budget);r=env.step({'action_id':aid})
    assert r['end_reason']=='budget_exhausted' and r['observations']==[]
    assert r['execution']['cumulative_s']==pytest.approx(budget)
    assert r['execution']['travelled_distance_m']==pytest.approx(q['distance_m']/2)
    assert r['execution']['actual_position_m']!=g.actions[aid]['platform_position_m']

def test_reference_occlusion_does_not_become_zero_measurement(g):
    tid='bearing:P2_B_G1';aid=choose(g,tid);ref=g.tasks[tid]['property_contracts']['offset_m']['nominal_reference_position_m']
    box=dict(lower_m=[v-.003 for v in ref],upper_m=[v+.003 for v in ref])
    env,_=setup(g,visibility_occluders=[box]);r=env.step({'action_id':aid});obs=r['observations'][0]
    assert r['execution']['processing_completed']
    assert all(v['status']=='not_observable' and v['value'] is None and not v['reference_observed'] for v in obs['measurements'].values())

def test_real_zero_estimate_and_repetition_do_not_create_precision(g):
    aid=choose(g,'bearing:P2_B_G1')
    env,_=setup(g,bearing_overrides={'P2_B_G1':{'offset_m':0.,'gap_m':0.}},
        fixed_bias_overrides={'bearing':{'offset_m':0.,'gap_m':0.}},
        observation_overrides={i:{'normal':{'bearing':{'offset_m':0.,'gap_m':0.}}} for i in (1,2)})
    a=env.step({'action_id':aid});b=env.step({'action_id':aid})
    for name in ('offset_m','gap_m'):
        x=a['observations'][0]['measurements'][name];y=b['observations'][0]['measurements'][name]
        assert x['value']==y['value']==0. and x['status']==y['status']=='estimated' and x['std']==y['std']>0
        assert a['snapshot']['typed_state']['tasks']['bearing:P2_B_G1']['properties'][name]['best_single']['std']==b['snapshot']['typed_state']['tasks']['bearing:P2_B_G1']['properties'][name]['best_single']['std']

def test_retransmission_and_forged_output_do_not_add_evidence_or_cost(g):
    env,start=setup(g);r=env.step({'action_id':choose(g,'bearing:P2_B_G1')});obs=r['observations'][0];cost=env.ledger.cost_s
    assert env.receive_observation(obs,'retry')['status']=='duplicate'
    altered=deepcopy(obs);altered['measurements']['offset_m']['value']+=.1
    assert env.receive_observation(altered,'conflict')['status']=='conflict'
    state=env.snapshot();assert not state['typed_state']['tasks']['bearing:P2_B_G1']['current']
    assert all(v['best_single'] is None for v in state['typed_state']['tasks']['bearing:P2_B_G1']['properties'].values())
    assert state['typed_state']['tasks']['bearing:P2_B_G2']['current'] and env.ledger.cost_s==cost
    next_step=env.step({'action_id':choose(g,'inventory:P2_C1',state['agent']['node_id'])})
    assert next_step['execution']['processing_completed']
    assert set(state['typed_state']['tasks']['bearing:P2_B_G1']['missing_required_properties'])=={'offset_m','gap_m'}
    scores=score_episode(dict(run_status='PASS',start=start,actions=[r,next_step],end=env.finish(),
        external_events=env.external_events()),env.private_snapshot())
    assert scores['typed_observations']==2 and len(scores['external_source_events'])==2

def test_one_capture_cannot_be_reassigned_to_another_task(g):
    env,_=setup(g);r=env.step({'action_id':choose(g,'bearing:P2_B_G1')});obs=deepcopy(r['observations'][0])
    obs['task_id']='bearing:P2_B_G2';obs['component_id']='P2_B_G2';obs['scope_ref']=g.tasks[obs['task_id']]['scope_ref']
    obs['coverage']=[dict(x,patch_id=x['patch_id'].replace('P2_B_G1','P2_B_G2')) for x in obs['coverage']]
    for v in obs['measurements'].values():v['reference_id']='P2_B_G2_PED:front'
    assert env.receive_observation(obs,'cross_task')['status']=='conflict'
    assert set(env.snapshot()['blocked_task_ids'])=={'bearing:P2_B_G1','bearing:P2_B_G2'}

def test_no_private_keys_in_public_and_no_live_reset(g):
    env,start=setup(g);r=env.step({'action_id':choose(g,'inventory:P2_C1')})
    def walk(value):
        if isinstance(value,dict):
            assert not(set(value)&{'truth','truth_id','seed','global_seed','global_world_seed','fixed_bias','fixture_overrides'})
            for v in value.values():walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    walk(start);walk(r)
    with pytest.raises(ValueError):env.reset(4)
    with pytest.raises(ValueError):env.step({'action_id':choose(g,'severe:P2_C1'),'desired_outcome':'buckling_cue'})

def test_same_physical_pose_keeps_global_counts_and_separate_processing_cap(g):
    env,_=setup(g);a=choose(g,'severe:P2_C1');inv='inventory:'+a
    for _ in range(3):env.step({'action_id':a})
    r=env.step({'action_id':inv});pose=g.actions[a]['pose_group_id']
    assert r['snapshot']['execution']['pose_attempts'][pose]==4
    assert r['snapshot']['execution']['task_pose_attempts']['severe:P2_C1|'+pose]==3
    with pytest.raises(ValueError):env.step({'action_id':a})

def test_handoff_preserves_paid_state_without_fabricated_external_measurement(g):
    env,_=setup(g);r=env.step({'action_id':choose(g,'severe:P2_C1')});end=env.request_handoff(['bearing:P2_B_G1'])
    assert end['simulated_s']==r['execution']['cumulative_s']
    assert end['snapshot']['agent']==r['snapshot']['agent'] and not end['full_task_complete']
    assert end['snapshot']['task_status']['handoff']['new_observations']==0
