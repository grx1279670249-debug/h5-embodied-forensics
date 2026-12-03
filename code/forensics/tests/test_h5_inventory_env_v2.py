from copy import deepcopy
import math
import pytest
from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_mixed_env import MixedEnv as OldEnv,MixedConfig as OldConfig
from forensics.sim.h5_inventory_env_v2 import MixedEnv,MixedConfig
from forensics.sim.h5_inventory_world_v2 import MixedWorldConfig
from forensics.evaluation.h5_inventory_evaluation_v2 import score_episode
from forensics.evaluation.h5_inventory_review_evaluation import score_review_episode

@pytest.fixture(scope='module')
def g():
    value=MixedGeometry()
    for t in value.tasks.values():
        if t['task_kind']=='inventory':t.update(qualification_basis='continuous_instance_centre',registered_support_required=False)
    return value

def aid_for(g,tid):return next(a for a in sorted(g.tasks[tid]['action_ids']) if g.actions[a]['qualified_patch_ids'])
def make(g,execution_controls=None,**fixtures):
    env=MixedEnv(config=MixedConfig(1000.,20),geometry=g,world_config=MixedWorldConfig())
    controls={i:{'acquisition':.999} for i in range(1,21)};controls.update(execution_controls or {})
    start=env.reset(2026110450,episode_id='review_fixture',execution_uniform_overrides=controls,**fixtures)
    return env,start
def finish_score(env,start,steps):
    public=dict(run_status='PASS',episode_id='review_fixture',start=start,actions=steps,end=env.finish(),external_events=env.external_events())
    private=env.private_snapshot();score=score_episode(public,private)
    reviewed=score_review_episode(public,env.candidate_review_audit(),geometry=env.geometry,geometry_audits=private['review_geometry_audits'])
    assert score['status']=='PASS' and reviewed['status']=='PASS'
    return public,reviewed
def public_review(env,state):
    rows=[r for r in env.public_review_opportunities(state) if r['opportunity']['template_all_qualified']]
    assert rows,'fixture requires a publicly qualified finite template'
    return min(rows,key=lambda r:(env.geometry.nominal_action_costs(r['opportunity']['action_id'],state['agent']['node_id'])['total'],r['opportunity']['action_id']))

def test_original_severe_sequence_keeps_reports_posteriors_and_costs(g):
    new=MixedEnv(config=MixedConfig(1200.,4),geometry=g,world_config=MixedWorldConfig())
    old=OldEnv(config=OldConfig(1200.,4),geometry=g)
    controls={i:{'acquisition':.999} for i in range(1,5)}
    a=new.reset(2026110450,episode_id='compatibility',execution_uniform_overrides=controls)
    b=old.reset(2026110450,episode_id='compatibility',execution_uniform_overrides=controls)
    for cid in ('P2_C1','P2_C2','P2_C1','P2_C2'):
        action=aid_for(g,'severe:'+cid);a=new.step({'action_id':action});b=old.step({'action_id':action})
        assert a['reports']==b['reports']
        assert a['execution']['cost_s']==b['execution']['cost_s']
        for c in ('P2_C1','P2_C2'):assert a['snapshot']['components'][c]['posterior']==b['snapshot']['components'][c]['posterior']

def test_new_true_review_is_bound_to_preexisting_public_track_and_new_capture(g):
    aid=aid_for(g,'inventory:P2_C1');uv=g.patches[g.actions[aid]['qualified_patch_ids'][0]]['uv_m']
    fixture=dict(truth_id='private_fixed_instance',category='crack',uv_m=uv,attributes=dict(length_m=.2,width_m=.001))
    controls={i:dict(uniform={'detection':{'private_fixed_instance':0.},'classification':{'private_fixed_instance':0.},'false_positive':.999},
        normal={'position':{'private_fixed_instance':[0.,0.]},'attributes':{'private_fixed_instance':{'length_m':0.,'width_m':0.}}}) for i in (1,2)}
    env,start=make(g,inventory_overrides={'P2_C1':[fixture],'P2_C2':[]},
        fixed_bias_overrides={'inventory_position':[0.,0.],'inventory_attributes':{'length_m':0.,'width_m':0.,'area_m2':0.}},observation_overrides=controls)
    a=env.step({'action_id':aid});choice=public_review(env,a['snapshot'])
    b=env.step({'action_id':choice['opportunity']['action_id'],'review_target_track_id':choice['target_track_id']})
    assert b['review_receipt']['outcome']=='support'
    assert b['request_intent']['pre_snapshot_id']==a['snapshot']['snapshot_id']
    assert a['observations'][0]['capture_root']!=b['observations'][0]['capture_root']
    assert env.review_state.consume(b['request_intent']['intent_id'],b,b['snapshot'])['status']=='duplicate'
    finish_score(env,start,[a,b])

def test_transient_false_clue_gets_counterevidence_without_deleting_base_track(g):
    aid=aid_for(g,'inventory:P2_C1')
    env,start=make(g,inventory_overrides={'P2_C1':[],'P2_C2':[]},fixed_bias_overrides={'inventory_position':[0.,0.]},
        observation_overrides={1:{'uniform':{'false_positive':0.},'normal':{'position':{'__false__':[0.,0.]}}},2:{'uniform':{'false_positive':.999}}})
    a=env.step({'action_id':aid});choice=public_review(env,a['snapshot'])
    b=env.step({'action_id':choice['opportunity']['action_id'],'review_target_track_id':choice['target_track_id']})
    assert b['review_receipt']['outcome']=='refutation'
    assert len(b['snapshot']['typed_state']['tasks']['inventory:P2_C1']['tracks'])==1
    assert not b['snapshot']['task_status']['full_task_complete']
    finish_score(env,start,[a,b])

def test_failed_review_attempt_keeps_unknown_and_one_paid_execution(g):
    aid=aid_for(g,'inventory:P2_C1')
    env,start=make(g,execution_controls={2:{'acquisition':0.}},inventory_overrides={'P2_C1':[],'P2_C2':[]},fixed_bias_overrides={'inventory_position':[0.,0.]},
        observation_overrides={1:{'uniform':{'false_positive':0.},'normal':{'position':{'__false__':[0.,0.]}}}})
    a=env.step({'action_id':aid});choice=public_review(env,a['snapshot'])
    b=env.step({'action_id':choice['opportunity']['action_id'],'review_target_track_id':choice['target_track_id']})
    assert b['review_receipt']['outcome']=='unknown' and b['review_receipt']['actual_attempt_added']
    assert b['review_observability']['status']=='unavailable' and not b['observations']
    assert b['execution']['cost_s']['acquisition']==2. and b['execution']['cost_s']['processing']==0.
    finish_score(env,start,[a,b])

def test_private_target_or_nonexistent_track_cannot_trigger_execution(g):
    env,_=make(g);aid=aid_for(g,'inventory:P2_C1')
    with pytest.raises(ValueError):env.step({'action_id':aid,'review_target_track_id':'unseen_private_target'})
    assert env.snapshot()['execution']['requests_used']==0
