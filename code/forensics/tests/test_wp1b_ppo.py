import json
import sys
import subprocess

import numpy as np
import pytest

from forensics.policies.wp1b_ppo import FEATURE_SCHEMA, PARAMETERS, act, feature_batch, forward, initial_parameters, load_policy, objective
from forensics.scripts import train_wp1b_ppo as trainer
from forensics.sim.wp1b_episode import BRANCHES, Episode, EpisodeFactory


FIXTURE = 202612090100


@pytest.fixture(scope="module")
def factory():
    return EpisodeFactory("agent")


def eligible(factory):
    for seed in range(FIXTURE,FIXTURE+100):
        e = factory.training_episode(seed)
        if e is not None:
            return seed, e
    pytest.fail("fixture stream has no reachable positive episode")


def test_t20_budget_return_and_deterministic_observations(factory):
    seed,e=eligible(factory)
    for event in ("hit","budget_miss"):
        a,b=factory.training_episode(seed), factory.training_episode(seed)
        total=0.
        truth={i for i,key in enumerate(a.ids) if a.world._cells[key]["b"]}
        for step in range(12):
            x,global_obs,mask=a.features()
            repeat=b.features()
            assert all(np.array_equal(one,two) for one,two in zip((x,global_obs,mask),repeat))
            summary=a.belief.features("adaptive")
            for col,key in enumerate(("joint_exposed","patch","spall")):
                assert np.array_equal(x[:,col],summary[key][a.index])
            assert np.array_equal(x[:,3],~mask) and np.array_equal(x[:,4:],factory.geometry)
            assert np.allclose(global_obs[:5],[summary["hypothesis_weights"][k] for k in BRANCHES])
            assert np.allclose(global_obs[5:8],[summary["direction"][k] for k in ("T","B","L")])
            assert tuple(global_obs[-2:])==(12-step,a.elapsed)
            assert int(mask.sum())==120-step
            allowed=np.flatnonzero(mask)
            action = min(truth) if event=="hit" else next(i for i in allowed if i not in truth)
            r,done=a.step_train(action)
            assert (r,done)==b.step_train(action)
            assert a.events[-1] == b.events[-1]
            total+=r
            with pytest.raises(ValueError):
                a.step_train(action)
            if done:
                break
        assert total == (-1. if event=="hit" else -13.)


def test_t21_observed_agent_only_file_access():
    code="""from forensics.scripts import train_wp1b_ppo as t
t.init_factory('agent')
batch,c,f,m,a,reads=t.collect((t.initial_parameters(1),t.BASE,202612090100,1,0,8,t.cursor(7)))
import json
print(json.dumps(reads))
"""
    result=subprocess.run([sys.executable,"-B","-c",code],cwd=trainer.ROOT,check=True,capture_output=True,text=True)
    paths=json.loads(result.stdout.strip().splitlines()[-1])
    assert "code/forensics/configs/progression/p2_agent.json" in paths
    assert all("world" not in p.lower() and "/private/" not in p for p in paths)
    assert all(trainer.sha(trainer.ROOT/p)==value for p,value in paths.items())


def test_t21_seed_sets_are_disjoint():
    intervals=[(trainer.DEV_FIRST,trainer.DEV_FIRST+2000)]
    for base,n in ((202612200002,1000),(202610600000,2),(202612050100,192),(202612100000,1000),
                    (202612200000,2)):
        count=6 if base in (202612200002,202610600000) else 3
        intervals.extend((base+i*10000,base+i*10000+n) for i in range(count))
    intervals.extend((trainer.stream(s,i),trainer.stream(s,i)+trainer.STREAM_WIDTH)
                     for s in trainer.SOURCES for i in range(5))
    intervals.sort()
    assert all(lo2>=hi1 for (_,hi1),(lo2,_) in zip(intervals,intervals[1:]))


def test_t22_checkpoint_policy_and_matched_near_readout(factory,tmp_path):
    seed,_=eligible(factory)
    path=tmp_path/"checkpoint.npz"
    trainer.atomic_npz(path,dict(initial_parameters(54),schema=np.asarray(FEATURE_SCHEMA)))
    policy=load_policy(path)
    raw1=factory.world("agent",seed)
    raw2=factory.world("agent",seed)
    e1,e2=Episode(factory,raw1,"RL"),Episode(factory,raw2,"RL")
    r1=e1.evaluate(policy)
    r2=e2.evaluate(load_policy(path))
    assert json.dumps(r1,sort_keys=True)==json.dumps(r2,sort_keys=True)
    for index,report in e1.events:
        row=factory.actions[index]
        assert report==raw2.observe_near(row["id"],e1.ids[index],row["recipe"]).to_wire()
    assert len(e1.events)==12


def test_t20_masked_actor_critic_and_clipped_policy_gradient():
    rng=np.random.default_rng(18)
    x,g=rng.random((4,8,7)),rng.random((4,10))
    legal=np.ones((4,8),bool)
    legal[0,2]=False
    p={k:v.astype(np.float64) for k,v in initial_parameters(173).items()}
    data=feature_batch(x,g,legal)
    actions=np.array([0,1,2,5])
    probs,_,_=forward(p,data)
    assert probs[0,2]==0 and np.allclose(probs.sum(axis=1),1.)
    order=np.arange(8)[::-1]
    alt,_,_=forward(p,feature_batch(x[:,order],g,legal[:,order]))
    assert np.allclose(probs[:,order],alt)
    logp=np.log(probs[np.arange(4),actions])+np.array([-.4,0,.5,0])
    adv=np.array([1.,-.5,-1.,.8])
    targets=np.array([-2.,-6.,-7.,-2.])
    cfg=dict(trainer.BASE,learning_rate=.001)
    _,grads=objective(p,data,actions,logp,adv,targets,cfg)
    for k in PARAMETERS:
        j=np.unravel_index(np.argmax(np.abs(grads[k])),p[k].shape)
        v=p[k][j]
        p[k][j]=v+1e-5
        hi=objective(p,data,actions,logp,adv,targets,cfg)[0]
        p[k][j]=v-1e-5
        lo=objective(p,data,actions,logp,adv,targets,cfg)[0]
        p[k][j]=v
        assert (hi-lo)/2e-5==pytest.approx(grads[k][j],abs=1e-6)


def test_t20_checkpoint_cursor_and_ppo_restore(factory,tmp_path,monkeypatch):
    monkeypatch.setattr(trainer,"FACTORY",factory)
    monkeypatch.setattr(trainer,"ACCESS",trainer.ConfigAccess("agent"))
    p=initial_parameters(87)
    cfg=dict(trainer.BASE,learning_rate=.0003)
    c=trainer.cursor(48)
    b,c,*_=trainer.collect((p,cfg,FIXTURE,1,0,3,c))
    opt=trainer.Optimizer(p)
    trainer.update(p,opt,b,cfg,np.random.default_rng(12))
    path=tmp_path/"resume.npz"
    trainer.save_progress(path,p,opt,dict(registration={"test":True},cursors=[c]))
    q,restore,state=trainer.restore(path,{"test":True})
    assert restore.t==opt.t and all(np.array_equal(q[k],p[k]) for k in p)
    original=trainer.collect((p,cfg,FIXTURE,1,0,8,c))[0]
    resumed=trainer.collect((q,cfg,FIXTURE,1,0,8,state["cursors"][0]))[0]
    assert all(np.array_equal(original[k],resumed[k]) for k in trainer.FIELDS)
