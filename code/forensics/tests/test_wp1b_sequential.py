import json
import numpy as np

from forensics.sim.wp1b_episode import Episode, EpisodeFactory


def test_t18_same_position_same_report_and_deterministic_complete_trace():
    f=EpisodeFactory()
    seed=202612082211
    world=f.world("W2",seed)
    arms=[Episode(f,world,k) for k in ("R0","R1+B+K")]
    for ep in arms:
        ep.step(3)
    assert arms[0].events==arms[1].events
    a=Episode(f,world,"R1+B+K").evaluate()
    b=Episode(f,f.world("W2",seed),"R1+B+K").evaluate()
    assert json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)
    assert len({p for p,_ in a["near"]})==12


def test_t23_greedy_in_learned_policy_slot_keeps_complete_frozen_judgment():
    f=EpisodeFactory()
    world=f.world("W2",202612082212)
    ordinary=Episode(f,world,"R1+B+K").evaluate()
    def greedy(local,glob,valid):
        return int(np.argmax(np.where(valid,local[:,0],-np.inf)))
    override=Episode(f,world,"RL").evaluate(greedy)
    assert json.dumps(ordinary,sort_keys=True,allow_nan=False)==json.dumps(override,sort_keys=True,allow_nan=False)
