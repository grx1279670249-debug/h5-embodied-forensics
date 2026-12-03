"""Timing-only probe on already-seen seed 2026110702 (R0, 12 requests). No analysis of outcomes."""
import sys,time,json,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'code'))
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy
from forensics.sim.h5_bridge_env import WholeBridgeConfig,WholeBridgeEnv
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_world import MixedWorldConfig
t=time.process_time();g=WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128));tg=time.process_time()-t
env=WholeBridgeEnv(config=WholeBridgeConfig(time_budget_s=18994.,max_actions=40),geometry=g,world_config=MixedWorldConfig(inventory_quality_min=.75))
t=time.process_time();start=env.reset(2026110702,episode_id='timing_probe');tr=time.process_time()-t
sel=CompiledInventoryReviewPolicy(start['task']);snap=start['snapshot'];rows=[]
for i in range(40):
    a=time.process_time();node=snap['agent']['node_id']
    q={aid:None if (c:=g.nominal_action_costs(aid,node)) is None else c['total'] for aid in g.actions}
    b=time.process_time();op=env.public_review_opportunities(snap);c_=time.process_time()
    d=sel.choose(snap,q,snap['review_state'],op);e=time.process_time()
    if d['status']!='chosen':break
    req={'action_id':d['action_id']}
    if d['review_target_track_id'] is not None:req['review_target_track_id']=d['review_target_track_id']
    st=env.step(req);f=time.process_time();snap=st['snapshot']
    rows.append(dict(quotes=b-a,review_ops=c_-b,choose=e-c_,step=f-e,kind=d['task_kind']))
    if st['ended']:break
import statistics as S
print(json.dumps(dict(geometry=tg,reset=tr,n=len(rows),**{k:dict(mean=S.mean(r[k] for r in rows),max=max(r[k] for r in rows)) for k in ('quotes','review_ops','choose','step')},rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
print([ (r['kind'],round(r['step'],2)) for r in rows])
