"""Run registered closed-loop arms on the identical bridge, budgets and fixed damage worlds."""
import argparse
import time
from io_study import CAT,ROUTE,CONF,PREP,OUT,ROOT,PKG,load,save,check,digest,fhash
from forensics.sim.h5_view_opportunities import Access
from forensics.sim.h5_view_inspection import ObservationService,Inspection,public_prior

def cases(conf):
    return [(prior,b,arm,False) for prior in conf["priors"] for b in conf["budgets_s"] for arm in conf["main_arms"]]+[
           (prior,conf["keyframe_budget_s"],arm,True) for prior in conf["priors"] for arm in conf["keyframe_arms"]]

def run(worlds):
    conf=load(CONF);own=load(PREP/"receipt.json");geom=load(PREP/"geometry_receipt.json");single=load(OUT/"single_column.json")
    check(all(x["status"]=="PASS" for x in (own,geom,single)),"single-column or input precondition")
    opts=load(PREP/"view_catalogue.json.gz");check(digest(opts)==geom["catalogue_digest"],"public geometry changed")
    access=Access(load(CAT),load(ROUTE)["steps"],conf,opts); priors={s:public_prior(load(PREP/"public_prior.json"),access,s) for s in conf["priors"]}
    code_digest=digest({path:fhash(ROOT/path) for path in ("code/forensics/sim/h5_view_inspection.py","code/forensics/sim/h5_view_opportunities.py",
                                      "code/forensics/inference/h5_view_evidence.py","code/forensics/policies/h5_view_allocation.py")})
    if len(set(worlds))!=len(worlds):raise ValueError("duplicate work assignment")
    for wid in worlds:
        check(wid in own["worlds"],"unregistered paired world")
        world=load(PREP/"private"/(wid+".json.gz"));tape=load(PREP/"observations"/(wid+".json.gz"))
        binding=next(r for r in own["receipts"] if r["world"]==wid)
        check(digest(world["cells"])==binding["truth_sha"] and digest(tape)==binding["tape_sha"],"world pairing")
        sensor=ObservationService(world,tape,conf);elapsed=time.process_time();n=0
        for prior,budget,arm,frames in cases(conf):
            eid=f"{wid}_{prior}_{budget}_{arm}_{int(frames)}"
            dest=OUT/"runs"/wid/(eid+".json.gz")
            if dest.exists():
                old=load(dest);check(old["code_hash"]==code_digest and old["protocol_sha"]==fhash(CONF),"incompatible cached episode")
                continue
            ep=Inspection(access,sensor,priors[prior],conf,arm,budget,frames)
            summary=ep.run()
            check(len(ep.events)<=conf["slot_limit"] and summary["time_s"]<=budget+1e-7,"time/loop cap")
            save(dest,dict(episode_id=eid,world=wid,prior=prior,budget=budget,arm=arm,frames=frames,
                 world_binding=binding["truth_sha"],protocol_sha=fhash(CONF),code_hash=code_digest,
                 public_prior_digest=digest(priors[prior]),summary=summary,actions=ep.events))
            n+=1
        save(OUT/"world_receipts"/(wid+".json"),dict(status="PASS",world=wid,registered=len(cases(conf)),
             new_runs=n,worker_cpu_s=time.process_time()-elapsed,code_hash=code_digest,truth_binding=binding["truth_sha"]))
        print(wid,n,round(time.process_time()-elapsed,1),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("worlds",nargs="+");run(ap.parse_args().worlds)
