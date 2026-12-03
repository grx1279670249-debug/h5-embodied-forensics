"""Prepare a blinded, action-indexed observation service and separate private overlays."""
import math
import random
from collections import Counter
from io_study import CAT,CONF,ROUTE,OLD,PKG,PREP,ROOT,load,save,check,digest,fhash
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.sim.h5_column_prior_world import ColumnPriorWorld
from forensics.sim.h5_bridge_world import MixedWorldConfig
from forensics.sim.bridge_damage import rng_for

def compact_observation(o):
    if o is None:return None
    return dict(coverage=[r["patch_id"] for r in o["coverage"] if r["status"]=="observed"],
                detections=[{k:d[k] for k in ("id","surface_id","uv_m","category","attributes")} for d in o["detections"]],
                measures={p:v["value"] for p,v in o["measurements"].items() if v["status"]=="estimated"})

def overlay(seed,pid,b,conf):
    def coin(key):return rng_for(seed,"view-modalities.v1",pid,key).random()
    expose=coin("exposure")<conf["exposure"]
    u=coin("lip"); lp=conf["lip_probability"]
    lip=0 if u>=lp else (1 if u<lp/2 else 2)
    v=coin("mimic");m=conf["mimic"]
    mimic=0 if v>=m else (2 if v<m*conf["mimic_global_fraction"] else 1)
    internal=coin("internal")<(conf["internal_if_buckled"] if b else conf["internal_if_not_buckled"])
    return [int(b),int(expose),lip,mimic,int(internal),int(coin("contact")>=conf["contact_failure"])]

def main():
    conf=load(CONF); bind=load(PKG/"source_bindings.json"); workflow=OLD/"workflow_v1"
    for p,h in [(CAT,bind["catalogue"]),(ROUTE,bind["route"]),(CONF,bind["protocol"]),(OLD/"proposal.json",bind["previous_spec"])]:
        check(fhash(p)==h,"source changed "+str(p))
    registration=load(workflow/"registered_matrix.json")["runs"]
    source=load(OLD/"proposal.json")
    geo=WholeBridgeGeometry(WholeBridgeGeometryConfig(**source["base_geometry_config"]))
    check(geo.public_catalog()["catalog_sha256"]==load(CAT)["catalog_sha256"],"original numeric geometry mismatch")
    route=[v["action_id"] for v in load(ROUTE)["steps"]]
    inputs=[]; receipts=[]
    for r in registration:
        if r["policy"]!="B" or r["budget_s"]!=12663:continue
        seed=r["seed"];eid=r["episode_id"];ep=workflow/"main/episodes"/eid
        for name,h in bind["epochs"][eid].items():check(fhash(ep/name)==h,"changed original "+name)
        facts=load(ep/"facts.json.gz"); priv=load(ep/"initial_private.json.gz")
        start=load(ep/"start.json.gz")["task"]
        check([e["action_id"] for e in facts["executions"]]==route,"unbound replay sequence")
        obs_by_ex={o["execution_id"]:o for o in facts["observations"]}
        world=ColumnPriorWorld(geo,seed,condition=r["private_condition"],config=MixedWorldConfig(**source["base_world_config"]))
        reconstructed=world.private_snapshot()
        for k in ("inventory","bearings","fixed_bias"):
            check(reconstructed[k]==priv["mixed_world"][k],"frozen independent nonsevere truth mismatch "+k)
        envtable={};retries=0
        for slot,ex in enumerate(facts["executions"],1):
            aid=ex["action_id"];oldobs=obs_by_ex.get(ex["id"])
            item=dict(success=ex["acquisition_success"],source_capture=ex["id"]+":capture",source_sha=ex["frozen_observation_sha256"])
            if ex["task_kind"]!="severe":
                item["observation"]=compact_observation(oldobs)
                if not ex["acquisition_success"]:
                    retry_slot=20000+slot;root=eid+":new-retry:"+str(slot)
                    success=rng_for(seed,"view-modalities.v1-retry",aid).random()>=conf["failure"]
                    fresh=world.observe(aid,root,slot_index=retry_slot) if success else None
                    item["retry"]=dict(success=success,observation=compact_observation(fresh),source_capture=root,source_sha=digest(fresh) if fresh else None)
                    retries+=1
            envtable[aid]=item
        cells={};prior={}
        for cid,original in sorted(priv["worlds"].items()):
            pub=start["severe_priors"][cid]["prior"]; weight=float(pub["mixture_weight"])
            ar=geo.tasks["severe:"+cid]["patches"];total=math.fsum(x["area_m2"] for x in ar.values())
            for pid,c in original["cells"].items():
                a=ar[pid]["area_m2"]/total
                prior[pid]=weight*float(pub["structural_probabilities"][pid])+(1-weight)*a/(1+a)
                cells[pid]=overlay(seed,pid,c["b"],conf)
        if not inputs:save(PREP/"public_prior.json",prior)
        else:check(prior==load(PREP/"public_prior.json"),"public task prior differs by world")
        # Registration ID is neutral: only the execution service/evaluator receives true labels.
        wid=f"W{len(inputs)+1:02d}";inputs.append(wid)
        save(PREP/"private"/(wid+".json.gz"),dict(cells=cells,environment_seed=seed,source_episode=eid,
                                                    truth_digest=digest(cells),inventory_scope="same paired base damage"))
        save(PREP/"observations"/(wid+".json.gz"),envtable)
        receipts.append(dict(world=wid,source=eid,rows=len(envtable),prebound_retries=retries,truth_sha=digest(cells),tape_sha=digest(envtable)))
    check(len(inputs)==len(conf["world_seeds"])==12 and set(bind["epochs"])=={x["source"] for x in receipts},"paired inventory")
    save(PREP/"receipt.json",dict(status="PASS",worlds=inputs,receipts=receipts,
        source_bindings=fhash(PKG/"source_bindings.json"),public_prior_sha=fhash(PREP/"public_prior.json")))
if __name__=="__main__":main()
