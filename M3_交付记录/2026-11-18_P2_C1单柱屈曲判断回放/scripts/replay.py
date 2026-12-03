"""Read public actions in time order. No truth files are opened by a replay worker."""
import argparse
import math
from collections import Counter
from common import COMP, METHODS, OUTPUT, PACKAGE, WORKFLOW, history_rows, read, require, save, source_file
from forensics.inference.h5_component_core import digest as payload_digest
from forensics.inference.h5_fixed_history_baselines import infer

TOLERANCE=1e-9

def vector(posterior, patches):
    require(posterior["status"]=="ok",str(posterior.get("diagnostics",{}))[:350])
    values=[posterior["patches"][p]["event"] for p in patches]+[posterior["global"]["any_event"]]
    require(all(math.isfinite(v) and 0<=v<=1 for v in values),"invalid probability")
    return values

def distance(a,b):
    require(len(a)==len(b),"probability dimension")
    return max(abs(x-y) for x,y in zip(a,b))

def unique_unit(r):
    return (r["capture_root"],r["patch_id"],r["source_group"])

def add_reports(known, rows):
    fresh=[]
    for row in rows:
        unit=unique_unit(row)
        other=known.get(unit)
        if other is None:
            known[unit]=row
            fresh.append(row)
        else:
            for k in ("qualification","outcome","quality","modality","source_group","repeat_group"):
                require(other[k]==row[k],"different readings claim the same capture and patch")
    return fresh

def snapshot(view, seen, base, patches, prior, errors):
    projection=view["projection"]
    payload=projection["payload"]
    require(projection["status"]=="ready" and view["current"] and not view["conflicts"],"archived view unavailable")
    require(all(payload[k]==base[k] for k in base if k!="reports"),"prior/model changed during replay")
    require(view["numerical_validation"]["input_sha256"]==payload_digest(payload),"payload hash mismatch")
    check=view["numerical_validation"]["comparison"]
    require(check["status"]=="PASS" and check["max_probability_absolute_difference"]<=TOLERANCE,"original refinement")
    selected=projection["selected"]
    require(len(selected)==len(seen)==len(payload["reports"]),"prefix counts")
    for raw, sel, canonical in zip(seen.values(),selected,payload["reports"]):
        require((sel["global_report_id"],sel["capture_root"],sel["global_patch_id"])==(raw["id"],raw["capture_root"],raw["patch_id"]),"future or mismatched report")
        require(canonical==sel["canonical_report"],"canonical report mapping")
        for field in ("patch_id","outcome","quality","qualification","repeat_group","source_group","modality"):
            require(canonical[field]==raw[field],"public value changed: "+field)
    shared=vector(view["canonical_posterior"],patches)
    independent=vector(infer(payload,"independent"),patches)
    downweighted=vector(infer(payload,"source_mean"),patches)
    refined=vector(infer(payload,"source_mean",refined=True),patches)
    err=distance(shared,independent)
    rwerr=distance(downweighted,refined)
    errors["shared_independent"]=max(errors["shared_independent"],err)
    errors["downweight_refined"]=max(errors["downweight_refined"],rwerr)
    require(max(err,rwerr)<=TOLERANCE,"probability equivalence or convergence failed")
    groups=Counter((r["patch_id"],r["source_group"]) for r in seen.values())
    if not groups or max(groups.values())==1:
        require(distance(independent,downweighted)<=TOLERANCE,"unit-weight equality")
    if not seen:
        require(distance(shared,prior)<=TOLERANCE,"empty history prior equality")
    return dict(zip(METHODS,(prior,independent,downweighted,shared)))

def run(eid, out_dir=None):
    row=next(x for x in history_rows() if x["episode_id"]==eid)
    ep=WORKFLOW/row["public_history_directory"]
    hashes=read(PACKAGE/"inputs/sources.json.gz")["episodes"][eid]
    def src(name):
        return source_file(ep/name,hashes[name])
    src("source_binding.json")
    start=src("start.json.gz")
    views={k:v for k,v in src("numerical.json.gz")["views"].items() if k.startswith(COMP+":")}
    fact=src("facts.json.gz")
    executions=fact["executions"]
    factual_observations={v["id"]:v for v in fact["observations"] if v["task_id"]=="severe:"+COMP}
    factual_acq={v["execution_ref"]:v for v in fact["acquisitions"] if v["task_id"]=="severe:"+COMP}
    del fact
    initial=start["snapshot"]["components"][COMP]["numerical_ref"]
    base=views[initial]["projection"]["payload"]
    patches=sorted(p["id"] for p in base["scope"]["patches"])
    require(len(patches)==144 and not base["reports"],"initial scope")
    require(all(float(base["model"][k])==v for k,v in (("exposure_probability",1),("column_mimic_probability",0),("source_degraded_probability",0))),"reliable observation contract")
    prior=vector(infer(base,"prior"),patches)
    seen={}; used={initial}; errors={"shared_independent":0.,"downweight_refined":0.}
    points=[{"time_s":0.,"step":0,"root":None,"reference":initial,"values":snapshot(views[initial],seen,base,patches,prior,errors)}]
    actions=[];time_s=0.;last_ref=initial
    files=sorted(hashes["steps"])
    require(files==[p.name for p in sorted((ep/"steps").glob("*.delta.json.gz"))] and len(files)==len(executions),"step inventory")
    for i,(name,exec_ref) in enumerate(zip(files,executions),1):
        require(name==f"{i:04d}.delta.json.gz","noncontiguous actions")
        record=source_file(ep/"steps"/name,hashes["steps"][name])
        step=record["step"]; ex=step["execution"]
        observations=step["observations"]
        require(len(observations)<=1 and ex["step_index"]==i and ex["episode_id"]==eid,"step identity")
        frozen_digest=payload_digest(observations[0]) if observations else None
        require(exec_ref==dict(ex,frozen_observation_sha256=frozen_digest),"step content or frozen observation hash")
        now=ex["cumulative_s"]
        require(now>=time_s and math.isclose(now-time_s,ex["elapsed_s"],abs_tol=1e-8),"action clock")
        time_s=now
        component=record["snapshot_delta"].get("d",{}).get("components",{}).get("d",{}).get(COMP,{}).get("d",{})
        ref=component.get("numerical_ref",{}).get("=",last_ref)
        if ex["task_id"]!="severe:"+COMP:
            require(ref==last_ref,"external action supplied a P2_C1 belief")
            continue
        obs=step["observations"]; acq=step["acquisition"]
        require(factual_acq.get(ex["id"])==acq and all(factual_observations.get(o["id"])==o for o in obs),"acquisition or observation source")
        rows=step["reports"]
        require(rows==[r for o in obs for r in o["reports"]],"reports vs observed facts")
        require(all(r["component_id"]==COMP and r["capture_root"]==acq["id"] and r["property_id"]=="buckling_presence" for r in rows),"root or scope")
        fresh=add_reports(seen,rows)
        require(not add_reports(seen,rows),"duplicate delivery altered history")
        if fresh:
            require(ex["acquisition_success"] and ex["processing_completed"] and ref!=last_ref and ref not in used,"actual acquisition to immutable new view")
            vals=snapshot(views[ref],seen,base,patches,prior,errors)
            points.append(dict(step=i,time_s=now,root=acq["id"],reference=ref,values=vals))
            used.add(ref)
        else:
            require(ref==last_ref,"empty observation changed belief")
        last_ref=ref
        actions.append(dict(step=i,time_s=now,elapsed_s=ex["elapsed_s"],execution_id=ex["id"],action_id=ex["action_id"],
                            capture_root=acq.get("id") if acq else None,success=ex["acquisition_success"],
                            processing_completed=ex["processing_completed"],failure=ex["failure_reason"],
                            observations=[o["id"] for o in obs],reports=fresh))
    end=src("end.json.gz")
    terminal=end["snapshot"]["components"][COMP]
    require(terminal["numerical_ref"]==last_ref and len(terminal["reports"])==len(seen),"terminal evidence")
    require([r["id"] for r in terminal["reports"]]==[r["id"] for r in seen.values()],"terminal source order")
    require(end["actions"]==len(files) and math.isclose(time_s,end["simulated_s"],abs_tol=1e-8),"terminal clock")
    require(used==set(views),"unbound numerical views")
    out=out_dir or OUTPUT/"episodes"
    save(out/(eid+".json.gz"),dict(status="PASS",episode_id=eid,policy=row["policy"],budget_s=row["budget_s"],
        scope=COMP,patch_ids=patches,vector_layout="sorted patch probabilities followed by whole-column probability",
        shared_source="original validated main and refined numerical artifact",errors=errors,points=points,actions=actions,
        all_original_steps=len(files),end_time_s=time_s,end_reason=end["end_reason"],terminal_point=len(points)-1,
        terminal_ref=last_ref,actual_captures=len(points)-1,actual_reports=len(seen),truth_files_opened=0))
    print(eid,len(points)-1,len(seen),errors,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("episode_id")
    run(ap.parse_args().episode_id)
