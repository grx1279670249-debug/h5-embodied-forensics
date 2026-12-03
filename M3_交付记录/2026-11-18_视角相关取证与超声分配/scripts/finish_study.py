"""Independently audit all paired episodes and bind the completed development package."""
import fcntl
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from io_study import CAT,ROUTE,CONF,OLD,OUT,PKG,PREP,ROOT,load,save,check,fhash,digest
from dispatch import run,total

def finish():
    c=load(CONF);cap=c["cpu_cap_s"];reserve=650
    check(load(OUT/"matrix_status.json")["status"]=="PASS","missing matrix")
    oldprobe=load(PKG/"receipts/audit_W01_01.json");check(oldprobe["status"]=="PASS","missing full audit probe")
    worlds=load(PREP/"receipt.json")["worlds"]
    parts=[worlds[1:7],worlds[7:]];caps=[max(360,round(oldprobe["cpu_s"]*len(g)*3)+100) for g in parts]
    check(total()+sum(caps)+reserve+420<cap,"postprocessing hard budget")
    with ThreadPoolExecutor(max_workers=2) as pool:
        work=[pool.submit(run,"audit_tail_"+str(i),"evaluate.py",g,lim) for i,(g,lim) in enumerate(zip(parts,caps))]
        for f in work:f.result()
    run("conditional_modality_sensitivity","sensitivity.py",[],60)
    run("all_matched_results","aggregate.py",[],360)
    run("ground_truth_attribution","attribution.py",[],400)
    # Record the whole archive inventory, and require byte identity for every legacy module used.
    import prepare,prepare_views,single_column,matrix,evaluate,attribution
    working=ROOT/"code/forensics"
    used={str(Path(m.__file__).resolve().relative_to(working)) for m in tuple(sys.modules.values())
          if getattr(m,"__file__",None) and Path(m.__file__).resolve().is_relative_to(working)}
    oldfiles=OLD/"freeze_execution_v1/project/code/forensics"
    legacy={};unused_differences=[]
    for path in oldfiles.rglob("*.py"):
        rel=path.relative_to(oldfiles);new=ROOT/"code/forensics"/rel
        equal=new.is_file() and fhash(path)==fhash(new)
        if not equal:
            check(str(rel) not in used,"runtime legacy source drift "+str(rel))
            unused_differences.append(dict(path=str(rel),live_exists=new.is_file(),archived_sha256=fhash(path)))
        else:legacy[str(rel)]=fhash(new)
    source_paths=["code/forensics/inference/h5_view_evidence.py","code/forensics/policies/h5_view_allocation.py",
        "code/forensics/sim/h5_view_inspection.py","code/forensics/sim/h5_view_opportunities.py",
        "code/forensics/scripts/h5_calibrate_repeat_views.py","code/forensics/tests/test_view_modalities.py",
        "任务协议/视角相关视觉与选择性超声_开发试验_v0.1.md"]
    for name in source_paths:
        target=PKG/"frozen_source"/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    new_sources={n.removeprefix("code/forensics/") for n in source_paths if n.startswith("code/forensics/")}
    check((used-new_sources)<=set(legacy),"unbound runtime dependency")
    save(OUT/"legacy_source_binding.json",dict(status="PASS",frozen_files=legacy,runtime_legacy=sorted(used-new_sources),
         unused_archive_differences=unused_differences,catalogue_sha256=fhash(CAT),route_sha256=fhash(ROUTE)))
    measured=total();check(measured+reserve<=cap,"CPU cap")
    jobs=[load(x) for x in sorted((PKG/"receipts").glob("*.json"))]
    save(OUT/"resource_accounting.json",dict(status="PASS",measured_cpu_s=measured,auxiliary_allowance_s=reserve,conservative_cpu_s=measured+reserve,
        internal_cap_s=cap,max_cores=2,gpu_used=False,failed_scientific_or_preparation_jobs=[dict(label=j["label"],cpu_s=j["cpu_s"]) for j in jobs if j["status"]!="PASS"],
        earlier_probe_retained=True,real_measurements=0,finished_utc=datetime.now(timezone.utc).isoformat()))
    hashes={}
    for f in sorted(PKG.rglob("*")):
        if f.is_file() and f.name not in ("delivery_manifest.json","run.lock","finish.lock") and "__pycache__" not in f.parts and ".tmp" not in f.name:
            hashes[str(f.relative_to(PKG))]=[f.stat().st_size,fhash(f)]
    save(PKG/"delivery_manifest.json",dict(status="PASS",files=hashes,bytes=sum(v[0] for v in hashes.values()),count=len(hashes)))
    print("PASS",len(hashes),measured+reserve,flush=True)
if __name__=="__main__":
    with (PKG/"finish.lock").open("a") as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);finish()
