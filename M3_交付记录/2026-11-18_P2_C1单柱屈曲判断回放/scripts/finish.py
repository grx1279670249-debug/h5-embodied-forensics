"""Score and independently verify the completed matrix, then bind the returned artifacts."""
from datetime import datetime, timezone
import os
import sys
from common import OUTPUT, PACKAGE, file_hash, read, require, save
from dispatch import AUX_RESERVE, CAP, RECEIPTS, charges, job

def main():
    matrix=read(OUTPUT/"matrix_receipt.json")
    sel=read(OUTPUT/"selection.json")
    require(matrix["status"]=="PASS" and matrix["replay_code"]==sel["replay_code"]==file_hash(PACKAGE/"scripts/replay.py"),"replay/source binding")
    require(len(os.sched_getaffinity(0))<=4,"CPU affinity")
    for name,limit in [("score",800),("independent_audit",1600),("acquisition_funnel",400)]:
        require(charges()+AUX_RESERVE+limit<CAP,"insufficient postprocessing budget")
        source=PACKAGE/"scripts"/(name+".py")
        job("final_"+name+"_"+file_hash(source)[:12],[source],limit,memory=8)
    verified=read(OUTPUT/"independent_audit.json")
    require(verified["status"]=="PASS" and read(OUTPUT/"quality_verification.json")["status"]=="PASS","verification status")
    readings=[read(f) for f in sorted(RECEIPTS.glob("*.json"))]
    measured=charges()
    require(measured+AUX_RESERVE<=CAP,"budget")
    save(OUTPUT/"resource_accounting.json",dict(status="PASS",measured_worker_and_wrapper_cpu_s=measured,
         conservative_auxiliary_allowance_s=AUX_RESERVE,conservative_total_cpu_s=measured+AUX_RESERVE,
         approved_cap_s=CAP,max_concurrent_cpu_cores=4,gpu_count=0,new_simulated_episodes=0,
         failed_attempts=[dict(label=r["label"],cpu_s=r["cpu_s"],log=r["log"]) for r in readings if r["status"]!="PASS"],
         recorded_jobs=len(readings),finished_utc=datetime.now(timezone.utc).isoformat()))
    files={}
    for dirname in ("results","receipts","scripts","inputs","tech_history"):
        directory=PACKAGE/dirname
        if not directory.exists():
            continue
        for f in sorted(directory.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.name!="delivery_manifest.json":
                files[str(f.relative_to(PACKAGE))]=dict(sha256=file_hash(f),size=f.stat().st_size)
    save(PACKAGE/"delivery_manifest.json",dict(status="PASS",algorithm="sha256",files=files,count=len(files)))
    print("PASS",len(files),"bound files; CPU seconds with allowance",measured+AUX_RESERVE,flush=True)

if __name__=="__main__":
    main()
