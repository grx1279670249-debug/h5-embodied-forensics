"""Budgeted replay controller. Run two long public histories before dispatching the remaining 46."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import math
import os
import platform
import subprocess
import sys
import time
from common import ARCHIVE, OUTPUT, PACKAGE, WORKFLOW, file_hash, history_rows, read, require, save, source_file

PYTHON=sys.executable
RECEIPTS=PACKAGE/"receipts"
CAP=28800
# Includes local preparation, transfer/packaging and unmetered control overhead.
AUX_RESERVE=900
# Keep processing/independent verification resources available during replay.
AFTER_RESERVE=2700

def charges():
    return sum(float(r.get("cpu_s",0))+float(r.get("wrapper_cpu_s",0))
               for p in RECEIPTS.glob("*.json") for r in [read(p)])

def job(label, cmd, cap, memory=6):
    attempts=sorted(RECEIPTS.glob(label+"-*.json"))
    if attempts:
        last=read(attempts[-1])
        if last["status"]=="PASS":
            return last
    ix=len(attempts)+1
    receipt=RECEIPTS/(label+f"-{ix:03d}.json")
    runner=ARCHIVE/"scripts/bounded_job.py"
    proc=subprocess.run([PYTHON,"-B",str(runner),"--receipt",str(receipt),"--cpu",str(cap),
                         "--memory-gib",str(memory),"--label",label,"--",PYTHON,"-B",*map(str,cmd)],
                        stdout=subprocess.DEVNULL)
    require(receipt.is_file(),"no bounded receipt for "+label)
    record=read(receipt)
    if proc.returncode or record["status"]!="PASS":
        raise RuntimeError(label+" failed. "+Path(record["log"]).read_text()[-1600:])
    return record

def inventory():
    import numpy, scipy, mpmath
    require((numpy.__version__,scipy.__version__,mpmath.__version__)==("2.5.3","1.18.1","1.3.0"),"library environment")
    require(0<len(os.sched_getaffinity(0))<=4,"four-CPU affinity limit")
    manifest=read(PACKAGE/"inputs/sources.json.gz")
    for name,h in {**manifest["archive_files"],**manifest["frozen_sources"]}.items():
        require(file_hash(ARCHIVE/name)==h,"changed previous source "+name)
    for filename,key in [("quality_reference.json","quality_reference_sha256"),("controlled_reference.md","controlled_reference_sha256"),("approved_scope.md","approval_sha256")]:
        require(file_hash(PACKAGE/"inputs"/filename)==manifest[key],"changed approval or reference "+filename)
    sizes=[]
    for row in history_rows():
        eid=row["episode_id"];loc=WORKFLOW/row["public_history_directory"]
        end=source_file(loc/"end.json.gz",manifest["episodes"][eid]["end.json.gz"])
        reports=end["snapshot"]["components"]["P2_C1"]["reports"]
        sizes.append(dict(eid=eid,policy=row["policy"],budget=row["budget_s"],actions=end["actions"],
                          reports=len(reports),captures=len({r["capture_root"] for r in reports})))
    probes={p:max((s for s in sizes if s["policy"]==p),key=lambda s:(s["actions"],s["reports"],s["eid"]))["eid"] for p in "AB"}
    require(len(sizes)==48 and sum(s["captures"] for s in sizes)==3218 and sum(s["reports"] for s in sizes)==3864,"public input census")
    save(OUTPUT/"selection.json",dict(status="PASS",rows=sizes,probes=probes,affinity=sorted(os.sched_getaffinity(0)),
         python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,mpmath=mpmath.__version__,
         frozen_source_files=len(manifest["frozen_sources"]),input_manifest=file_hash(PACKAGE/"inputs/sources.json.gz"),
         replay_code=file_hash(PACKAGE/"scripts/replay.py")))

def main():
    RECEIPTS.mkdir(exist_ok=True);OUTPUT.mkdir(exist_ok=True)
    code_version=file_hash(PACKAGE/"scripts/replay.py")[:12]
    current=OUTPUT/"selection.json"
    if current.exists():
        old=read(current)
        save(OUTPUT/("selection-"+old["replay_code"][:12]+".json"),old)
    job("03_inventory_"+code_version,[__file__,"inventory"],400)
    sel=read(OUTPUT/"selection.json")
    require(sel["replay_code"]==file_hash(PACKAGE/"scripts/replay.py"),"replay source changed since selection")
    sizes={s["eid"]:s for s in sel["rows"]}
    def worker(eid,cap):
        return job(eid+"_"+code_version,[PACKAGE/"scripts/replay.py",eid],cap)
    with ThreadPoolExecutor(max_workers=4) as pool:
        probes=sel["probes"]
        require(charges()+2*1500+AFTER_RESERVE+AUX_RESERVE<CAP,"insufficient probe budget")
        # Submit both before waiting to allow concurrent independent probes.
        running={p:pool.submit(worker,eid,1500) for p,eid in probes.items()}
        measured={p:f.result()["cpu_s"] for p,f in running.items()}
        remaining=[s for s in sizes.values() if s["eid"] not in probes.values()]
        def estimate(s):
            ref=sizes[probes[s["policy"]]]
            return measured[s["policy"]]*max(s[k]/max(ref[k],1) for k in ("actions","reports","captures"))
        forecast=sum(estimate(s) for s in remaining)*1.4+charges()+AFTER_RESERVE+AUX_RESERVE
        gate=dict(status="PASS" if forecast<=CAP else "BUDGET_REVIEW",probe_cpu_s=measured,probes=probes,conservative_projection_s=forecast,
                  cap_s=CAP,postprocessing_reserve_s=AFTER_RESERVE,auxiliary_reserve_s=AUX_RESERVE,
                  decision_utc=datetime.now(timezone.utc).isoformat(),remaining=len(remaining))
        save(OUTPUT/"budget_gate.json",gate); print("probe gate",gate,flush=True)
        require(forecast<=CAP,"projected eight-CPU-hour cap exceeded")
        for pos in range(0,len(remaining),4):
            batch=remaining[pos:pos+4]
            limits=[max(100,math.ceil(2*estimate(s)+45)) for s in batch]
            require(charges()+sum(limits)+AFTER_RESERVE+AUX_RESERVE<=CAP,"protected budget exhausted before next wave")
            futures=[pool.submit(worker,s["eid"],cap) for s,cap in zip(batch,limits)]
            for f in futures:
                f.result()
        for eid in sizes:
            require((OUTPUT/"episodes"/(eid+".json.gz")).is_file(),eid+" missing")
        save(OUTPUT/"matrix_receipt.json",dict(status="PASS",episodes=len(sizes),measured_receipt_cpu_s=charges(),
             receipt_check="PASS",replay_code=sel["replay_code"],cpu_cap_s=CAP,finished_utc=datetime.now(timezone.utc).isoformat()))

if __name__=="__main__":
    if sys.argv[1:]==["inventory"]:
        inventory()
    else:
        import fcntl
        with (PACKAGE/"matrix.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            main()
