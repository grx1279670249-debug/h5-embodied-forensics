"""Sequential gates and a two-core, receipt-based study budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys

from io19 import SPEC, OUT, PKG, ROOT, OLD, check, load, save, fhash

RECEIPTS=PKG/"receipts"
AUXILIARY=420
FINISH_RESERVE=400


def spent():
    total=0.
    for f in RECEIPTS.glob("*.json"):
        receipt=load(f)
        total+=receipt["cpu_s"]+receipt["wrapper_cpu_s"]
    return total


def launch(label, command, cap):
    RECEIPTS.mkdir(exist_ok=True)
    receipt=RECEIPTS/(label+".json")
    if receipt.exists():
        previous=load(receipt)
        check(previous["status"]=="PASS","retained failed attempt "+label)
        return previous
    shell=[sys.executable,"-B",str(OLD/"scripts/bounded_job.py"),"--receipt",str(receipt),
           "--cpu",str(int(cap)),"--memory-gib","8","--label",label,"--",sys.executable,"-B",*map(str,command)]
    result=subprocess.run(shell,stdout=subprocess.DEVNULL)
    check(receipt.is_file(),"worker did not produce a receipt "+label)
    record=load(receipt)
    if result.returncode or record["status"]!="PASS":
        raise RuntimeError(label+" failed\n"+Path(record["log"]).read_text()[-1600:])
    print(label,"PASS",round(record["cpu_s"],2),"CPU s",flush=True)
    return record


def run(stage):
    os.chdir(PKG)
    conf=load(SPEC);cap=conf["cpu_limit_s"]
    available=sorted(os.sched_getaffinity(0))[:conf["max_cores"]]
    os.sched_setaffinity(0,available)
    os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    for file,expected in load(PKG/"registered_sources.json").items():
        check(fhash(ROOT/file)==expected,"registered science source differs "+file)
    if stage=="pilot":
        check(spent()+200+820+AUXILIARY<=cap,"pilot cap")
        launch("preflight_01",["scripts/preflight.py"],200)
        launch("policy_checks",["scripts/check_policy.py"],90)
        launch("pilot_W01_01",["scripts/run_worlds.py","W01"],820)
        return
    if stage=="audit-pilot":
        check(spent()+900+AUXILIARY<=cap,"authorization for audit probe")
        launch("audit_pilot_W01",["scripts/audit_worlds.py","W01"],900)
        return
    if stage=="matrix":
        sim=load(RECEIPTS/"pilot_W01_01.json");aud=load(RECEIPTS/"audit_pilot_W01.json")
        check(sim["status"]==aud["status"]=="PASS","completed pilot and independent audit required")
        worlds=conf["worlds"][1:]
        remaining=len(worlds)
        projection=spent()+1.4*remaining*(sim["cpu_s"]+aud["cpu_s"])+AUXILIARY+FINISH_RESERVE
        gate=dict(status="PASS" if projection<=cap else "BUDGET_REVIEW",probe="W01",groups=16,
                  pilot_simulation_cpu_s=sim["cpu_s"],pilot_audit_cpu_s=aud["cpu_s"],
                  projection_cpu_s=projection,cap_s=cap,margin=1.4,remaining_worlds=remaining,
                  stable_source_sha256=fhash(PKG/"registered_sources.json"),utc=datetime.now(timezone.utc).isoformat())
        save(OUT/"budget_gate.json",gate);print(gate,flush=True)
        check(projection<=cap,"projected resource use above user-approved scope")
        for name,script,estimate,next_stage_reserve in [
            ("simulate","run_worlds.py",sim["cpu_s"],1.4*remaining*aud["cpu_s"]),
            ("audit","audit_worlds.py",aud["cpu_s"],0.)
        ]:
            groups=[worlds[:6],worlds[6:]]
            free=cap-spent()-AUXILIARY-FINISH_RESERVE-next_stage_reserve
            check(free>0,"CPU reservation exhausted")
            limits=[min(int(free*len(part)/remaining),max(120,math.ceil(2.2*estimate*len(part)+40))) for part in groups]
            check(min(limits)>0 and spent()+sum(limits)+AUXILIARY+FINISH_RESERVE<=cap,"wave exceeds global hard cap")
            with ThreadPoolExecutor(max_workers=2) as pool:
                fs=[pool.submit(launch,name+"_"+part[0]+"_"+part[-1],["scripts/"+script,*part],lim)
                    for part,lim in zip(groups,limits)]
                for f in fs:f.result()
        return
    if stage=="finish":
        check(spent()+FINISH_RESERVE+AUXILIARY<=cap,"closeout cap")
        launch("summarize",["scripts/summarize.py"],FINISH_RESERVE)
        return
    raise ValueError(stage)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","audit-pilot","matrix","finish"))
    with (PKG/"execution.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(parser.parse_args().stage)
