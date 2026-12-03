"""Bounded single-core runs with retained attempts and per-stage CPU receipts."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent


def cpu():
    stats=(resource.getrusage(resource.RUSAGE_SELF),resource.getrusage(resource.RUSAGE_CHILDREN))
    return sum(r.ru_utime+r.ru_stime for r in stats)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("site",choices=["local","autodl"]);ap.add_argument("attempt")
    args=ap.parse_args()
    if not args.attempt.isalnum():raise ValueError("simple attempt name required")
    site=HERE/("run_"+args.site);site.mkdir(exist_ok=True)
    lock=(site/".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spent=0.
    for file in site.glob("*/receipt.json"):
        prior=json.loads(file.read_text());spent+=prior["reserved_s"] if prior["status"]=="RUNNING" else prior["cpu_s"]
    remaining=int(2600-spent-3)
    if remaining<1:raise ValueError("site allocation exhausted")
    out=site/args.attempt;out.mkdir()
    aff=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{aff[0]});start=time.monotonic()
    env={**os.environ,"H5_TRUST_OUTPUT":str(out),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "NUMEXPR_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONPATH":str(HERE/"source/code")+os.pathsep+os.environ.get("PYTHONPATH","")}
    rec=dict(status="RUNNING",site=args.site,python=platform.python_version(),core=aff[0],available_affinity=len(aff),
             utc_start=datetime.now(timezone.utc).isoformat(),reserved_s=remaining,cpu_s=0,stages=[])
    for name in ("cpu.max","memory.max"):
        path=Path("/sys/fs/cgroup")/name
        if path.is_file():rec[name]=path.read_text().strip()
    def save():
        rec.update(cpu_s=cpu(),wall_s=time.monotonic()-start)
        p=out/"receipt.tmp";p.write_text(json.dumps(rec,indent=2)+"\n");p.replace(out/"receipt.json")
    save()
    try:
        frozen=json.loads((HERE/"frozen.json").read_text())
        for name,h in frozen.items():
            with (HERE/name).open("rb") as fd:
                if hashlib.file_digest(fd,"sha256").hexdigest()!=h:raise ValueError("staged file differs: "+name)
        rec["frozen_files"]=len(frozen)
        commands={"regression":["-m","unittest","forensics.tests.test_h5_prior_trust","forensics.tests.test_surface_reports",
                      "forensics.tests.test_view_work_order"],"collect":["collect.py"],"predict":["predict.py"],"score":["score.py"]}
        for name,cmd in commands.items():
            before=cpu();available=int(remaining-before-2)
            if available<=0:raise ValueError("CPU allowance exhausted")
            def cap():resource.setrlimit(resource.RLIMIT_CPU,(available,available+1))
            print(name,"started",flush=True)
            res=subprocess.run([sys.executable,"-B",*cmd],env=env,cwd=HERE,capture_output=True,text=True,preexec_fn=cap)
            rec["stages"].append(dict(stage=name,exit=res.returncode,cpu_s=cpu()-before,stdout=res.stdout,stderr=res.stderr))
            save()
            if res.returncode:raise RuntimeError(res.stderr[-2200:])
            print(name,"PASS",round(cpu()-before,2),flush=True)
        rec.update(status="PASS",utc_end=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        rec.update(status="FAIL",error=str(exc));raise
    finally:save()
    checks={}
    for path in sorted(out.rglob("*")):
        if path.is_file():
            with path.open("rb") as f:checks[str(path.relative_to(out))]=hashlib.file_digest(f,"sha256").hexdigest()
    (out/"manifest.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__=="__main__":main()
