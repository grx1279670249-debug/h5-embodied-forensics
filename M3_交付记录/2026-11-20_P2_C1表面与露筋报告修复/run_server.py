"""Serial, single-core CPU-budgeted execution on the versioned AutoDL copy."""
import fcntl
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
REMOTE_ALLOCATION_S=5400


def cpu():
    return sum(x.ru_utime+x.ru_stime for x in (resource.getrusage(resource.RUSAGE_SELF),resource.getrusage(resource.RUSAGE_CHILDREN)))


def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def main():
    lock=(HERE/".run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=HERE/"execution.json"
    if receipt.exists():
        raise FileExistsError("previous execution exists; preserve this attempt")
    inputs=json.loads((HERE/"frozen_files.json").read_text())
    for name,(size,want) in inputs.items():
        path=HERE/name
        if path.stat().st_size!=size or hashlib.sha256(path.read_bytes()).hexdigest()!=want:
            raise ValueError("frozen source mismatch: "+name)
    original=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{original[0]})
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "NUMEXPR_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1","PYTHONPATH":str(HERE/"source/code")}
    initial=cpu(); t0=time.monotonic()
    import numpy, scipy
    rec=dict(status="RUNNING",python=sys.version.split()[0],numpy=numpy.__version__,scipy=scipy.__version__,
             platform=platform.platform(),utc_start=datetime.now(timezone.utc).isoformat(),original_affinity_count=len(original),
             execution_core=original[0],max_concurrent_workers=1,remote_cpu_allocation_s=REMOTE_ALLOCATION_S,stages=[])
    write(receipt,rec)
    try:
        tests=["-m","unittest","forensics.tests.test_surface_reports","forensics.tests.test_view_modalities",
               "forensics.tests.test_h5_ultrasound_quotas"]
        for stage in ("legacy_and_new_tests","prepare","fixtures","predict","score","integration"):
            cost=cpu(); begin=time.monotonic()
            seconds=int(REMOTE_ALLOCATION_S-(cost-initial)-2)
            if seconds<=0:raise RuntimeError("remote allowance exhausted")
            def limit():
                resource.setrlimit(resource.RLIMIT_CPU,(seconds,seconds))
            cmd=tests if stage=="legacy_and_new_tests" else [str(HERE/"experiment.py"),stage]
            proc=subprocess.run([sys.executable,*cmd],env=env,cwd=HERE,capture_output=True,text=True,preexec_fn=limit)
            rec["stages"].append(dict(stage=stage,exit=proc.returncode,cpu_s=cpu()-cost,wall_s=time.monotonic()-begin,
                                      stdout=proc.stdout,stderr=proc.stderr))
            write(receipt,rec)
            print(stage,proc.returncode,round(cpu()-cost,3),flush=True)
            if proc.returncode:raise RuntimeError(proc.stderr[-2500:])
        rec["status"]="PASS"
    except BaseException as err:
        rec.update(status="FAIL",error=str(err))
        raise
    finally:
        rec.update(utc_end=datetime.now(timezone.utc).isoformat(),cpu_s=cpu()-initial,wall_s=time.monotonic()-t0)
        write(receipt,rec)
    files=[p for p in sorted(HERE.rglob("*")) if p.is_file() and p.name not in {".run.lock","server_manifest.json"}
           and "__pycache__" not in p.parts]
    write(HERE/"server_manifest.json",{"status":"PASS","files":{p.relative_to(HERE).as_posix():
          [p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()] for p in files}})


if __name__=="__main__":
    main()
