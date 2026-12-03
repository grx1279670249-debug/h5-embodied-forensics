import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    here = Path(__file__).resolve().parent
    grounded = sys.argv[1:] == ["--grounded"]
    if sys.argv[1:] and not grounded:
        raise ValueError("expected no option or --grounded")
    label = "B2" if grounded else "B"
    lock = (here / f".{label}_job.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    binary = "/root/autodl-tmp/forensics-models/qwen25-7b-q4km/python-cu124/llama_cpp/lib"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
               LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:" + binary + ":" + os.environ.get("LD_LIBRARY_PATH",""))
    logfile = here / f"{label}_runtime.log"
    state = dict(started=time.time(), state="RUNNING", pid=os.getpid())
    def save():
        tmp=here/f"{label}_status.tmp"
        tmp.write_text(json.dumps(state,indent=2))
        tmp.replace(here/f"{label}_status.json")
    save()
    with logfile.open("a") as log:
        ret = subprocess.run([sys.executable,"-Bu","run_b2.py" if grounded else "run_b.py"],cwd=here,env=env,stdout=log,stderr=subprocess.STDOUT)
    state.update(state="FINISHED" if ret.returncode==0 else "FAILED", returncode=ret.returncode, ended=time.time())
    save()
    return ret.returncode


if __name__=="__main__":
    raise SystemExit(main())
