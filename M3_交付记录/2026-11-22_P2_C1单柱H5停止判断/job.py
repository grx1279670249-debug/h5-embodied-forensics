"""One background process owns calibration, sealing, and the single untouched evaluation."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent

def main():
    lock=(HERE/".workflow.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(pid=os.getpid(),started=time.time(),completed=[])
    def publish(stage,**extra):
        state.update(stage=stage,updated=time.time(),**extra)
        tmp=HERE/"job_state.tmp"
        tmp.write_text(json.dumps(state,indent=2))
        tmp.replace(HERE/"job_state.json")
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    try:
        for split in ("calibration","holdout"):
            status=HERE/"results"/(split+"_status.json")
            if status.exists() and json.loads(status.read_text())["status"]=="FINISHED":
                state["completed"].append(split)
                continue
            publish(split)
            with (HERE/(split+".log")).open("a") as log:
                subprocess.run([sys.executable,"-Bu","run_study.py",split,"--workers","8"],cwd=HERE,env=env,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            state["completed"].append(split)
        publish("FINISHED")
    except BaseException:
        publish("FAILED",error=traceback.format_exc());raise

if __name__=="__main__":
    main()
