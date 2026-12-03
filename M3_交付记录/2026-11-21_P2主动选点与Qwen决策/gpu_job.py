"""One durable job, blocked on preparation's lock, then actual GPU inference and post-run receipts."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from setup_gpu_qwen import CACHE, GPU_PY, CUDA, HERE, save


def main():
    path=HERE/"gpu_job_status.json"
    lock=(HERE/".gpu_job.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(pid=os.getpid(),started=time.time(),backend="CUDA",model="Qwen2.5-7B-Instruct-Q4_K_M")
    def status(value,**kw):
        state.update(status=value,utc=time.time(),**kw);save(path,state)
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "LD_LIBRARY_PATH":str(CUDA/"lib64")+":"+str(GPU_PY/"llama_cpp/lib")+":"+os.environ.get("LD_LIBRARY_PATH","")}
    def call(script):
        subprocess.run([sys.executable,"-Bu",script],cwd=HERE,env=env,check=True)
    try:
        status("WAITING_FOR_CUDA_AND_WEIGHTS")
        # A single blocking lock wait, without any polling while the model files and runtime are prepared.
        gate=(CACHE/".setup.lock").open("a");fcntl.flock(gate,fcntl.LOCK_EX);gate.close()
        receipts=[json.loads(p.read_text()) for p in HERE.glob("gpu_setup_*.json")]
        if not any(r.get("status")=="PASS" for r in receipts):
            status("RESUMING_PREPARATION");call("setup_gpu_qwen.py")
        status("LAUNCHING_GPU_INFERENCE")
        call("brain.py")
        status("WRITING_DELIVERY")
        call("finish_gpu.py")
        summary=json.loads((HERE/"artifacts/qwen/验收.json").read_text())
        status("FINISHED",qualification=summary["qualification"],completed=time.time())
    except BaseException:
        status("FAILED",error=traceback.format_exc());raise


if __name__=="__main__":main()
