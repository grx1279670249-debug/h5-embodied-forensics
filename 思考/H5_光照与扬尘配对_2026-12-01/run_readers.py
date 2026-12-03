"""Run a complete dust level after all camera and range inputs for it exist."""
import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

from plume import LIGHTS, TRANSMIT

base, light, dest = (Path(p).resolve() for p in sys.argv[1:4])
dust = sys.argv[4]
assert dust in TRANSMIT
probe_hash = "92afae30ab2b87ed1e11a8e9ddb6aa0b78c541a0a72be65773d37cb9dc619fab"
environ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONPATH="/root/autodl-tmp/forensics-dev-venv/lib/python3.12/site-packages:" + str(base.parent.parent/"code"))


def run(method, lev):
    cmd = [sys.executable, str(dest/"read_cell.py"), str(base), str(light), str(dest), method, dust, lev, probe_hash]
    subprocess.run(cmd, env=environ, check=True)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run, "primary", lev) for lev in LIGHTS]
        for job in jobs:
            job.result()
    run("depth_first", "ev_minus4")
