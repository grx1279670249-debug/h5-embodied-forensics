"""After the renderer finishes, replay both dusty conditions and check the matched sensor output."""
import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    base, lighting, root = (Path(s).resolve() for s in sys.argv[1:])
    if not all((root/f).is_file() for f in ("render_manifest.json","range_manifest.json")):
        raise RuntimeError("The camera or range generator has not finished.")
    work = [
        ("read_light.log", "run_readers.py", str(base), str(lighting), str(root), "light"),
        ("read_heavy.log", "run_readers.py", str(base), str(lighting), str(root), "heavy"),
        ("sensor_audit.log", "inspect_sensor.py", str(base), str(lighting), str(root)),
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
               PYTHONPATH="/root/autodl-tmp/forensics-dev-venv/lib/python3.12/site-packages:"+str(base.parent.parent/"code"))

    def execute(job):
        filename, program, *args = job
        with (root/filename).open("w") as log:
            subprocess.run([sys.executable, str(root/program), *args], stdout=log, stderr=subprocess.STDOUT,
                           env=env, check=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(work)) as pool:
        futures=[pool.submit(execute,w) for w in work]
        for f in futures:
            f.result()
    execute(("score.log","score.py",str(base),str(lighting),str(root)))
