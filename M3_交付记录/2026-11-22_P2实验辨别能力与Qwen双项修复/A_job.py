import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent


def record(state, **details):
    tmp = HERE / "A_status.tmp"
    tmp.write_text(json.dumps(dict(state=state, time=time.time(), pid=os.getpid(), **details), indent=2))
    tmp.replace(HERE / "A_status.json")


def worker_limit(cpu, seconds):
    def limit():
        os.sched_setaffinity(0, {cpu})
        resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 1))
    return limit


def main():
    lock = (HERE / ".A_job.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cpus = sorted(os.sched_getaffinity(0))[-2:]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    ended = []
    start = time.time()
    try:
        for split, seconds in (("development", 550), ("holdout", 2900)):
            record("RUNNING", split=split, started=start, cpu_ids=cpus)
            procs = []
            for lane, cpu in enumerate(cpus):
                log = (HERE / f"A_{split}_{lane}.log").open("a")
                process = subprocess.Popen([sys.executable, "-Bu", "run_a.py", split, "--lane", str(lane), "--lanes", str(len(cpus))],
                                           cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, preexec_fn=worker_limit(cpu, seconds))
                procs.append((process, log))
            codes = []
            for p, stream in procs:
                codes.append(p.wait())
                stream.close()
            if any(codes):
                raise RuntimeError(f"{split} lane exit codes {codes}")
            subprocess.run([sys.executable, "-Bu", "run_a.py", split, "--aggregate"], cwd=HERE, env=env, check=True,
                           preexec_fn=worker_limit(cpus[0], 100))
            ended.append(split)
            summary = json.loads((HERE / "results" / split / "summary.json").read_text())
            if split == "development" and not summary["allow_holdout"]:
                break
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        record("FINISHED", completed=ended, child_cpu_s=usage.ru_utime+usage.ru_stime, started=start)
    except BaseException:
        record("FAILED", completed=ended, error=traceback.format_exc(), started=start)
        raise


if __name__ == "__main__":
    main()
