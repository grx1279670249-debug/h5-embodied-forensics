"""Run the three isolated stages and bind their output to this server execution."""
import datetime
import fcntl
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, data):
    target = ROOT / name
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def cpu_seconds():
    return sum(x.ru_utime + x.ru_stime for x in (resource.getrusage(resource.RUSAGE_SELF),
                                                   resource.getrusage(resource.RUSAGE_CHILDREN)))


def main():
    import numpy
    conf = json.loads((ROOT / "settings.json").read_text())
    if sha(ROOT / "执行依据.md") != conf["approved_protocol_sha256"]:
        raise RuntimeError("protocol binding")
    lock = (ROOT / ".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (ROOT / "execution.json").exists():
        raise RuntimeError("An execution already exists in this versioned directory")
    thread_env = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    env = {**os.environ, **thread_env, "PYTHONDONTWRITEBYTECODE": "1"}
    group = Path("/proc/self/cgroup").read_text().strip()
    part = next((line.split(":",2)[2].strip("/") for line in group.splitlines() if line.startswith("0::")), "")
    cg = Path("/sys/fs/cgroup") / part
    bounds = {k:(cg/k).read_text().strip() if (cg/k).exists() else None for k in ("cpu.max","memory.max")}
    receipt = dict(start_utc=now(), status="RUNNING", python=sys.version.split()[0], interpreter=sys.executable,
                   platform=platform.platform(), numpy=numpy.__version__, cgroup=group, cgroup_limits=bounds,
                   affinity_count=len(os.sched_getaffinity(0)), thread_environment=thread_env,
                   free_disk_bytes=shutil.disk_usage(ROOT).free, stages=[])
    write("execution.json", receipt)
    t0, c0 = time.monotonic(), cpu_seconds()
    try:
        for stage in ("prepare", "predict", "score"):
            start, cost = time.monotonic(), cpu_seconds()
            child = subprocess.run([sys.executable, str(ROOT / "replay.py"), stage], env=env,
                                   cwd=ROOT, capture_output=True, text=True, timeout=300)
            sec = {"name":stage, "exit_code":child.returncode, "wall_s":time.monotonic()-start,
                   "cpu_s":cpu_seconds()-cost, "stdout":child.stdout, "stderr":child.stderr}
            receipt["stages"].append(sec)
            write("execution.json", receipt)
            if child.returncode:
                raise RuntimeError(f"{stage} exited {child.returncode}")
        receipt["status"] = "PASS"
    except BaseException as exc:
        receipt.update(status="FAIL", error=str(exc))
        raise
    finally:
        receipt.update(end_utc=now(), wall_s=time.monotonic()-t0, cpu_s=cpu_seconds()-c0)
        write("execution.json", receipt)
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name not in {".run.lock", "server_manifest.json"}
                   and "__pycache__" not in p.parts)
    write("server_manifest.json", {"status":"PASS", "files":{
        p.relative_to(ROOT).as_posix(): [p.stat().st_size,sha(p)] for p in files}})
    print("PASS", len(files), "files", round(receipt["cpu_s"], 3), "CPU seconds")


if __name__ == "__main__":
    main()
