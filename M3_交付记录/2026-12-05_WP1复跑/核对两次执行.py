"""Check byte identity of two independent complete executions on the compute host."""
import argparse
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import numpy
import scipy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identical(left, right, filename):
    a, b = sha(left / filename), sha(right / filename)
    if a != b:
        raise ValueError(f"repetitions disagree on {filename}")
    return a


def receipt(pack, left, right):
    if left.resolve() == right.resolve():
        raise ValueError("two separate executions required")
    frozen = datetime.fromisoformat("2026-12-05T22:37:52+08:00")
    protocol = json.loads((pack / "protocol.json").read_bytes())
    protocol_sha = sha(pack / "protocol.json")
    record = {}
    for run in (left, right):
        started, ended = (datetime.fromisoformat((run/f"{key}_utc.txt").read_text().strip())
                          for key in ("start","end"))
        info = json.loads((run/"execution.json").read_text())
        if not frozen < started <= ended or info["smoke"] or info["protocol_sha256"] != protocol_sha:
            raise ValueError("execution dates, mode or protocol do not match the preregistration")
        record[run.name] = dict(start_utc=started.isoformat(), end_utc=ended.isoformat())
    hashes = {file: identical(left,right,file) for file in
              ("execution.json", "study.json", "primary.tsv", "secondary.tsv")}
    world_hashes = {}
    for i, setting in enumerate(protocol["world_settings"]):
        start = protocol["first_seed"] + i*protocol["setting_seed_stride"]
        seeds = range(start, start+protocol["worlds_per_setting"])
        expected = {f"{s}.json.gz" for s in seeds}
        for run in (left,right):
            if {f.name for f in (run/"private"/setting).iterdir()} != expected:
                raise ValueError("unexpected or missing private world")
        checksum = hashlib.sha256()
        for seed in seeds:
            file = f"private/{setting}/{seed}.json.gz"
            checksum.update(f"{seed} {identical(left,right,file)}\n".encode())
        world_hashes[setting] = dict(worlds=len(seeds), paired_archive_hash=checksum.hexdigest())
    return dict(passed=True,freeze_commit="d246be31c2e423962f6bb2647005856ed77713ff",
                freeze_commit_time=frozen.isoformat(), protocol_sha256=protocol_sha,
                runs=record, identical_files=hashes, identical_private_archives=world_hashes,
                environment=dict(python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack",type=Path)
    parser.add_argument("left",type=Path)
    parser.add_argument("right",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    result = receipt(args.pack,args.left,args.right)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
