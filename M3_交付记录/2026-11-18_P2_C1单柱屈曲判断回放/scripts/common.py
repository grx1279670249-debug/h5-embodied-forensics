"""File access for the 11/18 fixed-history package."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import sys

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
PREVIOUS = ROOT / "M3_交付记录/2026-11-15_质量与预算可辨识性诊断"
ARCHIVE = PREVIOUS if (PREVIOUS / "workflow_v1/report/H5_fixed_history_index.json").is_file() else PREVIOUS / "结果验收_2026-11-17/recovered"
WORKFLOW = ARCHIVE / "workflow_v1"
FROZEN = ARCHIVE / "freeze_execution_v1/project"
sys.path.insert(0, str(FROZEN / "code"))
COMP = "P2_C1"
METHODS = ("prior", "independent", "source_mean", "shared")
OUTPUT = PACKAGE / "results"

def require(test, message):
    if not test:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def file_hash(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def digest(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

def read(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)

def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(tmp, "wt", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
    tmp.replace(path)

def history_rows():
    return read(WORKFLOW / "report/H5_fixed_history_index.json")["histories"]

def source_file(path, expected):
    data = Path(path).read_bytes()
    require(sha(data) == expected, "changed source: " + str(path))
    return json.loads(gzip.decompress(data) if Path(path).suffix == ".gz" else data)
