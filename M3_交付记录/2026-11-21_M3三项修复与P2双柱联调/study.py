"""Approved inputs, deterministic artifact writers, and public P2 work-order registration."""
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "M3_交付记录"
PREV = BASE / "2026-11-18_视角相关取证与超声分配"
SINGLE = BASE / "2026-11-20_P2_C1表面与露筋报告修复"
if (BASE / (SINGLE.name + "_复核版") / "results/predictions.csv.gz").is_file():
    SINGLE = BASE / (SINGLE.name + "_复核版")
QUAL = BASE / "2026-11-15_质量与预算可辨识性诊断"
if not (QUAL / "workflow_v1/registered_matrix.json").is_file():
    QUAL = QUAL / "结果验收_2026-11-17/recovered"
CAT = BASE / "2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json"
ROUTE = BASE / "2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json"
def pretask_path(rel):
    candidate = ROOT / rel
    return candidate if candidate.is_file() else HERE / "inputs" / rel


TASK = pretask_path("M3_交付记录/2026-10-21_人工任务与工程规则入口/执行结果_最终/integrations/integration_0000/public/task_bundle.json")
OUT = Path(os.environ["M3_VALIDATION_OUT"])
COLS = ["P2_C1", "P2_C2"]
PID = "P2_C1:shell:r00:s1_0"
REL = {"independent": (.55, .55), "positive": (.70, .40)}
INPUTS = {}


def file_sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bind(p):
    if p not in INPUTS:
        INPUTS[p] = file_sha(p)
    return p


def archive(p, **kwargs):
    return (gzip.open if p.suffix == ".gz" else open)(bind(p), "rt", encoding="utf-8-sig", **kwargs)


def load(p):
    with archive(p) as f:
        return json.load(f)


def rows(p):
    with archive(p, newline="") as f:
        yield from csv.DictReader(f)


def jsonlines(p):
    with archive(p) as f:
        yield from (json.loads(line) for line in f)


def write(name, value, *, lines=False):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as f:
                for item in value if lines else [value]:
                    f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def configuration(assumed, components):
    from forensics.inference.h5_surface_evidence import VERSION
    a, b = REL[assumed]
    return dict(load(PREV/"protocol.json"), surface_observation=dict(schema=VERSION, components=components,
                exposure_if_buckled=a, exposure_if_not_buckled=b, exposure_sensitivity=.90, exposure_specificity=.95))


def access(conf):
    from forensics.sim.h5_view_opportunities import Access
    return Access(load(CAT), load(ROUTE)["steps"], conf, load(PREV/"prepared/view_catalogue.json.gz"))


def require(ok, message):
    if not ok:
        raise ValueError(message)
