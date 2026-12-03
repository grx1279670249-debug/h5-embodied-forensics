"""Versioned inputs and deterministic outputs of the fixed-history development study."""
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/"M3_交付记录"
OLD = BASE/"2026-11-18_视角相关取证与超声分配"
RECENT = BASE/"2026-11-21_M3三项修复与P2双柱联调/run_autodl/r01"
CAT = BASE/"2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json"
ROUTE = BASE/"2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json"
OUT = Path(os.environ.get("H5_TRUST_OUTPUT", HERE/"results"))
INPUT = HERE/"inputs"
sys.path.insert(0, str(HERE/"source/code" if (HERE/"source/code").is_dir() else ROOT/"code"))


def sha(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd,"sha256").hexdigest()


def encode(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def opened(path):
    return (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf-8-sig")


def load(path):
    with opened(path) as fd:return json.load(fd)


def lines(path):
    with opened(path) as fd:yield from (json.loads(line) for line in fd)


def write(path,values,*,stream=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix==".gz":
        with path.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding="utf8") as fd:
                for item in values if stream else [values]:fd.write(encode(item)+"\n")
    else:
        path.write_text(json.dumps(values,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def require(test,message):
    if not test:raise ValueError(message)


PROTOCOL = load(HERE/"protocol.json")
COLS = PROTOCOL["columns"]


def channel(relation):
    from forensics.inference.h5_surface_evidence import SurfaceChannel, VERSION
    config=load(INPUT/"public/channel.json")
    return SurfaceChannel.from_protocol(dict(config,surface_observation=dict(schema=VERSION,
        exposure_if_buckled=relation[0],exposure_if_not_buckled=relation[1],
        exposure_sensitivity=PROTOCOL["exposure_sensitivity"],exposure_specificity=PROTOCOL["exposure_specificity"])))


def maps(data,variant):
    original=data["structural"]
    if variant=="declared":return dict(original)
    if variant!="within_area_reversed":raise ValueError("unknown structural map")
    groups={}
    for pid,area in data["area"].items():groups.setdefault(round(area,10),[]).append(pid)
    result={}
    for ids in groups.values():
        ordered=sorted(ids,key=lambda pid:(original[pid],pid))
        result.update({pid:original[donor] for pid,donor in zip(ordered,reversed(ordered))})
    return result
