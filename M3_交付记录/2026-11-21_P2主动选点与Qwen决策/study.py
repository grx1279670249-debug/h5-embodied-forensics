"""Frozen/public inputs, deterministic artifact I/O and common inspection configuration."""
from __future__ import annotations
import gzip, hashlib, io, json, math, os, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/"source/code" if (HERE/"source/code").is_dir() else ROOT/"code"))
BASE=ROOT/"M3_交付记录"
PREV=BASE/"2026-11-21_H5同历史先验纠偏"
OLD=BASE/"2026-11-18_视角相关取证与超声分配"
CAT=BASE/"2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json"
ROUTE=BASE/"2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json"
OUT=Path(os.environ.get("P2_RUN_DIR",HERE/"artifacts"))


def load(p):
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf-8-sig") as f:
        return json.load(f)


def encode(o):
    return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)


def digest(o):return hashlib.sha256(encode(o).encode()).hexdigest()


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    if p.suffix==".gz":
        with tmp.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding="utf8") as fd:fd.write(encode(obj)+"\n")
    else:tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def check(test,message):
    if not test:raise ValueError(message)


PRO=load(HERE/"protocol.json")
COLS=tuple(PRO["columns"])


def config():
    from forensics.inference.h5_surface_evidence import VERSION
    return dict(load(OLD/"protocol.json"),surface_observation=dict(schema=VERSION,components=list(COLS),
        exposure_if_buckled=.70,exposure_if_not_buckled=.40,exposure_sensitivity=.90,exposure_specificity=.95),
        max_action_occurrences=2)


def maps(data,variant):
    if variant=="declared":return data["structural"].copy()
    from collections import defaultdict
    check(variant=="within_area_reversed","unknown map variant")
    bins=defaultdict(list);s=data["structural"];result={}
    for k,a in data["area"].items():bins[round(a,10)].append(k)
    for keys in bins.values():
        seq=sorted(keys,key=lambda k:(s[k],k))
        result.update({k:s[v] for k,v in zip(seq,reversed(seq))})
    return result
