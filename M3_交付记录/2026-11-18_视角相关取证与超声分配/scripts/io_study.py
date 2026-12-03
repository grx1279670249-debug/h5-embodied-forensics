"""Project paths and provenance for the paired development study."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import os
import sys

PKG=Path(__file__).resolve().parents[1]
ROOT=PKG.parents[1]
PREV=ROOT/"M3_交付记录/2026-11-15_质量与预算可辨识性诊断"
OLD=PREV if (PREV/"workflow_v1/report/H5_fixed_history_index.json").is_file() else PREV/"结果验收_2026-11-17/recovered"
CAT=ROOT/"M3_交付记录/2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json"
ROUTE=ROOT/"M3_交付记录/2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json"
CONF=PKG/"protocol.json"
PREP=PKG/"prepared"
OUT=PKG/"results"
sys.path.insert(0,str(ROOT/"code"))

def check(ok,detail):
    if not ok:raise ValueError(detail)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def fhash(p):
    with Path(p).open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()

def load(p):
    p=Path(p);op=gzip.open if p.suffix==".gz" else open
    with op(p,"rt",encoding="utf-8") as h:return json.load(h)

def save(p,obj):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_name(p.name+f".tmp{os.getpid()}")
    op=gzip.open if p.suffix==".gz" else open
    options={"compresslevel":2} if p.suffix==".gz" else {}
    with op(tmp,"wt",encoding="utf-8",**options) as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    tmp.replace(p)

def csvout(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError("empty output "+str(p))
    with p.open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
