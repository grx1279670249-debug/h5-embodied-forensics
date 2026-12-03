"""Descriptive stratified bootstrap on paired archived outputs; no new inspection/acquisition."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
import csv
import gzip
import json
import os
import numpy as np

OUT=Path(__file__).resolve().parent
B=OUT.parents[1]/"M3_交付记录"
v2=B/"2026-11-20_P2_C1表面与露筋报告修复/results"
groups={}
labels={}
with gzip.open(v2/"sample_scores.csv.gz","rt") as f:
    for r in csv.DictReader(f):
        key=(r["stream"],r["assumed_relation"],r["view"])
        cases=groups.setdefault(key,defaultdict(dict))
        cases[r["sample"]][r["format"]]=float(r["BrierB2"])
        assert labels.setdefault(r["sample"],int(r["B"]))==int(r["B"])
keys=sorted(groups);ids=sorted(labels)
assert len(keys)==16 and len(ids)==2048
x=np.array([[groups[key][sid]["coarsened"]-groups[key][sid]["full"] for key in keys] for sid in ids])
y=np.array([labels[s] for s in ids])
rng=np.random.default_rng(2026112016); draws=[]
for start in range(0,2000,40):
    total=np.zeros((40,len(keys)))
    for truth in (0,1):
        vals=x[y==truth]
        total+=vals[rng.integers(len(vals),size=(40,len(vals)))].sum(axis=1)
    draws.append(total/len(ids))
ci=np.quantile(np.concatenate(draws),(.025,.975),axis=0)
paired=[dict(generator=k[0],observer=k[1],view=k[2],mean=float(x[:,j].mean()),
             diff_if_true=float(x[y==1,j].mean()),diff_if_false=float(x[y==0,j].mean()),
             lower=float(ci[0,j]),upper=float(ci[1,j])) for j,k in enumerate(keys)]
old=B/"2026-10-28_先验失配机制对照/结果回收/run_v1/comparison/summary/loss_table.json"
mat=json.loads(old.read_text())["rows"]
early=[]
for k in ("0.25","4"):
    for query in ("target_event","any_event"):
        sel={r["method"]:r for r in mat if r["kappa"]==k and r["k"]==3 and r["condition"]=="reference" and
             r["evaluation_condition"]=="unconditional" and r["query"]==query}
        gap=lambda k: Decimal(sel["structural_only"][k])-Decimal(sel["shared"][k])
        initial,final=gap("own_initial_risk"),gap("loss")
        early.append(dict(kappa=k,query=query,initial_difference=str(initial),final_difference=str(final),
                          extra_difference_after_observation=str(final-initial)))
res=dict(seed=2026112016,draws=2000,samples=len(ids),method="fixed class sizes; resample whole specimens jointly over 16 conditions; pointwise 95%, exploratory",
         paired_coarsened_minus_full=paired,october_fixed_histories=early)
records=defaultdict(dict)
with gzip.open(v2/"public_pairs.csv.gz","rt") as f:
    for r in csv.DictReader(f):
        records[r["sample"],r["view"]][r["stream"]]=(r["first"],r["second"])
equal={(sid,v) for (sid,v),pair in records.items() if pair["positive"]==pair["independent"]}
by=defaultdict(dict)
with gzip.open(v2/"predictions.csv.gz","rt") as f:
    for r in csv.DictReader(f):
        key=(r["sample"],r["view"])
        if key in equal:
            by[(*key,r["assumed_relation"],r["format"])][r["stream"]]=tuple(float(r[f"p{k}{t}"]) for k in ("B","E") for t in (0,1,2))
largest=max(abs(a-b) for pair in by.values() for a,b in zip(pair["positive"],pair["independent"]))
res["public_generating_condition"]=dict(visible_values=sorted(next(iter(records.values())).keys()),
    exposed_history_rows=2*len(records),same_histories_cross_stream=len(equal),compared_prediction_pairs=len(by),
    maximum_difference_for_identical_history_and_assumption=largest)
(OUT/"归档效应与起点分解.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")
for r in paired:
    if r["view"]=="near":print(r["generator"],r["observer"],r["mean"],r["lower"],r["upper"])
