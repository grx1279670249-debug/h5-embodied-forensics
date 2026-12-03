"""Private evaluation, grid selection, risk intervals and paired world effects."""
from collections import Counter
from functools import lru_cache
import math
import statistics

import numpy as np
from scipy.stats import beta
from stop_common import (BUDGET,COLUMN,METHODS,OUT,PRO,PROBABILITY_METHODS,VARIANTS,check,
                         digest,load,sha,stop_prefix,world_folder,write)

GRID=tuple(range(101))+(None,)
def key(cut):
    return "never" if cut is None else str(cut)


def evaluate(tape,truth,panel,outcome):
    steps=outcome["steps"]; events=tape["events"][:steps]
    proposal=outcome["proposal"];cells=truth["cells"]
    positive=any(c[0] for p,c in cells.items() if p.startswith(COLUMN+":"))
    result=dict(terminal=outcome["terminal"],steps=steps,time_s=outcome["time_s"],model_s=outcome["model_s"],
                c1_steps=sum(e["patch"].startswith(COLUMN+":") for e in events),
                physical_s=events[-1]["physical_s"] if events else 0.,positive_world=bool(positive),patch=None,
                support=[],correct=0,error=0,error_kind=None)
    if outcome["terminal"]!="positive":return result
    patch=proposal["patch"];refs=proposal["support"];lookup={e["capture"]:e for e in events}
    scored=[]
    for root in refs:
        event=lookup.get(root)
        valid=False
        if event is not None and patch in cells and event["patch"]==patch and event["success"]:
            row=panel[event["action"]];cell=cells[patch];r=event["report"] or {}
            valid=bool(row["column"]==COLUMN and row["patch"]==patch and row["pose"]==event["pose"] and
                       cell[0] and cell[1] and row["recipe"][2][cell[2]]==7 and
                       r.get("exposure")=="seen" and r.get("contour_mask")==7 and r.get("shape")=="cue")
        scored.append(valid)
    correct=bool(positive and refs and len(set(refs))==len(refs) and all(scored))
    kind=None
    if not correct:
        kind="empty_column" if not positive else ("wrong_site" if patch not in cells or not cells[patch][0] else "unsupported_site")
    result.update(patch=patch,support=refs,correct=int(correct),error=int(not correct),error_kind=kind)
    return result


def proportion(n,d):
    if d==0:return {"n":n,"d":d,"rate":None,"ci95":None}
    return dict(n=n,d=d,rate=n/d,ci95=[0. if n==0 else float(beta.ppf(.025,n,d-n+1)),
                                        1. if n==d else float(beta.ppf(.975,n+1,d-n))])


def aggregate(rows,intervals=True):
    n=len(rows);check(n>0,"empty evaluation")
    y=sum(r["positive_world"] for r in rows);k=sum(r["correct"] for r in rows);e=sum(r["error"] for r in rows)
    counts=Counter(r["terminal"] for r in rows)
    check(k+e==counts["positive"] and sum(counts.values())==n,"terminal partition")
    res=dict(n=n,positive_worlds=y,claims=k+e,correct=k,errors=e,
             unconfirmed_positive=sum(r["positive_world"] and not r["correct"] for r in rows),
             undetermined_positive=sum(r["positive_world"] and r["terminal"]!="positive" for r in rows),
             transferred=counts["transferred"],budget=counts["budget"],
             errors_by_kind=dict(Counter(r["error_kind"] for r in rows if r["error"])),
             mean_steps=statistics.mean(r["steps"] for r in rows),mean_c1_steps=statistics.mean(r["c1_steps"] for r in rows),
             mean_time_s=statistics.mean(r["time_s"] for r in rows),mean_model_s=statistics.mean(r["model_s"] for r in rows))
    if intervals:
        res["rates"]={name:proportion(num,den) for name,num,den in [
            ("error_all",e,n),("error_claims",e,k+e),("correct_all",k,n),("correct_damaged",k,y),
            ("undetermined_damaged",res["undetermined_positive"],y),("transfer",counts["transferred"],n),
            ("budget",counts["budget"],n)]}
    return res


def effect(a,b,draw):
    result={}
    for name in ("correct","error","time_s","steps"):
        diff=np.array([r[name]-s[name] for r,s in zip(a,b,strict=True)],float)
        q=np.quantile(diff[draw].mean(axis=1),[.025,.975])
        result[name]=dict(estimate=float(diff.mean()),ci95=q.tolist(),different_worlds=int(np.count_nonzero(diff)))
    result["claim_disagreements"]=sum((r["terminal"],r["patch"])!=(s["terminal"],s["patch"]) for r,s in zip(a,b))
    return result


def summarize(split,panel,lock=None):
    n=PRO["historical_worlds"] if split=="historical" else PRO[split]["count"]
    variants=("declared",) if split=="historical" else VARIANTS
    names=[(v,m) for v in variants for m in METHODS]
    curves={name:{} for name in names}
    at_cut={name:{} for name in names}
    full=split!="holdout"
    for i in range(n):
        folder=world_folder(split,i)
        tape=load(folder/"public.json.gz")
        forecasts=load(folder/"prefixes.json.gz")
        truth=load(folder/"private.json.gz")
        for v,m in names:
            grid=(GRID if m in PROBABILITY_METHODS else (0,)) if full else (lock["cutoffs"][m],)
            trace=forecasts[v][m]
            cached={}
            for cutoff in grid:
                out=stop_prefix(tape,trace,cutoff)
                cache_key=(out["terminal"],out["steps"])
                if cache_key not in cached:
                    cached[cache_key]=evaluate(tape,truth,panel,out)
                at_cut[v,m].setdefault(key(cutoff),[]).append(cached[cache_key])
    local_cut={}
    if full:
        for name,raw in at_cut.items():
            curves[name]={s:aggregate(rs,False) for s,rs in raw.items()}
        for m in METHODS:
            if m not in PROBABILITY_METHODS:
                local_cut[m]=0;continue
            cs=curves["declared",m]
            feasible=[c for c in GRID if cs[key(c)]["errors"]*100<=5*n]
            def rank(c):
                x=cs[key(c)]
                return (-x["correct"],x["errors"],x["mean_time_s"],-(101 if c is None else c))
            local_cut[m]=min(feasible,key=rank)
        write(OUT/split/"curves.json.gz",{v:{m:curves[v,m] for m in METHODS} for v in variants})
    else:
        local_cut=lock["cutoffs"]
    draws=np.random.default_rng(202611225).integers(n,size=(10000,n))
    groups={};pairs={};all_rows={}
    for v in variants:
        selected={m:at_cut[v,m][key(local_cut[m])] for m in METHODS}
        groups[v]={m:aggregate(selected[m]) for m in METHODS}
        pairs[v]={m:effect(selected["h5"],selected[m],draws) for m in ("independent","fixed","first","vote")}
        all_rows[v]=selected
    write(OUT/split/"decisions.json.gz",all_rows)
    summary=dict(split=split,worlds=n,cutoffs=local_cut,groups=groups,paired_h5_minus=pairs,
                 descriptive_resubstitution=split in ("historical","calibration"))
    write(OUT/split/"summary.json",summary)
    return summary
