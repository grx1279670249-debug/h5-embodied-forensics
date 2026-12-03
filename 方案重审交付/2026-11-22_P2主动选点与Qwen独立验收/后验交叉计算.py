"""Independent positive integral on a finite interval from the raw observations at each of A's checkpoints."""
from collections import defaultdict
from functools import lru_cache
import json, gzip, math, os, sys, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=ROOT/"M3_交付记录/2026-11-21_P2主动选点与Qwen决策"
PREVIOUS=ROOT/"M3_交付记录/2026-11-21_H5同历史先验纠偏"
sys.path.insert(0,str(PREVIOUS))
from independent_validate import parse, scalar_likelihood


def read(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as fd:return json.load(fd)


def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});t=time.process_time()
    prior=read(PREVIOUS/"inputs/public/column_priors.json")
    settings=tuple(sorted(read(PREVIOUS/"inputs/public/channel.json").items()))
    panel=read(P/"artifacts/public/panel.json.gz")["actions"]
    layouts={}
    for c,data in prior.items():
        ids=sorted(data["area"]);area=np.array([data["area"][k] for k in ids],float);share=area/math.fsum(area)
        for name in ("declared","within_area_reversed"):
            structural=data["structural"].copy()
            if name=="within_area_reversed":
                by=defaultdict(list)
                for k in ids:by[round(data["area"][k],10)].append(k)
                for group in by.values():
                    ranked=sorted(group,key=lambda k:(data["structural"][k],k))
                    for k,donor in zip(ranked,reversed(ranked)):structural[k]=data["structural"][donor]
            layouts[c,name]=(ids,share,np.array([structural[k] for k in ids],float))
    # Gamma(1,1) density is exp(-lambda). After scaling each site's L0,L1 to at most 1,
    # the unnormalized omitted tail above 60 is at most exp(-60) for each component.
    rules={}
    for n in (64,96):
        x,weight=np.polynomial.legendre.leggauss(n);nodes=30*(x+1)
        rules[n]=(nodes,30*weight*np.exp(-nodes))
    zf_min=1.
    @lru_cache(None)
    def recompute(col,variant,seq,order):
        nonlocal zf_min
        ids,share,s=layouts[col,variant];loc={p:i for i,p in enumerate(ids)}
        l0,l1=np.ones((2,len(ids)));by=defaultdict(list)
        for patch,entry in seq:by[patch].append(entry)
        for p,history in by.items():
            a,b=scalar_likelihood(tuple(history),(.7,.4),settings);v=max(a,b)
            l0[loc[p]],l1[loc[p]]=a/v,b/v
        s_density=(1-s)*l0+s*l1;zs=s_density.prod();s_post=s*l1/s_density
        nodes,w=rules[order];p0=np.exp(-nodes[:,None]*share);p1=-np.expm1(-nodes[:,None]*share)
        density=p0*l0+p1*l1;raw=w*density.prod(axis=1);zf=raw.sum();zf_min=min(zf_min,zf)
        f_post=raw@(p1*l1/density)/zf
        none_multiplier=l0.prod()
        s_any=1-(1-s).prod()*none_multiplier/zs
        f_any=1-.5*none_multiplier/zf
        def flattened(alpha):
            return np.r_[alpha,alpha*s_any+(1-alpha)*f_any,alpha*s_post+(1-alpha)*f_post]
        return np.r_[flattened(.5),flattened(zs/(zs+zf))]
    maxerr=maxrule=0.;values=checkpoints=0
    for world in sorted((P/"artifacts").glob("*/*/complete.json")):
        for run in sorted(world.parent.glob("*/*.json.gz")):
            if run.parent.name=="private":continue
            r=read(run)
            for point in r["checkpoints"].values():
                checkpoints+=1
                obs=defaultdict(list)
                for e in r["events"][:point["steps"]]:
                    if e["success"]:
                        a=panel[e["action"]];obs[a["column"]].append((e["patch"],parse(a["recipe"],e["report"])))
                for c,snapshot in point["belief"].items():
                    key=(c,r["map_variant"],tuple(obs[c]))
                    reference=recompute(*key,96);check64=recompute(*key,64)
                    saved=np.array([z for m in ("fixed","adaptive") for z in [snapshot[m]["trust"],snapshot[m]["any"],*snapshot[m]["patch"]]])
                    maxerr=max(maxerr,float(np.max(abs(reference-saved))));maxrule=max(maxrule,float(np.max(abs(reference-check64))))
                    values+=len(saved)
    assert checkpoints==720 and values==420480 and max(maxerr,maxrule)<1e-10
    record=dict(checkpoints=checkpoints,probabilities=values,max_abs_diff=maxerr,max_64_vs_96=maxrule,
                min_scaled_fallback_normalizer=zf_min,absolute_tail_bound=math.exp(-60),cpu_s=time.process_time()-t,
                method="public reports only; scalar finite-state enumeration, normalization per site, ordinary 64/96-node Gauss-Legendre on [0,60]; no production trust updater")
    (HERE/"后验交叉计算结果.json").write_text(json.dumps(record,indent=2)+"\n");print(record)


if __name__=="__main__":main()
