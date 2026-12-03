"""Unblind only after the predictions have been written. Cluster all alternative histories by their source."""
from collections import Counter, defaultdict
import math
import numpy as np
from common import *


def mean(values):
    return float(np.mean(values)) if len(values) else None


def cluster_effect(cases,worlds,resamples):
    """World draws carry the two columns and their original denominators together."""
    if not cases:return dict(mean=None,ci=None,n_columns=0,n_worlds=0)
    count=Counter(key for key,_ in cases);totals=defaultdict(float)
    for key,value in cases:totals[key]+=value
    cn=np.array([count[w] for w in worlds]);sm=np.array([totals[w] for w in worlds])
    denom=cn[resamples].sum(axis=1);ok=denom>0
    sampled=sm[resamples].sum(axis=1)[ok]/denom[ok]
    return dict(mean=sum(sm)/int(sum(cn)),ci=np.quantile(sampled,[.025,.975]).tolist(),n_columns=len(cases),
                n_worlds=len(count),defined_bootstraps=int(ok.sum()))


def spatial():
    truth=load(INPUT/"private/column_truth.json.gz");models=load(INPUT/"public/column_priors.json");worlds=sorted(truth)
    spec=PROTOCOL["paired_ci"];boot=np.random.default_rng(spec["seed"]).integers(0,len(worlds),(spec["draws"],len(worlds)))
    samples=[];initial_discrepancy=0.
    for row in lines(OUT/"predictions/columns.jsonl.gz"):
        h=row["history"];c=row["column"];data=models[c];ids=sorted(data["area"]);labels=truth[h][c]
        y=np.array([labels["damage"][p] for p in ids],float);area=np.array([data["area"][p] for p in ids]);z=y.max()
        initial=row["prefix"][0]
        for name in ("adaptive","local"):
            initial_discrepancy=max(initial_discrepancy,float(np.max(abs(np.array(initial["fixed"]["patch"])-initial[name]["patch"]))))
        for step,s in enumerate(row["prefix"]):
            absent=np.array([p not in s["acquired_sites"] for p in ids])
            summary=dict(history=h,column=c,profile=row["profile"],branch=labels["branch"],step=step,positive_sites=int(y.sum()),
                         acquired=len(s["acquired_sites"]),shape_assessed=len(s["shape_assessed"]),pending_shape=len(ids)-len(s["shape_assessed"]))
            for name in ("fixed","adaptive","local"):
                est=s[name];res=np.square(np.array(est["patch"])-y)
                scores=dict(patch_brier=float(np.average(res,weights=area)),
                            unobserved_brier=float(np.average(res[absent],weights=area[absent])) if np.any(absent) else None,
                            positive_brier=float(np.average(res[y==1],weights=area[y==1])) if np.any(y) else None)
                if name!="local":
                    scores.update(any_brier=float((est["any"]-z)**2),any_probability=est["any"],trust=est["trust"])
                    if row["profile"]=="declared":
                        scores["trust_brier"]=(est["trust"]-int(labels["branch"]=="S"))**2
                summary[name]=scores
            require(s["engineering_declaration"] is None,"unregistered engineering declaration")
            samples.append(summary)
    require(initial_discrepancy<=1e-10 and len(samples)==12*2*2*10,"paired starting beliefs")
    write(OUT/"evaluation/spatial_prefixes.jsonl.gz",samples,stream=True)
    report={}
    for profile in PROTOCOL["spatial_profiles"]:
        block={}
        for branch in ("all","S","F"):
            subset=[r for r in samples if r["profile"]==profile and (branch=="all" or r["branch"]==branch)]
            times={}
            for n in PROTOCOL["timepoints"]:
                selected=[r for r in subset if r["step"]==n]
                times[n]={key:mean([r["adaptive"][key] for r in selected]) for key in ("any_brier","patch_brier","trust")}
                times[n]["fixed_any_brier"]=mean([r["fixed"]["any_brier"] for r in selected])
                times[n]["fixed_patch_brier"]=mean([r["fixed"]["patch_brier"] for r in selected])
            final=[r for r in subset if r["step"]==9];effects={}
            for metric in ("any_brier","patch_brier","unobserved_brier","positive_brier","trust_brier"):
                pairs=[(r["history"],r["fixed"][metric]-r["adaptive"][metric]) for r in final if r["fixed"].get(metric) is not None]
                effects[metric]=cluster_effect(pairs,worlds,boot)
            effects["local_minus_adaptive_patch_brier"]=cluster_effect([(r["history"],r["local"]["patch_brier"]-r["adaptive"]["patch_brier"])
                                                                        for r in final],worlds,boot)
            weights=[r["adaptive"]["trust"] for r in final]
            block[branch]=dict(columns=len(final),base_worlds=len({r["history"] for r in final}),
                buckled_columns=sum(r["positive_sites"]>0 for r in final),actual_buckled_patches=sum(r["positive_sites"] for r in final),
                no_shape_columns=sum(r["shape_assessed"]==0 for r in final),pending_shape=sum(r["pending_shape"] for r in final),
                patch_total=144*len(final),trust_raised=sum(w>.5+1e-10 for w in weights),
                trust_lowered=sum(w<.5-1e-10 for w in weights),trust_range=[min(weights),max(weights)] if weights else None,
                positive_any_loss_gain=sum(r["fixed"]["any_brier"]>r["adaptive"]["any_brier"]+1e-12 for r in final),
                times=times,effects=effects)
        remapped={c:sum(q!=models[c]["structural"][k] for k,q in maps(models[c],profile).items()) for c in COLS}
        report[profile]=dict(groups=block,remapped_sites=remapped)
    write(OUT/"spatial_results.json",dict(initial_max_error=initial_discrepancy,profiles=report))


def relation():
    truths=load(INPUT/"private/specimens.json.gz");subjects=sorted(truths);settings=PROTOCOL["local_relation_probe"]
    ids={s:i for i,s in enumerate(subjects)};truth=np.array([truths[s] for s in subjects]);rng=np.random.default_rng(PROTOCOL["paired_ci"]["seed"])
    groups=[np.flatnonzero(truth==v) for v in (0,1)];nboot=PROTOCOL["paired_ci"]["draws"]
    boot=np.concatenate([rng.choice(g,(nboot,len(g))) for g in groups],axis=1)
    methods=("fixed","adaptive","structural","fallback");by=defaultdict(dict);numbers=Counter();nodirect=Counter();trust_direction=defaultdict(Counter)
    for pred,side,public in zip(lines(OUT/"predictions/pairs.jsonl.gz"),lines(INPUT/"private/pair_index.jsonl.gz"),
                                lines(INPUT/"public/paired_histories.jsonl.gz"),strict=True):
        require(pred["row"]==side["public_row"] and digest(public)==side["public_sha256"],"private join digest")
        sample=side["sample"];gen=side["stream"];view=side["view"];i=ids[sample];y=truth[i]
        for n,z in enumerate(pred["prefix"]):
            require(n!=0 or max(abs(z[k]-.5) for k in methods+("trust",))<1e-12,"pair starts unequal")
            by[gen,n].setdefault(i,{})[view]=[(z[k]-y)**2 for k in methods]+[z["trust"],(z["trust"]-int(gen=="positive"))**2]
        numbers[gen]+=1;nodirect[gen]+=int(not pred["direct_shape"])
        w=pred["prefix"][-1]["trust"];trust_direction[gen]["up" if w>.5+1e-10 else "down" if w<.5-1e-10 else "flat"]+=1
    report={}
    for gen in ("positive","independent"):
        require(numbers[gen]==8192,"missing paired branches")
        times={}
        for n in range(3):
            p=by[gen,n]
            require(set(p)==set(range(2048)) and all(set(v)==set(settings["views"]) for v in p.values()),"specimen clusters incomplete")
            array=np.array([np.mean([p[i][v] for v in settings["views"]],axis=0) for i in range(2048)])
            gains=array[:,0]-array[:,1]
            stats={k:float(q) for k,q in zip(methods+("trust","trust_brier"),array.mean(axis=0))}
            stats["gain"]=float(gains.mean());stats["gain_ci"]=np.quantile(gains[boot].mean(axis=1),[.025,.975]).tolist()
            stats["gain_by_damage"]={str(v):float(gains[truth==v].mean()) for v in (0,1)}
            times[n]=stats
        report[gen]=dict(specimens=2048,branches=numbers[gen],shape_unassessed=nodirect[gen],trust_direction=dict(trust_direction[gen]),prefixes=times)
    write(OUT/"relation_results.json",report)


if __name__=="__main__":
    spatial();relation()
