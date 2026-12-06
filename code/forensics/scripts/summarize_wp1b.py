"""Paired sequential endpoint summaries; learned seeds are averaged within each physical world."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from forensics.scripts.run_wp1b_evaluation import digest,write_json


def mean_cell(values):
    vals=np.asarray(values,dtype=float)
    return dict(n=len(vals),sum=float(vals.sum()),mean=float(vals.mean()) if len(vals) else None)


def read_worlds(run, setting, info):
    rows=[]
    for seed in range(info["first_seed"],info["first_seed"]+info["count"]):
        with gzip.open(run/"private"/setting/f"{seed}.json.gz","rt") as f:
            item=json.load(f)
        if item["setting"]!=setting or item["seed"]!=seed or set(item["arms"])!=set(info["arms"]):
            raise ValueError("world identity mismatch")
        truth=item["truth"]
        pos=any(c["b"] for c in truth["columns"][0]["cells"].values())
        arms={}
        for name,records in item["arms"].items():
            if len(records)!=(5 if name in ("RL","RL-gen") else 1) or any(len(r["visits"])!=12 for r in records):
                raise ValueError("missing policy seed or near action")
            arms[name]=[{k:v for k,v in r.items() if k not in ("visits","initial_order","far_ref")}
                        for r in records]
        reach=arms["R1"][0]["frozen_first"] is not None
        rows.append((pos,reach,arms,truth["true_hypothesis"]))
    return rows


def describe(rows,arms):
    out={}
    all_metrics=("correct","wrong","wrong_location","total_seconds","survey_seconds","greedy_agreement")
    pos_metrics=("S1","S2","S3","frozen_first","frozen_hit1")
    for a in arms:
        n=len(rows[0][2][a])
        samples={"all": [r[2][a] for r in rows],"reachable": [r[2][a] for r in rows if r[1]]}
        desc={}
        seeds=[{} for _ in range(n)]
        for metric in all_metrics+pos_metrics:
            use=samples["all" if metric in all_metrics else "reachable"]
            x=np.asarray([[r[metric] for r in vals] for vals in use],float).reshape(-1,n)
            desc[metric]=mean_cell(x.mean(axis=1))
            for j in range(n):
                seeds[j][metric]=mean_cell(x[:,j])["mean"]
        for field in ("far_weights","end_weights"):
            keys=samples["all"][0][0][field].keys()
            desc[field]={k:float(np.mean([r[field][k] for group in samples["all"] for r in group])) for k in keys}
            h=rows[0][3]
            desc[field+"_true_hypothesis"]=desc[field].get(h) if h is not None else None
        hist=np.bincount([int(r["S1"]) for group in samples["reachable"] for r in group],minlength=14)[1:14]
        desc["S1_histogram_mean_counts_per_policy"]=(hist/n).tolist()
        if n>1:
            desc["per_checkpoint"]=seeds
            desc["S1_checkpoint_sd"]=float(np.std([s["S1"] for s in seeds],ddof=1)) if samples["reachable"] else None
        out[a]=desc
    return out


def paired(rows, reg, i):
    setting=reg["worlds"][i]
    primary=[x for x in reg["primary"] if x[1]==setting]
    comparisons=[(x[2],x[3]) for x in primary]+[tuple(x) for x in reg["secondary"]]
    if setting==reg["extra_comparison"][0]:
        comparisons.append(tuple(reg["extra_comparison"][1:]))
    arms={s for pair in comparisons for s in pair}
    use=[r[2] for r in rows if r[1]]
    n=len(use)
    if not n:
        raise ValueError("primary endpoint has no reachable positive world")
    data={(a,m):np.asarray([np.mean([r[m] for r in row[a]]) for row in use]) for a in arms for m in ("S1","S2","S3")}
    keys=[(a,b,m) for a,b in comparisons for m in ("S1","S2","S3")]
    delta=np.column_stack([data[a,m]-data[b,m] for a,b,m in keys])
    rng=np.random.default_rng(np.random.SeedSequence([reg["bootstrap_seed"],i]))
    means=[]
    for start in range(0,reg["bootstrap_draws"],100):
        size=min(100,reg["bootstrap_draws"]-start)
        draw=rng.integers(n,size=(size,n))
        weights=np.bincount((draw+n*np.arange(size)[:,None]).ravel(),minlength=size*n).reshape(size,n)
        means.append(weights@delta/n)
    bounds=np.quantile(np.vstack(means),[.025,.975,.003125,.996875,.00625,.99375],axis=0)
    primary_family={(a,b):lab[0] for lab,_,a,b in primary}
    pairs=defaultdict(dict)
    for j,(a,b,m) in enumerate(keys):
        ci=(bounds[4:6,j] if primary_family.get((a,b))=="Q" else bounds[2:4,j])
        pairs[a+" - "+b][m]=dict(n=n,left_sum=float(data[a,m].sum()),right_sum=float(data[b,m].sum()),
                       difference=float(delta[:,j].mean()),ci95=bounds[:2,j].tolist(),ci_adjusted=ci.tolist())
    output={}
    for lab,_,a,b in primary:
        obj=pairs[a+" - "+b]
        low,high=obj["S1"]["ci_adjusted"]
        if lab=="P3":
            decision="noninferior" if high<=.30 else "noninferiority_not_established"
        elif high<0:
            decision="earlier"
        elif low>0:
            decision="later"
        elif lab.startswith("Q") and low>=-.30 and high<=.30:
            decision="equivalent"
        else:
            decision="no_detected_difference"
        ls,hs=obj["S2"]["ci95"]
        opposed=(high<0 and hs<0) or (low>0 and ls>0)
        changes=None
        if opposed:
            rank= data[a,"S1"]-data[b,"S1"]
            hits= data[a,"S2"]-data[b,"S2"]
            changes={k:dict(n=int(mask.sum()),S1_difference_sum=float(rank[mask].sum()))
                     for k,mask in (("first_hit_improved",hits>0),("unchanged",hits==0),("first_hit_worsened",hits<0))}
        output[lab]=dict(world=setting,left=a,right=b,decision=decision,
                         reverse_S2_at_95=bool(opposed),discordance=changes,**obj)
    return output,dict(pairs)


def emit_tables(study, dest):
    fields=("comparison","world","left","right","metric","n","left_sum","right_sum","difference",
            "ci95_lower","ci95_upper","adjusted_confidence","adjusted_lower","adjusted_upper")
    primary_by_key={(v["world"],v["left"],v["right"]):k for k,v in study["primary"].items()}
    for main,name in ((True,"primary.tsv"),(False,"secondary.tsv")):
        with (dest/name).open("w",newline="") as f:
            writer=csv.writer(f,delimiter="\t",lineterminator="\n")
            writer.writerow(fields)
            for world,obj in study["settings"].items():
                for pair,m in obj["paired"].items():
                    a,b=pair.split(" - ")
                    lab=primary_by_key.get((world,a,b))
                    for metric,val in m.items():
                        if bool(lab and metric=="S1")!=main:
                            continue
                        conf=.9875 if lab and lab[0]=="Q" else .99375
                        writer.writerow([lab or "secondary",world,a,b,metric,val["n"],val["left_sum"],
                              val["right_sum"],val["difference"],*val["ci95"],conf,*val["ci_adjusted"]])
    with (dest/"groups.tsv").open("w",newline="") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(["world","group","metric","population","n","sum","mean"])
        for w,obj in study["settings"].items():
            for a,stats in obj["groups"].items():
                for k,val in stats.items():
                    if isinstance(val,dict) and set(val)=={"n","sum","mean"}:
                        writer.writerow([w,a,k,"reachable_positive" if k in ("S1","S2","S3","frozen_first","frozen_hit1") else "all",
                                         val["n"],val["sum"],val["mean"]])


def conclusion(study):
    lines=["# WP1b 序贯近看比较","","S1 为可达阳性世界上首次到达真屈曲区的近看步数，未在 12 步内到达记为 13。下表为左组减右组。P 组采用 99.375% 同时判定口径，Q 组采用 98.75%；个别区间为 Bonferroni 校正后的配对百分位区间。","","|比较|世界|左组 − 右组|S1 差／步|校正区间|预登记判定|","|---|---|---|---:|---|---|"]
    notes=[]
    for family in ("P","Q"):
        for name,r in sorted(study["primary"].items(),key=lambda x:int(x[0][1:])):
            if name[0]!=family:
                continue
            lo,hi=r["S1"]["ci_adjusted"]
            v=r["S1"]["difference"]
            phrase={"noninferior":"假设正确时，引入假设集的代价不超过 0.3 步",
                    "noninferiority_not_established":"未证实代价不超过 0.3 步",
                    "equivalent":"两者等效","no_detected_difference":"未检出差异",
                    "earlier":f"{r['left']} 使首访提前 {abs(v):.3f} 步",
                    "later":f"{r['left']} 使首访推迟 {abs(v):.3f} 步"}[r["decision"]]
            lines.append(f"|{name}|{r['world']}|{r['left']} − {r['right']}|{v:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{phrase}|")
            if r["reverse_S2_at_95"]:
                c=r["discordance"]
                notes.append(f"{name} 的 S2 与 S1 方向相反。首区命中改善／不变／下降的世界数分别为 "
                             + "／".join(str(c[k]["n"]) for k in c)+"，三类对 S1 差值总和的贡献分别为 "
                             + "／".join(f'{c[k]["S1_difference_sum"]:+.1f}' for k in c)+" 步。")
    lines += ["",*notes,"","[主项及两档区间](primary.tsv) · [次要比较](secondary.tsv) · [各组指标](groups.tsv)"]
    return "\n".join(lines)+"\n"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,required=True); ap.add_argument("--run",type=Path,required=True)
    a=ap.parse_args()
    reg=json.loads(a.protocol.read_text())
    x=json.loads((a.run/"execution.json").read_text())
    if x["smoke"] or x["protocol_sha256"]!=digest(a.protocol):
        raise ValueError("registered formal execution required")
    study=dict(protocol_sha256=x["protocol_sha256"],registry_sha256=x["registry_sha256"],settings={},primary={})
    for i,w in enumerate(reg["worlds"]):
        rows=read_worlds(a.run,w,x["settings"][w])
        if len(rows)!=reg["per_world"]:
            raise ValueError("incorrect world count")
        pri,secondary=paired(rows,reg,i)
        study["primary"].update(pri)
        study["settings"][w]=dict(worlds=len(rows),positive=sum(r[0] for r in rows),
                         p_any=sum(r[0] for r in rows)/len(rows),reachable_positive=sum(r[1] for r in rows),
                         true_hypothesis=rows[0][3],groups=describe(rows,x["settings"][w]["arms"]),paired=secondary)
    write_json(a.run/"study.json",study)
    emit_tables(study,a.run)
    (a.run/"一页结论.md").write_text(conclusion(study))


if __name__=="__main__":
    main()
