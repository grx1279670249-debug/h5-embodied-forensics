"""Score a completed, frozen WP1 run from the recorded action tapes and private truth."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


POPULATIONS = ("reachable_positive", "all_positive", "all_worlds")
RANK_METRICS = ("first", "hit1", "hit2", "hit_budget")
HISTORY_METRICS = ("correct", "wrong", "wrong_location", "unsupported_true_location",
                   "claims", "survey_seconds", "near_seconds", "seconds", "trust_far", "trust_end")
COMMON_METRICS = tuple("common."+key for key in HISTORY_METRICS)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def get(row, metric):
    if "." in metric:
        kind, field = metric.split(".")
        return row[kind][field]
    return row[metric]


def read_setting(folder, entry, protocol, index, arms, digest):
    setting = protocol["world_settings"][index]
    start = protocol["first_seed"] + index*protocol["setting_seed_stride"]
    n = protocol["worlds_per_setting"]
    manifest = entry["manifest"]
    require(entry["first_seed"] == start and entry["count"] == n and
            set(manifest["arms"]) == set(arms), "execution registration")
    private = folder/"private"/setting
    files = [private/f"{s}.json.gz" for s in range(start, start+n)]
    require(set(files) == set(private.iterdir()), "missing or duplicate trajectory")
    rows = []
    for seed, path in enumerate(files, start):
        with gzip.open(path, "rt") as stream:
            ep = json.load(stream)
        require(ep["seed"] == seed and ep["protocol_sha256"] == digest, "world binding")
        truth = {p for p,c in ep["columns"][0]["cells"].items() if c["b"]}
        traces, values = ep["traces"], ep["witnesses"]
        require(set(values) == set(traces) == set(arms), "incomplete arm records")
        survey_ids = [r["capture_id"] for r in ep["public_survey"]]
        common = [r["action"] for r in ep["public_common"]]
        require(len(survey_ids) == len(set(survey_ids)) == 48 and common == manifest["fixed_route"],
                "invalid physical collection")
        candidates = set(traces["matched"]["order"])
        require(len(candidates) == manifest["accessible"], "candidate scope")
        for arm in arms:
            w, trace = values[arm], traces[arm]
            owner = "matched" if arm == "mechanics_only" else arm.removesuffix("_nofar")
            reads = owner == arm
            require(trace["reads_far"] == reads and trace["far_capture_ids"] == (survey_ids if reads else []),
                    "far intake "+arm)
            require(trace["common_action_ids"] == common and trace["active"] == traces[owner]["active"] and
                    trace["ranked_route_owner"] == owner, "paired near tape "+arm)
            rank = trace["order"]
            require(len(rank) == len(candidates) and set(rank) == candidates, "candidate set "+arm)
            first = next((i for i,p in enumerate(rank, 1) if p in truth), None)
            require((w["first"],w["hit1"],w["hit2"],w["hit_budget"]) ==
                    (first,int(first == 1),int(first in (1,2)),int(first is not None and first <= 12)),
                    "rank endpoint "+arm)
            for kind in ("common", "ranked"):
                h = w[kind]
                require(h["survey_seconds"] == (48 if reads else 0)
                        and abs(h["seconds"]-h["survey_seconds"]-h["near_seconds"]) < 1e-9
                        and h["claims"] == h["correct"]+h["wrong"]
                        and h["wrong"] == h["wrong_location"] + h["unsupported_true_location"],
                        "clock or declaration accounting "+arm)
        rows.append((bool(truth), bool(truth & candidates), values))
    return rows


def comparisons(proto, setting, arms):
    requests = {}
    def add(left, right, metrics):
        key = (left,right)
        requests[key] = list(dict.fromkeys(requests.get(key, []) + list(metrics)))
    for code, group, left, right, metric in proto["primary"]:
        if group == setting:
            add(left, right, (metric,))
            add(left, right, RANK_METRICS + COMMON_METRICS)
    for left,right in (("fixed","matched"),("fixed","fixed_nofar")):
        add(left,right,RANK_METRICS + COMMON_METRICS)
    for arm in arms:
        if arm.startswith("M"):
            add(arm,"matched",("first",))
            if arm.endswith("_nofar"):
                add(arm.removesuffix("_nofar"),arm,RANK_METRICS + COMMON_METRICS)
    return requests


def compute(rows, proto, index):
    setting = proto["world_settings"][index]
    arms = proto["arms"][setting]
    selected = {
        "all_worlds": [row[2] for row in rows],
        "all_positive": [r[2] for r in rows if r[0]],
        "reachable_positive": [r[2] for r in rows if r[1]]}
    requests = comparisons(proto,setting,arms)
    metrics = list(RANK_METRICS)
    for kind in ("common","ranked"):
        metrics.extend(kind+"."+field for field in HISTORY_METRICS)
    out = {arm:{} for arm in arms}
    pairs = defaultdict(dict)
    for pop_i,pop in enumerate(POPULATIONS):
        use = selected[pop]
        n = len(use)
        cols = {}
        for arm in arms:
            for metric in metrics:
                if proto["population"][metric.split(".")[0]] != pop:
                    continue
                values = np.array([get(row[arm],metric) for row in use],dtype=np.float64)
                cols[arm,metric] = values
                out[arm][metric] = {"population":pop,"n":n,"sum":float(values.sum()),
                                    "mean":float(values.mean()) if n else None}
        keys = [(a,b,m) for (a,b),ms in requests.items() for m in ms if (a,m) in cols]
        if not keys:
            continue
        if n:
            delta = np.column_stack([cols[a,m]-cols[b,m] for a,b,m in keys])
            rng = np.random.default_rng(np.random.SeedSequence([proto["bootstrap_seed"],index,pop_i]))
            means = []
            # Generate percentile replicates in small batches; weights preserve within-world pairing.
            for offset in range(0,proto["bootstrap_draws"],100):
                length = min(100,proto["bootstrap_draws"]-offset)
                draws = rng.integers(n,size=(length,n))
                weights = np.bincount((draws + n*np.arange(length)[:,None]).ravel(),
                                      minlength=length*n).reshape(length,n)
                means.append(weights @ delta / n)
            bounds = np.quantile(np.vstack(means),[.025,.975,.00625,.99375],axis=0)
        for col,(a,b,m) in enumerate(keys):
            l,r = out[a][m],out[b][m]
            result = dict(metric=m,population=pop,n=n,left_sum=l["sum"],right_sum=r["sum"],
                          left_mean=l["mean"],right_mean=r["mean"],difference=None,
                          ci95=None,ci98_75=None)
            if n:
                result.update(difference=float(delta[:,col].mean()),ci95=bounds[:2,col].tolist(),
                              ci98_75=bounds[2:,col].tolist())
            pairs[a+" - "+b][m] = result
    return dict(worlds=len(rows),positive=len(selected["all_positive"]),
                reachable_positive=len(selected["reachable_positive"]),arms=out,paired=dict(pairs))


def tables(study, directory):
    header = ["id","setting","left","right","metric","population","n","left_sum","right_sum",
              "left_mean","right_mean","difference","ci95_low","ci95_high","ci98_75_low","ci98_75_high"]
    def line(label,setting,a,b,row):
        return [label,setting,a,b]+[row[k] for k in header[4:12]] + (row["ci95"] or [None,None]) + (row["ci98_75"] or [None,None])
    with (directory/"primary.tsv").open("w",newline="",encoding="utf-8") as dest:
        writer=csv.writer(dest,delimiter="\t",lineterminator="\n")
        writer.writerow(header)
        for label,p in study["primary"].items():
            writer.writerow(line(label,p["setting"],p["left"],p["right"],p["result"]))
    with (directory/"secondary.tsv").open("w",newline="",encoding="utf-8") as dest:
        writer=csv.writer(dest,delimiter="\t",lineterminator="\n")
        writer.writerow(header)
        for setting,s in study["settings"].items():
            for pair,items in s["paired"].items():
                a,b = pair.split(" - ")
                for m, row in items.items():
                    if not any(p["setting"]==setting and p["left"]==a and p["right"]==b
                               and p["result"]["metric"]==m for p in study["primary"].values()):
                        writer.writerow(line("secondary",setting,a,b,row))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text())
    digest=sha(args.protocol)
    execution=json.loads((args.run/"execution.json").read_text())
    require(not execution["smoke"] and execution["protocol_sha256"]==digest, "formal frozen run required")
    study=dict(schema=protocol["schema"],protocol_sha256=digest,execution=execution,settings={},primary={})
    for index,setting in enumerate(protocol["world_settings"]):
        rows=read_setting(args.run,execution["settings"][setting],protocol,index,protocol["arms"][setting],digest)
        study["settings"][setting]=compute(rows,protocol,index)
    for label,setting,left,right,metric in protocol["primary"]:
        pairs=study["settings"][setting]["paired"][left+" - "+right]
        result=pairs[metric]
        ci=result["ci95" if label=="C1" else "ci98_75"]
        direction="undefined" if ci is None else "positive" if ci[0]>0 else "negative" if ci[1]<0 else "includes_zero"
        study["primary"][label]=dict(setting=setting,left=left,right=right,result=result,
                                     interval_decision=direction,
                                     opposed=(metric=="hit1" and result["n"]>0 and result["difference"]*pairs["first"]["difference"]>0))
    (args.run/"study.json").write_text(json.dumps(study,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tables(study,args.run)


if __name__=="__main__":
    main()
