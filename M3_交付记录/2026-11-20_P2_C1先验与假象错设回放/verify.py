"""Local independent replay audit. Reconstruct likelihoods by a direct sum over the visual nuisance states."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "settings.json").read_text())
RES = HERE / "results"
TOL = CFG["nominal_tolerance"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sensor_terms(recipe, reading, damage, exposed, lip, mimic, params):
    _, quality, masks = recipe
    visible = masks[lip] if exposed else 0
    if reading == "v:0:unknown":
        return params["visual_reject"] if visible else 1.
    _, mask, label = reading.split(":")
    if not visible or int(mask) != visible:
        return 0.
    fake_detail = mimic == 2 or (mimic == 1 and (visible & 2) == 0)
    cue = params["visual_sensitivity"] * quality if damage or fake_detail else params["visual_fp"]
    informative = {"cue":cue, "suspected":(1-cue)*.1, "clear":(1-cue)*.9}
    return (1-params["visual_reject"]) * informative[label]


def independent_reference(params, recipes):
    # The internal-anomaly and contact states marginalize to one for a visual observation.
    @lru_cache(maxsize=None)
    def likelihoods(rate, view, first, second):
        expos = [1-params["exposure"], params["exposure"]]
        lp = params["lip_probability"]
        lips = [1-lp, lp/2, lp/2]
        glob = params["mimic_global_fraction"]
        mimics = [1-rate,rate*(1-glob),rate*glob]
        like = []
        for damage in (0,1):
            terms = [[],[],[]]
            for e,lip,mim in product(range(2),range(3),range(3)):
                weight = expos[e] * lips[lip] * mimics[mim]
                a = sensor_terms(recipes["near"],first,damage,e,lip,mim,params)
                b = sensor_terms(recipes[view],second,damage,e,lip,mim,params)
                for accum, value in zip(terms,(a,b,a*b)):
                    accum.append(weight*value)
            l1, l2, joint = map(math.fsum,terms)
            like.append((l1,l1*l2,joint))
        return tuple(zip(*like))

    def posterior(prior,rate,view,first,second):
        return tuple(prior*l1/((1-prior)*l0 + prior*l1) for l0,l1 in likelihoods(rate,view,first,second))
    return posterior


def boot_reference(deltas, labels):
    # Directly resample specimen rows; the production scorer aggregated multiplicities by matrix multiplication.
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    classes = [deltas[labels==t] for t in (0,1)]
    bs = []
    for start in range(0, CFG["bootstrap_draws"],64):
        k = min(64,CFG["bootstrap_draws"]-start)
        block = np.zeros((k,deltas.shape[1]))
        for array in classes:
            pick = rng.integers(len(array),size=(k,len(array)))
            block += array[pick].sum(axis=1)
        bs.append(block/len(labels))
    return np.percentile(np.concatenate(bs), [2.5,97.5], axis=0)


def main():
    manifest = json.loads((HERE / "server_manifest.json").read_text())["files"]
    for name, (size, want) in manifest.items():
        path = HERE / name
        check(path.stat().st_size == size and sha(path)==want, "server copy " + name)
    src = HERE.parent / CFG["source_study"]
    receipt = json.loads((HERE / "input_receipt.json").read_text())
    check(sha(src/"delivery_manifest.json")==CFG["source_manifest_sha256"], "archive authority")
    for name,(size,want) in receipt["source_files"].items():
        path=src/name
        check(path.stat().st_size==size and sha(path)==want, "local source " + name)
    source = {(r["specimen"],r["second_view"]):r for r in rows(src/"results/single_column_pairs.csv")}
    public = {(r["sample"],r["view"]):r for r in rows(HERE/"public/readings.csv")}
    private = {(r["sample"],r["view"]):r for r in rows(HERE/"evaluation/reference.csv")}
    check(len(source)==len(public)==len(private)==8192 and public.keys()==private.keys(), "pairs")
    ids = sorted({sid for sid,v in public})
    origins = {}
    for (sid,view),r in public.items():
        ev = private[sid,view]
        key = (ev["archive_id"],view)
        ref = source[key]
        check(set(r)=={"sample","view","first","second"} and (r["first"],r["second"],ev["truth"]) ==
              (ref["first"],ref["second"],ref["truth"]), "raw source projection")
        check(sid.isascii() and sid.startswith("S") and sid[1:].isdigit() and
              origins.setdefault(sid,key[0])==key[0], "opaque identifier")
    check(len(ids)==len(set(origins.values()))==2048, "one-to-one opaque map")
    cfg = json.loads((src/"protocol.json").read_text())
    opts = json.loads((src/"results/single_column.json").read_text())["public_candidates"]
    predictor = independent_reference(cfg,{v:opts[v]["recipe"] for v in CFG["views"]})
    conds = list(product(CFG["priors"],CFG["assumed_mimic"],CFG["views"]))
    Y = np.array([int(private[sid,"near"]["truth"]) for sid in ids])
    sid_ix = {sid:i for i,sid in enumerate(ids)}
    cond_ix = {k:i for i,k in enumerate(conds)}
    predictions = {}
    deltas = np.empty((len(ids),len(conds)))
    max_prob = max_nominal = max_scores = max_summary = max_paired = 0.
    for row in rows(RES/"probabilities.csv.gz"):
        sid,v = row["sample"],row["view"]
        p,m = float(row["prior"]),float(row["assumed_mimic"])
        o,ev = public[sid,v],private[sid,v]
        one,ind,shared = predictor(p,m,v,o["first"],o["second"])
        four = [float(row[k]) for k in ("p1_independent","p1_shared","p2_independent","p2_shared")]
        max_prob = max(max_prob,*(abs(a-b) for a,b in zip(four,(one,one,ind,shared))))
        if p==CFG["nominal_prior"] and m==CFG["generating_mimic"]:
            max_nominal = max(max_nominal,abs(ind-float(source[ev["archive_id"],v]["naive"])),
                              abs(shared-float(source[ev["archive_id"],v]["posterior"])))
        key = sid,p,m,v
        check(key not in predictions, "duplicate public prediction")
        predictions[key] = (one,ind,shared)
        y = int(ev["truth"])
        deltas[sid_ix[sid],cond_ix[p,m,v]] = (ind-y)**2 - (shared-y)**2
    check(len(predictions)==2048*len(conds) and max_prob<TOL and max_nominal<TOL,"posterior mismatch")
    # Sums in fixed public sample order. A small tolerance allows different summation methods.
    sum_names = ("L0","L1","L2","gain_01","gain_12")
    count_names = ("improved_01","tied_01","worse_01","improved_12","tied_12","worse_12",
                   "first_unknown_n","second_unknown_n")
    sums = defaultdict(lambda:[0.]*14)
    seen = set()
    for row in rows(RES/"sample_scores.csv.gz"):
        sid,p,m,v = row["sample"],float(row["prior"]),float(row["assumed_mimic"]),row["view"]
        method = row["method"]
        k = (sid,p,m,v,method)
        check(k not in seen,"duplicate score")
        seen.add(k)
        y = int(private[sid,v]["truth"])
        check(int(row["truth"])==y, "wrong scoring truth")
        one,ind,shared = predictions[sid,p,m,v]
        a,b = {"prior_only":(p,p), "independent":(one,ind), "shared":(one,shared)}[method]
        l0,l1,l2 = ((n-y)**2 for n in (p,a,b))
        g1,g2 = l0-l1,l1-l2
        values = (p,a,b,l0,l1,l2,g1,g2)
        max_scores = max(max_scores,*(abs(float(row[h])-x) for h,x in zip(("p0","p1","p2",*sum_names),values)))
        history = public[sid,v]
        truth_group = "buckling" if y else "no_buckling"
        groups = ["all",truth_group]
        if history["first"].endswith(":cue"):
            groups += ["first_cue","first_cue_"+truth_group]
        tol = CFG["gain_tie_tolerance"]
        terms = [1,l0,l1,l2,g1,g2,g1>tol,abs(g1)<=tol,g1< -tol,g2>tol,abs(g2)<=tol,g2< -tol,
                 history["first"]=="v:0:unknown",history["second"]=="v:0:unknown"]
        for group in groups:
            total = sums[p,m,v,method,group]
            for j,x in enumerate(terms):
                total[j] += x
    check(len(seen)==len(predictions)*3 and max_scores<TOL, "sample score mismatch")
    for row in rows(RES/"summary.csv"):
        key = float(row["prior"]),float(row["assumed_mimic"]),row["view"],row["method"],row["group"]
        acc = sums.pop(key)
        n=int(acc[0])
        check(n==int(row["n"]), "group n")
        for field,total in zip(sum_names,acc[1:6]):
            max_summary=max(max_summary,abs(total/n-float(row[field])))
        check(all(int(row[k])==round(a) for k,a in zip(count_names,acc[6:])),"group counts")
        for field, count in (("first_unknown_rate",acc[-2]),("second_unknown_rate",acc[-1])):
            max_summary = max(max_summary,abs(count/n-float(row[field])))
    check(not sums and max_summary<TOL,"group summary mismatch")
    quant=boot_reference(deltas,Y)
    remaining = set(conds)
    for row in rows(RES/"paired_differences.csv"):
        key=float(row["prior"]),float(row["assumed_mimic"]),row["view"]
        remaining.remove(key)
        j=cond_ix[key]
        vals=[deltas[:,j].mean(),deltas[Y==0,j].mean(),deltas[Y==1,j].mean(),quant[0,j],quant[1,j]]
        fields=("independent_minus_shared","difference_no_buckling","difference_buckling","paired_p025","paired_p975")
        max_paired=max(max_paired,*(abs(x-float(row[k])) for k,x in zip(fields,vals)))
    check(not remaining and max_paired<TOL,"paired effects / intervals mismatch")
    examples = json.loads((RES/"cases.json").read_text())
    for cond in examples["extreme_second_gains"]:
        p,m,v=cond["prior"],cond["assumed_mimic"],cond["view"]
        for e in cond["examples"]:
            y=e["truth"]
            gains = []
            for sid in ids:
                if int(private[sid,v]["truth"])==y:
                    a,_,b=predictions[sid,p,m,v]
                    gains.append((a-y)**2-(b-y)**2)
            want=(max(gains) if e["kind"]=="improved" else min(gains))
            sid=e["sample"]
            a,ind,b=predictions[sid,p,m,v]
            check(int(private[sid,v]["truth"])==y and public[sid,v]["first"]==e["first"] and
                  public[sid,v]["second"]==e["second"] and abs(want-e["shared_second_gain"])<TOL and
                  abs((a-y)**2-(b-y)**2-want)<TOL and abs(b-e["final_shared"])<TOL and abs(ind-e["final_independent"])<TOL,
                  "illustrative case mismatch")
    for v,e in examples["same_history_both_truths"].items():
        classified = Counter((public[sid,v]["first"],public[sid,v]["second"],int(private[sid,v]["truth"])) for sid in ids)
        check(e and classified[e["first"],e["second"],0]==e["nonbuckled"] and
              classified[e["first"],e["second"],1]==e["buckled"], "ambiguity example")
    report = dict(status="PASS", source_files_checked=len(receipt["source_files"]),
                  server_files_checked=len(manifest), samples=len(ids), samples_by_truth=dict(Counter(map(int,Y))),
                  paired_input_rows=len(public), condition_view_cells=len(conds),
                  public_prediction_rows=len(predictions), posterior_values=len(predictions)*4,
                  nominal_reference_values=2*len(public), method_sample_rows=len(seen), stage_losses=len(seen)*3,
                  stratified_group_rows=36*3*6, paired_pointwise_intervals=len(conds), bootstrap_draws=CFG["bootstrap_draws"],
                  max_abs_independent_posterior_error=max_prob,max_abs_independent_nominal_error=max_nominal,
                  max_abs_independent_score_error=max_scores,max_abs_summary_error=max_summary,max_abs_effect_or_interval_error=max_paired,
                  tolerance=TOL, server_manifest_sha256=sha(HERE/"server_manifest.json"), audit_code_sha256=sha(Path(__file__)))
    text=json.dumps(report,ensure_ascii=False,indent=2)+"\n"
    (HERE/"独立核验.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
