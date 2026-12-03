"""Replay a frozen two-view experiment. Run prepare, predict and score as separate processes."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import random
import runpy
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "settings.json").read_text())
OLD = HERE.parent / CFG["source_study"]
PUBLIC, EVAL, RESULTS = (HERE / name for name in ("public", "evaluation", "results"))
PRIORS, RATES, VIEWS = CFG["priors"], CFG["assumed_mimic"], CFG["views"]
METHODS = CFG["methods"]
PROB_FIELDS = ["p1_independent", "p1_shared", "p2_independent", "p2_shared"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


@contextmanager
def csv_writer(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        if path.suffix == ".gz":
            with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=4) as gz:
                with io.TextIOWrapper(gz, encoding="utf-8", newline="") as txt:
                    writer = csv.writer(txt, lineterminator="\n")
                    writer.writerow(fields)
                    yield writer
        else:
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as txt:
                writer = csv.writer(txt, lineterminator="\n")
                writer.writerow(fields)
                yield writer
    tmp.replace(path)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def prepare():
    manifest = OLD / "delivery_manifest.json"
    check(sha(manifest) == CFG["source_manifest_sha256"], "source manifest")
    expected = json.loads(manifest.read_text())["files"]
    names = ["protocol.json", "results/single_column.json", "results/single_column_pairs.csv",
             "results/single_column_summary.csv", "frozen_source/code/forensics/inference/h5_view_evidence.py"]
    for name in names:
        source = OLD / name
        check([source.stat().st_size, sha(source)] == expected[name], "changed " + name)
    protocol = json.loads((OLD / names[0]).read_text())
    fixture = json.loads((OLD / names[1]).read_text())
    model = runpy.run_path(str(OLD / names[-1]))
    channel = {key: protocol[key] for key in model["Channel"].__dataclass_fields__}
    check(channel["mimic"] == CFG["generating_mimic"], "generator mimic")
    recipes = {v: fixture["public_candidates"][v]["recipe"] for v in VIEWS}
    data = list(read_csv(OLD / names[2]))
    old_ids = sorted({r["specimen"] for r in data})
    random.Random(CFG["assignment_seed"]).shuffle(old_ids)
    opaque = {old: f"S{n:04d}" for n, old in enumerate(old_ids, 1)}
    pairs, sample_info = {}, {}
    for row in data:
        sid, view = opaque[row["specimen"]], row["second_view"]
        check(view in VIEWS and (sid, view) not in pairs, "duplicate / unexpected branch")
        first_and_y = (row["first"], int(row["truth"]))
        check(sample_info.setdefault(sid, first_and_y) == first_and_y, "fork has different first reading")
        pairs[sid, view] = row
    check(len(pairs) == 8192 and Counter(y for _, y in sample_info.values()) == {0: 1024, 1: 1024},
          "incomplete fixture")
    save_json(PUBLIC / "channel.json", {"channel": channel, "recipes": recipes})
    (PUBLIC / "frozen_channel.py").write_bytes((OLD / names[-1]).read_bytes())
    with csv_writer(PUBLIC / "readings.csv", ["sample", "view", "first", "second"]) as pub, \
         csv_writer(EVAL / "reference.csv", ["sample", "view", "truth", "archive_id", "nominal_shared",
                                               "nominal_independent"]) as ref:
        for sid in sorted(sample_info):
            for view in VIEWS:
                row = pairs[sid, view]
                pub.writerow([sid, view, row["first"], row["second"]])
                ref.writerow([sid, view, row["truth"], row["specimen"], row["posterior"], row["naive"]])
    save_json(HERE / "input_receipt.json", {
        "fixture": fixture["fixture"], "samples": len(sample_info), "paired_records": len(pairs),
        "authors_protocol_sha": CFG["approved_protocol_sha256"], "source_manifest_sha": sha(manifest),
        "source_files": {name: expected[name] for name in names},
        "public_files": {p.name: sha(p) for p in sorted(PUBLIC.iterdir()) if p.is_file()},
        "evaluation_sha": sha(EVAL / "reference.csv")})


def make_predictor(model, prior, channel, recipes):
    @lru_cache(maxsize=None)
    def predict_pair(view, first, second):
        # Both root IDs belong only to this two-capture branch. No sample ID or label enters the estimator.
        ev = model["Evidence"]({"target": prior}, channel)
        ev.update("target", "capture-A", recipes["near"], first)
        ind1, shared1 = ev.independent["target"], ev.probability("target")
        check(abs(ind1 - shared1) < CFG["nominal_tolerance"], "single-reading disagreement")
        check(ev.update("target", "capture-B", recipes[view], second), "missing second capture")
        ind2, shared2 = ev.independent["target"], ev.probability("target")
        check(not ev.update("target", "capture-B", recipes[view], second), "counted a retransmission")
        check((ev.independent["target"], ev.probability("target")) == (ind2, shared2), "retransmission changed belief")
        return ind1, shared1, ind2, shared2
    return predict_pair


def predict():
    model = runpy.run_path(str(PUBLIC / "frozen_channel.py"))
    config = json.loads((PUBLIC / "channel.json").read_text())
    base = model["Channel"](**config["channel"])
    recipes = {v: (mode, q, tuple(masks)) for v, (mode, q, masks) in config["recipes"].items()}
    rows = list(read_csv(PUBLIC / "readings.csv"))
    check(len(rows) == 8192 and set(rows[0]) == {"sample", "view", "first", "second"}, "prediction input schema")
    count = unique_calculations = 0
    with csv_writer(RESULTS / "probabilities.csv.gz", ["sample", "view", "prior", "assumed_mimic", *PROB_FIELDS]) as out:
        for p in PRIORS:
            for r in RATES:
                branch = make_predictor(model, p, replace(base, mimic=r), recipes)
                for row in rows:
                    probs = branch(row["view"], row["first"], row["second"])
                    out.writerow([row["sample"], row["view"], p, r, *probs])
                    count += 1
                unique_calculations += branch.cache_info().misses
    check(count == 73728, "prediction grid")
    save_json(RESULTS / "prediction_receipt.json", {"total_rows": count, "unique_condition_histories": unique_calculations,
              "public_readings_sha": sha(PUBLIC / "readings.csv"), "public_channel_sha": sha(PUBLIC / "channel.json"),
              "inference_code_sha": sha(PUBLIC / "frozen_channel.py"), "prediction_sha": sha(RESULTS / "probabilities.csv.gz")})


def bootstrap_intervals(values, labels):
    # Matrix axes are specimen and condition. Each draw reuses the same resampled specimen indices in all cells.
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    per_class = [np.flatnonzero(labels == y) for y in (0, 1)]
    draws = []
    for start in range(0, CFG["bootstrap_draws"], 64):
        size = min(64, CFG["bootstrap_draws"] - start)
        total = np.zeros((size, values.shape[1]))
        for indices in per_class:
            n = len(indices)
            picks = rng.integers(n, size=(size, n))
            weights = np.stack([np.bincount(pick, minlength=n) for pick in picks])
            total += weights @ values[indices]
        draws.append(total / len(labels))
    return np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)


def case_examples(sample_ids, y, first, second, s1, s2, i2):
    gain = (s1-y)**2 - (s2-y)**2
    selected = []
    for val in (0, 1):
        for name, direction in (("improved", 1), ("worsened", -1)):
            candidates = np.flatnonzero((y == val) & (direction*gain > CFG["gain_tie_tolerance"]))
            if not len(candidates):
                continue
            j = candidates[np.argmax(direction*gain[candidates])]
            selected.append(dict(kind=name, sample=sample_ids[j], truth=val, first=first[j], second=second[j],
                                first_shared=float(s1[j]), final_shared=float(s2[j]),
                                final_independent=float(i2[j]), shared_second_gain=float(gain[j])))
    return selected


def ambiguous_example(sample_ids, y, first, second, s1, s2):
    counts = Counter(zip(first, second, map(int, y)))
    mixed = [(a, b) for a, b, t in counts if t == 0 and counts[a,b,1]]
    if not mixed:
        return None
    a,b = min(mixed, key=lambda key: (-(counts[*key,0] + counts[*key,1]), key))
    ids = [next(j for j in range(len(y)) if (first[j], second[j], y[j]) == (a,b,t)) for t in (0,1)]
    return dict(first=a, second=b, nonbuckled=counts[a,b,0], buckled=counts[a,b,1],
                example_samples=[sample_ids[j] for j in ids], shared_after_first=float(s1[ids[0]]),
                shared_after_second=float(s2[ids[0]]))


def score():
    source = {(r["sample"],r["view"]): r for r in read_csv(PUBLIC / "readings.csv")}
    reference = {(r["sample"],r["view"]): r for r in read_csv(EVAL / "reference.csv")}
    check(source.keys() == reference.keys() and len(source) == 8192, "scoring joins")
    ids = sorted({sid for sid, _ in source})
    idx = {sid: j for j, sid in enumerate(ids)}
    y = np.array([int(reference[sid,"near"]["truth"]) for sid in ids])
    n = len(ids)
    grid = np.full((len(PRIORS),len(RATES),len(VIEWS),n,4), np.nan)
    for row in read_csv(RESULTS / "probabilities.csv.gz"):
        target = grid[PRIORS.index(float(row["prior"])), RATES.index(float(row["assumed_mimic"])),
                      VIEWS.index(row["view"]),idx[row["sample"]]]
        check(np.isnan(target).all(), "duplicate prediction")
        target[:] = [float(row[name]) for name in PROB_FIELDS]
    check(np.isfinite(grid).all() and np.all((grid >= 0) & (grid <= 1)), "incomplete or invalid probabilities")
    first = np.array([source[sid, "near"]["first"] for sid in ids])
    cue = np.char.endswith(first, ":cue")
    check([int(np.sum(cue & (y==t))) for t in (0,1)] == [20,372], "first-cue denominators")
    groups = {"all": np.ones(n, dtype=bool), "no_buckling": y==0, "buckling": y==1, "first_cue": cue,
              "first_cue_no_buckling": cue & (y==0), "first_cue_buckling": cue & (y==1)}
    keys, deltas, diff_rows, cases, ambiguous = [], [], [], [], {}
    score_fields = ["sample","view","prior","assumed_mimic","method","truth","p0","p1","p2",
                    "L0","L1","L2","gain_01","gain_12"]
    sum_fields = ["prior","assumed_mimic","view","method","group","n","L0","L1","L2","gain_01","gain_12",
                  "improved_01","tied_01","worse_01","improved_12","tied_12","worse_12",
                  "first_unknown_n","second_unknown_n","first_unknown_rate","second_unknown_rate"]
    nominal_max = 0.
    with csv_writer(RESULTS / "sample_scores.csv.gz",score_fields) as scored, \
         csv_writer(RESULTS / "summary.csv",sum_fields) as summary:
        for pi,p in enumerate(PRIORS):
            p0 = np.full(n,p)
            for mi,m in enumerate(RATES):
                for vi,v in enumerate(VIEWS):
                    ind1, sh1, ind2, sh2 = grid[pi,mi,vi].T
                    second = np.array([source[sid,v]["second"] for sid in ids])
                    unknown1, unknown2 = first == "v:0:unknown", second == "v:0:unknown"
                    d = (ind2-y)**2 - (sh2-y)**2
                    keys.append((p,m,v)); deltas.append(d)
                    diff_rows.append([float(d.mean()),float(d[y==0].mean()),float(d[y==1].mean())])
                    if m == CFG["generating_mimic"]:
                        cases.append(dict(prior=p,assumed_mimic=m,view=v,examples=case_examples(ids,y,first,second,sh1,sh2,ind2)))
                        if p == CFG["nominal_prior"]:
                            ambiguous[v] = ambiguous_example(ids,y,first,second,sh1,sh2)
                            for got, label in ((ind2,"nominal_independent"),(sh2,"nominal_shared")):
                                old = np.array([float(reference[sid,v][label]) for sid in ids])
                                nominal_max = max(nominal_max,float(np.max(np.abs(old-got))))
                    for method,(p1,p2) in zip(METHODS,((p0,p0),(ind1,ind2),(sh1,sh2))):
                        L0, L1, L2 = (p0-y)**2, (p1-y)**2, (p2-y)**2
                        g1, g2 = L0-L1, L1-L2
                        for j,sid in enumerate(ids):
                            scored.writerow([sid,v,p,m,method,int(y[j]),p,p1[j],p2[j],L0[j],L1[j],L2[j],g1[j],g2[j]])
                        for group,mask in groups.items():
                            ng = int(mask.sum())
                            metrics = [float(a[mask].mean()) for a in (L0,L1,L2,g1,g2)]
                            gain_counts = []
                            for gains in (g1[mask],g2[mask]):
                                tol = CFG["gain_tie_tolerance"]
                                gain_counts.extend([int(sum(gains>tol)),int(sum(abs(gains)<=tol)),int(sum(gains< -tol))])
                            u1,u2 = int(unknown1[mask].sum()),int(unknown2[mask].sum())
                            summary.writerow([p,m,v,method,group,ng,*metrics,*gain_counts,u1,u2,u1/ng,u2/ng])
    check(nominal_max <= CFG["nominal_tolerance"], "archived nominal predictions")
    intervals = bootstrap_intervals(np.stack(deltas,axis=1),y)
    with csv_writer(RESULTS / "paired_differences.csv",["prior","assumed_mimic","view","n","independent_minus_shared",
                    "difference_no_buckling","difference_buckling","paired_p025","paired_p975"]) as out:
        for j,key in enumerate(keys):
            out.writerow([*key,n,*diff_rows[j],intervals[0,j],intervals[1,j]])
    save_json(RESULTS / "cases.json", {"extreme_second_gains":cases, "same_history_both_truths":ambiguous})
    save_json(RESULTS / "score_receipt.json", {"condition_view_cells":len(keys), "samples":n, "paired_input_rows":len(source),
              "sample_method_rows":len(keys)*len(METHODS)*n, "nominal_checked_probabilities":len(source)*2,
              "nominal_max_abs_difference":nominal_max,"bootstrap_draws":CFG["bootstrap_draws"],
              "interval":CFG["interval"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare","predict","score"))
    {"prepare":prepare,"predict":predict,"score":score}[parser.parse_args().stage]()
