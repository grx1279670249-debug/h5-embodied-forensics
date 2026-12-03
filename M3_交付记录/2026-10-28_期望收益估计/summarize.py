"""Summaries for spec §3–4: world-level means, bootstrap CIs, 8-world distribution."""
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "remote_run_v1/results"
FROZEN = HERE.parents[0] / "2026-10-28_固定历史基线比较/结果回收/run_v1/comparison/scores/natural_summary.json"
METHODS = ("prior", "independent", "source_mean", "shared")
METRICS = ("observed_area_brier", "global_brier", "variance_gap_observed", "variance_gap_global")
B = 2000

rows = [json.loads(line) for line in (RES / "part_b.jsonl").open()]
by_world = defaultdict(list)
for r in rows:
    by_world[r["world"]].append(r)
assert all(len(v) == 12 for v in by_world.values())
worlds = sorted(by_world)


def world_value(w, method, metric, base=None):
    vals = []
    for r in by_world[w]:
        v = r["methods"][method][metric]
        if base:
            v -= r["methods"][base][metric]
        vals.append(v)
    return st.fmean(vals)


def boot(values, k=None, seed=0):
    rng = random.Random(seed)
    k = k or len(values)
    means = sorted(st.fmean(rng.choices(values, k=k)) for _ in range(B))
    return means[int(.025*B)], means[int(.975*B)-1], means


out = {"worlds": len(worlds), "rows": len(rows), "methods": {}, "differences": {}, "support": {}}
for m in METHODS:
    out["methods"][m] = {met: st.fmean(world_value(w, m, met) for w in worlds) for met in METRICS}
for m in ("independent", "source_mean", "shared"):
    for metric in ("observed_area_brier", "global_brier"):
        vals = [world_value(w, m, metric, "prior") for w in worlds]
        lo, hi, _ = boot(vals, seed=1)
        lo8, hi8, means8 = boot(vals, k=8, seed=2)
        out["differences"][f"{m}-prior:{metric}"] = dict(
            mean=st.fmean(vals), world_sd=st.stdev(vals), ci95=[lo, hi],
            eight_world_95=[lo8, hi8], eight_world_prob_negative=sum(x < 0 for x in means8)/B)

# observed 8-world differences from the frozen comparison
frozen = json.loads(FROZEN.read_text())
out["frozen_reference_note"] = "see 核对与结果说明.md table; compared below by hand"

# support: how often true damage is observed and how many reports it gets
tp_obs = [r["observed_true_positions"] for r in rows]
tp_all = [r["true_positions"] for r in rows]
out["support"] = dict(mean_true_positions=st.fmean(tp_all), mean_observed_true=st.fmean(tp_obs),
                      share_any_truth=st.fmean(r["any_truth"] for r in rows))
# observed-true-positive mean probability, pooled over rows that have one
for m in METHODS:
    v = [r["methods"][m]["observed_true_positive_mean"] for r in rows
         if r["methods"][m]["observed_true_positive_mean"] is not None]
    out["support"][f"{m}_observed_true_mean_probability"] = st.fmean(v)
    out["support"]["rows_with_observed_true"] = len(v)

# per-config shared-prior gain on observed Brier (relative to prior Brier)
cfg = defaultdict(lambda: defaultdict(list))
for r in rows:
    key = (r["illumination"], r["noise"])
    for m in METHODS:
        cfg[key][m].append(r["methods"][m]["observed_area_brier"])
out["per_config_relative_gain_vs_prior"] = {
    f"{k[0]}|{k[1]}": {m: 1 - st.fmean(v[m]) / st.fmean(v["prior"]) for m in METHODS if m != "prior"}
    for k, v in sorted(cfg.items())}

(HERE / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
