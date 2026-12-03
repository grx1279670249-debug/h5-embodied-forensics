"""Matched-model expected-gain diagnostics for the frozen model-A comparison.

Spec: 任务协议/P2_C1期望收益估计_执行规格_v0.1.md (hash frozen before results).
Part A enumerates every report history at one target position. Part B draws new
train-split development worlds with the original generator and replays the
frozen 8-slot report schedule. Existing source, inputs and results are read only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))

from forensics.inference import h5_fixed_history_baselines as F  # noqa: E402
from forensics.inference import h5_model_a as A  # noqa: E402
from forensics.inference.h5_model_a import JOINT_OUTCOMES  # noqa: E402
from forensics.sim.h5_model_a_world import ModelAWorld  # noqa: E402

RUN = ROOT / "M3_交付记录/2026-10-28_固定历史基线比较/结果回收/run_v1/comparison"
METHODS = ("prior", "independent", "source_mean", "shared")
LIGHTS = ("1", "0.60", "0.20")
NOISES = {"center": ["0.50", "0.05", "0.40", "0.05"], "eta025": ["0.25", "0.075", "0.60", "0.075"],
          "eta075": ["0.75", "0.025", "0.20", "0.025"], "uniform": ["0.25", "0.25", "0.25", "0.25"]}
TARGET = "P2_C1:shell:r02:s0_0"
QUALITIES = ("0.45", "0.60", "0.80")
TOL = 1e-9


def load(path):
    return json.loads(Path(path).read_text())


def frozen():
    manifest = load(RUN / "manifest.json")
    entries = {e["name"]: e for e in manifest["entries"]}
    natural = [e for e in manifest["episodes"] if e.get("kind") == "natural_development"]
    return entries, natural


def payload_for(base, light, noise):
    result = copy.deepcopy(base)
    result["reports"] = []
    result["observation_model"] = {"schema_version": "h5.observation_a.v1",
                                   "illumination": light, "noise_distribution": list(NOISES[noise])}
    return result


def infer(payload, method):
    result = A.infer(payload) if method == "shared" else F.infer(payload, method=method)
    if result["status"] != "ok":
        raise RuntimeError(f"{method}: {result['status']}")
    return result


def report(identity, pid, quality, outcome, slot=0):
    qualification, label = outcome
    return dict(id=identity, patch_id=pid, source_group="visual_0", repeat_group="visual_0:" + pid,
                modality="visual", quality=quality, qualification=qualification, outcome=label)


# ---------------- Part A ----------------

def part_a_cell(args):
    base, light, noise, quality, k = args
    template = payload_for(base, light, noise)
    p0 = infer(template, "prior")
    prior_t, prior_g = p0["patches"][TARGET]["event"], p0["global"]["any_event"]
    total_p = 0.
    loss = {m: [0., 0.] for m in METHODS}
    lr = None
    for history in itertools.product(JOINT_OUTCOMES, repeat=k):
        payload = copy.deepcopy(template)
        payload["reports"] = [report(f"a{i}", TARGET, quality, o) for i, o in enumerate(history)]
        out = {m: infer(payload, m) for m in METHODS}
        ph = math.exp(out["shared"]["log_evidence"])
        total_p += ph
        star_t, star_g = out["shared"]["patches"][TARGET]["event"], out["shared"]["global"]["any_event"]
        for m in METHODS:
            pt, pg = out[m]["patches"][TARGET]["event"], out[m]["global"]["any_event"]
            loss[m][0] += ph * ((pt-star_t)**2 + star_t*(1-star_t))
            loss[m][1] += ph * ((pg-star_g)**2 + star_g*(1-star_g))
    if k == 1:
        logs = F.local_log_likelihoods(dict(template, reports=[report("x", TARGET, quality, JOINT_OUTCOMES[1])]))
        lr_cue = math.exp(logs[TARGET][1]-logs[TARGET][0])
        logs = F.local_log_likelihoods(dict(template, reports=[report("x", TARGET, quality, JOINT_OUTCOMES[3])]))
        lr = dict(buckling_cue=lr_cue, local_no_detection=math.exp(logs[TARGET][1]-logs[TARGET][0]))
    return dict(illumination=light, noise=noise, quality=quality, k=k, history_probability_sum=total_p,
                prior_target=prior_t, prior_global=prior_g,
                expected_brier={m: dict(target=v[0], global_event=v[1]) for m, v in loss.items()},
                likelihood_ratio=lr)


# ---------------- Part B ----------------

def train_seeds(prefix, count):
    out, index = [], 0
    while len(out) < count:
        name = f"{prefix}{index:06d}"
        sha = hashlib.sha256(name.encode()).hexdigest()
        if int(sha[:8], 16) % 10 < 6:
            out.append((name, int(sha[:16], 16)))
        index += 1
    return out


def schedule(entries, episode):
    slots, seen = [], set()
    for name in episode["entries"][1:9]:
        reports = load(RUN / "inputs" / (entries[name]["input_sha256"] + ".json"))["reports"]
        new = [(r["patch_id"], r["quality"]) for r in reports if r["id"] not in seen]
        seen = {r["id"] for r in reports}
        slots.append(new)
    return slots


def simulate(base, seed, light, noise, slots):
    payload = payload_for(base, light, noise)
    world = ModelAWorld(payload, seed)
    reports = []
    for slot, rows in enumerate(slots, 1):
        acquisition = f"gain_slot{slot}:capture"
        for index, (pid, quality) in enumerate(rows):
            obs = world.observe(acquisition, pid, quality, slot_index=slot)
            reports.append(report(f"{acquisition}:report{index:03d}", pid, quality,
                                  (obs["qualification"], obs["outcome"])))
    payload["reports"] = reports
    truth = {pid: cell["b"] for pid, cell in world.snapshot()["cells"].items()}
    return payload, truth


def score(result, truth, areas, observed):
    ps = {p: result["patches"][p]["event"] for p in areas}
    def brier(ids):
        total = math.fsum(areas[p] for p in ids)
        return math.fsum(areas[p]*(ps[p]-truth[p])**2 for p in ids)/total
    pos = [p for p in observed if truth[p]]
    any_truth = any(truth.values())
    return dict(observed_area_brier=brier(observed), full_area_brier=brier(list(areas)),
                global_brier=(result["global"]["any_event"]-any_truth)**2,
                global_probability=result["global"]["any_event"],
                observed_true_positive_mean=(math.fsum(ps[p] for p in pos)/len(pos)) if pos else None)


def part_b_world(args):
    name, seed, base, slots = args
    rows = []
    for light in LIGHTS:
        for noise in NOISES:
            payload, truth = simulate(base, seed, light, noise, slots)
            areas = {p["id"]: float(p["area_m2"]) for p in payload["scope"]["patches"]}
            observed = sorted({r["patch_id"] for r in payload["reports"]})
            out = {m: infer(payload, m) for m in METHODS}
            star = out["shared"]
            row = dict(world=name, illumination=light, noise=noise, any_truth=any(truth.values()),
                       true_positions=sum(truth.values()),
                       observed_true_positions=sum(truth[p] for p in observed),
                       cue_reports=sum(r["outcome"] == "buckling_cue" for r in payload["reports"]),
                       methods={})
            obs_area = math.fsum(areas[p] for p in observed)
            for m in METHODS:
                s = score(out[m], truth, areas, observed)
                s["variance_gap_observed"] = math.fsum(
                    areas[p]*(out[m]["patches"][p]["event"]-star["patches"][p]["event"])**2 for p in observed)/obs_area
                s["variance_gap_global"] = (out[m]["global"]["any_event"]-star["global"]["any_event"])**2
                row["methods"][m] = s
            rows.append(row)
    return rows


def regression(entries, natural, base, slots):
    """Original 8 dev worlds must reproduce frozen reports and cached SH exactly."""
    seeds = dict(train_seeds("model_a_dev_", 8))
    checked, worst = 0, 0.
    noise_name = {tuple(v): k for k, v in NOISES.items()}
    for episode in natural:
        final = entries[episode["entries"][8]]
        frozen_payload = load(RUN / "inputs" / (final["input_sha256"] + ".json"))
        obs = frozen_payload["observation_model"]
        payload, _ = simulate(base, seeds[episode["base_scene_id"]], obs["illumination"],
                              noise_name[tuple(obs["noise_distribution"])], slots)
        key = lambda r: (r["patch_id"], r["quality"], r["qualification"], r["outcome"])
        if sorted(map(key, payload["reports"])) != sorted(map(key, frozen_payload["reports"])):
            raise SystemExit(f"report regression failed: {episode['id']}")
        cached = load(RUN / "cached_shared" / (final["input_sha256"] + ".json"))
        fresh = infer(payload, "shared")
        diffs = [abs(fresh["global"]["any_event"]-cached["global"]["any_event"])]
        diffs += [abs(fresh["patches"][p]["event"]-cached["patches"][p]["event"]) for p in cached["patches"]]
        worst = max(worst, max(diffs))
        if max(diffs) > TOL:
            raise SystemExit(f"SH regression failed: {episode['id']} {max(diffs)}")
        checked += 1
    return dict(episodes=checked, reports_identical=True, max_shared_abs_difference=worst, tolerance=TOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries, natural = frozen()
    base = load(RUN / "inputs" / (entries[natural[0]["entries"][0]]["input_sha256"] + ".json"))
    slots = schedule(entries, natural[0])
    for episode in natural:
        if schedule(entries, episode) != slots:
            raise SystemExit("schedule differs across frozen episodes")
    start = time.process_time(), time.time()

    reg = regression(entries, natural, base, slots)
    (out / "regression.json").write_text(json.dumps(reg, indent=2))
    print("regression", reg, flush=True)

    cells = [(base, l, n, q, k) for l in LIGHTS for n in NOISES for q in QUALITIES for k in (1, 2, 3)]
    with ProcessPoolExecutor(args.workers) as pool:
        part_a = list(pool.map(part_a_cell, cells))
    bad = [c for c in part_a if abs(c["history_probability_sum"]-1) > TOL]
    if bad:
        raise SystemExit(f"history probabilities do not sum to one: {len(bad)}")
    (out / "part_a.json").write_text(json.dumps(part_a, indent=1))
    print("part A done", flush=True)

    worlds = train_seeds("model_a_gain_", args.worlds)
    with ProcessPoolExecutor(args.workers) as pool, (out / "part_b.jsonl").open("w") as stream:
        for rows in pool.map(part_b_world, [(n, s, base, slots) for n, s in worlds], chunksize=4):
            for row in rows:
                stream.write(json.dumps(row) + "\n")
    children = os.times()
    resources = dict(parent_cpu_s=time.process_time()-start[0], wall_s=time.time()-start[1],
                     children_cpu_s=children.children_user+children.children_system,
                     python=sys.version, worlds=args.worlds, workers=args.workers)
    (out / "resources.json").write_text(json.dumps(resources, indent=2))
    print(resources, flush=True)


if __name__ == "__main__":
    main()
