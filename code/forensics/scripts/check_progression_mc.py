"""T6 continuous-generator check on a complete column, before/after far reports.

Draw complete worlds from WorldSampler's ordinary hinge-first generator in
bounded batches, then reject worlds by their noisy observations. Only after
the count file is in memory are the inference node table and posterior read.
The target is the conditional structural branch because every world follows
the stipulated mechanical law. T6's separate small-example check covers the
Gamma alternative and updated branch odds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

from forensics.inference.h5_progression_physics import DIRECTIONS, load_config, p2_geometry
from forensics.sim.h5_progression_world import WorldSampler, _far_probability


def _interval(k, n, tail):
    # Exact binomial confidence limits, with familywise error bounded by Bonferroni.
    lo = 0. if k == 0 else beta_dist.ppf(tail, k, n-k+1)
    hi = 1. if k == n else beta_dist.isf(tail, k+1, n-k)
    return float(lo), float(hi)


def _registered_evidence(zones):
    # Pick zones from public bounds only. Choose the most transverse-facing bottom
    # and top zones. The patch ID breaks geometric symmetries deterministically.
    def choice(end):
        def priority(i):
            row = zones[i]
            face = abs(math.sin((row.angle0+row.angle1)/2))
            height = row.v0 if end == "bottom" else -row.v1
            return height, -round(face, 12), row.patch_id
        return min(range(len(zones)), key=priority)
    return [(choice("bottom"), .80, "seen"), (choice("top"), .60, "not_seen")]


def check(worlds, seed, batch_size):
    zones = p2_geometry()
    world_cfg = load_config("world")
    sampler = WorldSampler(zones, world_cfg)
    cases = ("unconditional", "bottom_seen_top_not_seen")
    ids = tuple(z.patch_id for z in zones)
    evidence = _registered_evidence(zones)
    outcomes = (["any"] + ["direction/"+d for d in DIRECTIONS] +
                ["patch/"+pid for pid in ids] + ["spall/"+pid for pid in ids])
    counters = {case: np.zeros(len(outcomes), dtype=np.int64) for case in cases}
    accepted = dict.fromkeys(cases, 0)
    world_rng, sensor_rng = (np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(2))
    for start in range(0, worlds, batch_size):
        count = min(worlds-start, batch_size)
        draws = sampler.sample_batch(world_rng, count)
        cells, direction = draws["columns"][0], draws["direction"]
        b, s = cells["b"], cells["s"]
        if np.any(b & ~s) or np.any(cells["e"] & ~s):
            raise AssertionError("the world broke B => S or E => S")
        keep = np.ones(count, dtype=bool)
        for j, q, report in evidence:
            seen = sensor_rng.random(count) < _far_probability(q, s[:,j])
            keep &= seen if report == "seen" else ~seen
        for case, mask in zip(cases, (slice(None), keep)):
            bb, ss, dd = b[mask], s[mask], direction[mask]
            accepted[case] += len(dd)
            counters[case] += np.r_[np.count_nonzero(bb.any(axis=1)),
                                    [np.count_nonzero(dd == d) for d in DIRECTIONS],
                                    bb.sum(axis=0), ss.sum(axis=0)]
    # Inference is intentionally outside the empirical sampling path.
    from forensics.inference.h5_progression_physics import build_node_table
    from forensics.inference.h5_progression_prior import ProgressionPriorTrust
    agent_cfg = load_config("agent")
    table = build_node_table(zones, agent_cfg)
    inference = ProgressionPriorTrust(table)
    if tuple(table.patch_ids) != ids:
        raise ValueError("the registered inference/empirical patch order differs")
    checks = {}
    bound = 0.01
    tail = bound / (2*len(outcomes)*len(cases))
    for case in cases:
        if case != "unconditional":
            for j, q, report in evidence:
                inference.apply_far("fixed-"+str(j), ids[j], q, report)
        posterior = inference.snapshot(include_branches=True)["branches"]["structural"]
        target = np.r_[posterior["any"], [posterior["direction"][d] for d in DIRECTIONS],
                       posterior["patch"], posterior["spall"]]
        tests = {}
        for name, k, p in zip(outcomes, counters[case], target):
            k, n, p = int(k), accepted[case], float(p)
            if n == 0:
                raise ArithmeticError("no worlds passed the registered filter")
            lo, hi = _interval(k, n, tail)
            tests[name] = {"count": k, "empirical": k/n, "posterior": p,
                           "ci": [lo, hi], "in_interval": lo-2e-15 <= p <= hi+2e-15}
        checks[case] = {"accepted_worlds": accepted[case],
                        "outside": [k for k,v in tests.items() if not v["in_interval"]],
                        "metrics": tests}
    return {"schema": "h5.progression.t6_mc.v1", "worlds": worlds, "seed": seed,
            "batch_size": batch_size, "numpy": np.__version__,
            "world_config_sha256": sampler.config_hash, "world_calibrated_mu": sampler.mu,
            "agent_config_sha256": hashlib.sha256(json.dumps(agent_cfg, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest(),
            "agent_calibrated_mu": table.mu_z, "agent_node_table_sha256": table.node_hash,
            "target": "structural branch, complete P2_C1, every registered patch",
            "interval_method": "two-sided exact binomial, Bonferroni across all outcomes and cases",
            "familywise_alpha": bound, "registered_evidence": [
                {"patch_id": ids[j], "quality": q, "report": y} for j,q,y in evidence],
            "checks": checks, "scientific_pass": worlds >= 1_000_000 and all(
                not v["outside"] for v in checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=512052026)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.worlds <= 0 or args.batch_size <= 0:
        parser.error("positive world and batch counts required")
    result = check(args.worlds, args.seed, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({c: {"accepted": r["accepted_worlds"], "outside": len(r["outside"])}
                      for c,r in result["checks"].items()}))
    if not result["scientific_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
