"""A4 ranking of human-verified plate zones, with an evaluation-only outcome join."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from forensics.inference.h5_progression_physics import Zone, build_node_table, load_config
from forensics.inference.h5_progression_prior import ProgressionPriorTrust


TIE_SEED = 20261205
CLUSTER_SEED = 20261206
LABEL = {"是": True, "否": False}
EXTENT = {"0": 0, "<25%": 1, "25–50%": 2, ">50%": 3}


def plate_model(specimen):
    """The angles are unwrapped physical sectors, in degrees from the known loading axis."""
    props = specimen["mechanics"]
    diameter, height = props["diameter_m"], props["height_m"]
    edges = (0., .5 * diameter, diameter, 2 * diameter, height)
    if height <= edges[-2]:
        raise ValueError("H4 needs a registered upper edge above 2D")
    faces = sorted(specimen["face_sectors_deg"].items(), key=lambda p: p[1][0])
    if (not faces or abs(faces[-1][1][1] - faces[0][1][0] - 360) > 1e-7
            or any(abs(a[1][1] - b[1][0]) > 1e-7 for a, b in zip(faces, faces[1:]))):
        raise ValueError("face sectors must partition the complete circumference")
    zones = []
    for face, (a, b) in faces:
        if not (math.isfinite(a) and math.isfinite(b) and b > a):
            raise ValueError("invalid physical face")
        a, b = map(math.radians, (a, b))
        for i, (lo, hi) in enumerate(zip(edges, edges[1:]), 1):
            zones.append(Zone(f"{face}:H{i}", specimen["unit_id"], lo, hi, a, b,
                              .5 * diameter * (b-a) * (hi-lo)))
    cfg = load_config("agent")
    phi = {"uniaxial": "L", "biaxial": "B"}[specimen["loading"]]
    cfg.update(specimen=props, longitudinal_cap=False, direction_prior={
        d: float(d == phi) for d in ("T", "B", "L")})
    return build_node_table(zones, cfg)


def ordered(scores, unit, state):
    keys = sorted(scores)
    random.Random(f"{TIE_SEED}|{unit}|{state}").shuffle(keys)
    return sorted(keys, key=scores.get, reverse=True)


def rank_test_plate_zones(rows, specimen):
    """Rank each stage independently. Only scene identity, verified and spall enter inference."""
    stages = defaultdict(dict)
    for row in rows:
        if str(row["verified"]) != "1" or row["unit_id"] != specimen["unit_id"]:
            continue
        state = row["state"]
        if state.startswith("R-") or state in specimen.get("excluded_states", ()):
            continue
        key = f'{row["face"]}:{row["band"]}'
        if key in stages[state]:
            raise ValueError("repeated physical zone in the same stage")
        # A stage/face/band may aggregate multiple photos and one photo may cover four bands.
        # Prefer an audited physical capture grouping to file hashes when supplied.
        sources = row.get("capture_ids") or row.get("source_sha256s") or row.get("file_ids")
        if not sources:
            raise ValueError("verified zone requires its registered source identity")
        stages[state][key] = (row["spall"], frozenset(sources.split("|")))
    if not stages:
        return {}
    table = plate_model(specimen)
    out = {}
    for state, spall in sorted(stages.items()):
        model = ProgressionPriorTrust(table, None)
        used, offered = set(), []
        # Choose the target from identifiers before looking at its spall label.
        # Repeated crops of an exposure must not create independent likelihood factors.
        for key in ordered(dict.fromkeys(spall, 0), specimen["unit_id"], state):
            label, sources = spall[key]
            if key not in model.positions:
                raise ValueError(f"unregistered plate zone {key}")
            if sources & used:
                continue
            used.update(sources)
            if label in LABEL:
                model.apply_far("|".join(sorted(sources)), key, .6, "seen" if LABEL[label] else "not_seen")
                offered.append(key)
        snap = model.snapshot()["adaptive"]
        probs = {key: float(snap["patch"][model.positions[key]]) for key in spall}
        # Phase A assigns a common exposure prior. Use the same joint scores as simulation.
        scores = {r["patch_id"]: r["score"] for r in snap["ranking"] if r["patch_id"] in probs}
        out[state] = dict(patch=probs, score=scores, ranking=ordered(scores, specimen["unit_id"], state),
                          node_hash=table.node_hash, far_targets=offered)
    return out


def _score(ranking, positive):
    first = next(i for i, key in enumerate(ranking, 1) if key in positive)
    return dict(top1=int(first == 1), top2=int(first <= 2), first=first)


def evaluate_a4(rows, specimens):
    verified = [r for r in rows if str(r["verified"]) == "1"]
    stages = []
    missing = []
    for unit in sorted({r["unit_id"] for r in verified}):
        if unit not in specimens:
            missing.append(unit)
            continue
        specimen = specimens[unit]
        if unit != specimen["unit_id"]:
            raise ValueError("unit and mechanics registry disagree")
        subset = [r for r in verified if r["unit_id"] == unit]
        by_stage = defaultdict(list)
        for row in subset:
            by_stage[row["state"]].append(row)
        for state, result in rank_test_plate_zones(subset, specimen).items():
            truth = {f'{r["face"]}:{r["band"]}': LABEL[r["buckled"]] for r in by_stage[state]
                     if r["buckled"] in LABEL}
            ranking = [key for key in result["ranking"] if key in truth]
            positive = {key for key, flag in truth.items() if flag}
            n, m = len(ranking), len(positive)
            entry = dict(unit=unit, state=state, split=specimen["split"], n=n, m=m, unknown=len(by_stage[state])-n,
                         ranked=result, methods={})
            if m:
                fixed = sorted(truth, key=lambda key: (key.rsplit(":", 1)[1], key))
                entry["methods"].update(progression=_score(ranking, positive), fixed=_score(fixed, positive),
                    random=dict(top1=m/n, top2=1-math.comb(n-m, min(2,n))/math.comb(n,min(2,n)),
                                first=(n+1)/(m+1)))
                # Preserve the earlier extent-only analysis on its fully observed stage subset.
                extent = {f'{r["face"]}:{r["band"]}': EXTENT[r["spall_extent"]] for r in by_stage[state]
                          if r.get("spall_extent") in EXTENT}
                if truth.keys() <= extent.keys():
                    entry["methods"]["extent"] = _score(ordered({p:extent[p] for p in truth}, unit, state), positive)
            stages.append(entry)
    metrics = stage_metrics(stages)
    strata = {group: stage_metrics([r for r in stages if r["split"] == group])
              for group in sorted({r["split"] for r in stages})}
    return dict(rows=len(rows), verified=len(verified), missing_specimen_parameters=missing,
                excluded_or_unrankable_verified_rows=len(verified)-sum(r["n"]+r["unknown"] for r in stages),
                stages=stages, metrics=metrics, metrics_by_specimen_split=strata, tie_seed=TIE_SEED, cluster_seed=CLUSTER_SEED)


def stage_metrics(stages):
    metrics = {}
    for method in ("progression", "fixed", "random", "extent"):
        usable = [(r["unit"], r["methods"][method]) for r in stages if method in r["methods"]]
        groups = defaultdict(list)
        for unit, values in usable:
            groups[unit].append([values[k] for k in ("top1","top2","first")])
        result = dict(positive_stages=len(usable), specimens=len(groups), estimates=None,
                      cluster_ci95=None)
        if groups:
            units = sorted(groups)
            masses = np.array([np.sum(groups[k], axis=0) for k in units])
            counts = np.array([len(groups[k]) for k in units])
            result["estimates"] = dict(zip(("top1","top2","first"), masses.sum(axis=0)/counts.sum()))
            if len(units) >= 2:
                draw = np.random.default_rng(CLUSTER_SEED).integers(len(units), size=(2000,len(units)))
                bootstrap = masses[draw].sum(axis=1) / counts[draw].sum(axis=1)[:,None]
                result["cluster_ci95"] = dict(zip(("top1","top2","first"),
                                                  np.quantile(bootstrap, [.025,.975], axis=0).T.tolist()))
        metrics[method] = result
    return metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("zones", type=Path)
    cli.add_argument("--specimens", type=Path, help="JSON keyed by unit_id with independently sourced mechanics")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with args.zones.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream, delimiter="\t"))
    specs = json.loads(args.specimens.read_text()) if args.specimens else {}
    result = evaluate_a4(data, specs)
    result["zones_sha256"] = hashlib.sha256(args.zones.read_bytes()).hexdigest()
    result["specimens_sha256"] = hashlib.sha256(args.specimens.read_bytes()).hexdigest() if specs else None
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
