"""Score frozen observations and first-stop traces against separate simulation geometry."""
import csv
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "sensor/evaluation"
OUT = ROOT / "evaluation"
MODALITIES = ("rgb", "low", "high")
BRANCHES = ("first", "repeat", "side")
SHOTS = {"first": "front", "repeat": "repeat", "side": "side"}


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def index_unique(data, fields):
    result = {tuple(row[f] for f in fields): row for row in data}
    if len(result) != len(data):
        raise ValueError(f"Duplicate input for {fields}")
    return result


@lru_cache(maxsize=128)
def target_mask(case, shot):
    with np.load(EVAL / case / f"{shot}_mask.npz", allow_pickle=False) as data:
        return data["visible_segment"]


def on_target(mask, coordinate):
    if coordinate is None:
        return False
    x, y = [int(round(v)) for v in coordinate]
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return False
    return bool(mask[max(y-1, 0):min(y+2, h), max(x-1, 0):min(x+2, w)].any())


def summarize(rows):
    positive = sum(row["bent"] for row in rows)
    return {
        "n": len(rows), "bent": positive, "straight": len(rows)-positive,
        "stops": dict(sorted(Counter(x["outcome"] for x in rows).items())),
        "undetermined_bent": sum(x["bent"] and x["outcome"]=="undetermined" for x in rows),
        "undetermined_straight": sum(not x["bent"] and x["outcome"]=="undetermined" for x in rows),
        "single_capture_shape": dict(sorted(Counter(x["shape"] for x in rows).items())),
        "single_capture_grade": dict(sorted(Counter(x["grade"] for x in rows).items())),
        "mean_local_p": float(np.mean([x["patch_p"] for x in rows])),
        "mean_brier": float(np.mean([(x["patch_p"]-int(x["bent"]))**2 for x in rows])),
    }


def compare(left, right):
    rmap = {x["case"]: x for x in right}
    if len(rmap) != len(left) or set(rmap) != {x["case"] for x in left}:
        raise ValueError("Comparisons must be paired by case")
    result = {}
    for key in ("outcome", "grade", "raw_grade"):
        counts = Counter((a[key], rmap[a["case"]][key]) for a in left)
        result[key] = {f"{a}_to_{b}": n for (a,b), n in sorted(counts.items())}
    diff = [(rmap[a["case"]]["patch_p"]-a["patch_p"])*(1 if a["bent"] else -1) for a in left]
    result["posterior_direction"] = dict(toward=sum(v>1e-10 for v in diff),
        away=sum(v < -1e-10 for v in diff), unchanged=sum(abs(v)<=1e-10 for v in diff),
        mean_signed_change=float(np.mean(diff)))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    specs = json.loads((EVAL/"truth.json").read_text())["cases"]
    cases = {x["case_id"]: x for x in specs}
    strata = Counter((x["amplitude_mm"],x["occlusion"]) for x in specs)
    assert len(cases)==len(specs)==36 and len(strata)==12 and set(strata.values())=={3}
    front = index_unique(read_lines(ROOT/"front/reports.jsonl"), ("case","modality","shot"))
    traces = index_unique(read_lines(ROOT/"h5/out/prefixes.jsonl"), ("case","modality","branch"))
    assert len(front)==len(traces)==324
    assert set(traces)==set(itertools.product(cases, MODALITIES, BRANCHES))
    assert set(front)==set(itertools.product(cases, MODALITIES, SHOTS.values()))
    table = []
    by_group = {}
    for mode, branch in itertools.product(MODALITIES, BRANCHES):
        group = []
        for cid, spec in sorted(cases.items()):
            trace = traces[cid,mode,branch]
            shot = SHOTS[branch]
            visits = ["front"] if branch=="first" else ["front", shot]
            terminal_p = trace["actual_patch_p"]
            verdict = trace["actual_decision"]
            assert trace["first"] == traces[cid,mode,"first"]["first"]
            assert verdict in {"positive","undetermined"} and 0 <= terminal_p <= 1
            matches = {}
            points_hit = 0
            for j, view in enumerate(visits):
                f = front[cid,mode,view]
                step = trace["first"] if j==0 else trace["forced_second"]
                assert f["report"] == step["report"] and step["shot"] == view
                points = f["diagnostics"]["anchors_xy"]
                assert len(points) == 3
                points_hit = sum(on_target(target_mask(cid,view), p) for p in points)
                matches[step["capture"]] = f["report"]["shape"]=="cue" and points_hit==3
            shape = f["report"]["shape"]
            bent = bool(spec["bent"])
            assert bent == (spec["amplitude_mm"]>0)
            if shape in {"unassessed","suspected"}:
                raw_grade = grade = "unknown"
            else:
                assert shape in {"cue","clear"}
                raw_grade = "right" if (shape=="cue")==bent else "wrong"
                grade = "off_target" if points_hit<3 else raw_grade
            outcome = "undetermined"
            if verdict=="positive":
                has_support = any(matches[s] for s in trace["actual_support"])
                outcome = ("wrong_straight" if not bent else
                           "right" if has_support else "positive_without_identity_support")
            row = dict(case=cid, amplitude_mm=spec["amplitude_mm"], occlusion=spec["occlusion"],
                       replicate=spec["replicate"], bent=bent, mode=mode, branch=branch,
                       core_visible=spec["visibility"][shot]["core_visible_fraction"],
                       shape=shape, anchors_on_target=points_hit, raw_grade=raw_grade,
                       grade=grade, outcome=outcome, first_stop=trace["actual_first_stop"],
                       patch_p=terminal_p, first_p=trace["first"]["patch_p"],
                       column_p=trace["first"]["column_p"] if len(visits)==1 or trace["actual_first_stop"]==1
                       else trace["forced_second"]["column_p"])
            group.append(row)
        by_group[mode,branch] = group
        table.extend(group)
    with (OUT/"逐例结果.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)

    total, groups, paired = {}, {}, {}
    for (mode,branch), data in by_group.items():
        key=f"{mode}_{branch}"
        total[key]=summarize(data)
        for field in ("occlusion","amplitude_mm"):
            groups[key+"_"+field]={str(v):summarize([r for r in data if r[field]==v])
                                    for v in sorted({r[field] for r in data})}
        if mode!="rgb":
            paired["rgb_to_"+key]=compare(by_group["rgb",branch],data)
        if branch!="first":
            paired[mode+"_first_to_"+branch]=compare(by_group[mode,"first"],data)
        if branch=="side":
            paired[mode+"_repeat_to_side"]=compare(by_group[mode,"repeat"],data)
    document = {"totals":total,"marginals":groups,"paired":paired}
    (OUT/"summary.json").write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
