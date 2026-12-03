"""Reapply the November 29 scoring contract and compare the same cases across light levels."""
import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


LEVELS = ("ev0", "ev_minus2", "ev_minus4")
MODES = ("rgb", "low", "high")
BRANCH_FOR_SHOT = {"front":"first", "repeat":"repeat", "side":"side"}


def read_json(path):
    return json.loads(path.read_text())


def load_scoring(path):
    spec = importlib.util.spec_from_file_location("original_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(root, base):
    scorer = load_scoring(base/"evaluate.py")
    scorer.EVAL = base/"sensor/evaluation"
    score_root = root/"evaluation"
    score_root.mkdir(exist_ok=True)
    full = {}
    audit = {}
    for level in LEVELS:
        folder = base if level=="ev0" else root/level
        scorer.ROOT = folder
        scorer.OUT = score_root/level
        scorer.main()
        checkpoint = read_json(folder/"h5/out/checkpoint.json")
        if checkpoint != read_json(base/"h5/out/checkpoint.json"):
            raise ValueError("H5 changed across light levels")
        reports_file = folder/"front/reports.jsonl"
        trace_source = folder/"h5/out/manifest.json"
        assert read_json(trace_source)["input_sha256"]==digest(reports_file)
        reports = scorer.index_unique(scorer.read_lines(reports_file), ("case","modality","shot"))
        with (scorer.OUT/"逐例结果.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            br = row["branch"]
            rep = reports[row["case"],row["mode"],scorer.SHOTS[br]]
            row["light"] = level
            row["marked_target"] = bool(rep["report"]["surface_mask"])
            row["used_depth"] = rep["diagnostics"].get("source") == "current_depth_and_rgb"
            full[level,row["mode"],br,row["case"]]=row
        audit[level] = {"input_reports_sha256":digest(reports_file),"h5_trace_sha256":digest(folder/"h5/out/prefixes.jsonl"),
                        "rows":len(rows)}
    assert len(full)==36*3*3*3
    ids = sorted(set(k[3] for k in full))
    assert len(ids)==36
    all_groups = {}
    for level in LEVELS:
        for br in ("first","repeat","side"):
            for mode in MODES:
                group = [full[level,mode,br,c] for c in ids]
                pure = [full[level,"rgb",br,c] for c in ids]
                bright = [full["ev0",mode,br,c] for c in ids]
                entry = {"n":len(group),"grade":dict(Counter(r["grade"] for r in group)),
                         "stops":dict(Counter(r["outcome"] for r in group)),
                         "registered":sum(r["marked_target"] for r in group),
                         "used_depth":sum(r["used_depth"] for r in group)}
                for name, ref in (("same_rgb_to_method",pure),("bright_to_this_light",bright)):
                    entry[name] = dict(Counter(f'{a["grade"]}_to_{b["grade"]}' for a,b in zip(ref,group)))
                entry["by_occlusion"]={k:dict(Counter(r["grade"] for r in group if r["occlusion"]==k))
                                       for k in ("low","mid","high")}
                all_groups[f"{level}/{mode}/{br}"]=entry
    with (score_root/"全部光照逐例结果.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(next(iter(full.values()))))
        w.writeheader()
        w.writerows(full[k] for k in sorted(full))
    (score_root/"明暗配对汇总.json").write_text(json.dumps({"audit":audit,"groups":all_groups},
        ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    args=parser.parse_args()
    score(Path(__file__).resolve().parent,args.base.resolve())
