"""Audit only after reports are sealed. Keep errors and unsupported explicit readings distinct."""
import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from plume import LIGHTS, NOISE, SHOTS, TRANSMIT, digest, source_depth, source_rgb, write_json

BRANCH = {"front":"first", "repeat":"repeat", "side":"side"}
GRADES = ("right","wrong","unknown","off_target","range_unsupported")


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def output_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_original(path):
    spec = importlib.util.spec_from_file_location("original_scorer", path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def majority(values):
    return float(np.mean(values)) if len(values) else 0.


def anchor_support(obs, diag, rgb, depth, source):
    pair, cyan = obs.marks(rgb)
    assert pair is not None
    top, bottom = pair
    width = float(np.median([v[3] for v in pair]))
    assert width == diag["width_px"]
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    rust = ((r-g)>5) & ((g-b)>2) & ((r-b)>14) & (r>42)
    zref = [obs.anchor_depth(v, cyan, depth) for v in pair]
    flags = []
    for _, x, y, w in pair:
        x, y = int(round(x)), int(round(y))
        sl = np.s_[max(0,y-3):y+4,max(0,x-w):x+w+1]
        valid = np.isfinite(depth[sl]) & cyan[sl]
        flags.append(majority(source[sl][valid] == 1))
    return flags, zref, pair, rust, width


def range_fractions(obs, probe, diag, rgb, depth, K, source, target, mode):
    manifest, zref, (top, bottom), rust, width = anchor_support(obs, diag, rgb, depth, source)
    diameter_m = max(.001, width * np.mean(zref) / K[0,0])
    for x, y in diag["anchors_xy"]:
        fractions = [t for t in obs.FRACTIONS if round(top[2]*(1-t)+bottom[2]*t)==y]
        assert len(fractions) == 1
        t = fractions[0]
        center = top[1]*(1-t)+bottom[1]*t
        sigma = obs.SIGMA_M[mode]
        if diag["source"] == "current_depth_and_rgb":
            candidates = obs.row_candidates(rust, depth, y, center, width, sigma)
        else:
            assert diag["source"] == "rgb_markers_depth_edges"
            candidates = probe.edge_candidates(obs, depth, y, center, width, diameter_m, sigma)
        hit = [p for p in candidates if round(p.x) == x]
        assert len(hit) == 1
        c = hit[0]
        start = int(round(c.x - (c.width-1)/2))
        trim = int(c.width*.22)
        sl = np.s_[max(0,y-2):y+3,start+trim:start+int(c.width)-trim]
        valid = np.isfinite(depth[sl])
        assert np.isclose(np.median(depth[sl][valid]), c.z, rtol=0, atol=1e-7)
        manifest.append(majority((target[sl] & (source[sl]==1))[valid]))
    assert len(manifest) == 5
    return manifest


def evaluate_cell(base, lighting, root, method, dust, light, truth, ev, obs, probe):
    cell = root/"records"/method/dust/light
    record = json.loads((cell/"receipt.json").read_text())
    report_file, h5_file = cell/"front/reports.jsonl", cell/"h5/out/prefixes.jsonl"
    assert record["effective_reports_hash"] == digest(report_file) and record["h5_hash"] == digest(h5_file)
    effective = {(r["case"],r["shot"],r["modality"]):r for r in load_rows(report_file)}
    traces = {(r["case"],r["branch"],r["modality"]):r for r in load_rows(h5_file)}
    assert len(effective) == len(traces) == 324
    rows = []
    for cid in sorted(truth):
        spec = truth[cid]
        for shot in SHOTS:
            with np.load(base/"sensor/evaluation"/cid/f"{shot}_mask.npz") as stat:
                target = stat["visible_segment"]
            rgb = None
            for mode in ("rgb", *NOISE):
                reading = effective[cid,shot,mode]
                trace = traces[cid, BRANCH[shot], mode]
                step = trace["first"] if shot == "front" else trace["forced_second"]
                assert step["report"] == reading["report"] and (trace["first"]["report"]==effective[cid,"front","rgb"]["report"])
                diag = reading["diagnostics"]
                shape = reading["report"]["shape"]
                xy = diag["anchors_xy"]
                hits = sum(ev.on_target(target, pt) for pt in xy)
                fr = []
                source_name = diag.get("source","unregistered")
                used = source_name in ("current_depth_and_rgb","rgb_markers_depth_edges")
                if shape in ("unassessed","suspected"):
                    grade = "unknown"
                elif hits < 3:
                    grade = "off_target"
                else:
                    assert shape in ("cue","clear")
                    grade = "right" if (shape=="cue") == spec["bent"] else "wrong"
                    if used:
                        if rgb is None:
                            with Image.open(source_rgb(base,lighting,root,light,dust)/cid/(shot+".png")) as im:
                                rgb = np.asarray(im.convert("RGB"))
                        with np.load(source_depth(base,root,dust)/cid/f"{shot}_{mode}.npz") as geom:
                            depth, K = geom["depth_z_m"], geom["K"]
                        if dust == "none":
                            types = np.isfinite(depth).astype(np.uint8)
                        else:
                            with np.load(root/"provenance"/dust/cid/f"{shot}_{mode}.npz") as prov:
                                types = prov["source_type"]
                        fr = range_fractions(obs,probe,diag,rgb,depth,K,types,target,mode)
                        if min(fr) <= .5:
                            grade = "range_unsupported"
                first_p, final_p = trace["first"]["patch_p"], trace["actual_patch_p"]
                row = dict(method=method,dust=dust,light=light,case=cid,shot=shot,mode=mode,
                           amplitude_mm=spec["amplitude_mm"],occlusion=spec["occlusion"],placement=spec["replicate"],
                           shape=shape,bent=spec["bent"],grade=grade,xy_hits=hits,source=source_name,
                           min_support=min(fr) if fr else "",two_mark_three_target_support="|".join(f"{v:.4f}" for v in fr),
                           h5=trace["actual_decision"],initial_p=trace["initial_patch_p"],first_rgb_p=first_p,
                           actual_p=final_p,change_from_first=final_p-first_p,
                           target_core_visible_fraction=spec["visibility"][shot]["core_visible_fraction"])
                rows.append(row)
    return rows


def summarize(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    summary = []
    for k, group in sorted(grouped.items()):
        counts = Counter(r["grade"] for r in group)
        assert sum(counts[g] for g in GRADES) == len(group)
        h5 = Counter(r["h5"] for r in group)
        summary.append(dict(zip(keys,k), n=len(group), **{g:counts[g] for g in GRADES},
            needs_review=counts["unknown"]+counts["off_target"]+counts["range_unsupported"],
            h5_positive=h5["positive"], h5_undetermined=h5["undetermined"],
            mean_p=float(np.mean([r["actual_p"] for r in group])),max_p=max(r["actual_p"] for r in group)))
    return summary


def transition(index, ids, key, alternate, contrast):
    left = [index[(*alternate,c)] for c in ids]
    right = [index[(*key,c)] for c in ids]
    matrix = Counter((a["grade"],b["grade"]) for a,b in zip(left,right))
    assert sum(matrix.values())==len(ids)==36
    counts = Counter(r["grade"] for r in right)
    return dict(method=key[0],dust=key[1],light=key[2],shot=key[3],mode=key[4],contrast=contrast,n=len(ids),
                corrected_wrong=matrix["wrong","right"],
                wrong_to_unsupported=matrix["wrong","off_target"]+matrix["wrong","range_unsupported"],
                new_wrong=sum(matrix[g,"wrong"] for g in GRADES if g!="wrong"),
                retained_wrong=matrix["wrong","wrong"],
                gained_right=sum(matrix[g,"right"] for g in GRADES if g!="right"),
                lost_right=sum(matrix["right",g] for g in GRADES if g!="right"),
                right=counts["right"],wrong=counts["wrong"],unknown=counts["unknown"],
                identity_or_range_unverified=counts["off_target"]+counts["range_unsupported"],
                needs_review=len(ids)-counts["right"]-counts["wrong"],
                h5_positive=sum(r["h5"]=="positive" for r in right),
                h5_undetermined=sum(r["h5"]=="undetermined" for r in right),
                h5_more_toward_truth=sum((b["actual_p"]-a["actual_p"])*(1 if b["bent"] else -1)>1e-10 for a,b in zip(left,right)),
                h5_more_away_truth=sum((b["actual_p"]-a["actual_p"])*(1 if b["bent"] else -1)<-1e-10 for a,b in zip(left,right)),
                **{f"{a}_to_{b}":matrix[a,b] for a in GRADES for b in GRADES})


def score(base, lighting, root):
    sys.path.insert(0,str(base/"front"))
    sys.path.insert(0,str(lighting/"depth_probe"))
    import observe
    import depth_shape
    assert digest(base/"evaluate.py") == "674c5ce5dc32f20f482e17ced384144f5655dc09c4ae4eac18d31bcdee287e44"
    ev = load_original(base/"evaluate.py")
    records = json.loads((base/"sensor/evaluation/truth.json").read_text())["cases"]
    truth = {r["case_id"]:r for r in records}
    assert len(truth)==36
    result = root/"evaluation"
    result.mkdir(exist_ok=True)
    all_rows = []
    cells = list(product(["primary"],TRANSMIT,LIGHTS)) + [("depth_first",dust,"ev_minus4") for dust in TRANSMIT]
    for method,dust,light in cells:
        all_rows += evaluate_cell(base,lighting,root,method,dust,light,truth,ev,observe,depth_shape)
    idx = {(r["method"],r["dust"],r["light"],r["shot"],r["mode"],r["case"]):r for r in all_rows}
    assert len(idx)==len(all_rows)==len(cells)*324
    output_csv(result/"逐例读数与H5.csv",all_rows)
    output_csv(result/"条件计数.csv",summarize(all_rows,["method","dust","light","shot","mode"]))
    output_csv(result/"按弯度遮挡及尘团位置.csv",summarize(all_rows,["method","dust","light","shot","mode","amplitude_mm","occlusion","placement"]))
    comparisons = []
    for method,dust,light in cells:
        for shot,mode in product(("repeat","side"), ("rgb",*NOISE)):
            key=(method,dust,light,shot,mode)
            contrasts = [("add_depth",(method,dust,light,shot,"rgb"))] if mode!="rgb" else []
            contrasts.append(("first_rgb_to_second",(method,dust,light,"front","rgb")))
            if shot=="side":
                contrasts.append(("repeat_to_side",(method,dust,light,"repeat",mode)))
            if dust!="none":
                contrasts.append(("clear_to_dust",(method,"none",light,shot,mode)))
            for label,alt in contrasts:
                comparisons.append(transition(idx,sorted(truth),key,alt,label))
    output_csv(result/"配对转移.csv",comparisons)
    sides = {c:Counter(r["h5"] for r in all_rows if r["method"]==c and r["shot"]!="front") for c in ("primary","depth_first")}
    write_json(result/"audit_score.json",dict(cells=len(cells),unique_geometries=len(truth),rows=len(all_rows),
               second_eye_h5=sides,grade_categories=list(GRADES),count_contrasts=len(comparisons),
               max_observed_p=max(r["actual_p"] for r in all_rows if r["shot"]!="front")))
    print("SCORE_OK",len(all_rows),sides,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("base","lighting","root"):
        parser.add_argument(key,type=lambda a:Path(a).resolve())
    args=parser.parse_args()
    score(args.base,args.lighting,args.root)
