"""Describe the preassigned plume placements after grading the sealed predictions."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from make_ranges import intersect
from plume import SHOTS, bounds, extinction, write_json


def load_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def csv_out(path, rows):
    with path.open("w", encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inspect(base, root):
    ev=root/"evaluation"
    trial=load_csv(ev/"逐例读数与H5.csv")
    truth=json.loads((base/"sensor/evaluation/truth.json").read_text())["cases"]
    rays={}
    for spec in truth:
        c=spec["case_id"]
        for s in SHOTS:
            with np.load(base/"sensor/public"/c/(s+".npz")) as cam:
                _,_,length=intersect(cam["depth_z_m"],cam["K"],cam["c2w"],bounds(spec["replicate"]))
            with np.load(base/"sensor/evaluation"/c/(s+"_mask.npz")) as masks:
                selected=length[masks["visible_segment"]]
            assert selected.size
            rays[c,s]=dict(crossed=float(np.mean(selected>1e-8)),length=float(selected.mean()),
                          mean_T_heavy=float(np.exp(-extinction("heavy")*selected).mean()))
    groups=defaultdict(list)
    for r in trial:
        if r["shot"]!="front" and r["dust"]!="none":
            key=tuple(r[x] for x in ("method","light","dust","shot","mode","placement"))
            groups[key].append(r)
    rows=[]
    for k,g in sorted(groups.items()):
        assert len(g)==12
        cnt=Counter(r["grade"] for r in g)
        props=[rays[r["case"],r["shot"]]["crossed"] for r in g]
        mc=[rays[r["case"],r["shot"]]["mean_T_heavy"] for r in g]
        rows.append(dict(zip(("method","light","dust","shot","mode","placement"),k),n=len(g),
                         target_rays_in_plume_min=min(props),target_rays_in_plume_max=max(props),
                         min_mean_target_T_in_heavy=min(mc),max_mean_target_T_in_heavy=max(mc),
                         right=cnt["right"],wrong=cnt["wrong"],unknown=cnt["unknown"],
                         unsupported=cnt["off_target"]+cnt["range_unsupported"]))
    csv_out(ev/"逐机位穿尘与判读.csv",rows)
    chosen=[r for r in rows if r["mode"]=="low" and r["dust"]=="heavy"
            and (r["method"],r["light"]) in (("primary","ev0"),("primary","ev_minus2"),("depth_first","ev_minus4"))]
    write_json(ev/"重尘分位置.json",dict(note="Descriptive optical-path check on preassigned placements. Fraction uses every solid-visible target pixel.",
                                     rows=chosen))
    for r in chosen:
        print(r["method"],r["light"],r["shot"],r["placement"],round(r["target_rays_in_plume_min"],3),
              round(r["target_rays_in_plume_max"],3),r["right"],r["wrong"],r["unknown"],r["unsupported"])


if __name__=="__main__":
    inspect(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
