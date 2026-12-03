"""Post-run input/output integrity and observed noise statistics; no geometry truth."""
import collections
import json
from pathlib import Path
import sys

import numpy as np
from forensics.inference.h5_surface_evidence import SurfaceReport
from make_noise import CONDITIONS


def audit(public, output):
    reports = [json.loads(s) for s in (output/"reports.jsonl").read_text().splitlines()]
    cases = sorted(p.parent.name for p in public.glob("*/ready.json"))
    expected = {(c,s,m) for c in cases for s in ("front","repeat","side") for m in ("rgb","low","high")}
    assert len(cases) == 36
    assert len(reports) == len(expected) and {(r["case"],r["shot"],r["modality"]) for r in reports} == expected
    counts, sources = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for row in reports:
        rep = SurfaceReport.from_wire(row["report"])
        key = row["modality"] + "_" + row["shot"]
        counts[key][rep.shape] += 1
        sources[key][row["diagnostics"].get("source","no mark")] += 1
        for pt,bit in zip(row["diagnostics"]["anchors_xy"],(1,2,4)):
            assert bool(rep.contour_mask & bit) == (pt is not None)

    noise_stats = {}
    for mode in CONDITIONS:
        valid = possible = corr_count = 0
        total = ss = 0.
        moments = np.zeros(5)
        for case in cases:
            for shot in ("front","repeat","side"):
                with np.load(public/case/(shot+".npz")) as src:
                    clean = src["depth_z_m"].astype(float)
                with np.load(output/"noisy"/case/(shot+"_"+mode+".npz")) as obs:
                    err = (obs["depth_z_m"] - clean)*1000
                x = err[np.isfinite(err)]
                possible += int(np.isfinite(clean).sum())
                valid += len(x)
                total += x.sum()
                ss += np.square(x).sum()
                if shot == "front":
                    first = err
                if shot == "repeat":
                    both = np.isfinite(first) & np.isfinite(err)
                    a, b = first[both], err[both]
                    corr_count += len(a)
                    moments += np.array([a.sum(),b.sum(),(a*a).sum(),(b*b).sum(),(a*b).sum()])
        ma,mb,qa,qb,ab = moments / corr_count
        corr = (ab-ma*mb)/np.sqrt((qa-ma*ma)*(qb-mb*mb))
        noise_stats[mode] = dict(valid_requested_samples=possible,observed=valid,missing_fraction=1-valid/possible,
                                mean_error_mm=total/valid,rmse_mm=float(np.sqrt(ss/valid)),
                                front_repeat_same_pixel_error_correlation=float(corr))
    return dict(cases=len(cases),reports=len(reports),shape_counts=counts,source_counts=sources,
                observed_depth_noise=noise_stats)


if __name__ == "__main__":
    public, output = map(Path,sys.argv[1:])
    result = audit(public,output)
    (output/"公开输入核查.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
