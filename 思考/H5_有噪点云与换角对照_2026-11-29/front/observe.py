"""Convert one current camera acquisition to a v2 SurfaceReport without scene labels."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from forensics.inference.h5_surface_evidence import SurfaceReport


FRACTIONS = np.linspace(.06, .94, 41)
THIRDS = ((.12, .32), (.40, .60), (.68, .88))
SIGMA_M = {"low": .0015, "high": .007}


@dataclass
class Center:
    x: float
    y: int
    z: float
    width: float


def marks(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    cyan = np.minimum(g, b) - r > 9
    components, count = ndi.label(cyan)
    anchors = []
    for label, box in enumerate(ndi.find_objects(components, count), 1):
        if box is None:
            continue
        h = box[0].stop - box[0].start
        w = box[1].stop - box[1].start
        yy, xx = np.where(components[box] == label)
        if len(xx) >= 6 and 3 <= w <= rgb.shape[1] * .15 and w >= h:
            anchors.append((len(xx), float(np.mean(xx) + box[1].start),
                            float(np.mean(yy) + box[0].start), w))
    if len(anchors) < 2:
        return None, cyan
    # Retrieve the largest pair at different heights, avoiding isolated cyan speckle.
    pairs = [(a[0] + b[0], a, b) for a in anchors for b in anchors
             if b[2] - a[2] > .15 * rgb.shape[0] and abs(a[1] - b[1]) <= .18 * rgb.shape[1]]
    if not pairs:
        return None, cyan
    _, top, bottom = max(pairs, key=lambda p:p[0])
    return (top, bottom), cyan


def runs(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return zip(bounds[::2], bounds[1::2])


def anchor_depth(mark, cyan, depth):
    _, x, y, width = mark
    y, x = int(round(y)), int(round(x))
    ys = slice(max(0, y - 3), y + 4)
    xs = slice(max(0, x - width), x + width + 1)
    samples = depth[ys, xs][cyan[ys, xs]]
    valid = samples[np.isfinite(samples)]
    return float(np.median(valid)) if len(valid) >= 3 else np.nan


def finite_median(values):
    valid = values[np.isfinite(values)]
    return float(np.median(valid)) if len(valid) else np.nan


def row_candidates(rust, depth, y, center, diameter, sigma):
    left = max(0, int(center - 5 * diameter))
    right = min(rust.shape[1], int(center + 5 * diameter + 1))
    color = np.sum(rust[max(0,y-1):y+2, left:right], axis=0) >= 2
    color = ndi.binary_closing(color, structure=np.ones(3, dtype=bool))
    if depth is not None:
        patch = depth[max(0,y-2):y+3, left:right]
        profile = np.array([finite_median(patch[:,i]) for i in range(patch.shape[1])])
        good = np.isfinite(profile)
        if good.sum() < 2:
            return []
        profile = np.interp(np.arange(len(profile)), np.where(good)[0], profile[good])
        smooth = ndi.median_filter(profile, size=3, mode="nearest")
    candidates = []
    for start, end in runs(color):
        splits = []
        if depth is not None:
            # Split a 2D merged steel silhouette if a persistent range edge separates it.
            splits = (np.flatnonzero(np.abs(np.diff(smooth[start:end])) > max(.010, 3.25*sigma))
                      + start + 1).tolist()
        for a, b in zip([start, *splits], [*splits, end]):
            w = b-a
            if not .58*diameter <= w <= 1.65*diameter:
                continue
            x = (a+b-1)/2 + left
            z = 0.
            if depth is not None:
                # Use measured front surface samples, not an inferred object centerline.
                trim = int(w * .22)
                z = finite_median(patch[:,a+trim:b-trim])
                if not np.isfinite(z) or np.sum(np.isfinite(patch[:,a:b])) < .30 * patch[:,a:b].size:
                    continue
            candidates.append(Center(x,y,z,w))
    return candidates


def walk(rows, mark, z_origin, diameter, diameter_m, sigma, has_depth):
    previous = Center(mark[1], int(round(mark[2])), z_origin, diameter)
    outcome = []
    missing = 0
    for candidates in rows:
        ranked = []
        for c in candidates:
            dx = abs(c.x-previous.x)/diameter
            dz = abs(c.z-previous.z)/diameter_m if has_depth else 0.
            if dx > min(2.5, .75+.40*missing):
                continue
            if has_depth and dz > min(3.4, .85+.40*missing) + 2*sigma/diameter_m:
                continue
            disagreement = dx + .82*dz + .55*abs(c.width/diameter-1)
            ranked.append((disagreement, c))
        selected = min(ranked, key=lambda x:x[0])[1] if ranked else None
        outcome.append(selected)
        if selected:
            previous, missing = selected, 0
        else:
            missing += 1
    return outcome


def track(rgb, anchor_pair, cyan, depth=None, K=None, sigma=0.):
    top, bottom = anchor_pair
    diameter = float(np.median([top[3], bottom[3]]))
    has_depth = depth is not None
    reference = [anchor_depth(m, cyan, depth) for m in (top,bottom)] if has_depth else [0.,0.]
    empty = dict(trace_xy=[], anchors_xy=[None]*3, marker_xy=[[m[1],m[2]] for m in (top,bottom)],
                 contour_mask=0, shape="unassessed", deviation_D=None, deadband_D=None)
    if has_depth and not np.all(np.isfinite(reference)):
        return empty
    diameter_m = diameter*np.mean(reference)/K[0,0] if has_depth else 1.
    diameter_m = max(diameter_m, .001)
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    rust = ((r-g)>5) & ((g-b)>2) & ((r-b)>14) & (r>42)
    rows = []
    for t in FRACTIONS:
        x = top[1]*(1-t)+bottom[1]*t
        y = round(top[2]*(1-t)+bottom[2]*t)
        rows.append(row_candidates(rust, depth, y, x, diameter, sigma))
    fwd = walk(rows, top, reference[0], diameter, diameter_m, sigma, has_depth)
    rev = walk(reversed(rows), bottom, reference[1], diameter, diameter_m, sigma, has_depth)[::-1]
    accepted = {i:c for i,(c,d) in enumerate(zip(fwd,rev))
                if c is not None and d is not None and c is d}
    trace = [[int(round(c.x)),c.y] for c in accepted.values()]
    representatives = []
    for lo,hi in THIRDS:
        members = [i for i in accepted if lo <= FRACTIONS[i] <= hi]
        requested = np.sum((FRACTIONS>=lo) & (FRACTIONS<=hi))
        if len(members) >= .55 * requested:
            chosen = min(members, key=lambda i:abs(FRACTIONS[i] - (lo+hi)/2))
            pt = accepted[chosen]
            representatives.append([int(round(pt.x)),pt.y])
        else:
            representatives.append(None)
    mask = sum(1<<i for i,pt in enumerate(representatives) if pt is not None)
    result = dict(empty, trace_xy=trace, anchors_xy=representatives, contour_mask=mask,
                  matched_rows=len(trace), width_px=diameter)
    if mask != 7:
        return result
    # Apparent 2-D displacement in RGB, true 3-D front-surface chord with depth.
    # All three samples must be supported; an incomplete track stays unassessed.
    def point(x,y,z):
        if not has_depth:
            return np.array([x,y])
        return np.array([(x-K[0,2])*z/K[0,0], (y-K[1,2])*z/K[1,1], z])
    a = point(top[1],top[2],reference[0])
    btm = point(bottom[1],bottom[2],reference[1])
    axis = (btm-a)/max(np.linalg.norm(btm-a),1e-12)
    displacement = []
    for i,c in accepted.items():
        if .30 <= FRACTIONS[i] <= .70:
            offset = point(c.x,c.y,c.z)-a
            displacement.append(np.linalg.norm(offset-axis*np.dot(offset,axis)))
    scale = diameter_m if has_depth else diameter
    d = float(np.median(displacement)/scale)
    # Projection localization uncertainty + single-acquisition range uncertainty.
    # Multiple points in the median improve iid noise but do not remove source bias.
    margin = .08 + ((.35*sigma + (.001 if sigma<.003 else .003)) / scale if has_depth else 0.)
    shape = "suspected"
    if d-margin >= .45:
        shape = "cue"
    elif d+margin <= .38:
        shape = "clear"
    return dict(result, shape=shape, deviation_D=d, deadband_D=margin)


def make_report(pair, rgb_measurement, geometry):
    if pair is None:
        empty = dict(trace_xy=[],anchors_xy=[None,None,None],reason="missing registration marks")
        return SurfaceReport(0,"unknown"),empty
    selected = rgb_measurement
    source = "rgb"
    if geometry and (geometry["contour_mask"] == 7 or
                     geometry["contour_mask"].bit_count() > rgb_measurement["contour_mask"].bit_count()):
        selected, source = geometry, "current_depth_and_rgb"
    report = SurfaceReport(16, "seen", selected["contour_mask"], selected["shape"])
    diagnostics = dict(selected, source=source)
    if geometry:
        diagnostics["rgb_mask"] = rgb_measurement["contour_mask"]
        diagnostics["rgb_shape"] = rgb_measurement["shape"]
        diagnostics["geometry_mask"] = geometry["contour_mask"]
        diagnostics["geometry_deviation_D"] = geometry["deviation_D"]
    return report,diagnostics


def run(public, noisy, dest):
    subdirs = sorted(path.parent for path in public.glob("*/ready.json"))
    if not subdirs:
        raise ValueError(f"No completed public cases in {public}")
    with dest.open("w") as stream:
        for folder in subdirs:
            for shot in ("front", "repeat", "side"):
                rgb = np.asarray(Image.open(folder/f"{shot}.png").convert("RGB"))
                anchors,cyan = marks(rgb)
                baseline = track(rgb, anchors, cyan) if anchors is not None else None
                for condition in ("rgb","low","high"):
                    geo = None
                    if condition != "rgb" and anchors is not None:
                        with np.load(noisy/folder.name/f"{shot}_{condition}.npz", allow_pickle=False) as data:
                            geo = track(rgb, anchors, cyan, data["depth_z_m"], data["K"], SIGMA_M[condition])
                    report,diagnostics = make_report(anchors, baseline, geo)
                    row = dict(case=folder.name, shot=shot, modality=condition,
                               report=report.to_wire(), diagnostics=diagnostics)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
