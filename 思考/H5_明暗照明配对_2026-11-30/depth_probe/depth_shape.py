"""Anchor registration uses RGB. Candidate generation and shape use only measured range."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def edge_candidates(f, depth, row, x_ref, diameter_px, diameter_m, sigma):
    left=max(0, int(x_ref-5*diameter_px))
    right=min(depth.shape[1], int(x_ref+5*diameter_px+1))
    patch=depth[max(0,row-2):row+3,left:right]
    profile=np.array([f.finite_median(a) for a in patch.T])
    good=np.isfinite(profile)
    if good.sum()<2:
        return []
    values=np.interp(np.arange(len(profile)),np.flatnonzero(good),profile[good])
    smooth=ndi.median_filter(values,size=3,mode="nearest")
    changes=np.diff(smooth)
    limit=max(.010,3.25*sigma)
    cuts=np.flatnonzero(np.abs(changes)>limit)
    candidates=[]
    for li,ri in zip(cuts[:-1],cuts[1:]):
        a,b=li+1,ri+1
        w=b-a
        if changes[li]>=-limit or changes[ri]<=limit or not .58*diameter_px<=w<=1.65*diameter_px:
            continue
        measured=patch[:,a:b]
        if np.isfinite(measured).sum()<.30*measured.size:
            continue
        trim=int(w*.22)
        z=f.finite_median(patch[:,a+trim:b-trim])
        if not np.isfinite(z) or z-(smooth[a]+smooth[b-1])/2>max(.25*diameter_m,2*sigma):
            continue
        candidates.append(f.Center(left+(a+b-1)/2,row,z,w))
    return candidates


def measure(f, anchors, cyan, depth, K, sigma):
    top,bot=anchors
    width=float(np.median([top[3],bot[3]]))
    base=dict(source="rgb_markers_depth_edges",trace_xy=[],anchors_xy=[None]*3,
              contour_mask=0,shape="unassessed",matched_rows=0,width_px=width,
              deviation_D=None,deadband_D=None,marker_xy=[[a[1],a[2]] for a in anchors])
    z_anchor=[f.anchor_depth(a,cyan,depth) for a in anchors]
    if not np.isfinite(z_anchor).all():
        return base
    diameter_m=max(.001,width*np.mean(z_anchor)/K[0,0])
    rows=[]
    for t in f.FRACTIONS:
        x=top[1]*(1-t)+bot[1]*t
        y=round(top[2]*(1-t)+bot[2]*t)
        rows.append(edge_candidates(f,depth,y,x,width,diameter_m,sigma))
    down=f.walk(rows,top,z_anchor[0],width,diameter_m,sigma,True)
    up=f.walk(reversed(rows),bot,z_anchor[1],width,diameter_m,sigma,True)[::-1]
    accepted={i:c for i,(c,d) in enumerate(zip(down,up)) if c is not None and c is d}
    base["trace_xy"]=[[int(round(c.x)),c.y] for c in accepted.values()]
    base["matched_rows"]=len(accepted)
    for j,(lo,hi) in enumerate(f.THIRDS):
        members=[i for i in accepted if lo<=f.FRACTIONS[i]<=hi]
        total=np.sum((f.FRACTIONS>=lo)&(f.FRACTIONS<=hi))
        if len(members)>=.55*total:
            representative=min(members,key=lambda i:abs(f.FRACTIONS[i]-(lo+hi)/2))
            c=accepted[representative]
            base["anchors_xy"][j]=[int(round(c.x)),c.y]
            base["contour_mask"]|=1<<j
    if base["contour_mask"]!=7:
        return base
    def point(x,y,z):
        return np.array([(x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z])
    top3=point(top[1],top[2],z_anchor[0])
    bot3=point(bot[1],bot[2],z_anchor[1])
    axis=(bot3-top3)/max(np.linalg.norm(bot3-top3),1e-12)
    offsets=[point(c.x,c.y,c.z)-top3 for i,c in accepted.items() if .30<=f.FRACTIONS[i]<=.70]
    d=float(np.median([np.linalg.norm(v-axis*np.dot(v,axis)) for v in offsets])/diameter_m)
    margin=.08+(.35*sigma+(.001 if sigma<.003 else .003))/diameter_m
    shape="suspected"
    if d-margin>=.45:
        shape="cue"
    elif d+margin<=.38:
        shape="clear"
    base.update(deviation_D=d,deadband_D=margin,shape=shape)
    return base


def run(reference,lighting,out):
    input_module=reference/"front/observe.py"
    assert hashlib.sha256(input_module.read_bytes()).hexdigest()=="07737cfec22b86470b0d19727a80249a11ce830a948465072312a4099a2cdea7"
    sys.path.insert(0,str(input_module.parent))
    import observe as f
    publication=lighting/"ev_minus4"
    # Exact published single-frame RGB controls; do not re-analyze them with the new rule.
    rgb_control={}
    for entry in (publication/"front/reports.jsonl").read_text().splitlines():
        v=json.loads(entry)
        if v["modality"]=="rgb":
            rgb_control[v["case"],v["shot"]]=entry
    files=sorted((publication/"public").glob("*/ready.json"))
    assert len(files)==36 and len(rgb_control)==108
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix(".tmp")
    with temp.open("w") as stream:
        for receipt in files:
            cid=receipt.parent.name
            for shot in ("front","repeat","side"):
                print(rgb_control[cid,shot],file=stream)
                with Image.open(receipt.parent/(shot+".png")) as im:
                    anchors,cyan=f.marks(np.array(im.convert("RGB")))
                for mode in ("low","high"):
                    if anchors is None:
                        report=f.SurfaceReport(0,"unknown")
                        diag=dict(source="no_marker_registration",anchors_xy=[None]*3,trace_xy=[])
                    else:
                        with np.load(reference/"front/noisy"/cid/f"{shot}_{mode}.npz",allow_pickle=False) as geom:
                            diag=measure(f,anchors,cyan,geom["depth_z_m"],geom["K"],f.SIGMA_M[mode])
                        report=f.SurfaceReport(16,"seen",diag["contour_mask"],diag["shape"])
                    print(json.dumps(dict(case=cid,shot=shot,modality=mode,report=report.to_wire(),
                                          diagnostics=diag),allow_nan=False),file=stream)
    temp.replace(out)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
