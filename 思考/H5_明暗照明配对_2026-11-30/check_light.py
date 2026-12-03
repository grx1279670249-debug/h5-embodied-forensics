"""Compare observed RGB code values at matched pixels and verify the frozen reader."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


LEVELS = ("reference", "ev_minus2", "ev_minus4")
Q = (.10, .50, .90)
SHOTS = ("front", "repeat", "side")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def audit(old, root):
    manifest=json.loads((root/"render_manifest.json").read_text())
    ids=sorted(manifest["case_ids"])
    assert len(ids)==len(set(ids))==36
    reference=old/"sensor/public"
    records=[]
    witnesses=[]
    # Luma is a display-space brightness proxy; AgX+sRGB is not radiometrically linear.
    w=np.array([.2126,.7152,.0722])
    hist = {key:np.zeros(256,np.int64) for key in LEVELS}
    for cid in ids:
        receipt=json.loads((root/"render_receipts"/(cid+".json")).read_text())
        assert receipt["camera_verified"] and receipt["reference_geometry_parameters_verified"]
        for shot in SHOTS:
            rgb0=read_rgb(reference/cid/(shot+".png"))
            assert rgb0.shape==(404,480,3)
            witness=root/"reference_witness/public"/cid/(shot+".png")
            if witness.is_file():
                ad=np.abs(rgb0.astype(int)-read_rgb(witness))
                witnesses.append(dict(case=cid,shot=shot,pixel_identity=not ad.any(),
                                    mean_abs_code_difference=float(ad.mean()),
                                    maximum_abs_code_difference=int(ad.max())))
            previous=None
            for name in LEVELS:
                p=reference/cid/(shot+".png") if name=="reference" else root/name/"public"/cid/(shot+".png")
                if name!="reference":
                    row=next(r for r in receipt["frames"] if r["shot"]==shot and r["light"]==name)
                    assert digest(p)==row["image_sha256"]
                    assert row["source_ratio"]==manifest["level_ratios"][name]
                rgb=rgb0 if name=="reference" else read_rgb(p)
                assert rgb.shape == rgb0.shape
                luma = np.rint(rgb@w).astype(np.uint8)
                hist[name]+=np.bincount(luma.ravel(),minlength=256)
                per=dict(zip(("p10","median","p90"),map(float,np.quantile(luma,Q))))
                per["mean"]=float(luma.mean())
                per["black_luma_lt8"]=float(np.mean(luma<8))
                if previous is not None:
                    per["darker_than_preceding_level"]=float(np.mean(luma<previous))
                records.append(dict(case=cid,shot=shot,light=name,**per))
                previous=luma
    assert len(records)==324 and len(witnesses)==3
    group={}
    for name in LEVELS:
        count=hist[name]
        cum=count.cumsum()
        quant=np.searchsorted(cum, np.array(Q)*cum[-1]).tolist()
        group[name]=dict(p10_median_p90=quant,
                         mean=float(np.dot(np.arange(256),count)/cum[-1]),
                         black_luma_lt8=float(count[:8].sum()/cum[-1]),pixels=int(cum[-1]))
    preceding=[[r for r in records if r["light"]==name] for name in LEVELS]
    passing=sum(r["median"]>s["median"]>t["median"] and r["p90"]>s["p90"]>t["p90"]
                for r,s,t in zip(*preceding))
    data=dict(physical_model="All source light and world powers scaled, geometry/materials and exposure fixed. Independent depth is reused. No shot noise model, motion blur or automatic camera gain.",
              brightness_measure="Display-referred 8-bit luma, round(.2126R+.7152G+.0722B). Pooled p10, median, p90 over all 108 views per light.",
              pooled=group,strict_median_and_p90_decrease_images=passing,paired_image_count=108,
              baseline_recreated=witnesses,per_image=records)
    (root/"luminance.json").write_text(json.dumps(data,indent=2)+"\n")
    if passing!=108:
        print("ATTENTION: some image pairs had indistinguishable median or upper-decile brightness.")
    print(json.dumps({k:v for k,v in data.items() if k not in ("per_image",)},indent=2))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
