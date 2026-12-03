"""Audit synchronized RGB, optical depths, poses and evaluation-only visibility masks."""
import hashlib
import itertools
import json
import struct
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    public = root / "public"
    truth = root / "evaluation"
    records = json.loads((truth / "truth.json").read_text())["cases"]
    observed = json.loads((public / "observations.json").read_text())["cases"]
    cameras = {record["case_id"]: record["shots"] for record in observed}
    assert len(records) == len(cameras) == 36
    assert len({(r["amplitude_mm"],r["occlusion"],r["replicate"]) for r in records}) == 36
    strata = {}
    for occ, rep in itertools.product(("low","mid","high"),(1,2,3)):
        members = [r for r in records if r["occlusion"] == occ and r["replicate"] == rep]
        assert sorted(r["amplitude_mm"] for r in members) == [0,4,14,45]
        assert all(r["nuisance"] == members[0]["nuisance"] for r in members)
    shots = ("front","repeat","side")
    for r in records:
        cid = r["case_id"]
        assert [s["shot"] for s in cameras[cid]] == list(shots)
        assert r["bent"] == (r["amplitude_mm"] != 0)
        files=public/cid
        assert sha(files/"front.png") != sha(files/"repeat.png")
        assert sha(files/"front.npz") == sha(files/"repeat.npz")
        assert sha(files/"front.npz") != sha(files/"side.npz")
        for s in shots:
            pic = files / f"{s}.png"
            with pic.open("rb") as stream:
                png_header=stream.read(24)
            assert png_header[:8]==b"\x89PNG\r\n\x1a\n"
            assert png_header[12:16]==b"IHDR" and struct.unpack(">II",png_header[16:24])==(480,404)
            with np.load(files/f"{s}.npz",allow_pickle=False) as obs:
                assert sorted(obs.files) == ["K","c2w","depth_z_m"]
                d=obs["depth_z_m"]
                assert d.shape == (404,480) and np.isfinite(d).sum() == r["visibility"][s]["valid_depth_pixels"]
                K, c2w = obs["K"], obs["c2w"]
                assert K.shape == (3,3) and c2w.shape == (4,4)
                assert np.isfinite(K).all() and np.isfinite(c2w).all()
                assert np.nanmin(d)>0 and np.nanmax(d)<4 and np.allclose(c2w[:3,:3].T@c2w[:3,:3],np.eye(3),atol=1e-5)
            with np.load(truth/cid/f"{s}_mask.npz",allow_pickle=False) as masks:
                for k in ("segment","core"):
                    p,v=masks["projected_"+k],masks["visible_"+k]
                    assert p.shape == v.shape == (404,480) and p.dtype==v.dtype==np.bool_
                    assert p.any() and not (v & ~p).any()
                    assert abs(r["visibility"][s][k+"_visible_fraction"] - v.sum()/p.sum()) < 1e-10
                    strata.setdefault((r["occlusion"],s,k),[]).append(v.sum()/p.sum())
    rows=[dict(occlusion=k[0],shot=k[1],region=k[2],n=len(v),
               minimum=float(min(v)),mean=float(np.mean(v)),maximum=float(max(v)))
          for k,v in sorted(strata.items())]
    report=dict(case_count=len(records),nuisance_blocks=9,shot_count=len(records)*3,
                repeated_depth_identical=True,repeated_rgb_distinct=True,visible_fraction=rows)
    (root/"sensor_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
