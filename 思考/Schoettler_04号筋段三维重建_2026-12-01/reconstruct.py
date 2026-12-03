"""Recover cameras and visible surface depths using source photos only."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pycolmap as pc
from PIL import Image

# Nearby photographs with the bare original damage, including complementary close views.
IDS = [3309,3310,3311,3312,3313,3315,3316,3317,3318,3319,3320,3321,3323,3324,
       3325,3326,3327,3328,3329,3330,3331,3333,3334,3335,3336]
ORIGINALS=Path("/root/autodl-tmp/schoettler_h5_v1/originals")
ROOT=Path(__file__).resolve().parent
IMAGES=ROOT/"work/images"
DB=ROOT/"work/fit.db"
SPARSE=ROOT/"work/maps"
DENSE=ROOT/"work/mvs"
AUDIT=ROOT/"evidence"
BLAS_THREADS=8


def name(i):
    return f"IMG_{i}.jpg"


def write(p, value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def info(p):
    with Image.open(p) as im:
        ex=im.getexif()
        data=ex.get_ifd(34665)
        f=float(data[37386])
        return dict(width=im.width,height=im.height,f_mm=f,orientation=ex.get(274,1),
                    date=data.get(36867,""),f_prior_px=f*max(im.size)/22.3,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def sparse():
    IMAGES.mkdir(parents=True,exist_ok=True)
    SPARSE.mkdir(parents=True,exist_ok=True)
    sources={}
    for i in IDS:
        p=ORIGINALS/name(i)
        sources[name(i)]=info(p)
        target=IMAGES/name(i)
        if not target.exists():
            target.symlink_to(p)
    assert name(3332) not in sources and len(IDS)==len(sources)
    write(AUDIT/"source_images.json",sources)
    ext=pc.FeatureExtractionOptions()
    ext.max_image_size=2100
    ext.num_threads=BLAS_THREADS
    ext.sift.max_num_features=12500
    pc.extract_features(DB,IMAGES,camera_mode=pc.CameraMode.PER_IMAGE,extraction_options=ext,device=pc.Device.cuda)
    with pc.Database.open(DB) as db:
        for im in db.read_all_images():
            cam=db.read_camera(im.camera_id)
            d=sources[im.name]
            assert cam.width==d["width"] and cam.height==d["height"]
            cam.params=np.array([d["f_prior_px"],cam.width/2,cam.height/2,0.])
            cam.has_prior_focal_length=True
            db.update_camera(cam)
    mf=pc.FeatureMatchingOptions()
    mf.num_threads=BLAS_THREADS
    mf.guided_matching=True
    pc.match_exhaustive(DB,matching_options=mf,device=pc.Device.cuda)
    mp=pc.IncrementalPipelineOptions()
    mp.num_threads=BLAS_THREADS
    mp.mapper.abs_pose_min_num_inliers=20
    maps=pc.incremental_mapping(DB,IMAGES,SPARSE,options=mp)
    candidates=[(i,r) for i,r in maps.items() if {name(3329),name(3330),name(3319)}.issubset({im.name for im in r.images.values() if im.has_pose})]
    if not candidates:
        raise RuntimeError("No solution spanning the two fracture views")
    idx,rec=max(candidates,key=lambda v:v[1].num_reg_images())
    data=dict(path=str(SPARSE/str(idx)), registered=sorted(im.name for im in rec.images.values() if im.has_pose),
              n_points=rec.num_points3D(),mean_reprojection_error_px=rec.compute_mean_reprojection_error(),
              mean_track_length=rec.compute_mean_track_length(),version=pc.__version__)
    write(AUDIT/"sparse.json",data)
    print("SPARSE_OK",data,flush=True)


def dense():
    fit=json.loads((AUDIT/"sparse.json").read_text())
    DENSE.mkdir(exist_ok=True)
    opt=pc.UndistortCameraOptions()
    opt.max_image_size=1450
    pc.undistort_images(DENSE,Path(fit["path"]),IMAGES,num_patch_match_src_images=7,
                        undistort_options=opt,num_threads=BLAS_THREADS)
    pm=pc.PatchMatchOptions()
    pm.max_image_size=1450
    pm.geom_consistency=True
    pm.num_iterations=4
    pm.num_samples=10
    pm.window_radius=4
    pm.filter_min_num_consistent=2
    pm.cache_size=8
    pc.patch_match_stereo(DENSE,options=pm)
    n=len(list((DENSE/"stereo/depth_maps").glob("*.geometric.bin")))
    if n<6: raise RuntimeError(f"Only {n} geometric depth maps")
    write(AUDIT/"mvs.json",dict(depth_maps=n,resolution_limit=1450,config=str(pm),held_image_excluded=True))
    print("DENSE_OK",n,flush=True)


if __name__=="__main__":
    {"sparse":sparse,"dense":dense}[sys.argv[1]]()
