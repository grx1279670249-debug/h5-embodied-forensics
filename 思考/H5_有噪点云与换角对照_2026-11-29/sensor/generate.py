"""Generate anonymous RGB and axial depths in Blender 4.5; store simulator truth separately."""
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


SOURCE_DIGEST = "171c716670557d31c2d6d822c10cdb0ce955f870a207f2529a34229e43e840e5"
WIDTH, HEIGHT = 480, 404
SHOTS = ("front", "repeat", "side")
LEVELS = ("low", "mid", "high")
SOURCE, OUT = map(Path, sys.argv[sys.argv.index("--") + 1:])


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def vertices_of(obj):
    pts = np.zeros((len(obj.data.vertices), 3), np.float32)
    obj.data.vertices.foreach_get("co", pts.ravel())
    return pts


def distort_target(target, amplitude, cfg):
    pts = vertices_of(target)
    u = (pts[:, 2] - cfg["zc"]) / cfg["half"]
    lobe = np.where(np.abs(u) < 1, (1 + np.cos(np.pi*u))/2, 0)
    pts[:, 0] += cfg["offset_x"] + amplitude*np.sin(cfg["direction"])*lobe
    pts[:, 1] -= amplitude*np.cos(cfg["direction"])*lobe
    target.data.vertices.foreach_set("co", pts.ravel())
    target.data.update()


def add_residual_cover(cfg, level):
    # One intervening rough-edged cover fragment in every scene. Move it relative to the bar.
    offset = {"low": -.172, "mid": -.065, "high": .023}[level]
    x = offset + cfg["cover_x"] + cfg["offset_x"]
    y = -.085 + cfg["cover_y"]
    z = cfg["cover_z"]
    vertices = []
    corners = [(-.062,-.077),(-.038,-.086),(.058,-.079),(.067,-.046),
               (.063,.008),(.068,.061),(.046,.081),(-.045,.081),(-.069,.053)]
    for back in (False, True):
        for k,(dx,dz) in enumerate(corners):
            vertices.append((x+dx, y + (.019 if back else .0018*math.sin(3*k)), z+dz))
    n = len(corners)
    faces = [tuple(range(n)), tuple(reversed(range(n,2*n)))]
    faces += [(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    mesh = bpy.data.meshes.new("cover_fragment_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("remaining_cover_fragment", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(bpy.data.materials["Broken mortar"])


def configure(source, amplitude, level, replicate):
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 6
    scene.cycles.samples = 10
    scene.cycles.use_denoising = True
    scene.render.use_persistent_data = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("OptiX is unavailable.")
    scene.cycles.device = "GPU"
    rng = random.Random(20261129 + 997 * replicate + 13 * LEVELS.index(level))
    cfg = dict(direction=rng.uniform(-.30,.30), half=rng.uniform(.078,.095),
               zc=rng.uniform(-.009,.009), offset_x=rng.uniform(-.004,.004),
               cover_x=rng.uniform(-.003,.003), cover_y=rng.uniform(-.003,.003),
               cover_z=rng.uniform(-.005,.005), distractor_x=rng.uniform(-.003,.003))
    target = bpy.data.objects["Target longitudinal bar"]
    distort_target(target, amplitude/1000, cfg)
    distractor = bpy.data.objects["Bent secondary steel in projection"]
    distractor.location.x += {"low":-.040, "mid":-.005, "high":-.006}[level]
    distractor.location.x += cfg["distractor_x"] + cfg["offset_x"]
    add_residual_cover(cfg,level)
    return scene, target, cfg


def make_trees(scene, target):
    bpy.context.view_layer.update()
    vertices, faces = [], []
    obj_list = [target] + [o for o in scene.objects if o != target and o.type == "MESH" and not o.hide_render]
    for obj in obj_list:
        mesh = obj.data
        mesh.calc_loop_triangles()
        first = len(vertices)
        vertices.extend(obj.matrix_world @ v.co for v in mesh.vertices)
        faces.extend(tuple(first + j for j in tri.vertices) for tri in mesh.loop_triangles)
        if obj == target:
            target_tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
            ntarget = len(faces)
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True), target_tree, ntarget


def camera_grid(scene):
    cam = scene.camera
    fr = np.array(cam.data.view_frame(scene=scene))
    uv = fr[:,:2] / -fr[:,2,None]
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    fx,fy = np.array([WIDTH,HEIGHT])/(hi-lo)
    cx,cy = -lo[0]*fx-.5, hi[1]*fy-.5
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    pose = np.array(cam.matrix_world) @ np.diag([1,-1,-1,1])
    yy,xx = np.indices((HEIGHT,WIDTH))
    dirs = np.stack([(xx-cx)/fx,(yy-cy)/fy,np.ones_like(xx)],axis=-1) @ pose[:3,:3].T
    length = np.linalg.norm(dirs,axis=-1)
    vecs = [Vector(v) for v in (dirs/length[:,:,None]).reshape(-1,3).tolist()]
    return K,pose,vecs,length.ravel()


def depths_and_audit(scene, grids, trees, z_center, public, private, shot, frame):
    scene.frame_set(frame)
    if frame not in grids:
        grids[frame] = camera_grid(scene)
    K,pose,vecs,length = grids[frame]
    tree, bar_tree, ntarget = trees
    origin = Vector(pose[:3,3])
    hit = np.empty(len(vecs), dtype=np.float32)
    observed_target = np.zeros(len(vecs),bool)
    for i, ray in enumerate(vecs):
        loc, norm, tri, distance = tree.ray_cast(origin,ray,4.)
        hit[i] = np.nan if tri is None else distance
        observed_target[i] = tri is not None and tri < ntarget
    z = (hit/length).reshape(HEIGHT,WIDTH).astype(np.float32)
    np.savez_compressed(public/f"{shot}.npz",depth_z_m=z,K=K,c2w=pose)
    projected = np.zeros((HEIGHT,WIDTH),bool)
    core = np.zeros_like(projected)
    obs = observed_target.reshape(HEIGHT,WIDTH)
    # All bar-only intersections in the central half of the image; demonstrate that the
    # region covers every target hit independently from the amount of intervening cover.
    for row in range(HEIGHT):
        for col in range(WIDTH//4, 3*WIDTH//4):
            loc,_,_,_ = bar_tree.ray_cast(origin,vecs[row*WIDTH+col],4.)
            if loc is not None:
                projected[row,col] = abs(loc.z) <= .113
                core[row,col] = abs(loc.z-z_center) <= .055
    if obs[:,:WIDTH//4].any() or obs[:,3*WIDTH//4:].any():
        raise RuntimeError("Projected bar escaped the fixed audit ROI")
    np.savez_compressed(private/f"{shot}_mask.npz",visible_segment=projected & obs,
                        projected_segment=projected, visible_core=core & obs, projected_core=core)
    def fraction(roi):
        return float(np.count_nonzero(obs & roi)/np.count_nonzero(roi))
    return dict(core_visible_fraction=fraction(core),segment_visible_fraction=fraction(projected),
                valid_depth_pixels=int(np.isfinite(z).sum()),segment_px=int(projected.sum()))


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_DIGEST
    public, evaluation = OUT/"public", OUT/"evaluation"
    public.mkdir(parents=True, exist_ok=True)
    evaluation.mkdir(parents=True, exist_ok=True)
    strata=[(a,o,r) for a in (0,4,14,45) for o in LEVELS for r in (1,2,3)]
    random.Random(940713).shuffle(strata)
    cases, truth = [], []
    grids = {}
    started=time.monotonic()
    for i,(amp,occ,rep) in enumerate(strata):
        cid=hashlib.sha256(f"observation-{i}-48213".encode()).hexdigest()[:10]
        dest, priv = public/cid, evaluation/cid
        dest.mkdir(exist_ok=True)
        priv.mkdir(exist_ok=True)
        if (dest/"ready.json").exists() and (priv/"truth.json").exists():
            cases.append(json.loads((dest/"ready.json").read_text()))
            truth.append(json.loads((priv/"truth.json").read_text()))
            continue
        scene,target,cfg = configure(SOURCE,amp,occ,rep)
        trees = make_trees(scene,target)
        views = {}
        published = []
        for frame,shot in enumerate(SHOTS,1):
            scene.frame_set(frame)
            # RGB read noise changes on repeat via an independent Cycles sampling seed. The
            # physical scene and all calibration are shared by both first-camera observations.
            scene.render.filepath = str(dest/f"{shot}.png")
            bpy.ops.render.render(write_still=True)
            if shot == "repeat":
                os.link(dest/"front.npz",dest/"repeat.npz") if not (dest/"repeat.npz").exists() else None
                os.link(priv/"front_mask.npz",priv/"repeat_mask.npz") if not (priv/"repeat_mask.npz").exists() else None
                views[shot]=views["front"].copy()
            else:
                views[shot]=depths_and_audit(scene,grids,trees,cfg["zc"],dest,priv,shot,frame)
            published.append(dict(shot=shot,rgb=f"{cid}/{shot}.png",depth=f"{cid}/{shot}.npz"))
        row=dict(case_id=cid,shots=published)
        actual=dict(case_id=cid,amplitude_mm=amp,occlusion=occ,replicate=rep,bent=amp>0,
                    nuisance=cfg,visibility=views)
        write_json(priv/"truth.json",actual)
        write_json(dest/"ready.json",row)
        truth.append(actual)
        cases.append(row)
        print(f"CASE_READY {i+1}/36 elapsed_s={time.monotonic()-started:.1f}",flush=True)
    write_json(public/"observations.json",dict(cases=cases,width=WIDTH,height=HEIGHT,units="metres",
               depth="axial; pixel centres at integer OpenCV coordinates; world axes in c2w"))
    write_json(evaluation/"truth.json",dict(cases=truth,source_sha256=SOURCE_DIGEST,
               depths="ideal first opaque hit; noise introduced separately at each capture by frontend"))


main()
