"""Run in headless Blender. Export the first surface hit of each sampled camera ray."""
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene_surface(scene, graph):
    vertices = []
    faces = []
    for original in scene.objects:
        if original.hide_render or original.type != "MESH":
            continue
        obj = original.evaluated_get(graph)
        mesh = obj.to_mesh()
        mesh.calc_loop_triangles()
        offset = len(vertices)
        vertices.extend(obj.matrix_world @ v.co for v in mesh.vertices)
        faces.extend(tuple(offset + i for i in t.vertices) for t in mesh.loop_triangles)
        obj.to_mesh_clear()
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True)


def observe(scene, frame, outfile):
    scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    camera = scene.camera.evaluated_get(graph)
    bounds = np.asarray(camera.data.view_frame(scene=scene))
    xy = bounds[:, :2] / -bounds[:, 2:3]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    scale = scene.render.resolution_percentage / 100
    w, h = (int(a * scale) for a in (scene.render.resolution_x, scene.render.resolution_y))
    fx, fy = np.array([w, h]) / (hi - lo)
    cx, cy = -lo[0] * fx, hi[1] * fy
    K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    c2w = np.asarray(camera.matrix_world) @ np.diag([1., -1., -1., 1.])
    origin = c2w[:3, 3]
    rotation = c2w[:3, :3]
    tree = scene_surface(scene, graph)
    # Full image on a fixed three-pixel lattice. (u+0.5, v+0.5) is the pixel centre.
    coordinates = []
    points = []
    for v in range(1, h, 3):
        for u in range(1, w, 3):
            ray = rotation @ np.array([(u + .5 - cx) / fx, (v + .5 - cy) / fy, 1.])
            ray_length = np.linalg.norm(ray)
            near = camera.data.clip_start
            start = Vector(origin + ray * near)
            direction = Vector(ray / ray_length)
            hit = tree.ray_cast(start, direction, (camera.data.clip_end - near) * ray_length)[0]
            if hit is not None:
                coordinates.append((u, v))
                points.append(tuple(hit))
    xyz = np.asarray(points, dtype=np.float32)
    uv = np.asarray(coordinates, dtype=np.uint16)
    cam = (xyz - origin) @ rotation
    projected = cam[:, :2] / cam[:, 2:3] * [fx, fy] + [cx, cy]
    err = np.linalg.norm(projected - (uv.astype(float) + .5), axis=1)
    if len(xyz) == 0 or np.max(err) > .01 or np.min(cam[:, 2]) <= 0:
        raise ValueError("Invalid camera correspondence or camera coordinate system.")
    np.savez_compressed(outfile, xyz_m=xyz, uv=uv, depth_z_m=cam[:, 2].astype(np.float32),
                        camera_to_world_cv=c2w, K_edge=K, width=w, height=h, stride=3)
    return {"points": len(xyz), "max_reprojection_error_px": float(err.max()),
            "range_z_m": list(map(float, (cam[:, 2].min(), cam[:, 2].max()))),
            "file_sha256": digest(outfile)}


src, output = [Path(item) for item in sys.argv[sys.argv.index("--") + 1:]]
clouds = output / "clouds"
clouds.mkdir(exist_ok=True)
source_log = json.loads((src / "render_log.json").read_text())
expected_scenes = {"a": "7455eee7ac04da84dbbdd517ba05f462185f164aa223849034edadaa579057ab",
                   "b": "171c716670557d31c2d6d822c10cdb0ce955f870a207f2529a34229e43e840e5"}
meta = {"units": "metres", "blender": bpy.app.version_string,
        "depth": "ideal, noiseless first triangle hit of a visible opaque mesh; no material labels or normals",
        "camera": "OpenCV axes right/down/forward; K_edge origin at image top-left edge; add 0.5 to integer uv",
        "image_sampling": "u=1,4,...; v=1,4,..., full image; misses omitted",
        "source_rgb_log_sha256": digest(src / "render_log.json"), "scenes": {}}
for code, case in (("U4", "a"), ("V7", "b")):
    model = src / f"scene_{case}.blend"
    source = source_log["scenes"][case]
    assert digest(model) == expected_scenes[case] == source["model_sha256"]
    bpy.ops.wm.open_mainfile(filepath=str(model))
    rows = []
    for rec in source["frames"]:
        rgb_digest = digest(src / "images" / rec["name"])
        assert rgb_digest == rec["sha256"]
        frame = rec["frame"]
        observed = observe(bpy.context.scene, frame, clouds / f"{code}_{frame}.npz")
        rows.append({"frame": frame, "rgb": rec["name"], "rgb_sha256": rgb_digest, **observed})
    with np.load(clouds / f"{code}_1.npz") as front, np.load(clouds / f"{code}_2.npz") as repeat:
        identical = all(np.array_equal(front[key], repeat[key]) for key in front.files)
    if not identical:
        raise ValueError("Expected identical ideal depth at the repeated fixed camera.")
    meta["scenes"][code] = {"source_scene": model.name, "source_sha256": digest(model),
                             "front_repeat_geometry_identical": identical, "observations": rows}
(output / "observations.json").write_text(json.dumps(meta, indent=2) + "\n")
