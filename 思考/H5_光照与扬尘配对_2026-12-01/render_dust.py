"""Render a finite cloud in the original Blender scenes with a shared world-space density."""
import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plume import ASYMMETRY, LIGHTS, SHOTS, bounds, digest, extinction, source_rgb, write_json


def create_volume(scene, replicate):
    lo, hi = bounds(replicate)
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
             (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    mesh = bpy.data.meshes.new("Airborne dust domain in metres")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    cloud = bpy.data.objects.new("Airborne dust", mesh)
    scene.collection.objects.link(cloud)
    cloud.display_type = "WIRE"
    mat = bpy.data.materials.new("Airborne dust - neutral scattering")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    scatter = mat.node_tree.nodes.new("ShaderNodeVolumeScatter")
    scatter.name = "Dust extinction per metre"
    scatter.inputs["Color"].default_value = (1, 1, 1, 1)
    scatter.inputs["Anisotropy"].default_value = ASYMMETRY
    out = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(scatter.outputs["Volume"], out.inputs["Volume"])
    mesh.materials.append(mat)
    return scatter.inputs["Density"]


def load_builder(base, lighting, root, source):
    # The archived driver invokes main() unconditionally. Run only its frozen definitions.
    helper = lighting / "render_lights.py"
    body = helper.read_text().rstrip()
    assert body.endswith("\nmain()")
    ns = {"__name__": "archived_lights", "__file__": str(helper)}
    exec(compile(body.removesuffix("\nmain()"), str(helper), "exec"), ns)
    funcs = ns["frozen_builder"](base / "sensor/generate.py", source, root)
    assert digest(source) == funcs["SOURCE_DIGEST"]
    return funcs


def render(args):
    base, lighting, root, source = args.base, args.lighting, args.output, args.blend
    funcs = load_builder(base, lighting, root, source)
    truths = json.loads((base / "sensor/evaluation/truth.json").read_text())["cases"]
    assert len(truths) == 36
    start = time.monotonic()
    for i, spec in enumerate(truths):
        cid = spec["case_id"]
        receipt = root / "render_receipts" / (cid + ".json")
        if receipt.exists():
            continue
        scene, _, nuisance = funcs["configure"](source, spec["amplitude_mm"], spec["occlusion"], spec["replicate"])
        assert nuisance == spec["nuisance"]
        density = create_volume(scene, spec["replicate"])
        lamps = [(lamp, float(lamp.energy)) for lamp in bpy.data.lights]
        world = scene.world.node_tree.nodes["Background"].inputs["Strength"]
        ambient = float(world.default_value)
        frames = []
        for frame, shot in enumerate(SHOTS, 1):
            scene.frame_set(frame)
            cal = base / "sensor/public" / cid / (shot + ".npz")
            c2w = np.asarray(scene.camera.matrix_world) @ np.diag([1., -1., -1., 1.])
            with np.load(cal) as data:
                np.testing.assert_allclose(c2w, data["c2w"], atol=1e-7, rtol=0)
            assert scene.cycles.seed == (331 if frame == 1 else 1487)
            for dust in ("light", "heavy"):
                density.default_value = extinction(dust)
                for light, power in LIGHTS.items():
                    for lamp, original in lamps:
                        lamp.energy = original * power
                    world.default_value = ambient * power
                    assert scene.view_settings.exposure == 0.
                    dest = source_rgb(base, lighting, root, light, dust) / cid / (shot + ".png")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    scene.render.filepath = str(dest)
                    if (spec["amplitude_mm"], spec["occlusion"], spec["replicate"], shot, light, dust) == (14, "mid", 2, "front", "ev0", "heavy"):
                        scene.render.filepath = "//example.png"
                        bpy.ops.wm.save_as_mainfile(filepath=str(root / "dust_example.blend"), copy=True)
                        scene.render.filepath = str(dest)
                    bpy.ops.render.render(write_still=True)
                    frames.append(dict(file=str(dest.relative_to(root)), sha256=digest(dest)))
        for dust in ("light", "heavy"):
            for light in LIGHTS:
                dest = source_rgb(base, lighting, root, light, dust) / cid
                write_json(dest / "ready.json", {"case_id": cid, "shots": [{"shot": s, "rgb": f"{cid}/{s}.png"} for s in SHOTS]})
        write_json(receipt, dict(case=cid, bounds_m=bounds(spec["replicate"]), geometry_match=True,
                                 camera_match=True, cycled_seeds=[331,1487,1487], blender=bpy.app.version_string,
                                 frames=frames))
        print(f"DUST_READY {i+1}/36 seconds={time.monotonic()-start:.1f}", flush=True)
    assert len(list((root / "render_receipts").glob("*.json"))) == 36
    write_json(root / "render_manifest.json", dict(cases=36, new_rgb=648, baseline_sha256=digest(source),
               builder_sha256=digest(base / "sensor/generate.py"), recipe_sha256=digest(Path(__file__)),
               volume_sha256=digest(Path(__file__).with_name("plume.py")), example_sha256=digest(root / "dust_example.blend")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "lighting", "output", "blend"):
        p.add_argument(key, type=Path)
    render(p.parse_args(sys.argv[sys.argv.index("--") + 1:]))
