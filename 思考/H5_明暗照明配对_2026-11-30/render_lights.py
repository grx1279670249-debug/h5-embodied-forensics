"""Blender driver for paired reductions of emitted light at fixed RGB exposure."""
import hashlib
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np


EXPECTED_GENERATOR = "729984d40a4d1898b6e159f11a5bb4fd3e7e3a11442a0918c037fd8b929ad992"
SHOTS = ("front", "repeat", "side")
LEVELS = {"ev_minus2": 0.25, "ev_minus4": 0.0625}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def frozen_builder(generator, source, dest):
    if digest(generator) != EXPECTED_GENERATOR:
        raise ValueError("November 29 geometry builder hash changed")
    # This archived Blender entry point predates a __main__ guard. Load its definitions
    # without executing its entire reference experiment or modifying the archived file.
    body = generator.read_text().rstrip()
    assert body.endswith("\nmain()")
    body = body.removesuffix("\nmain()")
    old_argv = sys.argv
    functions = {"__name__": "frozen_sensor_builder", "__file__": str(generator)}
    try:
        sys.argv = [str(generator), "--", str(source), str(dest)]
        exec(compile(body, str(generator), "exec"), functions)
    finally:
        sys.argv = old_argv
    return functions


def main():
    old, root, source = map(Path, sys.argv[sys.argv.index("--") + 1:])
    funcs = frozen_builder(old/"sensor/generate.py", source, root)
    assert digest(source) == funcs["SOURCE_DIGEST"]
    cases = json.loads((old/"sensor/evaluation/truth.json").read_text())["cases"]
    plans = {r["case_id"]: r for r in
             json.loads((old/"sensor/public/observations.json").read_text())["cases"]}
    # Truth is used here to reproduce geometry. The reader gets RGB and only the
    # independent depth already acquired for the same frame in the reference experiment.
    started = time.monotonic()
    for i, case in enumerate(cases):
        cid = case["case_id"]
        receipt = root/"render_receipts"/(cid+".json")
        receipt.parent.mkdir(exist_ok=True)
        if receipt.exists():
            continue
        scene, _, cfg = funcs["configure"](source,case["amplitude_mm"],case["occlusion"],case["replicate"])
        assert cfg == case["nuisance"]
        lights = [(light, float(light.energy)) for light in bpy.data.lights]
        bg = scene.world.node_tree.nodes["Background"].inputs["Strength"]
        ambient = float(bg.default_value)
        exp0 = float(scene.view_settings.exposure)
        assert len(lights) == 2 and ambient > 0 and all(power > 0 for _,power in lights)
        rows = []
        for frame, shot in enumerate(SHOTS,1):
            scene.frame_set(frame)
            c2w = np.asarray(scene.camera.matrix_world) @ np.diag([1.,-1.,-1.,1.])
            with np.load(old/"sensor/public"/cid/(shot+".npz")) as ref:
                if not np.allclose(c2w, ref["c2w"], atol=1e-7, rtol=0):
                    raise ValueError(f"Camera changed: {cid}/{shot}")
            seed = int(scene.cycles.seed)
            assert seed == (331 if frame == 1 else 1487)
            # Three determinism witnesses, selected in advance: all 3 frames of the first case.
            for name, factor in ([("reference_witness",1.)] if i==0 else [])+list(LEVELS.items()):
                d = root/name/"public"/cid
                d.mkdir(parents=True,exist_ok=True)
                for light, power in lights:
                    light.energy = power*factor
                bg.default_value = ambient*factor
                assert scene.view_settings.exposure == exp0
                img = d/(shot+".png")
                scene.render.filepath = str(img)
                bpy.ops.render.render(write_still=True)
                rows.append(dict(shot=shot,light=name,source_ratio=factor,seed=seed,
                                 image_sha256=digest(img)))
        for name in LEVELS:
            d = root/name/"public"/cid
            write(d/"ready.json", dict(case_id=cid, shots=[
                {"shot":k,"rgb":f"{cid}/{k}.png"} for k in SHOTS]))
        write(receipt,dict(case=cid,blender=bpy.app.version_string,model_sha256=funcs["SOURCE_DIGEST"],
                           camera_verified=True,reference_geometry_parameters_verified=True,
                           source_light_energy_w={light.name:power for light,power in lights},
                           reference_world_strength=ambient,exposure=exp0,
                           color_transform=scene.view_settings.view_transform,frames=rows))
        print(f"CASE_LIGHTS_READY {i+1}/36 elapsed_s={time.monotonic()-started:.1f}",flush=True)
    assert len(cases) == len(plans) == len(list((root/"render_receipts").glob("*.json"))) == 36
    write(root/"render_manifest.json",dict(generator_sha256=EXPECTED_GENERATOR,
              blend_sha256=funcs["SOURCE_DIGEST"],level_ratios=LEVELS,case_ids=list(plans),
              public_reference_manifest_sha256=digest(old/"sensor/public/observations.json"),
              geometry_reference_manifest_sha256=digest(old/"sensor/evaluation/truth.json"),
              test_images=216,extra_reference_witness_images=3,
              physical_assumption="Fixed light positions/colors/materials/exposure; direct and world light power scaled together."))


main()
