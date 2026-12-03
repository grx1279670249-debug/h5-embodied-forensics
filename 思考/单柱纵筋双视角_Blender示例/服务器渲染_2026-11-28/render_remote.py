"""Run inside server Blender, from a folder containing the two saved .blend files."""
import hashlib
import json
import time
from pathlib import Path

import bpy


def use_optix(scene):
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.refresh_devices()
    devices = []
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
        if device.use:
            devices.append(device.name)
    if not devices:
        raise RuntimeError("No OptiX GPU is available")
    scene.cycles.device = "GPU"
    return devices


work = Path.cwd()
images = work / "images"
images.mkdir(exist_ok=True)
record = {"blender": bpy.app.version_string, "backend": "OPTIX", "scenes": {}}
for case in ("a", "b"):
    model = work / f"scene_{case}.blend"
    bpy.ops.wm.open_mainfile(filepath=str(model))
    scene = bpy.context.scene
    devices = use_optix(scene)
    info = {"model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "devices": devices, "frames": []}
    record["scenes"][case] = info
    print("Render device:", devices, flush=True)
    for frame, shot in enumerate(("front", "repeat", "side"), 1):
        scene.frame_set(frame)
        target = images / f"case_{case}_{shot}.png"
        scene.render.filepath = str(target)
        started = time.monotonic()
        if bpy.ops.render.render(write_still=True) != {"FINISHED"} or not target.is_file():
            raise RuntimeError(f"Missing rendered frame: {target}")
        info["frames"].append({"name": target.name, "frame": frame,
                               "render_save_s": round(time.monotonic() - started, 3),
                               "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
(work / "render_log.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
