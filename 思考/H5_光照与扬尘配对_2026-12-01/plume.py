"""Shared metric plume geometry for the Blender volume and the range sensor."""
import hashlib
import json
import math
from pathlib import Path

SHOTS = ("front", "repeat", "side")
LIGHTS = {"ev0": 1.0, "ev_minus2": 0.25, "ev_minus4": 0.0625}
TRANSMIT = {"none": 1.0, "light": 0.75, "heavy": 0.30}
NOISE = ("low", "high")
BOX_X = {1: (-0.40, 0.15), 2: (-0.32, 0.52), 3: (0.10, 0.60)}
Y_BOUNDS = (-0.62, -0.26)
Z_BOUNDS = (-0.36, 0.36)
ASYMMETRY = 0.35
SCATTER_SHARE = 0.30
LEADING_FRACTION = 0.08


def bounds(replicate):
    limits = (BOX_X[replicate], Y_BOUNDS, Z_BOUNDS)
    return tuple(v[0] for v in limits), tuple(v[1] for v in limits)


def extinction(dust):
    return -math.log(TRANSMIT[dust]) / (Y_BOUNDS[1] - Y_BOUNDS[0])


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def source_rgb(base, lighting, root, light, dust):
    if dust != "none":
        return root / "rgb" / dust / light
    if light == "ev0":
        return base / "sensor/public"
    return lighting / light / "public"


def source_depth(base, root, dust):
    return base / "front/noisy" if dust == "none" else root / "ranges" / dust
