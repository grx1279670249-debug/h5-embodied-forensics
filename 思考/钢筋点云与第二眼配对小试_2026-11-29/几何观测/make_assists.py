"""Project only the point samples available in the specified observation condition."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ANGLES = (0, -58, 58)
CONDITIONS = {"front": (1,), "repeat": (1, 2), "side": (1, 3)}
WIDTH, HEIGHT, PIXELS_PER_METRE = 480, 448, 900


def font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def projection(xyz, angle):
    theta = np.deg2rad(angle)
    x, y, z = xyz.T
    vx = x*np.cos(theta) + y*np.sin(theta)
    near = x*np.sin(theta) - y*np.cos(theta)
    col = np.rint(WIDTH/2 + vx*PIXELS_PER_METRE).astype(int)
    row = np.rint(HEIGHT/2 - (z-.008)*PIXELS_PER_METRE).astype(int)
    # A two-by-two pixel splat, with orthographic z-buffering. No surface interpolation.
    drawn = np.full(WIDTH*HEIGHT, -1, dtype=np.int32)
    for dx, dy in ((0,0), (0,1), (1,0), (1,1)):
        cx, cy = col+dx, row+dy
        good = np.flatnonzero((cx>=0) & (cx<WIDTH) & (cy>=0) & (cy<HEIGHT))
        flat = cy[good]*WIDTH + cx[good]
        order = np.lexsort((-near[good], flat))
        sorted_px = flat[order]
        first = np.r_[True, sorted_px[1:] != sorted_px[:-1]]
        candidate = good[order[first]]
        pixel = sorted_px[first]
        old = drawn[pixel]
        replace = (old < 0) | (near[candidate] > near[np.maximum(old,0)])
        drawn[pixel[replace]] = candidate[replace]
    pixels = np.full((WIDTH*HEIGHT,3), (13,23,31), dtype=np.uint8)
    valid = drawn >= 0
    # Common measurement axis. Grayscale intensity is unrelated to case or material.
    intensity = np.clip((.103 - y[drawn[valid]])/.235, 0, 1)
    gray = np.round(38 + 208*intensity).astype(np.uint8)
    pixels[valid] = np.repeat(gray[:,None], 3, axis=1)
    return Image.fromarray(pixels.reshape(HEIGHT,WIDTH,3))


def panel(points, output):
    canvas = Image.new("RGB",(len(ANGLES)*WIDTH, HEIGHT+66), (13,23,31))
    draw = ImageDraw.Draw(canvas)
    for i, angle in enumerate(ANGLES):
        x = WIDTH*i
        canvas.paste(projection(points, angle), (x,30))
        draw.text((x+11, 5), f"Observed points   |   {angle:+d} deg", font=font(16), fill="white")
        if i:
            draw.line((x,0,x,HEIGHT+31),fill=(100,114,124))
    draw.text((10,HEIGHT+37),
              "Orthographic reprojections of acquired surfaces. Lighter = closer along the first camera axis. "
              "Dark blue = no projected sample.", font=font(15), fill="white")
    start = canvas.width - 80
    draw.line((start, HEIGHT+57,start+45,HEIGHT+57), fill="white", width=2)
    draw.text((start, HEIGHT+35), "50 mm", font=font(13), fill="white")
    canvas.save(output)


root = Path(sys.argv[1])
folder = root/"assists"
folder.mkdir(exist_ok=True)
manifest = {"yaw_deg": ANGLES, "pixels_per_m": PIXELS_PER_METRE,
            "appearance": "identical global grayscale from world Y; no object labels, surface completion or RGB",
            "observations_per_condition": CONDITIONS, "files": {}}
for code in ("U4","V7"):
    for condition, frames in CONDITIONS.items():
        arrays = []
        for frame in frames:
            with np.load(root/"clouds"/f"{code}_{frame}.npz", allow_pickle=False) as entry:
                arrays.append(entry["xyz_m"])
        # Same-position repeated returns have exactly identical ideal depth.
        # Discard identical sets rather than rewarding them with artificial brightness.
        if len(arrays) == 2 and np.array_equal(*arrays):
            arrays.pop()
        path = folder/f"{code}_{condition}.png"
        panel(np.concatenate(arrays), path)
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["files"][f"{code}_front.png"] == manifest["files"][f"{code}_repeat.png"]
    assert manifest["files"][f"{code}_front.png"] != manifest["files"][f"{code}_side.png"]
(root/"assists.json").write_text(json.dumps(manifest, indent=2)+"\n")
