"""Synthesize imperfect range-camera measurements from each first-hit depth image."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates


CONDITIONS = {
    "low": dict(sigma_mm=1.5, bias_mm=1.0, step_mm=1.0, dropout=.04),
    "high": dict(sigma_mm=7.0, bias_mm=3.0, step_mm=4.0, dropout=.20),
}


def seed(*parts):
    key = "|".join(parts).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def make_depth(clean, case, shot, condition):
    spec = CONDITIONS[condition]
    height, width = clean.shape
    # One slowly varying calibration bias per sensor/configuration and case. Its map
    # in sensor pixel coordinates is shared between front, repeat and side.
    shared = np.random.default_rng(seed("rgbd-pilot-1", case, "fixed", condition))
    bias_grid = shared.standard_normal((9, 12))
    v, u = np.meshgrid(np.linspace(0, 8, height), np.linspace(0, 11, width), indexing="ij")
    bias = map_coordinates(bias_grid, [v, u], order=1, mode="nearest")
    bias -= bias.mean()
    bias *= spec["bias_mm"] / max(bias.std(), 1e-9)
    rng = np.random.default_rng(seed("rgbd-pilot-1", case, shot, condition))
    mm = clean.astype(np.float64) * 1000 + bias + rng.normal(0, spec["sigma_mm"], clean.shape)
    mm = np.rint(mm / spec["step_mm"]) * spec["step_mm"]
    invalid = ~np.isfinite(clean) | (clean <= 0) | (mm <= 0) | (rng.random(clean.shape) < spec["dropout"])
    mm[invalid] = np.nan
    return (mm / 1000).astype(np.float32)


def run(public, output):
    output.mkdir(parents=True, exist_ok=True)
    result = []
    cases = sorted(path.parent for path in public.glob("*/ready.json"))
    if not cases:
        raise ValueError(f"No completed public cases in {public}")
    for folder in cases:
        for shot in ("front", "repeat", "side"):
            with np.load(folder / f"{shot}.npz", allow_pickle=False) as packet:
                clean, K = packet["depth_z_m"], packet["K"]
                for condition in CONDITIONS:
                    target_dir = output / folder.name
                    target_dir.mkdir(exist_ok=True)
                    noisy = make_depth(clean, folder.name, shot, condition)
                    target = target_dir / f"{shot}_{condition}.npz"
                    np.savez_compressed(target, depth_z_m=noisy, K=K)
                    result.append(dict(case=folder.name, shot=shot, condition=condition,
                                       finite=int(np.isfinite(noisy).sum()),
                                       array_sha256=hashlib.sha256(noisy.tobytes()).hexdigest()))
    (output / "noise.json").write_text(json.dumps(dict(conditions=CONDITIONS, records=result), indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
