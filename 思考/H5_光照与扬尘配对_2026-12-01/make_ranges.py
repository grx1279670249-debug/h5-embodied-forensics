"""Simulate first returns through the same world-space plume rendered by Cycles."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from plume import LEADING_FRACTION, NOISE, SCATTER_SHARE, SHOTS, bounds, digest, extinction, write_json


def seeded(case, shot):
    seed = hashlib.sha256(f"airborne-dust-20261201/{case}/{shot}".encode()).digest()
    return np.random.default_rng(int.from_bytes(seed[:8], "little"))


def intersect(clean, K, c2w, box):
    yy, xx = np.indices(clean.shape)
    dirs = np.stack(((xx - K[0,2]) / K[0,0], (yy - K[1,2]) / K[1,1], np.ones_like(xx)), axis=-1)
    world = dirs @ c2w[:3,:3].T
    start = c2w[:3,3]
    entry = np.zeros(clean.shape)
    end = np.where(np.isfinite(clean), clean, 4.).astype(float)
    for ax in range(3):
        speed = world[:,:,ax]
        parallel = np.abs(speed) < 1e-10
        denom = np.where(parallel, 1., speed)
        a = (box[0][ax] - start[ax]) / denom
        b = (box[1][ax] - start[ax]) / denom
        entry = np.maximum(entry, np.where(parallel, -np.inf, np.minimum(a,b)))
        inside = box[0][ax] <= start[ax] <= box[1][ax]
        end = np.minimum(end, np.where(parallel, np.inf if inside else -np.inf, np.maximum(a, b)))
    axial = np.maximum(0., end - entry)
    return entry, axial, axial * np.linalg.norm(dirs, axis=-1)


def make(base, out):
    specs = json.loads((base / "sensor/evaluation/truth.json").read_text())["cases"]
    assert len(specs) == 36
    rows = []
    for spec in specs:
        cid = spec["case_id"]
        rep = spec["replicate"]
        for shot in SHOTS:
            with np.load(base / "sensor/public" / cid / (shot + ".npz")) as data:
                clean, K, c2w = data["depth_z_m"], data["K"], data["c2w"]
            entry, axial, length = intersect(clean, K, c2w, bounds(rep))
            rng = seeded(cid, shot)
            gate, at = rng.random(clean.shape), rng.random(clean.shape)
            read_noise = rng.normal(size=clean.shape)
            cy, cx = np.array(clean.shape) // 2
            outcome_masks = {}
            for dust in ("light", "heavy"):
                sigma = extinction(dust)
                T = np.exp(-sigma * length)
                loss = 1. - T**2
                front = gate < SCATTER_SHARE * loss
                missing = (gate < loss) & ~front
                outside = length == 0
                assert not front[outside].any() and not missing[outside].any()
                if dust == "heavy":
                    assert not (outcome_masks["touched"] & ~(front | missing)).any()
                outcome_masks["touched"] = front | missing
                for mode, sigma_m in (("low", .0015), ("high", .007)):
                    source = base / "front/noisy" / cid / f"{shot}_{mode}.npz"
                    with np.load(source) as data:
                        sensor = data["depth_z_m"].copy()
                        assert np.array_equal(K, data["K"])
                    sampled = sensor.copy()
                    sampled[missing] = np.nan
                    # Retain metric range noise on dust echoes; keep the echo inside the plume.
                    echo = entry + np.clip(at * LEADING_FRACTION * axial + sigma_m * read_noise, 0., axial)
                    sampled[front] = echo[front]
                    material = np.isfinite(sampled) & ~front
                    source_type = material.astype(np.uint8) + 2 * front.astype(np.uint8)
                    assert np.array_equal(np.isfinite(sampled), source_type > 0)
                    assert np.array_equal(sampled[outside], sensor[outside], equal_nan=True)
                    dst = out / "ranges" / dust / cid / f"{shot}_{mode}.npz"
                    private = out / "provenance" / dust / cid / dst.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    private.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(dst, depth_z_m=sampled, K=K)
                    np.savez_compressed(private, source_type=source_type)
                    rows.append(dict(case=cid, shot=shot, dust=dust, mode=mode, placement=rep,
                                 center_T=float(T[cy,cx]), center_path_m=float(length[cy,cx]),
                                 mean_T=float(T.mean()), ray_count=clean.size, cloudy_rays=int((~outside).sum()),
                                 dust_returns=int(front.sum()), opaque_returns=int(material.sum()),
                                 missing=int((source_type == 0).sum()), extra_drops=int((missing & np.isfinite(sensor)).sum()),
                                 file=str(dst.relative_to(out)), sha256=digest(dst),
                                 provenance=str(private.relative_to(out)), provenance_sha256=digest(private)))
            if shot == "front":
                front_path = length.copy()
            if shot == "repeat":
                np.testing.assert_array_equal(front_path, length)
        print(f"RANGES_READY {cid}", flush=True)
    assert len(rows) == 36 * 3 * 2 * 2
    write_json(out / "range_manifest.json", dict(records=rows, total_new=len(rows),
        formula="T=exp(-sigma*path); P(keep clear return)=T^2; P(dust) = 0.30*(1-T^2)",
        return_types={"0":"missing", "1":"opaque scene return", "2":"airborne dust return"},
        range_input_manifest=digest(base / "front/noisy_files.sha256")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    make(args.base.resolve(), args.out.resolve())
