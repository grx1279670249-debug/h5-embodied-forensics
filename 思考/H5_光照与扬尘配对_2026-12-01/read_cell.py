"""Run archived readers with public current-view data, then replay H5 with a common RGB first look."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from plume import LIGHTS, NOISE, SHOTS, TRANSMIT, digest, source_depth, source_rgb, write_json

FRONT_HASH = "07737cfec22b86470b0d19727a80249a11ce830a948465072312a4099a2cdea7"
REPLAY_HASH = "4f21896e4a80f48e7445049d5925ad42a1c89e8b447ca3763e8179d5af612ed2"


def as_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_lines(path, rows):
    with path.open("w") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def check_previous(path, previous):
    if path.read_bytes() != previous.read_bytes():
        raise ValueError(f"Clear control differs from original: {previous}")


def depth_first(args, rgb, noisy, raw):
    sys.path.insert(0, str(args.base / "front"))
    sys.path.insert(0, str(args.lighting / "depth_probe"))
    import observe
    import depth_shape

    assert digest(Path(depth_shape.__file__)) == args.probe_hash
    frozen = args.output / "records/primary" / args.dust / args.light / "raw.jsonl"
    rgb_control = {(k["case"],k["shot"]):k for k in as_lines(frozen) if k["modality"] == "rgb"}
    out = []
    for cid in sorted({case for case, _ in rgb_control}):
        for shot in SHOTS:
            out.append(rgb_control[cid,shot])
            with Image.open(rgb / cid / (shot + ".png")) as image:
                anchors, cyan = observe.marks(np.asarray(image.convert("RGB")))
            for mode in NOISE:
                if anchors is None:
                    rep = observe.SurfaceReport(0, "unknown")
                    diag = dict(source="no_marker_registration", anchors_xy=[None]*3, trace_xy=[])
                else:
                    with np.load(noisy / cid / f"{shot}_{mode}.npz") as rv:
                        diag = depth_shape.measure(observe, anchors, cyan, rv["depth_z_m"], rv["K"], observe.SIGMA_M[mode])
                    rep = observe.SurfaceReport(16,"seen",diag["contour_mask"],diag["shape"])
                out.append(dict(case=cid, shot=shot, modality=mode, report=rep.to_wire(), diagnostics=diag))
    write_lines(raw, out)


def run(args):
    base, lighting, root = args.base, args.lighting, args.output
    project = base.parent.parent
    sys.path.insert(0, str(project / "code"))
    assert digest(base/"front/observe.py") == FRONT_HASH and digest(base/"h5/replay.py") == REPLAY_HASH
    rgb = source_rgb(base, lighting, root, args.light, args.dust)
    noisy = source_depth(base, root, args.dust)
    assert len(list(rgb.glob("*/ready.json"))) == 36
    cell = root / "records" / args.method / args.dust / args.light
    cell.mkdir(parents=True, exist_ok=True)
    raw = cell / "raw.jsonl"
    if args.method == "primary":
        subprocess.run([sys.executable, str(base/"front/observe.py"), str(rgb), str(noisy), str(raw)], check=True)
    else:
        assert args.light == "ev_minus4"
        depth_first(args, rgb, noisy, raw)
    clean_reference = None
    if args.dust == "none":
        if args.method == "primary":
            old = base if args.light == "ev0" else lighting / args.light
        else:
            old = lighting / "depth_probe"
        if args.method == "primary":
            check_previous(raw, old / "front/reports.jsonl")
        else:
            assert as_lines(raw) == as_lines(old / "front/reports.jsonl")
        clean_reference = digest(old / "front/reports.jsonl")

    rows = as_lines(raw)
    assert len(rows) == 324 and len({(r["case"],r["shot"],r["modality"]) for r in rows}) == 324
    first = {r["case"]: r for r in rows if r["shot"] == "front" and r["modality"] == "rgb"}
    assert len(first) == 36
    fixed = [dict(first[r["case"]], modality=r["modality"]) if r["shot"]=="front" else r for r in rows]
    (cell / "front").mkdir(exist_ok=True)
    packed = cell / "front/reports.jsonl"
    write_lines(packed, fixed)
    h5 = cell / "h5/out"
    subprocess.run(["/root/autodl-tmp/forensics-dev-venv/bin/python", str(base / "h5/replay.py"),
                    "--root", str(project), "--reports", str(packed), "--output", str(h5), "--expected-cases", "36"], check=True)
    for src in ("checkpoint.json", "two_eye_envelope.json", "controls.json"):
        check_previous(h5 / src, base / "h5/out" / src)
    traces = as_lines(h5 / "prefixes.jsonl")
    for trace in traces:
        assert trace["first"]["report"] == first[trace["case"]]["report"]
    assert len(traces) == 324
    write_json(cell / "receipt.json", dict(clear_reference_hash=clean_reference, raw_hash=digest(raw),
               effective_reports_hash=digest(packed), h5_hash=digest(h5/"prefixes.jsonl"),
               common_first_rgb=True, replays=len(traces), front_hash=FRONT_HASH, replay_hash=REPLAY_HASH))
    print("READ_OK", args.method, args.dust, args.light, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for item in ("base","lighting","output"):
        p.add_argument(item, type=lambda a: Path(a).resolve())
    p.add_argument("method", choices=("primary","depth_first"))
    p.add_argument("dust", choices=list(TRANSMIT))
    p.add_argument("light", choices=list(LIGHTS))
    p.add_argument("probe_hash")
    run(p.parse_args())
