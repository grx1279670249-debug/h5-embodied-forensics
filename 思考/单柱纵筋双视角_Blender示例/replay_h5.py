"""Replay two hand-read image pairs per scene using the frozen P2_C1 H5 stopper."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE = ROOT / "M3_交付记录" / "2026-11-22_P2_C1单柱H5停止判断"
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(ROOT / "code"))

from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.policies.h5_column_stop import decision
from stop_common import ingest, make_stopper, public_inputs


# This registered site has a partially visible near-view contour and a full right-view
# contour under the same obstruction configuration. Neither photograph is registered
# to this actual bridge site. Only the two hand-read shapes below come from the images.
PATCH = "P2_C1:shell:r01:s2_1"
PROXY_MASK_CASE = 2
SIDE_READINGS = {"a": "cue", "b": "clear"}


def replay_pair(case, second, panel, prior, channel, cutoff):
    stopper = make_stopper("h5", "declared", prior, channel)
    steps = []
    for shot in ("front", second):
        image = HERE / "images" / f"case_{case}_{shot}.png"
        capture = image.stem
        is_side = shot == "side"
        shape = SIDE_READINGS[case] if is_side else "unassessed"
        action = PATCH + ("@right" if is_side else "@near")
        row = panel[action]
        if row["column"] != "P2_C1" or row["patch"] != PATCH:
            raise ValueError("Registered site mismatch")
        _, _, bar_masks, surface_masks = row["recipe"]
        contour = bar_masks[PROXY_MASK_CASE]
        surface = surface_masks[PROXY_MASK_CASE]
        report = SurfaceReport(surface, "seen", contour, shape).to_wire()
        event = dict(capture=capture, action=action, pose=row["pose"], patch=PATCH,
                     success=True, report=report)
        proposal = ingest(stopper, event, panel)
        if stopper.integrity_error:
            raise ValueError(stopper.integrity_error)
        outcome = decision(proposal, cutoff)
        steps.append(dict(image=str(image.relative_to(HERE)), sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                          capture=capture, proxy_action=action, proxy_pose=row["pose"],
                          public_report=report, direct_cue=shape == "cue",
                          candidate_patch=proposal["patch"] if proposal else None,
                          support=proposal["support"] if proposal else [],
                          passes_frozen_cutoff=outcome == "positive", decision=outcome))
    return steps


def main():
    panel, prior, channel = public_inputs()
    with (PACKAGE / "results/cutoffs.lock.json").open() as stream:
        cutoff = json.load(stream)["cutoffs"]["h5"]
    out = {
        "说明": "人工判读＋既有机位代理的接口演示。没有对像素做自动测量，也不估计检出概率。",
        "分支": "每个场景的 front+repeat 和 front+side 分别从同一结构先验开始。每条只输入两份当次观察。",
        "代理": "机位、质量和轮廓/表面掩码取自既有 P2_C1 目录的同一登记部位。"
                "与 Blender 机位和三维几何尚未配准。代理掩码不代表从图片恢复的点坐标。",
        "用法": "从案例图目录直接执行 replay_h5.py（需项目依赖 numpy、scipy 等）。"
                "判停调用冻结规则；仅回放给定动作，不运行导航、预算或选点策略。",
        "cutoff_percent": cutoff,
        "proxy_patch": PATCH,
        "proxy_recipe_mask_index": PROXY_MASK_CASE,
        "cases": {}
    }
    for case in SIDE_READINGS:
        out["cases"][case] = {f"front+{second}": replay_pair(case, second, panel, prior, channel, cutoff)
                              for second in ("repeat", "side")}
    (HERE / "h5_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
