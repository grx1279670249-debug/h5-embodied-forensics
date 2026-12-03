#!/usr/bin/env python3
"""跑一个回合，每一步存一张"真值 vs 已观测证据"并排图。用于人工检查仿真是否
符合直觉（会不会出现"障碍物挡住了但还是能看到"这类明显错误），不是自动化测试。

用法（需要venv里的matplotlib）：
    cd code/forensics
    .venv/bin/python -m forensics.scripts.run_visual_demo --seed 0 --out-dir /tmp/forensics_viz

依赖：本目录下的 .venv（系统matplotlib与本机numpy 2.x不兼容，见README）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from forensics.evidence.placeholder_detector import detections_to_evidence
from forensics.sim.config import SimConfig
from forensics.sim.env import ForensicsSimEnv
from forensics.viz.plot import save_side_by_side


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default="/tmp/forensics_viz")
    parser.add_argument(
        "--surface-type", type=str, default="planar", choices=["planar", "vertical", "overhead"],
        help="区域表面类型，见 entities.py::SURFACE_TYPES 模块级注释（2026-09-22新增）",
    )
    parser.add_argument(
        "--restricted-arc-deg", type=float, default=90.0,
        help="vertical/overhead 表面下视角集合的弧度范围，见 config.py::restricted_arc_deg",
    )
    args = parser.parse_args()

    cfg = SimConfig(
        seed=args.seed, max_steps=args.max_steps, min_targets=3, max_targets=5, max_obstacles=3,
        surface_type=args.surface_type, restricted_arc_deg=args.restricted_arc_deg,
    )
    env = ForensicsSimEnv(cfg)
    out_dir = Path(args.out_dir)

    obs = env.reset(seed=args.seed)
    layout = env.oracle()  # 仅demo/调试脚本可以这样用
    all_evidence = list(detections_to_evidence(obs.detections, obs.step_index, obs.viewpoint_id))
    save_side_by_side(layout, all_evidence, obs.viewpoint_id, out_dir / "step_00.png", step_index=0)
    print(f"step 0 (viewpoint={obs.viewpoint_id}): {len(obs.detections)} detections -> {out_dir/'step_00.png'}")

    # 简单策略：按视角编号顺序遍历一圈，便于人工核对每个视角画面的合理性
    for i in range(1, args.max_steps + 1):
        vp = i % env.n_viewpoints
        result = env.step(vp)
        units = detections_to_evidence(result.detections, result.step_index, result.viewpoint_id)
        all_evidence.extend(units)
        out_path = out_dir / f"step_{i:02d}.png"
        save_side_by_side(layout, all_evidence, result.viewpoint_id, out_path, step_index=i)
        print(
            f"step {i} (viewpoint={result.viewpoint_id}, failed={result.action_failed}): "
            f"{len(result.detections)} new detections, {len(all_evidence)} cumulative -> {out_path}"
        )
        if result.done:
            break

    print(f"\n完成，共{len(list(out_dir.glob('step_*.png')))}张图存于 {out_dir}")


if __name__ == "__main__":
    main()
