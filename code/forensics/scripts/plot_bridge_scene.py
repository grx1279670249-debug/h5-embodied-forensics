#!/usr/bin/env python3
"""把当前桥梁多构件表面场景画出来（含病害标注），用于人工核对与汇报。

这是**可视化脚本，不是实验**。它不训练、不评估、不产生任何 H5/H6 结论，
只是把 `sim/bridge_surface.py` 里已有的几何、可达性、病害真值和一次真实
观测回合画成图，方便肉眼确认"环境到底长什么样"。

产出三类图（写入 --out-dir）：
    world_layout.png          世界坐标俯视图：构件相对位置、候选视角、可达智能体（公开信息）
    surface_<id>_truth.png    单构件表面展开图 · 隐藏真值（病害点 + 遮挡矩形）【评估专用】
    surface_<id>_compare.png  左真值 / 右策略视角 并排对照

场景由 --scene 选择：
    default  当前默认场景：仅 railing_01 一个构件（crack/spall，ground 可达）
    multi    三构件演示场景：护栏(竖直,ground) + 桥面板(俯拍,ground) + 墩身(竖直,spatial)

用法（在 code/ 目录下）：
    forensics/.venv/bin/python -m forensics.scripts.plot_bridge_scene \
        --scene multi --out-dir /tmp/bridge_scene
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from forensics.evidence.bridge_adapter import surface_step_to_observation
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, ComponentSurfaceSpec, PlaneOccluder, SurfaceDefect,
)
from forensics.viz.bridge_plot import (
    plot_component_evidence, plot_component_truth, plot_world_layout, save_figure,
)

# 采样状态的信息量排序，与 state/schema.py::_STATUS_RANK 的约定一致：
# 回合内累积时取"信息量更高"的那个状态（框架§4.1 回合内跨次观测）。
_STATUS_RANK = {"observed": 4, "occluded": 3, "out_of_view": 2, "not_acquired": 1, "unknown": 0}


def _scene_default():
    """当前默认场景：只有 default_component()（护栏），病害由显式给定以保证可复现。"""
    cfg = BridgeSurfaceConfig(max_actions=8)
    defects = (
        SurfaceDefect("truth_0", 0.30, 0.35, "crack", surface_id="railing_face"),
        SurfaceDefect("truth_1", 0.85, 0.95, "spall", surface_id="railing_face"),
    )
    occluders = (PlaneOccluder(0.55, 1.05, 0.05, 0.50, depth_y=-0.3, surface_id="railing_face"),)
    plan = [(0, "ground"), (1, "ground"), (2, "ground"), (3, "ground")]
    return cfg, defects, occluders, plan


def _scene_multi():
    """三构件演示场景。桥面板与墩身当前**只存在于测试与本脚本**，不是默认场景。"""
    deck = ComponentSurfaceSpec(
        surface_id="deck_face", component_id="deck_01", width=1.6, height=1.2,
        orientation="horizontal_down", stand_off=0.7, world_offset_x=3.0,
        target_categories=("pavement_crack", "pothole"), accessible_agents=("ground",),
    )
    pier = ComponentSurfaceSpec(
        surface_id="pier_face", component_id="pier_01", width=1.2, height=1.6,
        orientation="vertical", stand_off=1.0, world_offset_x=6.0,
        target_categories=("crack", "spall"), accessible_agents=("spatial",),
    )
    cfg = BridgeSurfaceConfig(max_actions=16, extra_components=(deck, pier))
    defects = (
        SurfaceDefect("truth_0", 0.30, 0.35, "crack", surface_id="railing_face"),
        SurfaceDefect("truth_1", 0.85, 0.95, "spall", surface_id="railing_face"),
        SurfaceDefect("truth_2", 0.45, 0.30, "pavement_crack", surface_id="deck_face"),
        SurfaceDefect("truth_3", 1.20, 0.85, "pothole", surface_id="deck_face"),
        SurfaceDefect("truth_4", 0.60, 1.25, "crack", surface_id="pier_face"),
    )
    # 遮挡只支持竖直表面（horizontal_down 构造时会报错），所以只放在护栏上。
    occluders = (PlaneOccluder(0.55, 1.05, 0.05, 0.50, depth_y=-0.3, surface_id="railing_face"),)
    # 视角编号按 cfg.components 顺序、每构件 2x2 个子区域、每个可达智能体一份来分配：
    # 护栏 v0-v3 (ground)、桥面板 v4-v7 (ground)、墩身 v8-v11 (spatial)。
    plan = (
        [(v, "ground") for v in range(0, 8)]
        + [(v, "spatial") for v in range(8, 12)]
    )
    return cfg, defects, occluders, plan


_SCENES = {"default": _scene_default, "multi": _scene_multi}


def _run_episode(env: BridgeSurfaceEnv, plan, *, seed: int, episode_id: str):
    """跑一个固定动作序列的回合，返回 M2 观测事件列表。不做任何决策。"""
    events = [surface_step_to_observation(env.reset(seed=seed, episode_id=episode_id))]
    for viewpoint_id, agent_id in plan:
        events.append(surface_step_to_observation(env.step(viewpoint_id, agent_id=agent_id)))
    return events


def _accumulate(events, frame_to_surface):
    """把观测事件累积成 {sample_id: (status, quality)} 与按表面分组的检测列表。

    只读 M2 公开事件，不碰 oracle。状态取信息量更高者（与 PWS 的
    monotone_within_episode 假设一致——这是假设不是事实，真机上会被违反）。
    """
    sample_status: dict[str, tuple[str, float | None]] = {}
    detections_by_surface: dict[str, list] = {}
    for event in events:
        for region in event.regions:
            for sample in region.samples:
                prev = sample_status.get(sample.sample_id)
                new = (sample.status, sample.quality_proxy)
                if prev is None or _STATUS_RANK[new[0]] > _STATUS_RANK[prev[0]]:
                    sample_status[sample.sample_id] = new
                elif (new[0] == prev[0] == "observed"
                      and (new[1] or 0) > (prev[1] or 0)):
                    sample_status[sample.sample_id] = new
        for unit in event.detections:
            surface_id = frame_to_surface.get(unit.coordinate_frame)
            if surface_id is None:
                raise ValueError(f"检测的坐标系 {unit.coordinate_frame!r} 无法定位到表面")
            detections_by_surface.setdefault(surface_id, []).append(
                (unit.x_est, unit.y_est, unit.category, unit.quality_proxy or 0.0)
            )
    return sample_status, detections_by_surface


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=sorted(_SCENES), default="multi")
    parser.add_argument("--out-dir", type=str, default="/tmp/bridge_scene")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg, defects, occluders, plan = _SCENES[args.scene]()
    env = BridgeSurfaceEnv(cfg, defects=defects, occluders=occluders)
    events = _run_episode(env, plan, seed=args.seed, episode_id=f"viz_{args.scene}")
    task = env.task_spec

    # 真值只从 oracle() 取，且只用于左侧"评估专用"面板。
    truth = env.oracle()
    truth_defects = tuple(SurfaceDefect(**d) for d in truth["defects"])
    truth_occluders = tuple(PlaneOccluder(**o) for o in truth["occluders"])

    frame_to_surface = {f"{c.surface_id}_uv": c.surface_id for c in cfg.components}
    sample_status, detections_by_surface = _accumulate(events, frame_to_surface)

    out_dir = Path(args.out_dir)
    written = []

    fig, _ = plot_world_layout(cfg, task)
    written.append(save_figure(fig, out_dir / "world_layout.png"))

    for component in cfg.components:
        regions = [r for r in task.regions if r.surface_id == component.surface_id]

        fig, _ = plot_component_truth(component, truth_defects, truth_occluders)
        written.append(save_figure(fig, out_dir / f"surface_{component.surface_id}_truth.png"))

        fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.4))
        plot_component_truth(
            component, truth_defects, truth_occluders, ax=axes[0],
            title=f"[评估专用·真值] {component.component_id} / {component.surface_id}"
                  f"（{component.orientation}，可达 {'/'.join(component.accessible_agents)}）",
        )
        plot_component_evidence(
            component, regions, sample_status,
            detections=detections_by_surface.get(component.surface_id, ()), ax=axes[1],
            title=f"[策略视角] 跑完 {len(events) - 1} 个动作后攒到的证据",
        )
        fig.suptitle(
            f"病害为合成类别点，无形态/尺寸/严重程度；参数均未由真机或真实病害标定"
            f"（scene={args.scene}, seed={args.seed}）", fontsize=8, color="#b71c1c",
        )
        fig.tight_layout()
        written.append(save_figure(fig, out_dir / f"surface_{component.surface_id}_compare.png"))

    print(f"场景: {args.scene}   构件数: {len(cfg.components)}   "
          f"区域数: {len(task.regions)}   候选视角: {len(task.candidates)}   "
          f"采样点: {sum(len(r.samples) for r in task.regions)}")
    print(f"类别域: {', '.join(task.target_categories)}")
    print(f"病害真值(评估专用): {len(truth_defects)} 处 -> "
          + ", ".join(f"{d.surface_id}({d.u:.2f},{d.v:.2f}):{d.category}" for d in truth_defects))
    observed = sum(1 for s, _ in sample_status.values() if s == "observed")
    print(f"回合结束: 采样点 observed {observed}/{len(sample_status)}，"
          f"检测 {sum(len(v) for v in detections_by_surface.values())} 条")
    for path in written:
        print(f"  写出 {path}")


if __name__ == "__main__":
    main()
