"""桥梁多构件表面场景的可视化（matplotlib，2D，非渲染仿真）。

`viz/plot.py` 只支持旧 M1 方块场景（`sim/env.py` 的 `Layout`/`Viewpoint`）；
本模块对应 `sim/bridge_surface.py` 的 `BridgeSurfaceEnv`，是 M2 起的实际场地。

三种视图，刻意分开：

- ``plot_component_truth``：单构件表面**展开图**，画隐藏真值——病害点、遮挡矩形。
  **只能从 ``env.oracle()`` 取数据，仅供调试/汇报/评估核对，不代表策略能看到什么。**
- ``plot_component_evidence``：同一张表面展开图，但只画**策略实际拿到的内容**——
  采样点四态+质量、检测的估计位置。数据来自 M2 `ObservationEvent`，不碰 oracle。
- ``plot_world_layout``：世界坐标俯视图，画各构件表面在世界系里的相对位置、
  候选相机位姿与朝向、可达智能体。属于公开任务信息（`TaskSpec`），不含真值。

病害在本仿真里是**表面上的一个类别点**（`SurfaceDefect(u, v, category)`），
没有形态、宽度、长度或严重程度。图上的标记只表示"这里有一处该类别的病害实例"，
**不是裂缝形态示意图**。见 docs/bridge_surface_scenario.md。
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 必须在 import pyplot 前设置；无显示环境下也能保存图片
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# 中文标签需要 CJK 字体；找不到时静默回退，不因找字体失败而让绘图整体报错。
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "AR PL UMing TW MBE", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 采样点四态（+not_acquired）的配色。这套颜色直接对应 pws_contract.md 的三态区分：
# 绿=合格无检出可用的阴性证据来源；红/橙="去看了但看不清"的欠账；灰白="从没去看过"的空白。
SAMPLE_STATUS_STYLE = {
    "observed":     dict(color="#2e7d32", label="observed 看清了"),
    "occluded":     dict(color="#c62828", label="occluded 被遮挡"),
    "out_of_view":  dict(color="#ef6c00", label="out_of_view 不在视野"),
    "unknown":      dict(color="#bdbdbd", label="unknown 未知"),
    "not_acquired": dict(color="#eeeeee", label="not_acquired 未采集"),
}

# 病害类别 -> 标记样式。四个都是占位类别，未与第4章真实病害体系对齐。
DEFECT_STYLE = {
    "crack":          dict(marker="X", color="#b71c1c", size=150, label="crack 裂缝"),
    "spall":          dict(marker="s", color="#e65100", size=120, label="spall 剥落"),
    "pavement_crack": dict(marker="P", color="#4a148c", size=150, label="pavement_crack 路面裂缝"),
    "pothole":        dict(marker="o", color="#3e2723", size=130, label="pothole 坑洞"),
}
_DEFECT_FALLBACK = dict(marker="*", color="magenta", size=140, label="未登记类别")


def _defect_style(category: str) -> dict:
    return DEFECT_STYLE.get(category, {**_DEFECT_FALLBACK, "label": f"{category}（未登记）"})


def _draw_surface_frame(ax, component, *, title: str) -> None:
    """表面边框 + 2x2 子区域网格。网格与 build_public_task 的切分方式保持一致。"""
    w, h = component.width, component.height
    ax.add_patch(Rectangle((0, 0), w, h, facecolor="#fafafa", edgecolor="black", linewidth=1.4, zorder=0))
    ax.axvline(w / 2, color="black", linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)
    ax.axhline(h / 2, color="black", linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)
    for row in range(2):
        for col in range(2):
            ax.annotate(
                f"{component.surface_id}:r{row}{col}",
                ((col + 0.5) * w / 2, (row + 0.98) * h / 2),
                fontsize=6, color="#616161", ha="center", va="top", zorder=5,
            )
    ax.set_xlim(-0.12 * w, 1.12 * w)
    ax.set_ylim(-0.12 * h, 1.12 * h)
    ax.set_aspect("equal")
    ax.set_xlabel(f"u (m)  —  坐标系 {component.surface_id}_uv")
    ax.set_ylabel("v (m)")
    ax.set_title(title, fontsize=9)


def plot_component_truth(
    component,
    defects,
    occluders=(),
    ax=None,
    title: str | None = None,
):
    """单构件表面展开图 · 隐藏真值面板。

    ``defects`` / ``occluders`` 应来自 ``env.oracle()``（评估专用）。本函数不做
    任何"策略能否看到"的判断——它画的就是真值，调用方自己负责不要把这张图
    当成策略观测。
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(5.2, 5.2))

    _draw_surface_frame(
        ax, component,
        title=title or f"[评估专用·真值] {component.component_id} / {component.surface_id}"
                       f"（{component.orientation}）",
    )

    for occ in occluders:
        if occ.surface_id != component.surface_id:
            continue
        ax.add_patch(Rectangle(
            (occ.u_min, occ.v_min), occ.u_max - occ.u_min, occ.v_max - occ.v_min,
            facecolor="#455a64", alpha=0.35, hatch="//", edgecolor="#263238",
            linewidth=1.0, zorder=2,
        ))
        ax.annotate(
            f"遮挡 depth_y={occ.depth_y}", ((occ.u_min + occ.u_max) / 2, (occ.v_min + occ.v_max) / 2),
            fontsize=6, color="#263238", ha="center", zorder=6,
        )

    seen_categories = []
    for d in defects:
        if d.surface_id != component.surface_id:
            continue
        style = _defect_style(d.category)
        ax.scatter(d.u, d.v, marker=style["marker"], s=style["size"], color=style["color"],
                   edgecolors="white", linewidths=0.8, zorder=7)
        ax.annotate(
            f"{d.category}\n[{d.instance_id}]", (d.u, d.v), fontsize=6, color=style["color"],
            textcoords="offset points", xytext=(0, 9), ha="center", zorder=7,
        )
        if d.category not in seen_categories:
            seen_categories.append(d.category)

    if seen_categories:
        handles = [
            Line2D([], [], linestyle="none", marker=_defect_style(c)["marker"],
                   color=_defect_style(c)["color"], markersize=8, label=_defect_style(c)["label"])
            for c in seen_categories
        ]
        ax.legend(handles=handles, fontsize=6, loc="lower left", framealpha=0.9)

    if own_fig:
        return fig, ax
    return ax


def plot_component_evidence(
    component,
    regions,
    sample_status: dict,
    detections=(),
    ax=None,
    title: str | None = None,
):
    """单构件表面展开图 · 策略视角面板。

    ``regions``：该构件的公开 `InspectionRegion` 列表（来自 `TaskSpec`，含采样点坐标）。
    ``sample_status``：``{sample_id: (status, quality_or_None)}``，由 M2 观测事件累积。
    ``detections``：``(u_est, v_est, category, quality_proxy)`` 四元组，来自 `EvidenceUnit`。
    全部是策略实际可得的内容，本函数**不接受 oracle 数据**。
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(5.2, 5.2))

    _draw_surface_frame(
        ax, component,
        title=title or f"[策略视角] 已获得的观测证据 · {component.surface_id}",
    )

    present = []
    for region in regions:
        if region.surface_id != component.surface_id:
            continue
        for pt in region.samples:
            status, quality = sample_status.get(pt.sample_id, ("not_acquired", None))
            style = SAMPLE_STATUS_STYLE.get(status, SAMPLE_STATUS_STYLE["unknown"])
            # observed 的点用质量代理调透明度/大小：质量越低，这条"阴性证据"越不可靠。
            alpha = 0.3 + 0.7 * quality if (status == "observed" and quality is not None) else 0.85
            size = 26 + 46 * quality if (status == "observed" and quality is not None) else 26
            ax.scatter(pt.u, pt.v, s=size, color=style["color"], alpha=alpha,
                       edgecolors="#37474f", linewidths=0.4, zorder=4)
            if status not in present:
                present.append(status)

    # 同一处病害会被多个视角各检出一次（这正是 H5 要处理的"跨视角是不是同一个
    # 目标"），标注位置必须错开，否则叠成一团看不出到底有几条独立证据。
    _LABEL_OFFSETS = [(10, 10), (10, -14), (-10, 10), (-10, -14), (0, 18), (0, -22)]
    seen_categories = []
    for i, (u_est, v_est, category, quality) in enumerate(detections):
        style = _defect_style(category) if category else _DEFECT_FALLBACK
        ax.scatter(u_est, v_est, marker=style["marker"], s=style["size"] * 0.9,
                   facecolors="none", edgecolors=style["color"], linewidths=2.0, zorder=8)
        offset = _LABEL_OFFSETS[i % len(_LABEL_OFFSETS)]
        ax.annotate(
            f"{category or '?'} q={quality:.2f}", (u_est, v_est), fontsize=5.5, color=style["color"],
            textcoords="offset points", xytext=offset, zorder=9,
            ha="left" if offset[0] >= 0 else "right",
            arrowprops=dict(arrowstyle="-", color=style["color"], linewidth=0.5, alpha=0.6),
        )
        if category and category not in seen_categories:
            seen_categories.append(category)

    handles = [
        Line2D([], [], linestyle="none", marker="o", color=SAMPLE_STATUS_STYLE[s]["color"],
               markersize=7, label=SAMPLE_STATUS_STYLE[s]["label"])
        for s in SAMPLE_STATUS_STYLE if s in present
    ]
    handles += [
        Line2D([], [], linestyle="none", marker=_defect_style(c)["marker"], markerfacecolor="none",
               markeredgecolor=_defect_style(c)["color"], markeredgewidth=2.0, markersize=9,
               label=f"检测(空心) {c}")
        for c in seen_categories
    ]
    if handles:
        ax.legend(handles=handles, fontsize=6, loc="lower left", framealpha=0.9, ncol=1)

    if own_fig:
        return fig, ax
    return ax


def plot_world_layout(cfg, task, ax=None, title: str | None = None):
    """世界坐标俯视图（x-y 平面）：各构件表面位置、候选相机位姿与可达智能体。

    只使用 `BridgeSurfaceConfig` 的几何与公开 `TaskSpec`，不含病害真值。
    注意俯视图会把 z 轴压掉：``horizontal_down`` 的相机在表面正上方
    （z=+stand_off），俯视图里会与表面重叠，这是投影造成的，不是位置冲突。
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(11, 4.2))

    agent_color = {"ground": "#1565c0", "spatial": "#6a1b9a"}

    for component in cfg.components:
        x0 = component.world_offset_x
        if component.orientation == "vertical":
            # 表面落在 y=0 的一条线段上（法向 -y），相机在 y=-stand_off
            ax.plot([x0, x0 + component.width], [0, 0], color="black", linewidth=4.0, zorder=3)
            label_xy = (x0 + component.width / 2, 0.16)
        else:  # horizontal_down：表面是 z=0 平面上的矩形，相机在正上方
            ax.add_patch(Rectangle((x0, 0), component.width, component.height,
                                   facecolor="#cfd8dc", edgecolor="black", linewidth=1.4, zorder=2))
            label_xy = (x0 + component.width / 2, component.height + 0.16)
        agents = "/".join(component.accessible_agents)
        ax.annotate(
            f"{component.component_id}\n{component.surface_id}\n({component.orientation})\n"
            f"可达: {agents}\n类别: {', '.join(component.target_categories)}",
            label_xy, fontsize=6.5, ha="center", va="bottom", zorder=6,
        )

    # 竖直表面上、只差高度(z)的两个候选视角在俯视图里落在同一点——z 被压掉了。
    # 不挪动标记位置（那会谎报几何），只把标签逐个向下错开，并在图注里说明。
    stacked: dict[tuple[float, float], int] = {}
    for cand in task.candidates:
        if cand.pose is None:
            continue
        px, py, pz = cand.pose.position
        fx, fy, _fz = cand.pose.forward
        color = agent_color.get(cand.agent_id, "#546e7a")
        ax.scatter(px, py, marker="^", s=70, color=color, zorder=7)
        key = (round(px, 6), round(py, 6))
        rank = stacked.get(key, 0)
        stacked[key] = rank + 1
        ax.annotate(f"v{cand.viewpoint_id} (z={pz:.2f})", (px, py), fontsize=5.5, color=color,
                    textcoords="offset points", xytext=(7, 4 - 9 * rank), zorder=7)
        norm = math.hypot(fx, fy)
        if norm > 1e-9:  # 纯垂直朝向（俯拍）在俯视图上没有方向可画
            ax.arrow(px, py, 0.22 * fx / norm, 0.22 * fy / norm, head_width=0.06,
                     head_length=0.07, fc=color, ec=color, zorder=7, length_includes_head=True)

    handles = [
        Line2D([], [], linestyle="none", marker="^", color=c, markersize=9, label=f"{a} 候选视角")
        for a, c in agent_color.items()
        if any(cand.agent_id == a for cand in task.candidates)
    ]
    ax.legend(handles=handles, fontsize=7, loc="upper right", framealpha=0.9)
    ax.set_aspect("equal")
    ax.set_xlabel("世界 x (m)")
    ax.set_ylabel("世界 y (m)")
    ax.set_title(title or f"世界坐标俯视图 · task_id={task.task_id}"
                          "（公开任务信息，不含病害真值）", fontsize=9)
    ax.annotate(
        "俯视图压掉 z 轴：竖直面上只差高度的候选视角会重叠在同一点（标签已注明 z）；"
        "俯拍构件的相机位于其表面正上方。",
        xy=(0.01, -0.22), xycoords="axes fraction", fontsize=6.5, color="#616161", va="top",
    )
    ax.grid(True, linestyle=":", alpha=0.4)

    if own_fig:
        return fig, ax
    return ax


def save_figure(fig, out_path: str | Path, dpi: int = 130) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
