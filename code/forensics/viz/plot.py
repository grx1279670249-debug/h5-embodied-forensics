"""matplotlib 俯视图可视化（2D，非渲染仿真——只是把状态级仿真的数据画出来看）。

两种视图，刻意分开，不要混用：

- ``plot_oracle_snapshot``：画真值（区域边界、目标真实位置/颜色/形状、障碍物、
  全部预设视角）。仅用于调试/演示/核对，**不代表策略能看到的信息**——
  函数名和docstring都刻意强调"oracle"，避免以后被误用成"策略观测"的画法。
- ``plot_evidence_snapshot``：画"目前为止已经攒到的证据"（EvidenceUnit的
  估计位置、类别、质量），这才是对应策略实际观测能力的视图：只画已经
  通过 env.step() 观测到、转换成 EvidenceUnit 的内容，不能访问 oracle。

默认使用 Agg 后端（无需图形界面），适合在服务器/无显示环境下跑。
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 必须在 import pyplot 前设置；无显示环境下也能保存图片
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

# 中文标签需要CJK字体，否则中文字符会显示为方框（本机已装 Noto Sans CJK SC）。
# 找不到该字体时静默回退到默认字体，不因为找字体失败而让绘图整体报错。
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "AR PL UMing TW MBE", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from forensics.evidence.schema import EvidenceUnit
from forensics.sim.entities import Layout, Viewpoint

_CATEGORY_COLOR_FALLBACK = "gray"


def _category_to_color(category: str | None) -> str:
    if category is None:
        return _CATEGORY_COLOR_FALLBACK
    # category 形如 "red_square"，取颜色前缀；不认识的颜色名回退为灰色
    prefix = category.split("_", 1)[0]
    known = {"red", "green", "blue", "yellow", "purple"}
    return prefix if prefix in known else _CATEGORY_COLOR_FALLBACK


def _draw_region_boundary(ax, width: float, height: float) -> None:
    ax.plot([0, width, width, 0, 0], [0, 0, height, height, 0], color="black", linewidth=1.0)
    ax.set_xlim(-0.5, width + 0.5)
    ax.set_ylim(-0.5, height + 0.5)
    ax.set_aspect("equal")


def _draw_viewpoints(ax, viewpoints: list[Viewpoint], current_id: int | None) -> None:
    for vp in viewpoints:
        is_current = vp.viewpoint_id == current_id
        color = "tab:blue" if is_current else "lightgray"
        ax.plot(vp.x, vp.y, marker="^", color=color, markersize=8 if is_current else 5, zorder=3)
        ax.annotate(
            str(vp.viewpoint_id), (vp.x, vp.y), fontsize=6, color=color,
            textcoords="offset points", xytext=(4, 4),
        )
        if is_current:
            # 画一个楔形表示FOV，半径用max_range截断到一个较小的展示长度，避免楔形过大遮住画面
            display_r = min(vp.max_range, 3.0)
            wedge = Wedge(
                (vp.x, vp.y), display_r,
                math.degrees(vp.heading_rad) - vp.fov_deg / 2,
                math.degrees(vp.heading_rad) + vp.fov_deg / 2,
                alpha=0.12, color="tab:blue", zorder=1,
            )
            ax.add_patch(wedge)


def plot_oracle_snapshot(
    layout: Layout,
    current_viewpoint_id: int | None = None,
    ax=None,
    title: str | None = None,
):
    """画真值快照。仅供调试/演示，调用方需自行保证不把这个图当作"策略观测"使用。"""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(5, 5))

    _draw_region_boundary(ax, layout.region.width, layout.region.height)
    _draw_viewpoints(ax, layout.viewpoints, current_viewpoint_id)

    # 热点中心（若使用hotspot分布）：虚线圆圈标注，仅供调试核对，明确不是策略
    # 可见的信息（热点半径只是示意，非精确覆盖边界）。
    if layout.hotspot_centers:
        hotspot_r = layout.region.diagonal * 0.25  # 与 config.hotspot_radius_factor 默认值一致的示意半径
        for hx, hy in layout.hotspot_centers:
            ax.add_patch(
                Circle((hx, hy), hotspot_r, facecolor="none", edgecolor="orange",
                       linestyle="--", linewidth=1.2, zorder=1)
            )

    for obs in layout.obstacles:
        ax.add_patch(Circle((obs.x, obs.y), obs.radius, color="dimgray", alpha=0.5, zorder=2))

    for t in layout.targets:
        color = t.color if t.color in {"red", "green", "blue", "yellow", "purple"} else "black"
        ax.add_patch(Circle((t.x, t.y), t.radius, color=color, alpha=0.9, zorder=4))
        ax.annotate(
            f"T{t.target_id}:{t.shape}", (t.x, t.y), fontsize=6,
            textcoords="offset points", xytext=(0, -12), ha="center",
        )

    ax.set_title(title or f"真值快照（oracle，仅供调试，非策略观测，surface={layout.region.surface_type}）")
    if own_fig:
        return fig, ax
    return ax


def plot_evidence_snapshot(
    layout_region_wh: tuple[float, float],
    viewpoints: list[Viewpoint],
    evidence_units: list[EvidenceUnit],
    current_viewpoint_id: int | None = None,
    ax=None,
    title: str | None = None,
):
    """画"目前为止已观测到的证据"。只接受 EvidenceUnit 列表（策略实际能拿到的
    数据），不接受 Layout/oracle，避免调用方顺手把真值也画进来。
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(5, 5))

    width, height = layout_region_wh
    _draw_region_boundary(ax, width, height)
    _draw_viewpoints(ax, viewpoints, current_viewpoint_id)

    for u in evidence_units:
        color = _category_to_color(u.category)
        # 质量越低，透明度越低、点越小——直观表现"这条证据有多不可靠"
        alpha = 0.25 + 0.65 * u.quality_proxy
        size_pts = 40 + 260 * u.quality_proxy
        ax.scatter(
            u.x_est, u.y_est, s=size_pts, color=color, alpha=alpha,
            edgecolors="black", linewidths=0.5, zorder=4,
        )
        label = u.category if u.category else "?"
        ax.annotate(
            f"{label}\nq={u.quality_proxy:.2f}", (u.x_est, u.y_est), fontsize=5,
            textcoords="offset points", xytext=(0, -14), ha="center",
        )

    ax.set_title(title or f"已观测证据快照（{len(evidence_units)}条，非真值）")
    if own_fig:
        return fig, ax
    return ax


def save_side_by_side(
    layout: Layout,
    evidence_units: list[EvidenceUnit],
    current_viewpoint_id: int,
    out_path: str | Path,
    step_index: int = 0,
) -> None:
    """左：真值（调试用）；右：策略实际攒到的证据。并排存一张图，方便人工核对
    "策略看到的" 和 "实际情况" 差多少——这个核对本身只应该在评估/调试时做，
    不应该出现在策略代码路径里。
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    plot_oracle_snapshot(
        layout, current_viewpoint_id=current_viewpoint_id, ax=axes[0],
        title=f"[调试用] 真值 step={step_index}",
    )
    plot_evidence_snapshot(
        (layout.region.width, layout.region.height),
        layout.viewpoints, evidence_units,
        current_viewpoint_id=current_viewpoint_id, ax=axes[1],
        title=f"[策略视角] 已观测证据 step={step_index}",
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
