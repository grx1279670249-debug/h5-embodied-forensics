"""几何可见性与遮挡判定 + 成像质量代理指标。

不做照片级渲染（M1目标明确排除）：只算"从视角V看目标T，是否在视场角+量程
内、视线是否被障碍物或其它目标遮挡、遮挡到什么程度"，用一个标量质量代理
（0~1）近似表示"这次观测能多大程度支持判断这个目标的颜色/形状"。

质量代理的具体函数形式（衰减系数、遮挡比例算法）都是占位实现，见
sim/config.py 顶部说明；预期在手动演示后用真实"能不能看清"的例子校正，
但函数接口（输入位置/半径，输出0~1质量代理）预期保持不变。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point

from forensics.sim.config import SimConfig
from forensics.sim.entities import Obstacle, Target, Viewpoint


@dataclass(frozen=True)
class VisibilityResult:
    visible: bool  # 是否在FOV+量程内且未被完全遮挡
    quality: float  # 0~1 成像质量代理（0=完全不可见，越接近1越清晰）
    distance: float
    angle_off_center_deg: float
    occluded_fraction: float  # 视线被遮挡的比例估计（0=无遮挡，1=完全遮挡）


def _angle_to(vx: float, vy: float, heading_rad: float, tx: float, ty: float) -> float:
    """目标相对视角朝向的偏离角度（度），范围 [0, 180]。"""
    bearing = math.atan2(ty - vy, tx - vx)
    diff = (bearing - heading_rad + math.pi) % (2 * math.pi) - math.pi
    return abs(math.degrees(diff))


def _occlusion_fraction(
    view_xy: tuple[float, float],
    target_xy: tuple[float, float],
    target_radius: float,
    blockers: list[tuple[float, float, float]],
) -> float:
    """占位遮挡估计：以视线为轴，构造目标的左右切线，统计有多少条采样线
    （模拟目标可见轮廓的若干采样点到视角的连线）被任一遮挡物圆盘截断。

    这不是物理精确的可见面积计算，是一个足以制造"部分遮挡 -> 质量下降"
    "完全遮挡 -> 质量趋近0"梯度的占位近似，具体精度不作为M1验收标准
    （M1验收只要求"随机策略可运行、观测不可越权"，不要求遮挡计算的物理精度）。
    """
    if not blockers:
        return 0.0

    vx, vy = view_xy
    tx, ty = target_xy
    dx, dy = tx - vx, ty - vy
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return 0.0
    # 垂直于视线方向的单位向量，用于在目标圆盘上采样"左中右"三条视线
    perp = (-dy / dist, dx / dist)

    n_samples = 5
    blocked = 0
    for i in range(n_samples):
        frac = (i / (n_samples - 1) - 0.5) * 2.0  # -1..1
        sample = (tx + perp[0] * target_radius * frac, ty + perp[1] * target_radius * frac)
        line = LineString([view_xy, sample])
        target_dist = Point(view_xy).distance(Point(sample))
        is_blocked = False
        for bx, by, br in blockers:
            blocker_pt = Point(bx, by)
            if blocker_pt.distance(Point(view_xy)) >= target_dist:
                continue  # 遮挡物比目标更远，不可能挡住
            if line.distance(blocker_pt) < br:
                is_blocked = True
                break
        if is_blocked:
            blocked += 1
    return blocked / n_samples


def compute_visibility(
    viewpoint: Viewpoint,
    target: Target,
    other_targets: list[Target],
    obstacles: list[Obstacle],
    cfg: SimConfig,
) -> VisibilityResult:
    """计算某视角观察某目标的可见性与质量代理。

    other_targets：布局中除该目标外的其它目标，也可能相互遮挡（形成场景B
    "必须换视角才能确认"的一种来源）。
    """
    vx, vy = viewpoint.x, viewpoint.y
    dist = math.hypot(target.x - vx, target.y - vy)
    angle_off = _angle_to(vx, vy, viewpoint.heading_rad, target.x, target.y)

    in_range = dist <= viewpoint.max_range
    in_fov = angle_off <= viewpoint.fov_deg / 2.0

    if not (in_range and in_fov):
        return VisibilityResult(
            visible=False, quality=0.0, distance=dist,
            angle_off_center_deg=angle_off, occluded_fraction=1.0,
        )

    blockers = [(o.x, o.y, o.radius) for o in obstacles]
    blockers += [(t.x, t.y, t.radius) for t in other_targets]
    occluded_fraction = _occlusion_fraction((vx, vy), (target.x, target.y), target.radius, blockers)

    if occluded_fraction >= 1.0:
        return VisibilityResult(
            visible=False, quality=0.0, distance=dist,
            angle_off_center_deg=angle_off, occluded_fraction=1.0,
        )

    # 质量随距离（越远越模糊）、偏离视场中心角度（越边缘越差）、遮挡比例衰减，
    # 三项相乘的具体形式是占位，仅保证单调性与合理值域。
    distance_factor = max(0.0, 1.0 - dist / viewpoint.max_range)
    angle_factor = max(0.0, 1.0 - angle_off / (viewpoint.fov_deg / 2.0))
    occlusion_factor = 1.0 - occluded_fraction

    quality = distance_factor * angle_factor * occlusion_factor

    # 2026-09-23新增：空间智能体（无人机/爬壁机器人等）的成像质量额外乘以一个
    # <1的衰减系数（见config.py::spatial_quality_penalty的说明），体现"同样
    # 几何条件下空间智能体成像更不稳定"这一方向性假设。地面智能体
    # （viewpoint.agent_type=="ground"，2026-09-23之前的唯一路径）不受影响，
    # 系数恒为1.0。
    if viewpoint.agent_type == "spatial":
        quality *= cfg.spatial_quality_penalty

    quality = max(cfg.occlusion_quality_floor if occluded_fraction > 0 else 0.0, quality)
    quality = min(1.0, quality)

    return VisibilityResult(
        visible=True, quality=quality, distance=dist,
        angle_off_center_deg=angle_off, occluded_fraction=occluded_fraction,
    )
