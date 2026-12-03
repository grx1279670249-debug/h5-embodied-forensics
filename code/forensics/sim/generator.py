"""随机区域/目标/障碍物/视角生成器。

对应 M1 行动项"实现区域/目标随机生成器（数量、位置可控随机化）"和"实现预设
视角集合"。生成的是真值布局（Layout），只应由 env.reset() 内部调用或测试/
评估代码调用，不应暴露给策略。
"""

from __future__ import annotations

import math
import random

from forensics.sim.config import SimConfig
from forensics.sim.entities import Layout, Obstacle, Region, Target, Viewpoint

_COLORS = ["red", "green", "blue", "yellow", "purple"]
_SHAPES = ["square", "rectangle", "cylinder"]


def _random_point_in_region(rng: random.Random, region: Region, margin: float) -> tuple[float, float]:
    x = rng.uniform(margin, region.width - margin)
    y = rng.uniform(margin, region.height - margin)
    return x, y


def _sample_hotspot_centers(rng: random.Random, region: Region, cfg: SimConfig) -> list[tuple[float, float]]:
    """随机撒 n_hotspots 个热点中心（也是随机的，不是任何真实先验知识——热点
    本身位置随机是为了不在生成阶段就泄漏"先验应该关注哪里"这个信息；先验
    融入机制测试的是"给定一个某处声称是热点的先验陈述，方法能不能利用它"，
    不是"方法能不能自己找到真实热点在哪"。
    """
    margin = cfg.target_radius * 1.5
    return [_random_point_in_region(rng, region, margin) for _ in range(cfg.n_hotspots)]


def _sample_target_position(
    rng: random.Random,
    region: Region,
    cfg: SimConfig,
    hotspot_centers: list[tuple[float, float]],
    margin: float,
) -> tuple[float, float]:
    """按 cfg.target_distribution 采样一个候选目标位置（未做重叠检查，由调用方
    的 _too_close 拒绝采样循环处理）。"""
    if cfg.target_distribution == "uniform" or not hotspot_centers:
        return _random_point_in_region(rng, region, margin)

    # "hotspot"：以 hotspot_weight : 1 的相对概率，在"某个热点附近"或"区域内
    # 任意位置"之间二选一，再在选中的范围内均匀采样。这是一个粗糙的占位实现
    # （不是严格的高斯混合或核密度），足以造出"目标更常出现在热点附近，但仍有
    # 一部分目标出现在热点之外"这个统计效果，用于测试先验加权覆盖率等机制在
    # "先验部分正确"时是否稳健。
    p_hotspot = cfg.hotspot_weight / (cfg.hotspot_weight + 1.0)
    if rng.random() < p_hotspot:
        cx, cy = rng.choice(hotspot_centers)
        r = region.diagonal * cfg.hotspot_radius_factor
        for _ in range(20):  # 有限次重试，避免热点贴边时死循环
            x = cx + rng.uniform(-r, r)
            y = cy + rng.uniform(-r, r)
            if margin <= x <= region.width - margin and margin <= y <= region.height - margin:
                return x, y
    return _random_point_in_region(rng, region, margin)


def _too_close(x: float, y: float, r: float, placed: list[tuple[float, float, float]], min_gap: float) -> bool:
    for px, py, pr in placed:
        if math.hypot(x - px, y - py) < (r + pr + min_gap):
            return True
    return False


def _generate_viewpoints(
    region: Region,
    cfg: SimConfig,
    *,
    agent_type: str = "ground",
    n: int | None = None,
    radius_factor: float | None = None,
    restricted_arc_deg: float | None = None,
    fov_deg: float | None = None,
    max_range: float | None = None,
) -> list[Viewpoint]:
    """占位视角集合生成。

    - ``region.surface_type == "planar"``：围绕区域中心等角度环视一整圈
      （360°），对应桌面式颜色方块实验，机器人可以从任意方向靠近。
    - ``"vertical"`` / ``"overhead"``：只在正对区域中心方向左右
      ``restricted_arc_deg`` 范围内取点，模拟"机器人只能在地面沿墙面/
      顶面一侧移动，不能绕到结构背面"这条真实约束（见 entities.py 模块级
      注释：两者在当前抽象层面几何计算完全相同，只是弧度范围收窄，不是真的
      三维竖直/仰视遮挡建模）。

    见 config.py 中 viewpoints_per_region 的说明：这不是机械臂姿态离散化，
    只是让 env 有一个非空、几何上"分散在不同角度/一段弧度内"的预设视角
    集合可用。

    2026-09-23新增 ``agent_type``/``n``/``radius_factor``/``restricted_arc_deg``/
    ``fov_deg``/``max_range`` 关键字参数：用于生成第二类"spatial"智能体的
    视角集合（第5章多智能体协同巡检仿真扩展实验）。不传时全部退回默认地面
    智能体（``cfg.viewpoints_per_region``/``cfg.viewpoint_radius_factor``/
    ``cfg.restricted_arc_deg``/``cfg.fov_deg``/``cfg.max_range``），行为与
    2026-09-23之前完全一致。``viewpoint_id`` 在两类智能体各自的列表内独立
    从0编号，不跨智能体唯一（见 entities.py::Viewpoint 的说明）。
    """
    cx, cy = region.center
    n = cfg.viewpoints_per_region if n is None else n
    radius = region.diagonal / 2.0 * (cfg.viewpoint_radius_factor if radius_factor is None else radius_factor)
    arc_deg = cfg.restricted_arc_deg if restricted_arc_deg is None else restricted_arc_deg
    vp_fov_deg = cfg.fov_deg if fov_deg is None else fov_deg
    vp_max_range = cfg.max_range if max_range is None else max_range

    if region.surface_type == "planar":
        angles = [2 * math.pi * i / n for i in range(n)]
    else:
        # 弧度范围收窄：以"正对区域中心的固定基准方向"（这里取0弧度，即
        # 区域正右侧）为中心，在 ±arc_deg/2 范围内等间隔取点。
        # 基准方向本身是占位选择，不代表真实墙面朝向，待手动演示/M3 Pro
        # 现场确定实际可达移动范围后修正。
        half_arc = math.radians(arc_deg) / 2.0
        if n == 1:
            angles = [0.0]
        else:
            angles = [-half_arc + 2 * half_arc * i / (n - 1) for i in range(n)]

    viewpoints = []
    for i, angle in enumerate(angles):
        vx = cx + radius * math.cos(angle)
        vy = cy + radius * math.sin(angle)
        heading = math.atan2(cy - vy, cx - vx)  # 朝向区域中心
        viewpoints.append(
            Viewpoint(
                viewpoint_id=i, x=vx, y=vy, heading_rad=heading,
                fov_deg=vp_fov_deg, max_range=vp_max_range, agent_type=agent_type,
            )
        )
    return viewpoints


def generate_layout(cfg: SimConfig, seed: int | None = None) -> Layout:
    """生成一次回合的随机真值布局。"""
    actual_seed = seed if seed is not None else cfg.seed
    rng = random.Random(actual_seed)

    region = Region(width=cfg.region_size[0], height=cfg.region_size[1], surface_type=cfg.surface_type)

    n_targets = rng.randint(cfg.min_targets, cfg.max_targets)
    n_obstacles = rng.randint(cfg.min_obstacles, cfg.max_obstacles)

    hotspot_centers: list[tuple[float, float]] = []
    if cfg.target_distribution == "hotspot":
        hotspot_centers = _sample_hotspot_centers(rng, region, cfg)

    placed: list[tuple[float, float, float]] = []
    targets: list[Target] = []
    margin = cfg.target_radius * 1.5
    min_gap = cfg.min_target_gap  # 场景参数独立于下游方法的关联阈值

    attempts = 0
    while len(targets) < n_targets and attempts < n_targets * 50:
        attempts += 1
        x, y = _sample_target_position(rng, region, cfg, hotspot_centers, margin)
        if _too_close(x, y, cfg.target_radius, placed, min_gap):
            continue
        placed.append((x, y, cfg.target_radius))
        targets.append(
            Target(
                target_id=len(targets),
                x=x, y=y,
                color=rng.choice(_COLORS),
                shape=rng.choice(_SHAPES),
                radius=cfg.target_radius,
            )
        )

    obstacles: list[Obstacle] = []
    for i in range(n_obstacles):
        r = rng.uniform(*cfg.obstacle_radius_range)
        x, y = _random_point_in_region(rng, region, r + 0.1)
        obstacles.append(Obstacle(obstacle_id=i, x=x, y=y, radius=r))

    viewpoints = _generate_viewpoints(region, cfg)

    # 2026-09-23新增：默认不生成（enable_spatial_agent=False时spatial_viewpoints
    # 保持为空列表，与2026-09-23之前的行为完全一致）。仅当第5章扩展实验显式
    # 启用时，才额外生成第二类"spatial"智能体的视角集合，使用独立的
    # spatial_* 参数（见config.py），与地面智能体的参数互不影响。
    spatial_viewpoints: list[Viewpoint] = []
    if cfg.enable_spatial_agent:
        spatial_viewpoints = _generate_viewpoints(
            region, cfg,
            agent_type="spatial",
            n=cfg.spatial_viewpoints_per_region,
            radius_factor=cfg.spatial_viewpoint_radius_factor,
            restricted_arc_deg=cfg.spatial_restricted_arc_deg,
            fov_deg=cfg.spatial_fov_deg,
            max_range=cfg.spatial_max_range,
        )

    return Layout(
        region=region, targets=targets, obstacles=obstacles,
        viewpoints=viewpoints, rng_seed=actual_seed,
        hotspot_centers=hotspot_centers,
        spatial_viewpoints=spatial_viewpoints,
    )
