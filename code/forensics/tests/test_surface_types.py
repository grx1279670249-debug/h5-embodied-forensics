"""表面类型（planar/vertical/overhead）与目标热点分布的测试。

对应用户2026-09-22提出的问题：机器人只能平面移动，但真实震后病害分布在
竖直面/顶面上——测试见 entities.py::SURFACE_TYPES 模块级注释里说明的抽象方式：
非planar表面下视角集合收窄到一段弧度范围，不是360°环视。
"""

from __future__ import annotations

import math

import pytest

from forensics.sim.config import SimConfig
from forensics.sim.entities import Region
from forensics.sim.env import ForensicsSimEnv
from forensics.sim.generator import generate_layout


def test_invalid_surface_type_raises():
    with pytest.raises(ValueError):
        Region(width=4.0, height=4.0, surface_type="diagonal")


def test_planar_viewpoints_span_full_circle():
    cfg = SimConfig(surface_type="planar", viewpoints_per_region=8, seed=0)
    layout = generate_layout(cfg, seed=0)
    headings = sorted(vp.heading_rad for vp in layout.viewpoints)
    # 360°环视：视角朝向应跨越接近整个圆周（相邻视角间隔约等于 2π/n）
    span = (headings[-1] - headings[0]) % (2 * math.pi)
    assert span > math.pi  # 明显超过半圈，说明确实分布在整个圆周上


def test_vertical_viewpoints_restricted_to_arc():
    cfg = SimConfig(surface_type="vertical", viewpoints_per_region=8, restricted_arc_deg=90.0, seed=0)
    layout = generate_layout(cfg, seed=0)
    # 视角位置相对区域中心的角度应被限制在 restricted_arc_deg 范围内
    cx, cy = layout.region.center
    angles = [math.atan2(vp.y - cy, vp.x - cx) for vp in layout.viewpoints]
    angle_span = max(angles) - min(angles)
    assert angle_span <= math.radians(cfg.restricted_arc_deg) + 1e-6


def test_overhead_viewpoints_restricted_to_arc():
    cfg = SimConfig(surface_type="overhead", viewpoints_per_region=6, restricted_arc_deg=60.0, seed=1)
    layout = generate_layout(cfg, seed=1)
    cx, cy = layout.region.center
    angles = [math.atan2(vp.y - cy, vp.x - cx) for vp in layout.viewpoints]
    angle_span = max(angles) - min(angles)
    assert angle_span <= math.radians(cfg.restricted_arc_deg) + 1e-6


def test_restricted_surface_env_still_runs():
    """非planar表面下，随机策略仍应能正常跑完回合（复用M1验收逻辑，防止
    弧度收窄导致除零/死循环等问题）。"""
    cfg = SimConfig(surface_type="vertical", max_steps=10, seed=0)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    for _ in range(cfg.max_steps):
        result = env.step(0)
    assert result.done


def test_hotspot_distribution_produces_centers():
    cfg = SimConfig(
        target_distribution="hotspot", n_hotspots=2, min_targets=4, max_targets=4, seed=0,
    )
    layout = generate_layout(cfg, seed=0)
    assert len(layout.hotspot_centers) == 2


def test_uniform_distribution_has_no_hotspot_centers():
    cfg = SimConfig(target_distribution="uniform", seed=0)
    layout = generate_layout(cfg, seed=0)
    assert layout.hotspot_centers == []


def test_hotspot_distribution_clusters_targets_near_centers():
    """粗粒度统计检验：hotspot模式下，目标到最近热点中心的平均距离应明显小于
    uniform模式（不追求精确的分布形状检验，只验证"确实更集中"这个方向性结论）。
    """
    def _mean_min_dist_to_hotspot(cfg: SimConfig, seeds: range) -> float:
        dists = []
        for seed in seeds:
            layout = generate_layout(cfg, seed=seed)
            if not layout.hotspot_centers:
                continue
            for t in layout.targets:
                d = min(math.hypot(t.x - hx, t.y - hy) for hx, hy in layout.hotspot_centers)
                dists.append(d)
        return sum(dists) / len(dists)

    base_kwargs = dict(min_targets=5, max_targets=5, n_hotspots=1, hotspot_weight=8.0)
    hotspot_cfg = SimConfig(target_distribution="hotspot", **base_kwargs)
    uniform_cfg = SimConfig(target_distribution="uniform", **base_kwargs)

    # uniform模式下没有热点中心概念，借用hotspot_cfg生成的热点中心位置作为参照点
    # （只用于统计对比，不影响uniform模式本身的生成逻辑）。
    seeds = range(30)
    hotspot_mean = _mean_min_dist_to_hotspot(hotspot_cfg, seeds)

    dists_uniform = []
    for seed in seeds:
        h_layout = generate_layout(hotspot_cfg, seed=seed)
        u_layout = generate_layout(uniform_cfg, seed=seed + 10_000)
        if not h_layout.hotspot_centers:
            continue
        for t in u_layout.targets:
            d = min(math.hypot(t.x - hx, t.y - hy) for hx, hy in h_layout.hotspot_centers)
            dists_uniform.append(d)
    uniform_mean = sum(dists_uniform) / len(dists_uniform)

    assert hotspot_mean < uniform_mean
