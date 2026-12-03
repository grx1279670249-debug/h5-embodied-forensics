"""第5章多智能体协同巡检仿真扩展实验：空间（"spatial"）智能体的占位参数与行为。

对应2026-09-23方案调整决策记录"第5章引入多智能体协同巡检仿真扩展实验（集中式，
地面+空间智能体）"，见里程碑清单M1行动项"新增第二类（空间移动）智能体的视角
生成、成本、失败模型"。

这些测试只锁定"默认关闭时行为不变" + "启用后空间智能体确实更弱/更贵"两件事，
不代表任何真实无人机/爬壁机器人参数已标定——具体数值仍是PLACEHOLDER。
"""

from __future__ import annotations

import pytest

from forensics.sim.config import SimConfig
from forensics.sim.env import ForensicsSimEnv
from forensics.sim.generator import generate_layout


def test_spatial_agent_disabled_by_default_leaves_layout_unchanged():
    """enable_spatial_agent默认False：spatial_viewpoints为空列表，不影响
    2026-09-23之前生成的ground视角集合。"""
    cfg = SimConfig(seed=0)
    layout = generate_layout(cfg, seed=0)
    assert layout.spatial_viewpoints == []
    assert len(layout.viewpoints) == cfg.viewpoints_per_region


def test_spatial_agent_enabled_generates_independent_viewpoint_set():
    cfg = SimConfig(seed=0, enable_spatial_agent=True, spatial_viewpoints_per_region=4)
    layout = generate_layout(cfg, seed=0)
    assert len(layout.spatial_viewpoints) == 4
    assert all(vp.agent_type == "spatial" for vp in layout.spatial_viewpoints)
    assert all(vp.agent_type == "ground" for vp in layout.viewpoints)
    # 两类智能体的viewpoint_id各自从0独立编号，不跨智能体唯一
    assert [vp.viewpoint_id for vp in layout.spatial_viewpoints] == [0, 1, 2, 3]


def test_layout_viewpoints_for_dispatches_by_agent_type():
    cfg = SimConfig(seed=0, enable_spatial_agent=True)
    layout = generate_layout(cfg, seed=0)
    assert layout.viewpoints_for("ground") is layout.viewpoints
    assert layout.viewpoints_for("spatial") is layout.spatial_viewpoints
    with pytest.raises(ValueError):
        layout.viewpoints_for("aerial")


def test_env_step_defaults_to_ground_agent_unchanged():
    """默认agent_type="ground"：2026-09-23之前所有 env.step(vp) 调用点行为不变。"""
    cfg = SimConfig(seed=0, max_steps=5)
    env = ForensicsSimEnv(cfg)
    obs = env.reset(seed=0)
    assert obs.agent_type == "ground"
    result = env.step(0)
    assert result.agent_type == "ground"


def test_env_step_spatial_agent_requires_enable_flag():
    """未启用enable_spatial_agent时，spatial智能体视角集合为空，step()应因
    越界抛出ValueError（与"视角编号越界"复用同一个错误路径，不需要专门的
    "未启用"错误分支）。"""
    cfg = SimConfig(seed=0, max_steps=5)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    assert env.n_spatial_viewpoints == 0
    with pytest.raises(ValueError):
        env.step(0, agent_type="spatial")


def test_env_step_spatial_agent_runs_when_enabled():
    cfg = SimConfig(seed=0, max_steps=10, enable_spatial_agent=True, spatial_viewpoints_per_region=4)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    assert env.n_spatial_viewpoints == 4
    result = env.step(2, agent_type="spatial")
    assert result.agent_type == "spatial"
    assert 0 <= result.viewpoint_id < 4


def test_spatial_agent_switch_cost_and_failure_prob_are_higher():
    """空间智能体的换视角代价、失败概率应显式高于地面智能体（同一份占位配置下，
    不代表任何真实标定，只验证"确实更贵"这个方向性设计）。"""
    cfg = SimConfig()
    assert cfg.spatial_switch_cost_base > cfg.switch_cost_base
    assert cfg.spatial_switch_cost_per_radian > cfg.switch_cost_per_radian
    assert cfg.spatial_switch_failure_prob > cfg.switch_failure_prob
    assert cfg.spatial_fov_deg < cfg.fov_deg
    assert cfg.spatial_max_range < cfg.max_range
    assert cfg.spatial_quality_penalty < 1.0


def test_spatial_agent_observation_quality_is_penalized():
    """相同布局、相同（近似）视角几何下，空间智能体观测到的质量代理应更低。

    做法：用同一个seed生成两份布局，一份只用ground视角，另一份额外生成
    spatial视角集合并直接放在与ground视角完全相同的坐标/朝向上做对照
    （绕开随机弧度生成差异，只隔离"quality_penalty乘法因子"这一个变量）。
    """
    from dataclasses import replace

    cfg = SimConfig(seed=0, max_steps=5, min_targets=3, max_targets=3, max_obstacles=0)
    env = ForensicsSimEnv(cfg)
    obs = env.reset(seed=0)
    layout = env.oracle()  # 仅测试代码可调用oracle

    # 构造一份"spatial"版本的同一个视角（只改agent_type，坐标/朝向/FOV/量程
    # 全部复用ground视角，隔离quality_penalty这一个变量）。
    ground_vp = layout.viewpoints[obs.viewpoint_id]
    spatial_vp = replace(ground_vp, agent_type="spatial")
    layout.spatial_viewpoints = [spatial_vp]

    ground_detections = env._observe(obs.viewpoint_id, agent_type="ground")  # noqa: SLF001 白盒回归检查
    spatial_detections = env._observe(0, agent_type="spatial")  # noqa: SLF001

    assert len(ground_detections) == len(spatial_detections) > 0
    for g, s in zip(ground_detections, spatial_detections):
        assert s.quality < g.quality
        assert abs(s.quality - g.quality * cfg.spatial_quality_penalty) < 1e-9
