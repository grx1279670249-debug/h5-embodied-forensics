"""多构件 + 智能体可达性测试（2026-09-27新增）。

对应方案调整决策记录同日条目"结构先验契约 + 多构件/可达性扩展"。这些测试
锁定的是"多构件几何生成正确、跨构件成本更高、可达性约束代码强制"这几件
具体的事，不涉及H5停止规则或先验融合逻辑本身——那些不在本文件范围内。
"""

from __future__ import annotations

import pytest

from forensics.evidence.bridge_adapter import surface_step_to_observation
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, ComponentSurfaceSpec, SurfaceDefect,
)

_DETERMINISTIC = dict(recall_scale=1.0, confusion_probability=0.0, false_positive_probability=0.0,
                       switch_failure_probability=0.0, spatial_quality_penalty=1.0,
                       spatial_failure_increment=0.0)


def _pier() -> ComponentSurfaceSpec:
    """地震关键构件，物理上只有空间智能体（无人机/爬壁机器人）能够到。"""
    return ComponentSurfaceSpec(
        surface_id="pier_face", component_id="pier_01", orientation="vertical",
        world_offset_x=10.0, target_categories=("crack", "spall"), accessible_agents=("spatial",),
    )


def _deck() -> ComponentSurfaceSpec:
    """桥面路面，地面车可达，水平俯拍朝向，独立的路面病害类别域。"""
    return ComponentSurfaceSpec(
        surface_id="deck_face", component_id="deck_01", orientation="horizontal_down",
        world_offset_x=20.0, target_categories=("pavement_crack", "pothole"), accessible_agents=("ground",),
    )


def _make_env(*, extra_components=(), defects=(), occluders=(), max_actions=6, **cfg_overrides):
    merged = dict(_DETERMINISTIC)
    merged.update(cfg_overrides)
    cfg = BridgeSurfaceConfig(max_actions=max_actions, extra_components=extra_components, **merged)
    return BridgeSurfaceEnv(cfg, defects=defects, occluders=occluders)


# ---------------------------------------------------------------------------
# 向后兼容：extra_components=() 时行为与2026-09-27之前完全一致
# ---------------------------------------------------------------------------

def test_default_config_has_no_extra_components():
    cfg = BridgeSurfaceConfig()
    assert cfg.extra_components == ()
    assert len(cfg.components) == 1
    assert cfg.components[0].surface_id == "railing_face"


def test_single_component_task_id_unchanged():
    env = _make_env()
    assert env.task_spec.task_id == "bridge_surface_v1"
    assert len(env.task_spec.candidates) == 4


# ---------------------------------------------------------------------------
# 多构件几何生成
# ---------------------------------------------------------------------------

def test_multi_component_generates_regions_and_candidates_per_component():
    env = _make_env(extra_components=(_pier(), _deck()))
    assert env.task_spec.task_id == "bridge_multi_surface_v1"
    assert len(env.task_spec.candidates) == 12  # 3构件 × 4视角
    surface_ids = {r.surface_id for r in env.task_spec.regions}
    assert surface_ids == {"railing_face", "pier_face", "deck_face"}
    assert len(env.task_spec.regions) == 12  # 3构件 × 4子区域


def test_viewpoint_ids_are_contiguous_and_ordered_by_component():
    env = _make_env(extra_components=(_pier(), _deck()))
    railing_ids = [c.viewpoint_id for c in env.task_spec.candidates if c.agent_id == "ground"
                   and c.pose.position[0] < 5]
    pier_ids = [c.viewpoint_id for c in env.task_spec.candidates if c.agent_id == "spatial"]
    assert railing_ids == [0, 1, 2, 3]
    assert pier_ids == [4, 5, 6, 7]


def test_components_are_physically_separated_in_world_coordinates():
    """世界坐标里不同构件的位置区域不重叠（复用world_offset_x隔开）。"""
    env = _make_env(extra_components=(_pier(),))
    railing_x = [c.pose.position[0] for c in env.task_spec.candidates if c.agent_id == "ground"]
    pier_x = [c.pose.position[0] for c in env.task_spec.candidates if c.agent_id == "spatial"]
    assert max(railing_x) < min(pier_x)


# ---------------------------------------------------------------------------
# 可达性代码强制（accessible_agents）
# ---------------------------------------------------------------------------

def test_pier_candidates_are_only_assigned_to_spatial_agent():
    env = _make_env(extra_components=(_pier(),))
    pier_candidates = [c for c in env.task_spec.candidates
                       if any(r.region_id.startswith("pier_face") for r in env.task_spec.regions)]
    # 直接校验：所有落在pier_face区域对应的候选视角agent_id都是spatial
    pier_region_ids = {r.region_id for r in env.task_spec.regions if r.surface_id == "pier_face"}
    assert pier_region_ids  # 确实生成了pier_face的区域
    spatial_only = [c.agent_id for c in env.task_spec.candidates
                    if c.pose.position[0] >= 10.0]  # pier的world_offset_x=10.0
    assert set(spatial_only) == {"spatial"}


def test_step_rejects_wrong_agent_id_for_inaccessible_component():
    env = _make_env(extra_components=(_pier(),), defects=())
    env.reset(seed=0, episode_id="access_reject")
    pier_viewpoint = next(c.viewpoint_id for c in env.task_spec.candidates if c.agent_id == "spatial")
    with pytest.raises(ValueError):
        env.step(pier_viewpoint, agent_id="ground")


def test_step_accepts_matching_agent_id():
    env = _make_env(extra_components=(_pier(),), defects=())
    env.reset(seed=0, episode_id="access_accept")
    pier_viewpoint = next(c.viewpoint_id for c in env.task_spec.candidates if c.agent_id == "spatial")
    result = env.step(pier_viewpoint, agent_id="spatial")
    assert result.agent_id == "spatial"


def test_step_without_agent_id_argument_skips_the_check():
    """不传agent_id时保持2026-09-27之前的调用方式，不做可达性校验。"""
    env = _make_env(extra_components=(_pier(),), defects=())
    env.reset(seed=0, episode_id="access_skip")
    pier_viewpoint = next(c.viewpoint_id for c in env.task_spec.candidates if c.agent_id == "spatial")
    result = env.step(pier_viewpoint)  # 无agent_id参数
    assert result.agent_id == "spatial"


# ---------------------------------------------------------------------------
# 跨构件隔离：类别域、遮挡、可见性
# ---------------------------------------------------------------------------

def test_defect_category_must_belong_to_its_own_component_domain():
    env = _make_env(extra_components=(_deck(),),
                     defects=(SurfaceDefect("bad", 0.3, 0.3, "crack", surface_id="deck_face"),))
    with pytest.raises(ValueError):
        env.reset(seed=0, episode_id="category_domain")


def test_defect_surface_id_must_be_a_declared_component():
    env = _make_env(defects=(SurfaceDefect("bad", 0.3, 0.3, "crack", surface_id="nonexistent"),))
    with pytest.raises(ValueError):
        env.reset(seed=0, episode_id="unknown_surface")


def test_component_isolation_defect_not_visible_from_other_components_viewpoint():
    """一个构件上的病害，从另一个构件的候选视角看不到。"""
    env = _make_env(extra_components=(_pier(),),
                     defects=(SurfaceDefect("t1", 0.3, 0.3, "crack", surface_id="pier_face"),))
    result = env.reset(seed=0, episode_id="isolation")  # 默认从railing_face的0号视角开始
    assert result.detections == ()


def test_occluder_only_affects_its_own_component():
    """遮挡物按surface_id过滤，不影响其它构件的可见性。"""
    from forensics.sim.bridge_surface import PlaneOccluder

    occluder = PlaneOccluder(0.0, 1.2, 0.0, 1.2, surface_id="railing_face")  # 挡住整个railing
    env = _make_env(extra_components=(_pier(),), occluders=(occluder,),
                     defects=(SurfaceDefect("t1", 0.3, 0.3, "crack", surface_id="pier_face"),))
    result = env.reset(seed=0, episode_id="occluder_isolation")
    # railing被完全遮挡：应无检测且采样点非observed
    assert result.detections == ()
    railing_states = {s.status for r in result.regions if r.region_id.startswith("railing_face")
                      for s in r.samples}
    assert "observed" not in railing_states
    # 切到pier视角应能正常看到（不受railing遮挡物影响）
    pier_vp = next(c.viewpoint_id for c in env.task_spec.candidates if c.agent_id == "spatial")
    pier_result = env.step(pier_vp)
    assert len(pier_result.detections) == 1


# ---------------------------------------------------------------------------
# 换构件成本更高（复用欧氏距离换视角成本模型）
# ---------------------------------------------------------------------------

def test_switching_between_components_costs_more_than_within_component():
    # Compare movement by the SAME agent. Calling a second robot is not travel
    # from the first robot's location.
    env = _make_env(extra_components=(_deck(),), defects=())
    env.reset(seed=0, episode_id="cost_compare")
    within_component_cost = env.step(1).cost  # railing viewpoint 0 -> 1
    env2 = _make_env(extra_components=(_deck(),), defects=())
    env2.reset(seed=0, episode_id="cost_compare2")
    deck_vp = next(c.viewpoint_id for c in env2.task_spec.candidates if c.pose.position[0] >= 20)
    cross_component_cost = env2.step(deck_vp, agent_id="ground").cost
    assert cross_component_cost > within_component_cost


# ---------------------------------------------------------------------------
# M2适配器：多构件下坐标系不再写死
# ---------------------------------------------------------------------------

def test_adapter_uses_per_component_coordinate_frame():
    env = _make_env(extra_components=(_deck(),),
                     defects=(SurfaceDefect("t2", 0.3, 0.3, "pothole", surface_id="deck_face"),))
    env.reset(seed=0, episode_id="frame_check")
    deck_vp = next(c.viewpoint_id for c in env.task_spec.candidates
                   if c.pose.position[0] >= 20.0)
    result = env.step(deck_vp)
    event = surface_step_to_observation(result)
    assert len(event.detections) == 1
    assert event.detections[0].coordinate_frame == "deck_face_uv"


def test_extra_components_are_not_auto_populated_with_random_defects():
    """2026-09-27范围限制：额外构件不参与自动随机生成，必须显式传defects。"""
    cfg = BridgeSurfaceConfig(max_actions=4, extra_components=(_pier(),),
                              min_targets=3, max_targets=3)
    env = BridgeSurfaceEnv(cfg)  # defects=None -> 自动生成
    env.reset(seed=0, episode_id="no_auto_extra")
    truth = env.oracle()
    assert all(d["surface_id"] == "railing_face" for d in truth["defects"])
