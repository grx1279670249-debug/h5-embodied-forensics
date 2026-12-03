"""水平俯拍几何测试（``orientation="horizontal_down"``，2026-09-27新增）。

对应桥面路面病害场景：相机在路面上方沿-z方向俯拍，与此前唯一支持的竖直朝向
（相机在表面前方水平拍摄）共享同一套通用入射角公式。这里验证泛化后的公式在
两种朝向下都给出合理、一致的几何结果，以及明确不支持的部分（遮挡物）确实
在构造时报错而不是静默产生错误结果。
"""

from __future__ import annotations

import math

import pytest

from forensics.evidence.bridge_adapter import surface_step_to_observation
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, ComponentSurfaceSpec, PlaneOccluder, SurfaceDefect,
)

_DETERMINISTIC = dict(recall_scale=1.0, confusion_probability=0.0, false_positive_probability=0.0,
                       switch_failure_probability=0.0)


def _deck_component(**overrides) -> ComponentSurfaceSpec:
    defaults = dict(
        surface_id="deck_face", component_id="deck_01", orientation="horizontal_down",
        world_offset_x=0.0, target_categories=("pavement_crack", "pothole"),
        accessible_agents=("ground",),
    )
    defaults.update(overrides)
    return ComponentSurfaceSpec(**defaults)


def _deck_only_env(*, defects=(), max_actions=4, **cfg_overrides):
    merged = dict(_DETERMINISTIC)
    merged.update(cfg_overrides)
    # 只用一个水平构件：为了不牵扯默认的railing构件，把railing也换成
    # extra_components里的deck，通过给默认场景喂空defects+只在deck上放病害
    # 达到"实质上只关心deck幾何"的测试效果，不需要改变build_public_task的
    # "至少一个默认构件"约定。
    cfg = BridgeSurfaceConfig(max_actions=max_actions, extra_components=(_deck_component(),), **merged)
    return BridgeSurfaceEnv(cfg, defects=defects)


def _deck_viewpoint_id(env: BridgeSurfaceEnv) -> int:
    return next(c.viewpoint_id for c in env.task_spec.candidates if c.pose.forward == (0.0, 0.0, -1.0))


def test_horizontal_camera_looks_straight_down():
    env = _deck_only_env()
    deck_candidates = [c for c in env.task_spec.candidates if c.pose.forward == (0.0, 0.0, -1.0)]
    assert len(deck_candidates) == 4
    for c in deck_candidates:
        assert c.pose.position[2] > 0  # 相机在路面上方（z>0一侧）


def test_quality_peaks_directly_under_the_camera_aim_point():
    """俯拍视角下，正对相机瞄准点的采样点应有最高质量代理（与竖直朝向的
    "越正对表面质量越高"这一性质一致，验证入射角公式泛化正确）。"""
    env = _deck_only_env()
    deck_vp = _deck_viewpoint_id(env)
    env.reset(seed=0, episode_id="quality_peak")
    result = env.step(deck_vp)
    aim_region = next(r for r in result.regions if r.region_id == "deck_face:r00")
    qualities = {s.sample_id: s.quality_proxy for s in aim_region.samples}
    assert qualities["deck_face:r00:s11"] == max(q for q in qualities.values() if q is not None)


def test_defect_on_deck_is_detected_from_directly_above():
    env = _deck_only_env(defects=(SurfaceDefect("t0", 0.3, 0.3, "pothole", surface_id="deck_face"),))
    deck_vp = _deck_viewpoint_id(env)
    env.reset(seed=0, episode_id="detect")
    result = env.step(deck_vp)
    assert len(result.detections) == 1
    assert result.detections[0].category == "pothole"
    # 位置估计带噪声，不应与真值逐位相等
    assert (result.detections[0].u_est, result.detections[0].v_est) != (0.3, 0.3)


def test_camera_behind_surface_sees_nothing():
    """相机必须在表面法向的外侧（horizontal_down: z>0一侧），否则看不到——
    这是"camera_side"检查的泛化版本，此前只对vertical朝向验证过。"""
    from forensics.evidence.schema import SensorPose

    env = _deck_only_env(defects=(SurfaceDefect("t0", 0.3, 0.3, "pothole", surface_id="deck_face"),))
    env.reset(seed=0, episode_id="behind")
    component = env._components_by_surface["deck_face"]  # noqa: SLF001 白盒回归检查
    below_surface_pose = SensorPose("bridge_world", (0.3, 0.3, -0.8), (0.0, 0.0, 1.0))
    state, quality = env._measure_point(below_surface_pose, component, 0.3, 0.3)  # noqa: SLF001
    assert state == "out_of_view"
    assert quality is None


def test_occluder_bound_to_horizontal_surface_raises_at_construction():
    """明确不支持：水平俯拍表面没有深度轴概念，绑定遮挡物应在构造时报错，
    不能静默产生错误的几何结果。"""
    occluder = PlaneOccluder(0.0, 1.2, 0.0, 1.2, surface_id="deck_face")
    cfg = BridgeSurfaceConfig(max_actions=4, extra_components=(_deck_component(),))
    with pytest.raises(ValueError):
        BridgeSurfaceEnv(cfg, occluders=(occluder,))


def test_invalid_orientation_raises():
    with pytest.raises(ValueError):
        ComponentSurfaceSpec(surface_id="x", component_id="x", orientation="diagonal")


def test_adapter_reports_correct_frame_for_horizontal_component():
    env = _deck_only_env(defects=(SurfaceDefect("t0", 0.3, 0.3, "pothole", surface_id="deck_face"),))
    deck_vp = _deck_viewpoint_id(env)
    env.reset(seed=0, episode_id="frame")
    result = env.step(deck_vp)
    event = surface_step_to_observation(result)
    assert event.detections[0].coordinate_frame == "deck_face_uv"
