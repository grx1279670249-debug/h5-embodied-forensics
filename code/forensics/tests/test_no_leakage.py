"""护栏测试：策略只能获得当前观测，不能跳转到最佳视角或读取真值。

这些测试不是"证明绝对不可能泄漏"（Python无法阻止调用方直接import内部模块
乱来），而是锁定"正常调用 StepResult/RawDetection 时，不会意外携带真值字段
或未来信息"这个契约，作为回归测试。
"""

from __future__ import annotations

import dataclasses

from forensics.sim.config import SimConfig
from forensics.sim.env import ForensicsSimEnv, RawDetection, StepResult


def test_raw_detection_has_no_target_id_field():
    """RawDetection不应包含仿真内部的target_id真值编号。"""
    fields = {f.name for f in dataclasses.fields(RawDetection)}
    assert "target_id" not in fields


def test_step_result_only_reflects_current_viewpoint():
    """step()返回的观测数量不应超过"当前视角能几何可见的目标数"，
    且必须等于用同一视角单独调用_observe的结果（即不掺入其它视角信息）。
    """
    cfg = SimConfig(seed=0, max_steps=10)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    result = env.step(1)
    # 直接从内部_observe再算一次同一视角的结果，应完全一致（同一视角、无动作失败时）
    if not result.action_failed:
        recomputed = env._observe(result.viewpoint_id)  # noqa: SLF001 白盒回归检查
        assert len(recomputed) == len(result.detections)


def test_oracle_not_called_by_step_return_value():
    """StepResult本身不应包含oracle()才能给出的字段（如完整targets列表）。"""
    field_names = {f.name for f in dataclasses.fields(StepResult)}
    assert "targets" not in field_names
    assert "layout" not in field_names
    assert "oracle" not in field_names


def test_detections_position_is_noisy_not_ground_truth():
    """探测到的位置估计不应等于目标真值坐标（应叠加了与质量相关的噪声），
    否则跨视角位置关联阈值的测试会在"完美坐标"下失去意义。
    """
    cfg = SimConfig(seed=0, max_steps=5, min_targets=3, max_targets=3)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    layout = env.oracle()  # 仅测试代码可以调用oracle
    result = env.step(0)
    exact_matches = 0
    for det in result.detections:
        for t in layout.targets:
            if abs(det.x_est - t.x) < 1e-9 and abs(det.y_est - t.y) < 1e-9:
                exact_matches += 1
    assert exact_matches == 0, "探测位置不应与真值坐标逐位相等（应含噪声）"


def test_cannot_query_future_viewpoint_without_stepping():
    """env应无法在不消耗一次step的情况下查询"如果切到视角k会看到什么"。"""
    env = ForensicsSimEnv(SimConfig())
    env.reset(seed=0)
    assert not hasattr(env, "peek") and not hasattr(env, "preview_step")
