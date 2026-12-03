"""M2 局部表面场景测试：`sim/bridge_surface.py` + `evidence/bridge_adapter.py` +
`evidence/replay.py`。

对应《M2执行计划_2026-09-26.md》验收条件第5步"回归与隔离验证"。这些测试锁定的
是"占位合成场景的接口契约"，不是任何标定过的病害检测精度或结构判断结论——
四类样例（正常发现/合格无检出/看不清/动作失败）的构造方式见
`docs/bridge_surface_scenario.md`。
"""

from __future__ import annotations

import json

import pytest

from forensics.evidence.bridge_adapter import surface_step_to_observation
from forensics.evidence.replay import (
    read_events, read_task, summarize, validate_for_task, write_events, write_task,
)
from forensics.evidence.schema import observation_to_dict
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, PlaneOccluder, SurfaceDefect,
)

# 场景固定参数：与 docs/bridge_surface_scenario.md 描述一致，四类样例各自关闭
# 不相关的随机性（漏检/混淆/误检/动作失败），只保留要展示的那一种事实。
_DETERMINISTIC = dict(recall_scale=1.0, confusion_probability=0.0, false_positive_probability=0.0,
                       switch_failure_probability=0.0)


def _make_env(*, defects=(), occluders=(), max_actions=2, **cfg_overrides):
    merged = dict(_DETERMINISTIC)
    merged.update(cfg_overrides)
    cfg = BridgeSurfaceConfig(max_actions=max_actions, **merged)
    return BridgeSurfaceEnv(cfg, defects=defects, occluders=occluders)


# ---------------------------------------------------------------------------
# 场景规格：四类开发样例，对应 docs/bridge_surface_scenario.md 的表格
# ---------------------------------------------------------------------------

def test_case_normal_detection_reports_category_and_provenance():
    """正常发现：存在表面病害且当前视角提供合格量测。"""
    env = _make_env(defects=(SurfaceDefect("truth_0", 0.3, 0.3, "crack"),))
    result = env.reset(seed=0, episode_id="case_normal")
    assert len(result.detections) == 1
    det = result.detections[0]
    assert det.category == "crack"
    assert det.confidence is not None
    assert det.quality_proxy >= env.cfg.classify_quality_floor
    # 位置估计带噪声，不应与真值逐位相等（护栏：不得暴露真值坐标）
    assert (det.u_est, det.v_est) != (0.3, 0.3)

    event = surface_step_to_observation(result)
    assert event.detections[0].category == "crack"
    assert event.detections[0].source == f"placeholder_bridge_detector_v1:{result.agent_id}"
    # 观测事件可来回序列化（JSON往返的一部分，完整往返见test_replay_roundtrip）
    json.dumps(observation_to_dict(event), ensure_ascii=False)


def test_case_qualified_no_detection_keeps_observation_event():
    """合格无检出：当前表面采样可观测，检测列表为空，但观测事件本身必须保留。"""
    env = _make_env(defects=())
    result = env.reset(seed=0, episode_id="case_no_detection")
    assert result.detections == ()
    observed = [s for reg in result.regions for s in reg.samples if s.status == "observed"]
    assert observed, "至少应有部分采样点在合格视角下标记为observed"
    assert all(s.quality_proxy is not None for s in observed)

    event = surface_step_to_observation(result)
    assert event.acquisition_status == "captured"
    assert event.detections == ()
    # 空检测不等于"没拍摄"：区域采样观测必须存在且非全部unknown
    assert any(s.status == "observed" for reg in event.regions for s in reg.samples)


def test_case_occluded_marks_samples_without_fabricating_negative_evidence():
    """看不清：遮挡导致检查条件不足，保留遮挡样本，不给阴性证据充分性。"""
    occluder = PlaneOccluder(0.0, 1.2, 0.0, 1.2)  # 覆盖整个表面前方
    env = _make_env(defects=(SurfaceDefect("truth_0", 0.3, 0.3, "crack"),), occluders=(occluder,))
    result = env.reset(seed=0, episode_id="case_occluded")
    assert result.detections == ()
    states = {s.status for reg in result.regions for s in reg.samples}
    assert states <= {"occluded", "out_of_view"}
    assert "observed" not in states

    event = surface_step_to_observation(result)
    # 遮挡样本不可携带质量代理（护栏：未观察到就不能有编造的质量数字）
    for region in event.regions:
        for sample in region.samples:
            if sample.status == "occluded":
                assert sample.quality_proxy is None


def test_case_action_failure_keeps_actual_pose_not_requested():
    """动作失败：请求新视角未到达，实际视角与请求视角分开记录，成本仍计入。"""
    env = _make_env(defects=(), switch_failure_probability=1.0, max_actions=1)
    reset_result = env.reset(seed=0, episode_id="case_failed")
    starting_viewpoint = reset_result.viewpoint_id
    result = env.step((starting_viewpoint + 1) % len(env.task_spec.candidates))
    assert result.action_failed is True
    assert result.requested_viewpoint_id != result.viewpoint_id
    assert result.viewpoint_id == starting_viewpoint  # 失败后保持原位姿
    assert result.cost > 0  # 失败仍消耗成本

    event = surface_step_to_observation(result)
    assert event.requested_viewpoint_id != event.viewpoint_id
    assert event.viewpoint_id == starting_viewpoint
    assert event.action_failed is True
    assert event.action_cost > 0


# ---------------------------------------------------------------------------
# 护栏：隐藏场景与真值隔离
# ---------------------------------------------------------------------------

def test_defects_never_occlude_each_other():
    """两个病害实例几乎同位置时应互不遮挡，都能各自被检测到。"""
    env = _make_env(defects=(
        SurfaceDefect("t0", 0.30, 0.30, "crack"),
        SurfaceDefect("t1", 0.31, 0.31, "spall"),
    ))
    result = env.reset(seed=0, episode_id="case_no_mutual_occlusion")
    assert len(result.detections) == 2


def test_surface_step_result_has_no_ground_truth_fields():
    """SurfaceStep/SurfaceDetection不应包含真值实例编号或隐藏几何。"""
    import dataclasses

    from forensics.sim.bridge_surface import SurfaceDetection, SurfaceStep

    step_fields = {f.name for f in dataclasses.fields(SurfaceStep)}
    detection_fields = {f.name for f in dataclasses.fields(SurfaceDetection)}
    assert "instance_id" not in step_fields
    assert "instance_id" not in detection_fields
    assert not hasattr(BridgeSurfaceEnv, "peek")


def test_oracle_only_available_after_reset_and_is_separate_call():
    env = _make_env(defects=(SurfaceDefect("truth_0", 0.3, 0.3, "crack"),))
    with pytest.raises(RuntimeError):
        env.oracle()
    result = env.reset(seed=0, episode_id="case_oracle")
    assert result.detections is not None  # 正常观测调用不需要oracle
    truth = env.oracle()
    assert truth["defects"][0]["category"] == "crack"
    assert "not real bridge damage" in truth["note"]


def test_public_task_excludes_hidden_geometry():
    """公开任务描述只有候选视角与已知区域几何，没有隐藏病害数量或遮挡物地图。"""
    task = BridgeSurfaceEnv(BridgeSurfaceConfig()).task_spec
    task_fields = set(vars(task).keys()) if hasattr(task, "__dict__") else {
        f for f in task.__dataclass_fields__
    }
    assert "defects" not in task_fields
    assert "occluders" not in task_fields
    assert "hidden" not in task_fields


def test_step_before_reset_raises():
    env = _make_env(defects=())
    with pytest.raises(RuntimeError):
        env.step(0)


def test_out_of_range_viewpoint_raises():
    env = _make_env(defects=())
    env.reset(seed=0, episode_id="case_bounds")
    with pytest.raises(ValueError):
        env.step(len(env.task_spec.candidates))


# ---------------------------------------------------------------------------
# 每个必检子区域至少存在一个能达到开发质量门槛的视角（验收条件第5条）
# ---------------------------------------------------------------------------

def test_every_required_region_has_a_qualifying_viewpoint():
    cfg = BridgeSurfaceConfig(max_actions=4)
    env = BridgeSurfaceEnv(cfg, defects=(), occluders=())
    env.reset(seed=0, episode_id="case_coverage")
    best_quality = {region.region_id: 0.0 for region in env.task_spec.regions}
    for viewpoint_id in range(len(env.task_spec.candidates)):
        result = env.step(viewpoint_id) if viewpoint_id > 0 else env.reset(seed=0, episode_id="case_coverage")
        for region in result.regions:
            qualities = [s.quality_proxy for s in region.samples if s.status == "observed"]
            if qualities:
                best_quality[region.region_id] = max(best_quality[region.region_id], max(qualities))
    for region_id, quality in best_quality.items():
        assert quality >= cfg.quality_threshold, f"{region_id} 没有任何视角达到开发质量门槛"


# ---------------------------------------------------------------------------
# M2 接口 / 回放消费者：JSON往返、任务校验、护栏隔离
# ---------------------------------------------------------------------------

def _run_fixed_episode(env: BridgeSurfaceEnv, plan: list[int], *, episode_id: str):
    events = [surface_step_to_observation(env.reset(seed=0, episode_id=episode_id))]
    for viewpoint_id in plan:
        events.append(surface_step_to_observation(env.step(viewpoint_id)))
    return events


def test_replay_roundtrip_and_validation(tmp_path):
    env = _make_env(defects=(SurfaceDefect("truth_0", 0.3, 0.3, "crack"),), max_actions=4)
    events = _run_fixed_episode(env, [1, 2, 3], episode_id="case_replay")
    task = env.task_spec

    for event in events:
        validate_for_task(task, event)

    events_path = tmp_path / "events.jsonl"
    task_path = tmp_path / "task.json"
    write_events(events_path, events)
    write_task(task_path, task)

    round_tripped_events = read_events(events_path)
    round_tripped_task = read_task(task_path)
    assert round_tripped_events == events
    assert round_tripped_task == task

    summary = summarize(task, events)
    assert summary["observation_events"] == len(events)
    assert summary["actions"] == 3
    assert summary["task_completion_assessed"] is False
    assert summary["unique_target_count"] is None


def test_replay_summary_reports_empty_and_failed_actions_correctly():
    env = _make_env(defects=(), max_actions=2, switch_failure_probability=1.0)
    events = _run_fixed_episode(env, [1], episode_id="case_replay_failed")
    task = env.task_spec
    summary = summarize(task, events)
    assert summary["empty_detection_events"] == len(events)
    assert summary["action_failures"] == 1


def test_validate_for_task_rejects_wrong_task_id():
    import dataclasses

    env = _make_env(defects=())
    events = _run_fixed_episode(env, [1], episode_id="case_validate")
    bad_event = events[1]
    wrong_task = dataclasses.replace(env.task_spec, task_id="not_the_real_task")
    with pytest.raises(ValueError):
        validate_for_task(wrong_task, bad_event)


def test_consumer_module_does_not_import_simulator():
    """回放消费者不得导入仿真模块（验收条件："消费者不导入仿真模块或读取评估真值"）。"""
    import forensics.evidence.replay as replay_module

    source = replay_module.__file__
    with open(source, encoding="utf-8") as fh:
        text = fh.read()
    assert "forensics.sim" not in text
    assert "oracle" not in text
