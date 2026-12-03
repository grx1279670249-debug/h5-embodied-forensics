#!/usr/bin/env python3
"""生成《M2执行计划_2026-09-26.md》要求的四类可复现开发样例。

对应 `docs/bridge_surface_scenario.md` 的四类开发样例表格：正常发现、合格无
检出、看不清（遮挡）、动作失败。每类样例固定随机种子、关闭不相关的随机性
（漏检/类别混淆/误检/动作失败按需单独开关），只展示表格里那一种事实。

产出（每类样例一组文件，写入 --out-dir）：
    sample_<index>.events.jsonl     观测事件（M2 ObservationEvent），策略/H5应消费的内容
    sample_<index>.task.json        公开任务描述（TaskSpec）
    sample_<index>.eval_truth.json  评估专用：隐藏病害真值、样例名称与说明——
                            不进入events.jsonl，不得被策略读取

样例名称和真值只出现在 eval_truth.json 里（对应场景文档"样例名称和真值只出现
在开发清单/评估文件中，不进入策略事件"）。本脚本同时对每类样例做一次自检
（assert），确认生成的数据确实体现了该样例要展示的事实；自检失败说明占位参数
漂移，需要先修文档或代码，不能直接产出样例。

用法：
    cd code && python3 -m forensics.scripts.run_bridge_demo --out-dir /tmp/bridge_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forensics.evidence.bridge_adapter import surface_step_to_observation
from forensics.evidence.replay import summarize, validate_for_task, write_events, write_task
from forensics.evidence.schema import ObservationEvent
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, PlaneOccluder, SurfaceDefect,
)

# 与四类样例无关的随机性统一关闭，只保留每类样例要展示的那一种事实。
_DETERMINISTIC = dict(
    recall_scale=1.0, confusion_probability=0.0, false_positive_probability=0.0,
    switch_failure_probability=0.0,
)


def _run_episode(env: BridgeSurfaceEnv, plan: list[int], *, episode_id: str) -> list[ObservationEvent]:
    events = [surface_step_to_observation(env.reset(seed=0, episode_id=episode_id))]
    for viewpoint_id in plan:
        events.append(surface_step_to_observation(env.step(viewpoint_id)))
    return events


def _case_normal_detection() -> tuple[BridgeSurfaceEnv, list[int], str]:
    cfg = BridgeSurfaceConfig(max_actions=2, **_DETERMINISTIC)
    env = BridgeSurfaceEnv(cfg, defects=(SurfaceDefect("truth_0", 0.3, 0.3, "crack"),))
    return env, [0], "正常发现：存在表面病害且当前视角提供合格量测。"


def _case_qualified_no_detection() -> tuple[BridgeSurfaceEnv, list[int], str]:
    cfg = BridgeSurfaceConfig(max_actions=2, **_DETERMINISTIC)
    env = BridgeSurfaceEnv(cfg, defects=())
    return env, [1], "合格无检出：当前表面采样可观测，检测列表为空，观测事件仍需保留。"


def _case_occluded() -> tuple[BridgeSurfaceEnv, list[int], str]:
    cfg = BridgeSurfaceConfig(max_actions=2, **_DETERMINISTIC)
    occluder = PlaneOccluder(0.0, 1.2, 0.0, 1.2)  # 覆盖整个表面前方
    env = BridgeSurfaceEnv(cfg, defects=(SurfaceDefect("truth_0", 0.3, 0.3, "crack"),), occluders=(occluder,))
    return env, [1], "看不清：遮挡导致检查条件不足，保留遮挡样本，不赋予阴性证据充分性。"


def _case_action_failure() -> tuple[BridgeSurfaceEnv, list[int], str]:
    cfg = BridgeSurfaceConfig(max_actions=1, **{**_DETERMINISTIC, "switch_failure_probability": 1.0})
    env = BridgeSurfaceEnv(cfg, defects=())
    return env, [1], "动作失败：请求新视角未到达，记录失败和已耗成本；观测仍属于实际位姿。"


_CASES = {
    "case1_normal_detection": _case_normal_detection,
    "case2_qualified_no_detection": _case_qualified_no_detection,
    "case3_occluded": _case_occluded,
    "case4_action_failure": _case_action_failure,
}


def _self_check(name: str, events: list[ObservationEvent]) -> None:
    """确认生成数据确实体现了该样例要展示的事实，防止占位参数漂移导致样例失真。"""
    last = events[-1]
    if name == "case1_normal_detection":
        assert any(e.detections for e in events), "正常发现样例应至少有一次检测"
        assert any(d.category is not None for e in events for d in e.detections)
    elif name == "case2_qualified_no_detection":
        assert all(not e.detections for e in events), "合格无检出样例不应有任何检测"
        assert any(s.status == "observed" for e in events for r in e.regions for s in r.samples)
    elif name == "case3_occluded":
        assert all(not e.detections for e in events), "遮挡样例不应有任何检测"
        states = {s.status for e in events for r in e.regions for s in r.samples}
        assert "observed" not in states, "遮挡样例不应出现observed采样"
    elif name == "case4_action_failure":
        assert last.action_failed is True
        assert last.requested_viewpoint_id != last.viewpoint_id
        assert last.action_cost > 0
    else:
        raise AssertionError(f"unknown case {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=str, default="/tmp/bridge_demo")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for index, (name, build) in enumerate(_CASES.items()):
        env, plan, description = build()
        sample_id = f"sample_{index:03d}"
        events = _run_episode(env, plan, episode_id=sample_id)
        task = env.task_spec

        for event in events:
            validate_for_task(task, event)
        summary = summarize(task, events)
        _self_check(name, events)

        events_path = out_dir / f"{sample_id}.events.jsonl"
        task_path = out_dir / f"{sample_id}.task.json"
        truth_path = out_dir / f"{sample_id}.eval_truth.json"

        write_events(events_path, events)
        write_task(task_path, task)
        truth_path.write_text(json.dumps({
            "case_name": name,
            "description": description,
            "oracle": env.oracle(),
            "note": "评估专用文件；样例名称与隐藏真值不进入events.jsonl，策略/H5不得读取本文件。",
        }, ensure_ascii=False, indent=2))

        manifest.append({
            "sample_id": sample_id, "case_name": name, "description": description,
            "events_path": str(events_path), "task_path": str(task_path),
            "eval_truth_path": str(truth_path), "summary": summary,
        })
        print(f"[{name}] {description}")
        print(f"  events={events_path.name} task={task_path.name} truth={truth_path.name}")
        print(f"  observation_events={summary['observation_events']} "
              f"empty_detection_events={summary['empty_detection_events']} "
              f"action_failures={summary['action_failures']}")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\n四类样例已生成于 {out_dir}，清单见 {manifest_path.name}")
    print("提醒：本脚本产出的是M2接口开发样例，不代表H5/H6性能、真实感知精度或低风险保证。")


if __name__ == "__main__":
    main()
