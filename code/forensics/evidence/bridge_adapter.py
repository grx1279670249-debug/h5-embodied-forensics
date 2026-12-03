"""本场景（bridge_surface）与通用契约之间的胶水层。

包含两类映射：
1. 观测侧：``surface_step_to_observation`` 把仿真观测转成 M2 的
   ``ObservationEvent``。
2. 先验侧：``component_region_map`` / ``defect_counts_by_component`` 提供
   "构件↔子区域"、"表面↔构件"这两条**本场景特有**的映射知识——
   ``evidence/structural_prior.py`` 刻意不包含这些规则，因为它要保持场景无关；
   把场景知识集中在这里，是为了让"先验颗粒度（构件）粗于检查颗粒度（子区域）"
   这件事在代码里显式可见，而不是被悄悄抹平。
"""
from forensics.evidence.schema import EvidenceUnit, ObservationEvent, component_region_map_for_task
from forensics.sim.bridge_surface import BridgeSurfaceConfig, SurfaceStep, build_public_task


def surface_step_to_observation(result: SurfaceStep) -> ObservationEvent:
    event_id = f"{result.episode_id}:{result.agent_id}:s{result.step_index}:v{result.viewpoint_id}"
    detector = "placeholder_bridge_detector_v1"
    detections = tuple(
        EvidenceUnit(
            observation_id=f"{event_id}:d{i}", event_id=event_id,
            step_index=result.step_index, viewpoint_id=result.viewpoint_id,
            category=d.category, x_est=d.u_est, y_est=d.v_est,
            confidence=d.confidence, quality_proxy=d.quality_proxy,
            source=f"{detector}:{result.agent_id}", agent_id=result.agent_id,
            # 2026-09-27：每个构件有自己的坐标系（f"{surface_id}_uv"），不能再
            # 写死单一帧名——多构件场景下不同构件的(u,v)坐标本身互不可比。
            coordinate_frame=f"{d.surface_id}_uv", length_unit="m", position_std=d.position_std,
            confidence_basis="synthetic_category_score_uncalibrated",
        ) for i, d in enumerate(result.detections)
    )
    return ObservationEvent(
        observation_id=event_id, episode_id=result.episode_id, task_id=result.task_id,
        step_index=result.step_index, agent_id=result.agent_id, detector_id=detector,
        requested_viewpoint_id=result.requested_viewpoint_id, viewpoint_id=result.viewpoint_id,
        sensor_pose=result.sensor_pose, acquisition_status="captured",
        action_failed=result.action_failed, action_cost=result.cost, cost_unit="synthetic_cost",
        cumulative_cost=result.cumulative_cost, remaining_actions=result.remaining_actions,
        truncated=result.truncated, detections=detections, regions=result.regions,
    )


def component_region_map(cfg: BridgeSurfaceConfig) -> dict[str, tuple[str, ...]]:
    """生成侧兼容包装；H5应直接使用 schema.component_region_map_for_task(task)。

    构件归属已进入公开任务；一个构件的多个表面全部聚合，不再相互覆盖。
    """
    return component_region_map_for_task(build_public_task(cfg))


def defect_counts_by_component(oracle_truth: dict, cfg: BridgeSurfaceConfig) -> dict[str, int]:
    """从 ``BridgeSurfaceEnv.oracle()`` 的返回统计各构件真实病害实例数。

    这是**生成阶段**的辅助函数（真值 -> 造先验），策略侧不应调用。需要 cfg 是
    为了把病害的 ``surface_id`` 翻译成先验表使用的 ``component_id``。
    """
    surface_to_component = {c.surface_id: c.component_id for c in cfg.components}
    counts: dict[str, int] = {c.component_id: 0 for c in cfg.components}
    for defect in oracle_truth["defects"]:
        component_id = surface_to_component.get(defect["surface_id"])
        if component_id is None:
            raise ValueError(f"oracle defect references unknown surface {defect['surface_id']!r}")
        counts[component_id] += 1
    return counts
