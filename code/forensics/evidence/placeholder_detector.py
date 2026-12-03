"""M2 占位检测器：把 M1 仿真的 RawDetection 转换成 EvidenceUnit。

这是"若真实第4章模块暂不可用，先提供占位模拟器"（M2行动项）的落地。
第4章格式确定后，预期新增一个平行模块（如 `evidence/ch4_detector.py`）
产出同样的 `EvidenceUnit` 列表，H5侧代码不需要改动。
"""

from __future__ import annotations

from forensics.evidence.schema import (
    CandidateView, EvidenceUnit, InspectionRegion, ObservationEvent,
    RegionObservation, SampleObservation, TaskSpec,
)
from forensics.sim.config import SimConfig
from forensics.sim.env import RawDetection, StepResult


def legacy_task_spec(cfg: SimConfig) -> TaskSpec:
    """Public configuration only; no true target count, layout or hotspot access."""
    candidates = [CandidateView(i, "ground") for i in range(cfg.viewpoints_per_region)]
    if cfg.enable_spatial_agent:
        candidates.extend(CandidateView(i, "spatial") for i in range(cfg.spatial_viewpoints_per_region))
    return TaskSpec(
        task_id="legacy_color_inspection_v1", component_id="legacy_region", surface_id=cfg.surface_type,
        regions=(InspectionRegion("legacy_region", cfg.surface_type, "legacy_surface_xy", (),
                                  component_id="legacy_region"),),
        candidates=tuple(candidates),
        target_categories=tuple(f"{color}_{shape}" for color in ("red", "green", "blue", "yellow", "purple")
                                for shape in ("square", "rectangle", "cylinder")),
        length_unit="abstract_unit", max_actions=cfg.max_steps,
        quality_threshold=cfg.min_quality_for_coverage,
        geometry_basis="legacy 2D scene; region samples and sensor pose unavailable",
    )


def detections_to_evidence(
    detections: list[RawDetection],
    step_index: int,
    viewpoint_id: int,
    *,
    episode_id: str = "legacy",
    agent_id: str = "ground",
    event_id: str | None = None,
) -> list[EvidenceUnit]:
    """把一次 step() 返回的 RawDetection 列表转换为 EvidenceUnit 列表。

    category 用 "{color}_{shape}" 拼接（仅占位阶段的类别命名方式，色块场景
    专用；病害场景的 category 命名待第4章接口确定后另行设计）。质量太低、
    color/shape 均为 None 时，category 置 None，confidence 置 0——代表
    "观测到有东西，但认不出是什么"，这类证据仍然计入覆盖判断（M3/M4的职责），
    不在这里丢弃。
    """
    event_id = event_id or f"{episode_id}:{agent_id}:s{step_index}:v{viewpoint_id}"
    units: list[EvidenceUnit] = []
    for i, det in enumerate(detections):
        if det.color is not None and det.shape is not None:
            category = f"{det.color}_{det.shape}"
            confidence = det.quality  # 占位：置信度直接复用质量代理，待真实检测器提供独立置信度估计
        else:
            category = None
            confidence = 0.0

        units.append(
            EvidenceUnit(
                observation_id=f"{event_id}:d{i}",
                step_index=step_index,
                viewpoint_id=viewpoint_id,
                category=category,
                x_est=det.x_est,
                y_est=det.y_est,
                confidence=confidence,
                quality_proxy=det.quality,
                source=f"placeholder_sim_detector:{agent_id}",
                event_id=event_id,
                agent_id=agent_id,
                # 精确真值距离/角度仅留在M1内部调试对象，不进入M2。
                raw={},
            )
        )
    return units


def step_to_observation(
    result: StepResult,
    *,
    episode_id: str,
    task_id: str = "legacy_inspection",
    task: TaskSpec | None = None,
    cumulative_cost: float | None = None,
    remaining_actions: int | None = None,
) -> ObservationEvent:
    """Legacy M1 adapter. Missing coverage and pose remain explicitly unknown.

    No oracle call and no reconstruction of coverage from target detections.
    Existing color/shape confidence is still an uncalibrated quality proxy;
    this legacy path must not be used as evidence of frontend calibration.
    """
    event_id = f"{episode_id}:{result.agent_type}:s{result.step_index}:v{result.viewpoint_id}"
    regions = () if task is None else tuple(
        RegionObservation(
            region_id=region.region_id,
            samples=tuple(SampleObservation(p.sample_id, "unknown") for p in region.samples),
            measurement_basis="legacy_sensor_did_not_measure_regions",
        )
        for region in task.regions
    )
    return ObservationEvent(
        observation_id=event_id, episode_id=episode_id,
        task_id=task.task_id if task is not None else task_id,
        step_index=result.step_index, agent_id=result.agent_type,
        detector_id="placeholder_sim_detector",
        requested_viewpoint_id=result.requested_viewpoint_id,
        viewpoint_id=result.viewpoint_id, sensor_pose=None,
        acquisition_status="captured", action_failed=result.action_failed,
        action_cost=result.cost, cost_unit="legacy_simulated_cost",
        cumulative_cost=cumulative_cost, remaining_actions=remaining_actions,
        truncated=result.truncated,
        detections=tuple(detections_to_evidence(
            result.detections, result.step_index, result.viewpoint_id,
            episode_id=episode_id, agent_id=result.agent_type, event_id=event_id,
        )),
        regions=regions,
    )
