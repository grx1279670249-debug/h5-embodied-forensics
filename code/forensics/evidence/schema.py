"""M2 public task and observation contract, version m2.v2 (reads m2.v1).

No simulator import is permitted here. An empty detection list does not erase an
observation; sampled visibility, quality, actual pose and execution feedback are
separate facts. None means unavailable, never zero error or complete coverage.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "m2.v2"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"m2.v1", SCHEMA_VERSION})
SAMPLE_STATES = frozenset({"observed", "occluded", "out_of_view", "unknown", "not_acquired"})


def _finite(value: float, name: str, *, nonnegative: bool = False) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")


def _probability(value: float | None, name: str) -> None:
    if value is not None:
        _finite(value, name)
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must lie in [0, 1]")


@dataclass(frozen=True)
class EvidenceUnit:
    """单次观测中，对单个候选目标的一条证据。

    注意与 sim.env.RawDetection 的区别：RawDetection 是仿真内部的"传感器
    原始输出"抽象；EvidenceUnit 是提供给 H5（M3起）的稳定接口。两者当前
    字段接近是因为 placeholder_detector 几乎直接透传，但接口分离本身就是
    M2 的验收目的——将来 RawDetection 换成真实检测器输出时，EvidenceUnit
    的字段不必跟着变。
    """

    observation_id: str  # 本条证据在本回合内的唯一编号（不是target_id，不代表身份关联结论）
    step_index: int
    viewpoint_id: int

    category: str | None  # 类别标签（如"red_square"或病害类别），置信度不足时可为None
    x_est: float
    y_est: float

    confidence: float | None  # 类别置信度；None=未提供，不是错误完成概率
    quality_proxy: float | None  # 观测质量；None=未测量

    source: str = "placeholder_sim_detector"  # 证据来源标注，占位阶段固定为此值
    raw: dict[str, Any] = field(default_factory=dict)  # 旧构造兼容；M2事件禁止非空raw
    event_id: str | None = None
    agent_id: str = "ground"
    coordinate_frame: str = "legacy_surface_xy"
    length_unit: str = "abstract_unit"
    z_est: float | None = None
    position_std: tuple[float, ...] | None = None
    confidence_basis: str = "legacy_quality_proxy_uncalibrated"

    def __post_init__(self) -> None:
        if not self.observation_id or not self.source or not self.coordinate_frame:
            raise ValueError("evidence id, source and coordinate_frame are required")
        if self.step_index < 0 or self.viewpoint_id < 0:
            raise ValueError("step and viewpoint identifiers must be nonnegative")
        _finite(self.x_est, "x_est")
        _finite(self.y_est, "y_est")
        if self.z_est is not None:
            _finite(self.z_est, "z_est")
        _probability(self.confidence, "confidence")
        _probability(self.quality_proxy, "quality_proxy")
        if self.position_std is not None:
            if len(self.position_std) != (2 if self.z_est is None else 3):
                raise ValueError("position_std dimensionality must match the position")
            for value in self.position_std:
                _finite(value, "position_std", nonnegative=True)


@dataclass(frozen=True)
class SensorPose:
    frame_id: str
    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    length_unit: str = "m"
    basis: str = "synthetic_pose_feedback"

    def __post_init__(self) -> None:
        if not self.frame_id or len(self.position) != 3 or len(self.forward) != 3:
            raise ValueError("a named 3D sensor coordinate frame is required")
        for value in (*self.position, *self.forward):
            _finite(value, "pose")
        if not math.isclose(sum(x * x for x in self.forward), 1.0, abs_tol=1e-6):
            raise ValueError("forward must be a unit vector")


@dataclass(frozen=True)
class SurfacePoint:
    sample_id: str
    u: float
    v: float

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id is required")
        _finite(self.u, "u")
        _finite(self.v, "v")


@dataclass(frozen=True)
class InspectionRegion:
    region_id: str
    surface_id: str
    coordinate_frame: str
    samples: tuple[SurfacePoint, ...]
    required: bool = True
    # v2 makes component ownership public. None is only for legacy v1 reading.
    component_id: str | None = None

    def __post_init__(self) -> None:
        if not self.region_id or not self.surface_id or not self.coordinate_frame:
            raise ValueError("region identity and coordinate frame are required")
        if self.component_id is not None and not self.component_id:
            raise ValueError("component_id must be nonempty when supplied")


@dataclass(frozen=True)
class CandidateView:
    viewpoint_id: int
    agent_id: str
    pose: SensorPose | None = None

    def __post_init__(self) -> None:
        if not self.agent_id or self.viewpoint_id < 0:
            raise ValueError("invalid candidate viewpoint")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    component_id: str
    surface_id: str
    regions: tuple[InspectionRegion, ...]
    candidates: tuple[CandidateView, ...]
    target_categories: tuple[str, ...]
    length_unit: str
    max_actions: int
    quality_threshold: float
    budget_unit: str = "action_step"
    geometry_basis: str = "synthetic_known_surface"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (self.schema_version not in SUPPORTED_SCHEMA_VERSIONS or not self.task_id or self.max_actions < 1
                or not self.regions or not self.length_unit):
            raise ValueError("invalid task identity, schema version or budget")
        _probability(self.quality_threshold, "quality_threshold")
        ids = [r.region_id for r in self.regions]
        sample_ids = [p.sample_id for r in self.regions for p in r.samples]
        view_ids = [(v.agent_id, v.viewpoint_id) for v in self.candidates]
        if len(ids) != len(set(ids)) or len(sample_ids) != len(set(sample_ids)):
            raise ValueError("region and sample identifiers must be unique")
        if len(view_ids) != len(set(view_ids)) or not view_ids:
            raise ValueError("candidate (agent, viewpoint) pairs must be unique and nonempty")
        surface_owners = {}
        frame_surfaces = {}
        for region in self.regions:
            owner = _region_component_id(self, region)
            identity = (owner, region.coordinate_frame)
            previous = surface_owners.setdefault(region.surface_id, identity)
            if previous != identity:
                raise ValueError("each surface must have one component and coordinate frame")
            frame_surface = frame_surfaces.setdefault(region.coordinate_frame, region.surface_id)
            if self.schema_version == SCHEMA_VERSION and frame_surface != region.surface_id:
                # EvidenceUnit identifies a local surface through its frame.
                # Shared world-frame detections need a future explicit owner.
                raise ValueError("each local coordinate frame must identify exactly one surface")


def _region_component_id(task: TaskSpec, region: InspectionRegion) -> str:
    if region.component_id is not None:
        return region.component_id
    # Old single-surface records contain enough public information to resolve
    # ownership. Multi-surface v1 records do not; never guess from an ID string.
    if (task.schema_version == "m2.v1" and task.component_id
            and {r.surface_id for r in task.regions} == {task.surface_id}):
        return task.component_id
    raise ValueError("explicit region component_id required; legacy ownership is ambiguous")


def component_region_map_for_task(task: TaskSpec) -> dict[str, tuple[str, ...]]:
    """Group all public regions by component, including multiple surfaces.

    Consumers need only a serialized TaskSpec, never environment configuration
    or naming conventions. Top-level component_id/surface_id are legacy hints;
    v2 ownership is defined by the regions.
    """
    task.__post_init__()
    result: dict[str, list[str]] = {}
    for region in task.regions:
        result.setdefault(_region_component_id(task, region), []).append(region.region_id)
    return {component: tuple(regions) for component, regions in result.items()}


@dataclass(frozen=True)
class SampleObservation:
    sample_id: str
    status: str
    quality_proxy: float | None = None

    def __post_init__(self) -> None:
        if not self.sample_id or self.status not in SAMPLE_STATES:
            raise ValueError("invalid sample observation")
        _probability(self.quality_proxy, "quality_proxy")
        if self.status == "observed" and self.quality_proxy is None:
            raise ValueError("observed samples must carry their measured quality")
        if self.status != "observed" and self.quality_proxy is not None:
            raise ValueError("unobserved samples cannot carry fabricated quality")


@dataclass(frozen=True)
class RegionObservation:
    region_id: str
    samples: tuple[SampleObservation, ...]
    measurement_basis: str

    def __post_init__(self) -> None:
        ids = [s.sample_id for s in self.samples]
        if not self.region_id or not self.measurement_basis or len(ids) != len(set(ids)):
            raise ValueError("invalid or duplicated region observations")


@dataclass(frozen=True)
class ObservationEvent:
    observation_id: str
    episode_id: str
    task_id: str
    step_index: int
    agent_id: str
    detector_id: str
    requested_viewpoint_id: int | None
    viewpoint_id: int
    sensor_pose: SensorPose | None
    acquisition_status: str
    action_failed: bool
    action_cost: float
    cost_unit: str
    cumulative_cost: float | None
    remaining_actions: int | None
    truncated: bool
    detections: tuple[EvidenceUnit, ...]
    regions: tuple[RegionObservation, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError("unsupported observation schema")
        if not all((self.observation_id, self.episode_id, self.task_id, self.agent_id, self.detector_id)):
            raise ValueError("observation identity and provenance are required")
        if self.step_index < 0 or self.viewpoint_id < 0:
            raise ValueError("step/viewpoint must be nonnegative")
        if self.acquisition_status not in {"captured", "not_acquired"}:
            raise ValueError("invalid acquisition status")
        if self.acquisition_status == "not_acquired" and self.detections:
            raise ValueError("no detections are allowed without acquisition")
        if self.acquisition_status == "not_acquired" and any(
            s.status not in {"not_acquired", "unknown"} for r in self.regions for s in r.samples
        ):
            raise ValueError("no visibility measurements are allowed without acquisition")
        _finite(self.action_cost, "action_cost", nonnegative=True)
        if self.cumulative_cost is not None:
            _finite(self.cumulative_cost, "cumulative_cost", nonnegative=True)
            if self.cumulative_cost < self.action_cost:
                raise ValueError("cumulative cost cannot be smaller than this action cost")
        if self.remaining_actions is not None and self.remaining_actions < 0:
            raise ValueError("remaining_actions must be nonnegative")
        ids = [d.observation_id for d in self.detections]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate detection evidence ids")
        region_ids = [r.region_id for r in self.regions]
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("duplicate region observations")
        for detection in self.detections:
            if detection.raw:
                raise ValueError("raw debug data is not permitted in an M2 observation")
            if (detection.event_id != self.observation_id or detection.step_index != self.step_index
                    or detection.viewpoint_id != self.viewpoint_id or detection.agent_id != self.agent_id):
                raise ValueError("detection must refer to this actual observation event")
            if detection.source != f"{self.detector_id}:{self.agent_id}":
                raise ValueError("detection and event provenance disagree")


def observation_to_dict(event: ObservationEvent) -> dict[str, Any]:
    # Revalidate the deprecated mutable raw field before serialization as well.
    event.__post_init__()
    data = asdict(event)
    for detection in data["detections"]:
        detection.pop("raw", None)
    return data


def observation_from_dict(data: dict[str, Any]) -> ObservationEvent:
    values = dict(data)
    pose = values.get("sensor_pose")
    if pose is not None:
        pose = dict(pose)
        pose["position"] = tuple(pose["position"])
        pose["forward"] = tuple(pose["forward"])
        values["sensor_pose"] = SensorPose(**pose)
    detections = []
    for item in values["detections"]:
        item = dict(item)
        if item.get("position_std") is not None:
            item["position_std"] = tuple(item["position_std"])
        detections.append(EvidenceUnit(**item))
    values["detections"] = tuple(detections)
    values["regions"] = tuple(RegionObservation(**{
        **r, "samples": tuple(SampleObservation(**s) for s in r["samples"]),
    }) for r in values["regions"])
    return ObservationEvent(**values)


def task_to_dict(task: TaskSpec) -> dict[str, Any]:
    return asdict(task)


def task_from_dict(data: dict[str, Any]) -> TaskSpec:
    values = dict(data)
    values["regions"] = tuple(
        InspectionRegion(**{**r, "samples": tuple(SurfacePoint(**p) for p in r["samples"])})
        for r in values["regions"]
    )
    candidates = []
    for candidate in values["candidates"]:
        item = dict(candidate)
        if item.get("pose") is not None:
            p = dict(item["pose"])
            p["position"], p["forward"] = tuple(p["position"]), tuple(p["forward"])
            item["pose"] = SensorPose(**p)
        candidates.append(CandidateView(**item))
    values["candidates"] = tuple(candidates)
    values["target_categories"] = tuple(values["target_categories"])
    return TaskSpec(**values)


def is_placeholder_source(unit: EvidenceUnit) -> bool:
    """标记该证据是否来自占位检测器（而非第4章真实模块）。

    M3及以后的代码如果需要区分"这是占位数据还是真实第4章数据"（例如做消融
    实验时），应调用此函数而不是自行判断 source 字符串，避免占位标记散落
    在多处。
    """
    return unit.source.split(":", 1)[0] in {"placeholder_sim_detector", "placeholder_bridge_detector_v1"}
