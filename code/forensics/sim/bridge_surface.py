"""Synthetic bridge surface acquisition, with independent per-agent state.

The finite task may contain multiple surfaces/components. Public M2 v2 regions
carry component ownership; hidden defects and occluders stay evaluation-only.
Each agent has its own position and sensor/motion random streams. A step returns
only that agent's actual acquisition, including its own old pose on failure.
Declared accessibility is enforced for candidate generation and acquisition;
inaccessible regions remain unknown even if they are geometrically nearby.

Vertical and horizontal-down planes share the incidence-angle model. Opaque
rectangles use local coordinates on their bound vertical surface; horizontal
occluders are rejected because that geometry has not been implemented.
Space-agent quality/cost/failure penalties are synthetic placeholders, not
hardware calibration. Default ground behavior retains the original random
streams. See docs/bridge_surface_scenario.md for initialization, budget and
deployment-cost limitations. This environment does not implement H5/H6.
"""
from __future__ import annotations

import math
import hashlib
import random
import uuid
from dataclasses import asdict, dataclass, field

from forensics.evidence.schema import (
    CandidateView, InspectionRegion, RegionObservation, SampleObservation,
    SensorPose, SurfacePoint, TaskSpec,
)

ORIENTATIONS = frozenset({"vertical", "horizontal_down"})
_NORMALS = {"vertical": (0.0, -1.0, 0.0), "horizontal_down": (0.0, 0.0, 1.0)}
DEFAULT_ACCESSIBLE_AGENTS = ("ground",)


@dataclass(frozen=True)
class ComponentSurfaceSpec:
    """一个构件的合成表面几何 + 可达性/类别声明。

    ``world_offset_x`` 把每个构件的局部(u,v)坐标搬到世界坐标系里互不重叠的
    位置，让同一智能体跨较远构件移动产生相应距离成本。切换调用不同智能体
    不等于从另一台机器的位置出发，各自成本按各自位置计算。
    """

    surface_id: str
    component_id: str
    width: float = 1.2
    height: float = 1.2
    orientation: str = "vertical"  # ORIENTATIONS 之一
    stand_off: float = 0.8  # 相机与表面的名义距离（法向方向）
    world_offset_x: float = 0.0
    target_categories: tuple[str, ...] = ("crack", "spall")
    accessible_agents: tuple[str, ...] = DEFAULT_ACCESSIBLE_AGENTS

    def __post_init__(self):
        if not self.surface_id or not self.component_id:
            raise ValueError("surface_id and component_id are required")
        if self.orientation not in ORIENTATIONS:
            raise ValueError(f"orientation must be one of {sorted(ORIENTATIONS)}")
        for name in ("width", "height", "stand_off"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.world_offset_x):
            raise ValueError("world_offset_x must be finite")
        if not self.target_categories or len(set(self.target_categories)) != len(self.target_categories):
            raise ValueError("target_categories must be a nonempty set of unique labels")
        if not self.accessible_agents or any(not a for a in self.accessible_agents):
            raise ValueError("accessible_agents must be a nonempty tuple of nonempty ids")


def default_component() -> ComponentSurfaceSpec:
    """M2默认场景：护栏一段（地面车可达），沿用此前"pier_face"的几何数字。

    2026-09-27改名：此前的标签"墩身"未经检查地面车可达性——桥墩墩身通常在
    桥面以下/水中，麦轮底盘物理上够不到。几何本身（1.2m见方竖直面、2×2子
    区域、3×3采样点）是通用的已知竖直平面，故事标签换成护栏后与地面车的真实
    活动范围一致；数值不变，因此不影响任何已验收的测试。
    """
    return ComponentSurfaceSpec(
        surface_id="railing_face", component_id="railing_01",
        width=1.2, height=1.2, orientation="vertical", stand_off=0.8,
        target_categories=("crack", "spall"), accessible_agents=("ground",),
    )


@dataclass(frozen=True)
class BridgeSurfaceConfig:
    max_range: float = 4.0
    fov_deg: float = 90.0  # circular cone approximation
    max_actions: int = 12
    min_targets: int = 0
    max_targets: int = 6
    min_target_gap: float = 0.08
    position_std: float = 0.015  # independent of any association threshold
    quality_scale: float = 1.0
    quality_threshold: float = 0.6  # development check, not a calibrated stop rule
    recall_scale: float = 0.95
    confusion_probability: float = 0.05
    false_positive_probability: float = 0.02  # per acquisition
    reported_confidence: float = 0.85  # uncalibrated classification proxy
    classify_quality_floor: float = 0.2
    switch_failure_probability: float = 0.05
    switch_cost_base: float = 1.0
    switch_cost_per_m: float = 1.0
    acquisition_cost: float = 0.2
    # Synthetic heterogeneity only; these are not measured hardware parameters.
    spatial_quality_penalty: float = 0.7
    spatial_cost_multiplier: float = 2.5
    spatial_failure_increment: float = 0.1
    # 2026-09-27新增：额外构件（默认空，向后兼容——不传时行为与此前完全一致，
    # 只有 default_component() 这一个构件）。见模块docstring"多构件+可达性扩展"。
    extra_components: tuple[ComponentSurfaceSpec, ...] = ()

    def __post_init__(self):
        for name in ("max_range",):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0 < self.fov_deg < 180 or self.max_actions < 1:
            raise ValueError("invalid field of view or action budget")
        if not 0 <= self.min_targets <= self.max_targets:
            raise ValueError("invalid target count range")
        for name in ("quality_scale", "quality_threshold", "recall_scale",
                     "confusion_probability", "false_positive_probability",
                     "reported_confidence", "classify_quality_floor", "switch_failure_probability",
                     "spatial_quality_penalty", "spatial_failure_increment"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("position_std", "min_target_gap", "switch_cost_base",
                     "switch_cost_per_m", "acquisition_cost"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not math.isfinite(self.spatial_cost_multiplier) or self.spatial_cost_multiplier < 1:
            raise ValueError("spatial_cost_multiplier must be finite and at least 1")
        surface_ids = [c.surface_id for c in self.components]
        if len(surface_ids) != len(set(surface_ids)):
            raise ValueError("component surface_id values must be unique")

    @property
    def components(self) -> tuple[ComponentSurfaceSpec, ...]:
        """全部构件（默认构件 + extra_components），按此顺序分配视角编号。"""
        return (default_component(), *self.extra_components)


@dataclass(frozen=True)
class SurfaceDefect:
    instance_id: str  # evaluation only; never copied to a detection
    u: float
    v: float
    category: str
    surface_id: str = "railing_face"  # 2026-09-27新增字段，默认值=旧默认构件，向后兼容


@dataclass(frozen=True)
class PlaneOccluder:
    """Rectangle in the bound vertical surface's local (u,v,depth_y) frame."""
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    depth_y: float = -0.3
    surface_id: str = "railing_face"  # 2026-09-27新增字段，默认值=旧默认构件，向后兼容

    def __post_init__(self):
        values = (self.u_min, self.u_max, self.v_min, self.v_max, self.depth_y)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("occluder coordinates must be finite")
        if self.u_min > self.u_max or self.v_min > self.v_max or self.depth_y >= 0:
            raise ValueError("invalid front-surface occluder")


@dataclass(frozen=True)
class SurfaceDetection:
    u_est: float
    v_est: float
    category: str | None
    confidence: float | None
    quality_proxy: float
    position_std: tuple[float, float]
    # 2026-09-27新增：这条检测来自哪个构件表面，供 evidence/bridge_adapter.py
    # 选择正确的 coordinate_frame（每个构件有自己的 f"{surface_id}_uv" 坐标系，
    # 不能笼统写死单一帧名）。默认值=旧默认构件，向后兼容此前的单构件调用方式。
    surface_id: str = "railing_face"


@dataclass(frozen=True)
class SurfaceStep:
    episode_id: str
    task_id: str
    step_index: int
    requested_viewpoint_id: int | None
    viewpoint_id: int
    sensor_pose: SensorPose
    detections: tuple[SurfaceDetection, ...]
    regions: tuple[RegionObservation, ...]
    cost: float
    cumulative_cost: float
    action_failed: bool
    remaining_actions: int
    truncated: bool
    agent_id: str = "ground"


def _world_position(component: ComponentSurfaceSpec, u: float, v: float) -> tuple[float, float, float]:
    """构件局部(u,v)表面坐标 -> 世界坐标。两种朝向共享同一个平面参数化，
    只是"哪个轴是深度"不同：vertical用y做深度，horizontal_down用z做深度。"""
    if component.orientation == "vertical":
        return (component.world_offset_x + u, 0.0, v)
    return (component.world_offset_x + u, v, 0.0)


def _camera_pose_for_region(component: ComponentSurfaceSpec, col_center: float, row_center: float) -> SensorPose:
    if component.orientation == "vertical":
        position = (component.world_offset_x + col_center, -component.stand_off, row_center)
        forward = (0.0, 1.0, 0.0)
    else:
        position = (component.world_offset_x + col_center, row_center, component.stand_off)
        forward = (0.0, 0.0, -1.0)
    return SensorPose("bridge_world", position, forward)


def build_public_task(cfg: BridgeSurfaceConfig) -> TaskSpec:
    regions = []
    views = []
    all_categories: list[str] = []
    for component in cfg.components:
        for row in range(2):
            for col in range(2):
                region_id = f"{component.surface_id}:r{row}{col}"
                samples = tuple(
                    SurfacePoint(
                        f"{region_id}:s{j}{i}",
                        (col + (i + 0.5) / 3) * component.width / 2,
                        (row + (j + 0.5) / 3) * component.height / 2,
                    )
                    for j in range(3) for i in range(3)
                )
                coordinate_frame = f"{component.surface_id}_uv"
                regions.append(InspectionRegion(region_id, component.surface_id, coordinate_frame, samples,
                                                component_id=component.component_id))
                col_center = (col + 0.5) * component.width / 2
                row_center = (row + 0.5) * component.height / 2
                pose = _camera_pose_for_region(component, col_center, row_center)
                for agent_id in component.accessible_agents:
                    views.append(CandidateView(len(views), agent_id, pose))
        for category in component.target_categories:
            if category not in all_categories:
                all_categories.append(category)
    # 2026-09-27：单构件场景（extra_components=()）下task_id/component_id/surface_id
    # 沿用default_component()的标识，多构件场景下component_id/surface_id取第一个
    # 构件的值仅作旧字段占位——v2真正归属在regions[i].component_id/surface_id，
    # candidates[i].agent_id只表示执行者，不表示构件归属。
    primary = cfg.components[0]
    return TaskSpec(
        task_id="bridge_multi_surface_v1" if cfg.extra_components else "bridge_surface_v1",
        component_id=primary.component_id, surface_id=primary.surface_id,
        regions=tuple(regions), candidates=tuple(views), target_categories=tuple(all_categories),
        length_unit="m", max_actions=cfg.max_actions, quality_threshold=cfg.quality_threshold,
        geometry_basis="synthetic_known_surfaces; vertical or horizontal_down; uncalibrated",
    )


class BridgeSurfaceEnv:
    """Current-view acquisition API. oracle() is exclusively for evaluation."""

    def __init__(self, cfg: BridgeSurfaceConfig | None = None, *,
                 defects: tuple[SurfaceDefect, ...] | None = None,
                 occluders: tuple[PlaneOccluder, ...] = ()):
        self.cfg = cfg or BridgeSurfaceConfig()
        self.task_spec = build_public_task(self.cfg)
        self._components_by_surface = {c.surface_id: c for c in self.cfg.components}
        self._validate_occluders(occluders)
        self._provided_defects = defects
        self._occluders = tuple(occluders)
        self._active = False
        self._defects: tuple[SurfaceDefect, ...] = ()
        self._step_index = 0
        self._cumulative_cost = 0.0
        self._current_viewpoints: dict[str, int] = {}

    def _validate_occluders(self, occluders: tuple[PlaneOccluder, ...]) -> None:
        for occluder in occluders:
            component = self._components_by_surface.get(occluder.surface_id)
            if component is None:
                raise ValueError(f"occluder surface_id={occluder.surface_id!r} is not a task component")
            if component.orientation != "vertical":
                raise ValueError(
                    f"PlaneOccluder is not supported on orientation={component.orientation!r} "
                    f"(surface_id={occluder.surface_id!r}); horizontal_down surfaces have no depth "
                    "axis for the current ray-rectangle occlusion test — see module docstring"
                )

    def reset(self, seed: int | None = None, *, episode_id: str | None = None) -> SurfaceStep:
        self._seed = random.SystemRandom().randrange(2**32) if seed is None else seed
        self._layout_rng = random.Random(self._seed)
        agent_ids = {c.agent_id for c in self.task_spec.candidates}
        # Stable by agent identity, so adding/calling another agent does not
        # consume this agent's sensor/motion draws. Preserve old ground streams.
        salts = {agent: (0 if agent == "ground" else
                        int.from_bytes(hashlib.sha256(agent.encode()).digest()[:8], "big"))
                 for agent in agent_ids}
        self._motion_rng = {a: random.Random(self._seed + 1_000_003 + salt)
                            for a, salt in salts.items()}
        self._sensor_rng = {a: random.Random(self._seed + 2_000_003 + salt)
                            for a, salt in salts.items()}
        self._episode_id = episode_id or uuid.uuid4().hex
        self._defects = self._provided_defects if self._provided_defects is not None else self._generate_defects()
        ids = []
        for defect in self._defects:
            component = self._components_by_surface.get(defect.surface_id)
            if component is None:
                raise ValueError(f"defect surface_id={defect.surface_id!r} is not a task component")
            if (not 0 <= defect.u <= component.width or not 0 <= defect.v <= component.height
                    or defect.category not in component.target_categories):
                raise ValueError("defect outside its component surface or unsupported for that component")
            ids.append(defect.instance_id)
        if len(ids) != len(set(ids)):
            raise ValueError("evaluation instance ids must be unique")
        self._step_index = 0
        self._cumulative_cost = 0.0
        self._current_viewpoints = {}
        for candidate in self.task_spec.candidates:
            self._current_viewpoints.setdefault(candidate.agent_id, candidate.viewpoint_id)
        self._active = True
        return self._acquire(agent_id="ground", requested=None, cost=0.0, failed=False)

    def _generate_defects(self) -> tuple[SurfaceDefect, ...]:
        """默认构件上随机撒点生成病害。2026-09-27范围限制：额外构件
        （``extra_components``）不参与自动随机生成——要在额外构件上放病害，
        必须显式传入 ``defects``。这是刻意的最小化设计：跨构件的随机分布
        模型不是本轮目标，避免范围失控（见方案调整决策记录）。"""
        primary = self.cfg.components[0]
        count = self._layout_rng.randint(self.cfg.min_targets, self.cfg.max_targets)
        defects = []
        for _ in range(max(1, count * 200)):
            if len(defects) == count:
                return tuple(defects)
            u = self._layout_rng.uniform(0.02 * primary.width, 0.98 * primary.width)
            v = self._layout_rng.uniform(0.02 * primary.height, 0.98 * primary.height)
            if any(math.hypot(u - d.u, v - d.v) < self.cfg.min_target_gap
                   for d in defects if d.surface_id == primary.surface_id):
                continue
            defects.append(SurfaceDefect(f"truth_{len(defects)}", u, v,
                                        self._layout_rng.choice(primary.target_categories),
                                        surface_id=primary.surface_id))
        raise ValueError("cannot generate requested layout with the configured physical gap")

    def step(self, viewpoint_id: int, *, agent_id: str | None = None) -> SurfaceStep:
        """执行"切换到 viewpoint_id 并观测"这一个动作。

        2026-09-27新增可选 ``agent_id``：传入时校验该视角确实属于这个智能体
        （``task_spec.candidates[viewpoint_id].agent_id == agent_id``），不匹配
        则 ``raise ValueError``——这是"构件只能由声明的accessible_agents观察"
        这条物理约束在动作执行侧的强制点（生成任务时的强制点见
        ``ComponentSurfaceSpec.accessible_agents`` 如何决定candidates的生成，
        见``build_public_task``）。不传（默认None）时不做这层校验，保持与
        2026-09-27之前完全一致的调用方式。
        """
        if not self._active:
            raise RuntimeError("reset before stepping; ended episodes cannot continue")
        if not isinstance(viewpoint_id, int) or not 0 <= viewpoint_id < len(self.task_spec.candidates):
            raise ValueError("viewpoint is not in the public candidate set")
        candidate = self.task_spec.candidates[viewpoint_id]
        if agent_id is not None and candidate.agent_id != agent_id:
            raise ValueError(
                f"viewpoint_id={viewpoint_id} belongs to agent_id={candidate.agent_id!r}, "
                f"not {agent_id!r} — this component is not accessible to that agent"
            )
        agent_id = candidate.agent_id
        previous = self.task_spec.candidates[self._current_viewpoints[agent_id]].pose
        requested = candidate.pose
        distance = math.dist(previous.position, requested.position)
        cost = (self.cfg.switch_cost_base + self.cfg.switch_cost_per_m * distance
                + self.cfg.acquisition_cost)
        failure_probability = self.cfg.switch_failure_probability
        if agent_id == "spatial":
            cost *= self.cfg.spatial_cost_multiplier
            failure_probability = min(1.0, failure_probability + self.cfg.spatial_failure_increment)
        failed = self._motion_rng[agent_id].random() < failure_probability
        self._step_index += 1
        self._cumulative_cost += cost
        if not failed:
            self._current_viewpoints[agent_id] = viewpoint_id
        result = self._acquire(agent_id=agent_id, requested=viewpoint_id, cost=cost, failed=failed)
        self._active = not result.truncated
        return result

    def _measure_point(self, pose: SensorPose, component: ComponentSurfaceSpec,
                        u: float, v: float, *, agent_id: str | None = None) -> tuple[str, float | None]:
        """Synthetic current-view ray result, analogous to a depth validity mask.

        It is valid for the simulator to use hidden geometry to emit an actual
        current sensor measurement. No hidden geometry or future mask is exposed.

        2026-09-27泛化：入射角公式改写为通用形式
        ``incidence = max(0, dot(pose.position - point, normal) / distance)``，
        对vertical分支代入normal=(0,-1,0)可精确还原此前的特化公式
        ``max(0, -pose.position[1]/distance)``（见模块docstring推导）。
        """
        if agent_id is not None and agent_id not in component.accessible_agents:
            return "unknown", None
        point = _world_position(component, u, v)
        delta = tuple(point[i] - pose.position[i] for i in range(3))
        distance = math.sqrt(sum(x * x for x in delta))
        if distance == 0 or distance > self.cfg.max_range:
            return "out_of_view", None
        normal = _NORMALS[component.orientation]
        # 相机必须在表面法向的外侧（vertical: y<0一侧；horizontal_down: z>0一侧），
        # 否则视为看不到（等价于此前"pose.position[1] >= 0"的检查，泛化到两种朝向）。
        camera_side = sum((pose.position[i] - point[i]) * normal[i] for i in range(3))
        if camera_side <= 0:
            return "out_of_view", None
        alignment = sum(delta[i] * pose.forward[i] for i in range(3)) / distance
        fov_boundary = math.cos(math.radians(self.cfg.fov_deg / 2))
        if alignment < fov_boundary and not math.isclose(alignment, fov_boundary, rel_tol=0, abs_tol=1e-12):
            return "out_of_view", None
        for obstacle in self._occluders:
            if obstacle.surface_id != component.surface_id:
                continue  # 遮挡物只挡同一构件表面的视线，不同构件互不影响
            ratio = (obstacle.depth_y - pose.position[1]) / delta[1]
            if not 0 < ratio < 1:
                continue
            x = pose.position[0] + ratio * delta[0]
            z = pose.position[2] + ratio * delta[2]
            local_u = x - component.world_offset_x
            if obstacle.u_min <= local_u <= obstacle.u_max and obstacle.v_min <= z <= obstacle.v_max:
                return "occluded", None
        incidence = max(0.0, camera_side / distance)
        quality = self.cfg.quality_scale * (1 - (distance / self.cfg.max_range) ** 2) * incidence
        if agent_id == "spatial":
            quality *= self.cfg.spatial_quality_penalty
        return "observed", max(0.0, min(1.0, quality))

    def _noisy_detection(self, u: float, v: float, category: str | None, quality: float,
                          surface_id: str, *, agent_id: str) -> SurfaceDetection:
        noise = self.cfg.position_std
        rng = self._sensor_rng[agent_id]
        return SurfaceDetection(
            u + rng.gauss(0, noise), v + rng.gauss(0, noise),
            category, self.cfg.reported_confidence if category is not None else None,
            quality, (noise, noise), surface_id=surface_id,
        )

    def _acquire(self, *, agent_id: str, requested: int | None, cost: float, failed: bool) -> SurfaceStep:
        viewpoint_id = self._current_viewpoints[agent_id]
        pose = self.task_spec.candidates[viewpoint_id].pose
        rng = self._sensor_rng[agent_id]
        regions = []
        visible_samples = []  # (SurfacePoint, quality, ComponentSurfaceSpec) — 保留构件归属，
        # 供下面误检分支挑选同构件的类别，不能借用其它构件的类别域。
        for region in self.task_spec.regions:
            component = self._components_by_surface[region.surface_id]
            measurements = []
            for point in region.samples:
                state, quality = self._measure_point(pose, component, point.u, point.v, agent_id=agent_id)
                measurements.append(SampleObservation(point.sample_id, state, quality))
                if state == "observed" and quality >= self.cfg.classify_quality_floor:
                    visible_samples.append((point, quality, component))
            basis = ("current_pose_synthetic_depth_rays_and_quality" if agent_id in component.accessible_agents
                     else "not_acquired_by_this_agent_access_constraint")
            regions.append(RegionObservation(region.region_id, tuple(measurements), basis))
        detections = []
        for defect in self._defects:
            component = self._components_by_surface[defect.surface_id]
            state, quality = self._measure_point(pose, component, defect.u, defect.v, agent_id=agent_id)
            if state != "observed" or rng.random() >= self.cfg.recall_scale * quality:
                continue
            category = defect.category if quality >= self.cfg.classify_quality_floor else None
            if (category is not None and len(component.target_categories) > 1
                    and rng.random() < self.cfg.confusion_probability):
                category = next(c for c in component.target_categories if c != category)
            detections.append(self._noisy_detection(defect.u, defect.v, category, quality, defect.surface_id,
                                                    agent_id=agent_id))
        if (visible_samples and rng.random() < self.cfg.false_positive_probability):
            point, quality, component = rng.choice(visible_samples)
            detections.append(self._noisy_detection(point.u, point.v,
                              rng.choice(component.target_categories), quality,
                              component.surface_id, agent_id=agent_id))
        # A detection's list position must not silently act as a persistent truth ID.
        rng.shuffle(detections)
        return SurfaceStep(
            episode_id=self._episode_id, task_id=self.task_spec.task_id, step_index=self._step_index,
            requested_viewpoint_id=requested, viewpoint_id=viewpoint_id,
            sensor_pose=pose, detections=tuple(detections), regions=tuple(regions), cost=cost,
            cumulative_cost=self._cumulative_cost, action_failed=failed,
            remaining_actions=max(0, self.cfg.max_actions - self._step_index),
            truncated=self._step_index >= self.cfg.max_actions,
            agent_id=agent_id,
        )

    def oracle(self) -> dict:
        """Evaluation-only copy, never pass it to the policy or M2 adapter."""
        if not hasattr(self, "_episode_id"):
            raise RuntimeError("reset before reading evaluation truth")
        return {
            "seed": self._seed,
            "defects": [asdict(d) for d in self._defects],
            "occluders": [asdict(o) for o in self._occluders],
            "note": "evaluation only; synthetic point defects, not real bridge damage",
        }
