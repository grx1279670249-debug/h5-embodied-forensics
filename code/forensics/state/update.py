"""M3 Persistent World State 更新器：把 M2 观测事件累积成证据状态。

护栏（由测试锁定）：
- 不 import ``forensics.sim``，不读取评估真值；只消费 ``TaskSpec``/``ObservationEvent``。
- 复用 ``evidence.replay.validate_for_task`` 做任务一致性校验，而不是另写一份——
  M2 的验收标准是"H5后续所有模块只依赖这一份接口"。
- 拒绝把真实观测写入 ``is_hypothetical=True`` 的推演分支（框架§3 H6：
  "实际执行所得观测才写入证据事实"）。

**关联阈值形式**：``threshold = k·σ_combined + floor``。令 ``association_k_sigma=0``
即退化为裸常数阈值（只剩 floor），因此"自适应 k·σ"与"裸常数"两种方案由同一套
代码支持，M3-b 标定时可直接比较，不需要改实现。**当前 k 与 floor 均未标定。**
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from forensics.evidence.replay import validate_for_task
from forensics.evidence.schema import (
    EvidenceUnit, ObservationEvent, TaskSpec, _region_component_id,
)
from forensics.evidence.structural_prior import (
    StructuralPriorTable, region_attention_weights, region_check_requirement_scales,
)
from forensics.evidence.schema import component_region_map_for_task
from forensics.state.config import StateConfig
from forensics.state.schema import (
    ConflictRecord, PersistentWorldState, RegionEvidence, SampleState, TargetHypothesis,
    UpdateRecord,
)

ASSOCIATION_MODE = "mutual_nearest_neighbour"
"""互为最近邻：A 的最近邻是 B 且 B 的最近邻是 A 才配对。

选它而不是贪心最近邻，是因为**贪心的结果依赖检测在列表里的顺序**——同一份
证据换个遍历次序就可能得到不同的关联，那样标定出来的阈值没有意义。互为最近邻
是对称的。本机器无 scipy，全局最优匹配需自行实现，当前规模下不划算。
"""


def _sigma(std: tuple[float, ...] | None) -> float:
    """把各轴位置标准差压成一个标量。无误差信息时返回 0（阈值由 floor 兜底）。"""
    if not std:
        return 0.0
    return sum(std) / len(std)


def _distance(ax: float, ay: float, az: float | None, bx: float, by: float, bz: float | None) -> float:
    d2 = (ax - bx) ** 2 + (ay - by) ** 2
    if az is not None and bz is not None:
        d2 += (az - bz) ** 2
    return math.sqrt(d2)


class PersistentWorldStateUpdater:
    """按观测事件顺序更新证据状态。一个实例对应一个任务。"""

    def __init__(self, task: TaskSpec, config: StateConfig | None = None,
                 prior: StructuralPriorTable | None = None) -> None:
        self.task = task
        self.config = config or StateConfig()
        self.prior = prior
        self._frame_regions: dict[str, list[str]] = {}
        for region in task.regions:
            self._frame_regions.setdefault(region.coordinate_frame, []).append(region.region_id)
        self._sample_xy = {
            p.sample_id: (p.u, p.v)
            for region in task.regions for p in region.samples
        }
        self._sample_region = {
            p.sample_id: region.region_id
            for region in task.regions for p in region.samples
        }

    # ------------------------------------------------------------------ 初始化
    def initial_state(self, episode_id: str | None = None) -> PersistentWorldState:
        regions: dict[str, RegionEvidence] = {}
        for region in self.task.regions:
            regions[region.region_id] = RegionEvidence(
                region_id=region.region_id,
                component_id=_region_component_id(self.task, region),
                required=region.required,
                samples={p.sample_id: SampleState(sample_id=p.sample_id) for p in region.samples},
                quality_threshold=self.task.quality_threshold,
                config=self.config,
            )
        state = PersistentWorldState(
            task_id=self.task.task_id,
            config=self.config,
            regions=regions,
            episode_id=episode_id,
            remaining_actions=self.task.max_actions,
        )
        self._inject_prior(state)
        return state

    def _inject_prior(self, state: PersistentWorldState) -> None:
        """注入结构先验（通道一/二）。``enable_prior=False`` 时整体跳过。

        缺先验的区域保持 ``None`` 而不是填 0.0——0.0 会被读成"先验认为这里
        没损伤"，与"这里没有先验"是完全不同的两件事。
        """
        if not self.config.enable_prior or self.prior is None:
            return
        mapping = component_region_map_for_task(self.task)
        attention = region_attention_weights(self.prior, mapping)
        scales = region_check_requirement_scales(self.prior, mapping)
        for region_id, region in state.regions.items():
            region.prior_attention = attention.get(region_id)
            region.prior_check_scale = scales.get(region_id)

    # ------------------------------------------------------------------ 主更新
    def apply(self, state: PersistentWorldState, event: ObservationEvent) -> UpdateRecord:
        if state.is_hypothetical:
            raise ValueError(
                "refusing to write a real observation into a hypothetical branch; "
                "predicted updates belong to the M6 World Model path"
            )
        if state.task_id != event.task_id:
            raise ValueError("observation belongs to a different task")
        if event.observation_id in state.consumed_observations:
            raise ValueError(f"observation already consumed: {event.observation_id}")
        validate_for_task(self.task, event)

        reasons: list[str] = []
        state.step_index = event.step_index
        state.remaining_actions = event.remaining_actions
        state.truncated = event.truncated
        state.action_failures += int(event.action_failed)
        state.cumulative_cost += event.action_cost
        if event.action_failed:
            reasons.append("action_failed")
        if event.acquisition_status == "not_acquired":
            reasons.append("not_acquired")

        state.visits.setdefault(f"{event.agent_id}:{event.viewpoint_id}", []).append(
            event.step_index)
        state.last_agent_id = event.agent_id
        if event.sensor_pose is not None:
            state.last_pose_by_agent[event.agent_id] = tuple(event.sensor_pose.position)

        self._update_regions(state, event)
        attributed = self._attribute_detections(state, event)
        admitted, rejected = self._update_targets(state, event, reasons)
        self._detect_presence_conflicts(state, event, attributed, reasons)

        record = UpdateRecord(
            observation_id=event.observation_id,
            step_index=event.step_index,
            evidence_schema_version=event.schema_version,
            admitted_detections=admitted,
            rejected_detections=rejected,
            reasons=tuple(reasons),
            wall_time=datetime.now(timezone.utc).isoformat(),
        )
        state.consumed_observations.append(event.observation_id)
        state.update_log.append(record)
        return record

    def apply_all(self, state: PersistentWorldState, events) -> None:
        for event in events:
            self.apply(state, event)

    # ------------------------------------------------------------------ 区域
    def _update_regions(self, state: PersistentWorldState, event: ObservationEvent) -> None:
        monotone = self.config.monotone_within_episode
        for region_obs in event.regions:
            region = state.regions[region_obs.region_id]
            for sample_obs in region_obs.samples:
                region.samples[sample_obs.sample_id].absorb(
                    status=sample_obs.status,
                    quality=sample_obs.quality_proxy,
                    agent_id=event.agent_id,
                    viewpoint_id=event.viewpoint_id,
                    observation_id=event.observation_id,
                    monotone=monotone,
                )

    def _attribute_detections(self, state: PersistentWorldState,
                              event: ObservationEvent) -> set[str]:
        """把检测归属到采样点邻域，用于判定"合格无检出"。

        用的是 ``sample_attribution_radius``，**与关联阈值是两个独立参数**。
        混用会让阴性证据统计随关联阈值漂移，M5 的覆盖/先验消融就无法解释。
        """
        touched: set[str] = set()
        radius = self.config.sample_attribution_radius
        for det in event.detections:
            for region_id in self._frame_regions.get(det.coordinate_frame, ()):
                region = state.regions[region_id]
                for sid, sample in region.samples.items():
                    u, v = self._sample_xy[sid]
                    if math.hypot(det.x_est - u, det.y_est - v) <= radius:
                        sample.detection_observation_ids.append(det.observation_id)
                        touched.add(sid)
        return touched

    def _detect_presence_conflicts(self, state: PersistentWorldState, event: ObservationEvent,
                                   attributed: set[str], reasons: list[str]) -> None:
        """检出"本次合格覆盖但无检出，而此前该处有过检出"的矛盾。

        这是信息量最大的一种冲突，也正是 M2 坚持"零检测也保留事件 + 采样点四态"
        换来的东西——没有这两个设计，这种矛盾根本观察不到。
        """
        if not self.config.enable_conflict or event.acquisition_status != "captured":
            return
        for region_obs in event.regions:
            region = state.regions[region_obs.region_id]
            for sample_obs in region_obs.samples:
                sid = sample_obs.sample_id
                if sid in attributed or sample_obs.status != "observed":
                    continue
                sample = region.samples[sid]
                if not region._qualified(sample):
                    continue
                prior_hits = [o for o in sample.detection_observation_ids
                              if not o.startswith(event.observation_id)]
                if not prior_hits:
                    continue
                target = self._nearest_target_to_sample(state, sid)
                conflict = ConflictRecord(
                    conflict_type="presence_disagreement",
                    observation_ids=(event.observation_id, *prior_hits),
                    note=f"sample {sid} qualified-empty now but had detections before",
                    step_index=event.step_index,
                )
                reasons.append("presence_disagreement")
                if target is not None:
                    target.conflicts.append(conflict)
                    target.status = "disputed"

    def _nearest_target_to_sample(self, state: PersistentWorldState,
                                  sample_id: str) -> TargetHypothesis | None:
        u, v = self._sample_xy[sample_id]
        best, best_d = None, float("inf")
        for t in state.targets:
            d = math.hypot(t.x_est - u, t.y_est - v)
            if d < best_d:
                best, best_d = t, d
        return best if best_d <= self.config.sample_attribution_radius else None

    # ------------------------------------------------------------------ 目标
    def _threshold(self, det: EvidenceUnit, target: TargetHypothesis) -> float:
        combined = math.sqrt(_sigma(det.position_std) ** 2 + _sigma(target.position_std) ** 2)
        return self.config.association_k_sigma * combined + self.config.association_floor

    def _update_targets(self, state: PersistentWorldState, event: ObservationEvent,
                        reasons: list[str]) -> tuple[int, int]:
        dets = list(event.detections)
        if not dets:
            return 0, 0

        pool = [t for t in state.targets if t.coordinate_frame in
                {d.coordinate_frame for d in dets}]

        # 每条检测的候选假设（阈值内），按距离排序
        cands: dict[str, list[tuple[float, TargetHypothesis]]] = {}
        for det in dets:
            near = []
            for t in pool:
                if t.coordinate_frame != det.coordinate_frame:
                    continue
                d = _distance(det.x_est, det.y_est, det.z_est, t.x_est, t.y_est, t.z_est)
                if d <= self._threshold(det, t):
                    near.append((d, t))
            near.sort(key=lambda p: p[0])
            cands[det.observation_id] = near

        # 互为最近邻：检测 d 的首选是 t，且 t 在本次事件中的首选也是 d
        best_for_target: dict[int, tuple[float, str]] = {}
        for det in dets:
            near = cands[det.observation_id]
            if not near:
                continue
            d, t = near[0]
            key = id(t)
            if key not in best_for_target or d < best_for_target[key][0]:
                best_for_target[key] = (d, det.observation_id)

        admitted = 0
        for det in dets:
            near = cands[det.observation_id]
            matched = None
            if near:
                d, t = near[0]
                if best_for_target.get(id(t), (None, None))[1] == det.observation_id:
                    matched = t
                if len(near) > 1 and self.config.enable_conflict:
                    t.conflicts.append(ConflictRecord(
                        conflict_type="merge_ambiguity",
                        observation_ids=(det.observation_id,),
                        note=f"{len(near)} hypotheses within the association threshold",
                        step_index=event.step_index,
                    ))
                    reasons.append("merge_ambiguity")
            if matched is None:
                self._new_target(state, event, det, reasons)
            else:
                self._merge_into(matched, event, det, reasons)
            admitted += 1
        return admitted, 0

    def _view_key(self, event: ObservationEvent) -> tuple[str, int]:
        """跨视角身份。``enable_cross_view=False`` 时用 step 代替视角编号，
        使"同视角重复观测"与"不同视角观测"无法区分——证据计数退化为检测条数，
        正是朴素历史投票基线的行为。"""
        if self.config.enable_cross_view:
            return (event.agent_id, event.viewpoint_id)
        return (event.agent_id, event.step_index)

    def _new_target(self, state: PersistentWorldState, event: ObservationEvent,
                    det: EvidenceUnit, reasons: list[str]) -> None:
        t = TargetHypothesis(
            hypothesis_id=f"h{len(state.targets):04d}",
            coordinate_frame=det.coordinate_frame,
            x_est=det.x_est, y_est=det.y_est, z_est=det.z_est,
            position_std=det.position_std,
            category_votes={det.category: float(det.confidence or 1.0)},
            supporting_observations=[det.observation_id],
            distinct_viewpoints={self._view_key(event)},
            sources={(event.agent_id, event.detector_id)},
            best_quality=det.quality_proxy,
            first_seen_step=event.step_index,
            last_seen_step=event.step_index,
        )
        state.targets.append(t)
        reasons.append("new_hypothesis")

    def _merge_into(self, t: TargetHypothesis, event: ObservationEvent,
                    det: EvidenceUnit, reasons: list[str]) -> None:
        sd, st = _sigma(det.position_std), _sigma(t.position_std)
        if sd > 0 and st > 0:                       # 逆方差加权
            wd, wt = 1.0 / sd ** 2, 1.0 / st ** 2
            total = wd + wt
            t.x_est = (t.x_est * wt + det.x_est * wd) / total
            t.y_est = (t.y_est * wt + det.y_est * wd) / total
            if t.z_est is not None and det.z_est is not None:
                t.z_est = (t.z_est * wt + det.z_est * wd) / total
            fused = math.sqrt(1.0 / total)
            t.position_std = tuple(fused for _ in (t.position_std or (0.0, 0.0)))
        else:                                       # 无误差信息时退化为等权平均
            n = t.observation_count
            t.x_est = (t.x_est * n + det.x_est) / (n + 1)
            t.y_est = (t.y_est * n + det.y_est) / (n + 1)

        if self.config.enable_conflict:
            prev = t.category
            t.category_votes[det.category] = t.category_votes.get(det.category, 0.0) + float(
                det.confidence or 1.0)
            if prev is not None and det.category is not None and prev != det.category:
                t.conflicts.append(ConflictRecord(
                    conflict_type="category_disagreement",
                    observation_ids=(det.observation_id,),
                    note=f"previously {prev}, now {det.category}",
                    step_index=event.step_index,
                ))
                t.status = "disputed"
                reasons.append("category_disagreement")
        else:
            t.category_votes = {det.category: 1.0}   # 关掉冲突维度：直接取最近一次

        t.supporting_observations.append(det.observation_id)
        t.distinct_viewpoints.add(self._view_key(event))
        t.sources.add((event.agent_id, event.detector_id))
        if det.quality_proxy is not None and (t.best_quality is None
                                              or det.quality_proxy > t.best_quality):
            t.best_quality = det.quality_proxy
        t.last_seen_step = event.step_index
        if t.status == "candidate" and t.distinct_view_count >= 2:
            # 跨视角确证：被两个不同视角看到过才升级。**阈值未标定**，
            # 真正的确认规则属于 M4，这里只是状态层的一个可消融标记。
            t.status = "confirmed"
        reasons.append("merged_into_existing")
