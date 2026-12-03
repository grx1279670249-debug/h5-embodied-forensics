"""M3 Persistent World State 的数据结构（``pws.v1``）。

本模块**不得 import ``forensics.sim``**，也不得读取评估真值——与 ``evidence/replay.py``
同一条边界，由测试锁定。它只消费 M2 公开接口（``TaskSpec``/``ObservationEvent``）。

三个语义必须分清（这是第5章立论的地基）：

- **未观察**：从没去看过。是空白，不是证据。
- **不可判定**：去看了，但被遮挡/不在视野/质量不达标。是欠账，不是证据。
- **合格无检出**：看清楚了，确实没东西。**只有这一类才能支撑"这里没问题"。**

把后两者混为一谈，整章的阴性证据论证就不成立。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from forensics.state.config import StateConfig

SCHEMA_VERSION = "pws.v1"

CONFLICT_TYPES = frozenset({
    "category_disagreement",   # 两次观测给出不同类别
    "position_drift",          # 融合位置漂移超出误差预算
    "presence_disagreement",   # 某视角合格覆盖了该处却无检出，另一视角有检出
    "split_ambiguity",         # 距离落在阈值边界，可能把一个目标拆成两个
    "merge_ambiguity",         # 多条检测竞争同一个假设，可能把两个目标并成一个
})

TARGET_STATUSES = frozenset({"candidate", "confirmed", "disputed"})

_STATUS_RANK = {"unknown": 0, "not_acquired": 1, "out_of_view": 2, "occluded": 3, "observed": 4}
"""采样点状态的信息量排序，用于 ``monotone_within_episode`` 下的"只升不降"。

排序理由：``observed`` 最有信息；其余三者都属"没看成"，但"去了且被挡住"
（occluded）比"不在视野"（out_of_view）比"这次没采集"（not_acquired）比
"从没试过"（unknown）更具体。**这是一条约定，不是物理事实**，改动它会改变
不可判定样本的构成，必须在实验记录里说明。
"""


@dataclass
class ConflictRecord:
    """一条未解决或已解决的证据冲突。

    冲突被显式记录而不是默默取最后一次，是 H5 相对朴素基线的差异之一；
    ``enable_conflict=False`` 时整个记录过程停用，用于隔离这一维的贡献。
    """

    conflict_type: str
    observation_ids: tuple[str, ...]
    note: str
    step_index: int
    resolved: bool = False

    def __post_init__(self) -> None:
        if self.conflict_type not in CONFLICT_TYPES:
            raise ValueError(f"unknown conflict type: {self.conflict_type}")
        if not self.observation_ids:
            raise ValueError("a conflict must cite the observations it arose from")


@dataclass
class TargetHypothesis:
    """一个目标**假设**——注意是假设，不是确认的目标。

    ``hypothesis_id`` 是状态内部编号，与隐藏真值的 ``instance_id`` 无关，也
    不保证一一对应。把它当成真值 ID 使用会让重计/合并统计失去意义。
    """

    hypothesis_id: str
    coordinate_frame: str
    x_est: float
    y_est: float
    z_est: float | None = None
    position_std: tuple[float, ...] | None = None

    category_votes: dict[str | None, float] = field(default_factory=dict)
    supporting_observations: list[str] = field(default_factory=list)
    distinct_viewpoints: set[tuple[str, int]] = field(default_factory=set)
    sources: set[tuple[str, str]] = field(default_factory=set)
    conflicts: list[ConflictRecord] = field(default_factory=list)

    best_quality: float | None = None
    first_seen_step: int = 0
    last_seen_step: int = 0
    status: str = "candidate"

    def __post_init__(self) -> None:
        if self.status not in TARGET_STATUSES:
            raise ValueError(f"unknown target status: {self.status}")

    @property
    def category(self) -> str | None:
        """得票最高的类别。票数相同时返回 None —— 无依据的平局不编造结论。"""
        if not self.category_votes:
            return None
        top = max(self.category_votes.values())
        winners = [k for k, v in self.category_votes.items() if math.isclose(v, top)]
        return winners[0] if len(winners) == 1 else None

    @property
    def observation_count(self) -> int:
        """支持它的证据条数（含同一视角的重复观测）。"""
        return len(self.supporting_observations)

    @property
    def distinct_view_count(self) -> int:
        """**从几个不同的 (智能体, 视角) 看到过它。**

        这是本类最重要的量。同一视角看 10 次仍然只是 1 份独立证据；10 个视角
        各看 1 次才是 10 份。朴素历史投票基线只会数 ``observation_count``，
        分不出这两种情况——这正是 H5 要证明有价值的地方。
        """
        return len(self.distinct_viewpoints)

    @property
    def unresolved_conflicts(self) -> int:
        return sum(1 for c in self.conflicts if not c.resolved)


@dataclass
class SampleState:
    """单个采样点的累积状态。"""

    sample_id: str
    status: str = "unknown"
    best_quality: float | None = None
    observed_by: set[tuple[str, int]] = field(default_factory=set)
    observation_ids: list[str] = field(default_factory=list)
    detection_observation_ids: list[str] = field(default_factory=list)
    """归属到本采样点邻域的检测证据编号（半径见 ``sample_attribution_radius``）。
    非空即表示"这里看到过东西"，因此本采样点不能计入合格无检出。"""

    def absorb(self, status: str, quality: float | None, agent_id: str, viewpoint_id: int,
               observation_id: str, monotone: bool) -> None:
        """并入一次新观测。``monotone=True`` 时只升不降。"""
        if status not in _STATUS_RANK:
            raise ValueError(f"unknown sample status: {status}")
        self.observation_ids.append(observation_id)
        if status == "observed":
            self.observed_by.add((agent_id, viewpoint_id))
            if quality is not None and (self.best_quality is None or quality > self.best_quality):
                self.best_quality = quality
        if monotone and _STATUS_RANK[status] < _STATUS_RANK[self.status]:
            return
        self.status = status


@dataclass
class RegionEvidence:
    """一个子区域的累积证据。

    派生量全部按采样点逐个算，**不给整块区域一个平均分**——框架§2 明确
    "单一加权平均不能掩盖局部缺口"。一块区域 90% 看清、10% 完全没看，
    平均分很好看，但没看的那 10% 里可能正好有病害。
    """

    region_id: str
    component_id: str
    required: bool
    samples: dict[str, SampleState]
    quality_threshold: float
    config: StateConfig = field(default_factory=StateConfig)

    prior_attention: float | None = None
    """结构先验的发生概率代理。``None`` = 没有先验，**不是 0.0**（0.0 会被误读成
    "先验认为这里没损伤"）。``enable_prior=False`` 时恒为 None。"""

    prior_check_scale: float | None = None
    """结构先验的预期严重度代理。当前**不是**检查门槛或遗漏损失，见先验契约。"""

    # ---------- 三态 ----------
    def _qualified(self, s: SampleState) -> bool:
        if s.status != "observed":
            return False
        if not self.config.enable_quality:
            return True          # 关掉质量维度：只要看到了就算合格
        return s.best_quality is not None and s.best_quality >= self.quality_threshold

    @property
    def unobserved_samples(self) -> tuple[str, ...]:
        """**未观察**：从没测到过。"""
        return tuple(sid for sid, s in self.samples.items()
                     if s.status in {"unknown", "not_acquired"})

    @property
    def indeterminate_samples(self) -> tuple[str, ...]:
        """**不可判定**：去看了但看不清（遮挡/视野外/质量不达标）。"""
        return tuple(sid for sid, s in self.samples.items()
                     if s.status in {"occluded", "out_of_view"}
                     or (s.status == "observed" and not self._qualified(s)))

    @property
    def qualified_empty_samples(self) -> tuple[str, ...]:
        """**合格无检出**：看清楚了，且邻域没有任何检出。只有这一类是阴性证据。"""
        return tuple(sid for sid, s in self.samples.items()
                     if self._qualified(s) and not s.detection_observation_ids)

    @property
    def qualified_samples(self) -> tuple[str, ...]:
        """看清楚了的采样点（无论有没有检出）。"""
        return tuple(sid for sid, s in self.samples.items() if self._qualified(s))

    @property
    def effective_coverage(self) -> float:
        """合格覆盖率。``enable_coverage=False`` 时退化为"测到过的比例"。"""
        if not self.samples:
            return 0.0
        if not self.config.enable_coverage:
            measured = sum(1 for s in self.samples.values() if s.status != "unknown")
            return measured / len(self.samples)
        return len(self.qualified_samples) / len(self.samples)

    @property
    def residual_gap(self) -> tuple[str, ...]:
        """剩余缺口 = 未观察 + 不可判定。这是"还欠多少"的唯一口径。"""
        return tuple(sorted(set(self.unobserved_samples) | set(self.indeterminate_samples)))

    @property
    def redundant_sources(self) -> int:
        """覆盖过本区域的不同 (智能体, 视角) 数量。``enable_cross_view=False`` 时恒为
        0——该维度停用时不应再有"独立来源"的概念。"""
        if not self.config.enable_cross_view:
            return 0
        views: set[tuple[str, int]] = set()
        for s in self.samples.values():
            views |= s.observed_by
        return len(views)


@dataclass
class UpdateRecord:
    """一次状态更新的审计记录。

    框架§4.1 要求"每次更新保留观测编号、证据版本、准入理由和时间"。这条记录
    就是它的落地——没有它，"证据可追溯"只是文档里的一句话。
    """

    observation_id: str
    step_index: int
    evidence_schema_version: str
    admitted_detections: int
    rejected_detections: int
    reasons: tuple[str, ...]
    wall_time: str


@dataclass
class PersistentWorldState:
    """跨次观测持久化的证据状态。

    ``is_hypothetical`` 区分"确认的事实"与"World Model 推演出来的分支"。
    框架§4.1 要求"内部假设、确认事实和预测分支分开存储"，§3 H6 要求
    "实际执行所得观测才写入证据事实"——这两条由 ``fork_hypothetical()``
    与更新器里的拒绝逻辑共同保证。
    """

    task_id: str
    config: StateConfig
    regions: dict[str, RegionEvidence]
    schema_version: str = SCHEMA_VERSION
    episode_id: str | None = None

    targets: list[TargetHypothesis] = field(default_factory=list)
    consumed_observations: list[str] = field(default_factory=list)
    update_log: list[UpdateRecord] = field(default_factory=list)

    step_index: int = 0
    cumulative_cost: float = 0.0
    remaining_actions: int | None = None
    truncated: bool = False
    action_failures: int = 0

    visits: dict[str, list[int]] = field(default_factory=dict)
    """``"{agent_id}:{viewpoint_id}" -> 访问过的 step 列表``。动作侧特征需要
    "这个视角去过几次、上次什么时候去的"，这是公开可得信息，不涉及几何。"""

    last_pose_by_agent: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    """各智能体最后一次的实际位姿。**按智能体分别保存**——2026-09-28 修复过
    "多智能体共用位姿"的缺陷，不能退回去。"""

    last_agent_id: str | None = None

    is_hypothetical: bool = False
    """True 表示这是 World Model 的推演分支，不是事实。禁止写入真实观测。"""

    # ---------- 聚合派生量 ----------
    @property
    def required_regions(self) -> tuple[RegionEvidence, ...]:
        return tuple(r for r in self.regions.values() if r.required)

    @property
    def declared_sample_count(self) -> int:
        return sum(len(r.samples) for r in self.regions.values())

    def counts_by_state(self) -> dict[str, int]:
        """全局三态计数。任何"够不够"的判断都应该从这里出发，而不是从检测条数。"""
        return {
            "unobserved": sum(len(r.unobserved_samples) for r in self.regions.values()),
            "indeterminate": sum(len(r.indeterminate_samples) for r in self.regions.values()),
            "qualified_empty": sum(len(r.qualified_empty_samples) for r in self.regions.values()),
            "qualified_total": sum(len(r.qualified_samples) for r in self.regions.values()),
        }

    def coverage_profile(self) -> dict[str, float]:
        """区域覆盖率的 min/mean/max。

        **min 必须保留**：只看 mean 会让"有一块区域完全没看"被平均掉，而那
        恰恰是最该去的地方。M6 的特征向量同样必须带 min。
        """
        if not self.regions:
            return {"min": 0.0, "mean": 0.0, "max": 0.0}
        vals = [r.effective_coverage for r in self.regions.values()]
        return {"min": min(vals), "mean": sum(vals) / len(vals), "max": max(vals)}

    def targets_by_status(self) -> dict[str, int]:
        out = {s: 0 for s in sorted(TARGET_STATUSES)}
        for t in self.targets:
            out[t.status] += 1
        return out

    @property
    def unresolved_conflict_count(self) -> int:
        return sum(t.unresolved_conflicts for t in self.targets)

    @property
    def required_regions_with_gap(self) -> int:
        return sum(1 for r in self.required_regions if r.residual_gap)

    def fork_hypothetical(self) -> "PersistentWorldState":
        """复制出一个推演分支（World Model 钩子 2）。

        返回的副本 ``is_hypothetical=True``，更新器会拒绝把真实观测写进去。
        M6 的多步规划在这个副本上链式推演：预测动作 a₁ → 更新副本 → 从副本再
        预测 a₂。**没有这个机制，规划 3 步会把同一块区域的收益重复计算 3 次**
        （每步都以为那块还没看），让 H6 看起来特别有效——而那是假的。
        框架§3 H6："多步预测须具有可传播的状态/信念更新，防止重复计算同一证据收益"。
        """
        import copy

        clone = copy.deepcopy(self)
        clone.is_hypothetical = True
        return clone

    def summary(self) -> dict[str, object]:
        """非结论性摘要。与 ``replay.summarize`` 一样显式标注未作完成判定——
        完成判断是 M4 的职责，状态层不越权。"""
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "is_hypothetical": self.is_hypothetical,
            "step_index": self.step_index,
            "cumulative_cost": self.cumulative_cost,
            "remaining_actions": self.remaining_actions,
            "truncated": self.truncated,
            "action_failures": self.action_failures,
            "observations_consumed": len(self.consumed_observations),
            "declared_samples": self.declared_sample_count,
            "counts_by_state": self.counts_by_state(),
            "coverage": self.coverage_profile(),
            "targets_by_status": self.targets_by_status(),
            "distinct_view_counts": [t.distinct_view_count for t in self.targets],
            "unresolved_conflicts": self.unresolved_conflict_count,
            "required_regions_with_gap": self.required_regions_with_gap,
            "config": self.config.describe(),
            "task_completion_assessed": False,
            "note": "M3 状态层；覆盖与阴性证据不等于完成判定，停止规则见M4",
        }


def iter_samples(regions: Iterable[RegionEvidence]) -> Iterable[SampleState]:
    for region in regions:
        yield from region.samples.values()
