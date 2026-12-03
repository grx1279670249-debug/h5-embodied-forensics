"""World Model 钩子 1：把证据状态导出为**定长**数字向量（``pws_features.v1``）。

M6 的预测器要在**未见布局**上工作，而不同布局的区域数、候选视角数都不一样
（护栏场景 2 个区域，三构件场景可能 7 个）。所以不能把每个区域的特征拼起来，
必须分两段：

- **全局段**：对区域做 min/mean/max 等聚合，长度与区域数无关。
- **动作段**：对**一个**候选 (智能体, 视角) 算它自己的特征。M6 预测的是
  "做动作 a 之后会怎样"，所以样本天然是 (全局状态, 具体动作) 的配对；
  这样学到的是"面对这种缺口 + 这种动作会怎样"，而不是"这个特定房间会怎样"。

**为什么全局段必须带 min**：框架§2"单一加权平均不能掩盖局部缺口"。只喂 mean，
预测器学不到"有一块区域完全没看"，而那恰恰是最该去的地方。

**动作段刻意很薄**：只放公开可得、不需要几何的量（去过几次、隔了多久、
位姿距离）。"这个动作能新覆盖多少采样点"之类**故意不在这里手算**——那正是
M6 World Model 要学的目标量，手算进输入等于把答案喂给它；而且 H5 侧本来就
拿不到可见性/遮挡几何（那在 ``sim`` 里，本包禁止 import）。
"""

from __future__ import annotations

from dataclasses import dataclass

from forensics.evidence.schema import TaskSpec
from forensics.state.schema import PersistentWorldState

FEATURE_SCHEMA_VERSION = "pws_features.v1"

GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    "targets_candidate",
    "targets_confirmed",
    "targets_disputed",
    "distinct_view_mean",
    "distinct_view_max",
    "coverage_min",
    "coverage_mean",
    "coverage_max",
    "frac_unobserved",
    "frac_indeterminate",
    "frac_qualified_empty",
    "unresolved_conflicts",
    "frac_required_regions_with_gap",
    "frac_actions_used",
    "frac_actions_remaining",
    "cumulative_cost",
    "action_failures",
    "truncated",
    "prior_available",
    "prior_attention_max",
    "prior_attention_mean",
)

ACTION_FEATURE_NAMES: tuple[str, ...] = (
    "action_times_visited",
    "action_visited_before",
    "action_steps_since_last_visit",
    "action_pose_known",
    "action_pose_distance",
    "action_same_agent_as_last",
)

FEATURE_NAMES: tuple[str, ...] = GLOBAL_FEATURE_NAMES + ACTION_FEATURE_NAMES


@dataclass(frozen=True)
class FeatureSpec:
    """特征导出的配置。版本号进入实验记录，改了就必须重训 M6 预测器。"""

    version: str = FEATURE_SCHEMA_VERSION
    include_action_block: bool = True

    @property
    def names(self) -> tuple[str, ...]:
        return FEATURE_NAMES if self.include_action_block else GLOBAL_FEATURE_NAMES

    @property
    def length(self) -> int:
        return len(self.names)


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def global_features(state: PersistentWorldState, task: TaskSpec) -> tuple[float, ...]:
    """全局段。长度恒为 ``len(GLOBAL_FEATURE_NAMES)``，与区域数无关。"""
    counts = state.counts_by_state()
    cov = state.coverage_profile()
    declared = state.declared_sample_count
    by_status = state.targets_by_status()
    views = [t.distinct_view_count for t in state.targets]

    priors = [r.prior_attention for r in state.regions.values() if r.prior_attention is not None]
    # 缺先验时填 0 并由 prior_available 标记。不能只填 0 不给标记——
    # 那会让"没有先验"和"先验说这里没损伤"在向量里长得一模一样。
    prior_available = 1.0 if priors else 0.0

    required = len(state.required_regions)
    used = state.step_index

    return (
        float(by_status.get("candidate", 0)),
        float(by_status.get("confirmed", 0)),
        float(by_status.get("disputed", 0)),
        _safe_div(float(sum(views)), float(len(views))),
        float(max(views)) if views else 0.0,
        cov["min"],
        cov["mean"],
        cov["max"],
        _safe_div(float(counts["unobserved"]), float(declared)),
        _safe_div(float(counts["indeterminate"]), float(declared)),
        _safe_div(float(counts["qualified_empty"]), float(declared)),
        float(state.unresolved_conflict_count),
        _safe_div(float(state.required_regions_with_gap), float(required)),
        _safe_div(float(used), float(task.max_actions)),
        _safe_div(float(state.remaining_actions or 0), float(task.max_actions)),
        float(state.cumulative_cost),
        float(state.action_failures),
        float(state.truncated),
        prior_available,
        max(priors) if priors else 0.0,
        _safe_div(float(sum(priors)), float(len(priors))) if priors else 0.0,
    )


def action_features(state: PersistentWorldState, task: TaskSpec,
                    agent_id: str, viewpoint_id: int) -> tuple[float, ...]:
    """动作段：一个候选 (智能体, 视角) 的公开可得特征。"""
    key = f"{agent_id}:{viewpoint_id}"
    visits = state.visits.get(key, [])
    times = float(len(visits))
    visited = 1.0 if visits else 0.0
    # 从没去过时填 1.0（"无限久以前"归一化到上界），并由 visited_before 区分。
    since = _safe_div(float(state.step_index - visits[-1]), float(task.max_actions)) if visits else 1.0

    pose = None
    for cand in task.candidates:
        if cand.agent_id == agent_id and cand.viewpoint_id == viewpoint_id:
            pose = cand.pose
            break
    here = state.last_pose_by_agent.get(agent_id)
    if pose is None or here is None:
        pose_known, distance = 0.0, 0.0
    else:
        pose_known = 1.0
        distance = sum((a - b) ** 2 for a, b in zip(pose.position, here)) ** 0.5

    same_agent = 1.0 if state.last_agent_id == agent_id else 0.0
    return (times, visited, since, pose_known, distance, same_agent)


def feature_vector(state: PersistentWorldState, task: TaskSpec,
                   action: tuple[str, int] | None = None,
                   spec: FeatureSpec | None = None) -> tuple[float, ...]:
    """完整特征向量。``action=None`` 且 spec 要求动作段时，动作段补零。

    补零而不是报错，是为了让"还没选动作"的状态也能被导出（例如做状态可视化
    或给停止器用）；M6 训练时必须显式传入动作，否则整段恒为零、学不到东西。
    """
    spec = spec or FeatureSpec()
    vec = global_features(state, task)
    if not spec.include_action_block:
        return vec
    if action is None:
        return vec + tuple(0.0 for _ in ACTION_FEATURE_NAMES)
    return vec + action_features(state, task, action[0], action[1])


def feature_dict(state: PersistentWorldState, task: TaskSpec,
                 action: tuple[str, int] | None = None,
                 spec: FeatureSpec | None = None) -> dict[str, float]:
    """带名字的版本，供调试与实验记录使用（训练请用 ``feature_vector``）。"""
    spec = spec or FeatureSpec()
    return dict(zip(spec.names, feature_vector(state, task, action, spec)))
