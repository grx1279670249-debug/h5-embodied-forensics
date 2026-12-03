"""M3-a Persistent World State 测试。

锁定的是**状态累积的契约**，不是任何标定过的阈值或 H5 效果结论。关联阈值
（``association_k_sigma``/``association_floor``）与采样归属半径当前都是未标定
占位，正反例标定与 split/merge 权衡曲线属于 M3-b，本文件不作任何精度主张。
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from forensics.evidence.bridge_adapter import surface_step_to_observation
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, PlaneOccluder, SurfaceDefect,
)
from forensics.state import (
    ABLATION_SWITCHES, FeatureSpec, PersistentWorldStateUpdater, StateConfig,
    TargetHypothesis, feature_dict, feature_vector,
)

_DETERMINISTIC = dict(recall_scale=1.0, confusion_probability=0.0,
                      false_positive_probability=0.0, switch_failure_probability=0.0)


def _env(*, defects=(), occluders=(), max_actions=3, **overrides):
    merged = dict(_DETERMINISTIC)
    merged.update(overrides)
    return BridgeSurfaceEnv(BridgeSurfaceConfig(max_actions=max_actions, **merged),
                            defects=defects, occluders=occluders)


def _run(env, viewpoints, config=None, episode_id="ep"):
    """跑一个回合并把观测喂进状态，返回 (updater, state)。"""
    up = PersistentWorldStateUpdater(env.task_spec, config or StateConfig())
    state = up.initial_state(episode_id=episode_id)
    up.apply(state, surface_step_to_observation(env.reset(seed=0, episode_id=episode_id)))
    for vp in viewpoints:
        up.apply(state, surface_step_to_observation(env.step(vp)))
    return up, state


# ---------------------------------------------------------------------------
# 护栏
# ---------------------------------------------------------------------------

def _state_modules():
    return sorted((pathlib.Path(__file__).resolve().parent.parent / "state").glob("*.py"))


def _imported_modules(path: pathlib.Path) -> set[str]:
    """用 AST 取真实 import，而不是搜源码文本。

    文本搜索会把文档里"本包不得 import forensics.sim"这句说明本身当成违规，
    那样测的是措辞不是行为。AST 只看实际的 import 语句。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _code_identifiers(path: pathlib.Path) -> set[str]:
    """代码中实际出现的名字与属性名（不含字符串、注释、文档字符串）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


def test_state_package_does_not_import_simulation():
    """``forensics.state`` 不得 import ``forensics.sim``——与 replay.py 同一条边界。

    这不是"证明绝不可能泄漏"（Python 拦不住调用方乱来），而是锁定本包自身的
    依赖方向，作为回归测试。
    """
    for path in _state_modules():
        offenders = {m for m in _imported_modules(path) if m.startswith("forensics.sim")}
        assert not offenders, f"{path.name} 不应依赖仿真模块：{offenders}"


def test_state_package_never_touches_evaluation_truth():
    """状态层代码中不得出现真值访问入口（文档里提到名字是允许的）。"""
    for path in _state_modules():
        used = _code_identifiers(path)
        for banned in ("oracle", "eval_truth", "instance_id"):
            assert banned not in used, f"{path.name} 代码中访问了真值标识 {banned}"


def test_refuses_real_observation_into_hypothetical_branch():
    """框架§3 H6："实际执行所得观测才写入证据事实"。"""
    env = _env(defects=(SurfaceDefect("t0", 0.3, 0.3, "crack"),))
    up, state = _run(env, [])
    branch = state.fork_hypothetical()
    assert branch.is_hypothetical
    with pytest.raises(ValueError, match="hypothetical"):
        up.apply(branch, surface_step_to_observation(env.step(1)))


def test_duplicate_observation_is_refused():
    env = _env(defects=())
    up = PersistentWorldStateUpdater(env.task_spec)
    state = up.initial_state()
    event = surface_step_to_observation(env.reset(seed=0))
    up.apply(state, event)
    with pytest.raises(ValueError, match="already consumed"):
        up.apply(state, event)


# ---------------------------------------------------------------------------
# 三态：第5章立论的地基
# ---------------------------------------------------------------------------

def test_qualified_empty_is_not_the_same_as_unobserved():
    """"看清了没东西"与"什么都没看到"必须分开——两者检测数都是 0。"""
    clear = _env(defects=())
    _, s_clear = _run(clear, [], episode_id="clear")

    blocked = _env(defects=(), occluders=(PlaneOccluder(0.0, 1.2, 0.0, 1.2),))
    _, s_blocked = _run(blocked, [], episode_id="blocked")

    c_clear, c_blocked = s_clear.counts_by_state(), s_blocked.counts_by_state()
    assert c_clear["qualified_empty"] > 0, "合格视角应产生阴性证据"
    assert c_blocked["qualified_empty"] == 0, "全遮挡不得产生任何阴性证据"
    assert c_blocked["unobserved"] + c_blocked["indeterminate"] > 0
    assert s_clear.coverage_profile()["mean"] > s_blocked.coverage_profile()["mean"]


def test_residual_gap_counts_indeterminate_as_debt_not_evidence():
    """不可判定计入剩余缺口，不能被当成"查过了"。"""
    env = _env(defects=(), occluders=(PlaneOccluder(0.0, 1.2, 0.0, 1.2),))
    _, state = _run(env, [])
    for region in state.regions.values():
        assert region.residual_gap, "遮挡区域必须留有缺口"
        assert region.qualified_empty_samples == ()


def test_coverage_profile_keeps_min_not_only_mean():
    """框架§2"单一加权平均不能掩盖局部缺口"——min 必须存在且可被读出。"""
    env = _env(defects=())
    _, state = _run(env, [])
    profile = state.coverage_profile()
    assert set(profile) == {"min", "mean", "max"}
    assert profile["min"] <= profile["mean"] <= profile["max"]


# ---------------------------------------------------------------------------
# 跨视角依赖：H5 相对朴素历史投票的核心差异
# ---------------------------------------------------------------------------

def test_repeat_same_viewpoint_does_not_inflate_distinct_views():
    """同一视角看多次仍只算一份独立证据。"""
    env = _env(defects=(SurfaceDefect("t0", 0.3, 0.3, "crack"),), max_actions=3)
    _, state = _run(env, [0, 0])
    assert state.targets, "应至少形成一个目标假设"
    target = state.targets[0]
    assert target.observation_count >= 2, "证据条数应随重复观测增加"
    assert target.distinct_view_count == 1, "但独立视角数不应增加"


def test_disabling_cross_view_degrades_to_counting_detections():
    """``enable_cross_view=False`` 时，重复观测被当成独立证据（朴素基线行为）。"""
    env = _env(defects=(SurfaceDefect("t0", 0.3, 0.3, "crack"),), max_actions=3)
    _, state = _run(env, [0, 0], config=StateConfig(enable_cross_view=False))
    target = state.targets[0]
    assert target.distinct_view_count == target.observation_count


# ---------------------------------------------------------------------------
# 消融开关：M5 归因的前提
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("switch", ABLATION_SWITCHES)
def test_each_ablation_switch_can_be_disabled_and_still_run(switch):
    """每一维单独关掉后，完整回合仍可跑通——这是"可归因"的前提条件。

    如果某个开关一关系统就崩，M5 就做不出该维度的消融组。
    """
    env = _env(defects=(SurfaceDefect("t0", 0.3, 0.3, "crack"),), max_actions=3)
    config = StateConfig(**{switch: False})
    _, state = _run(env, [1, 0], config=config)
    assert state.summary()["config"][switch] is False
    assert len(state.consumed_observations) == 3
    state.counts_by_state()
    state.coverage_profile()


def test_disabling_quality_treats_any_observation_as_qualified():
    _, strict = _run(_env(defects=()), [], config=StateConfig(enable_quality=True))
    _, loose = _run(_env(defects=()), [], config=StateConfig(enable_quality=False))
    assert (loose.counts_by_state()["qualified_total"]
            >= strict.counts_by_state()["qualified_total"])


# ---------------------------------------------------------------------------
# World Model 钩子
# ---------------------------------------------------------------------------

def test_feature_vector_has_fixed_length_across_different_layouts():
    """不同布局（区域数不同）必须给出等长向量——M6 要在未见布局上泛化。"""
    spec = FeatureSpec()
    lengths = set()
    for defects in ((), (SurfaceDefect("t0", 0.3, 0.3, "crack"),)):
        env = _env(defects=defects)
        up, state = _run(env, [])
        lengths.add(len(feature_vector(state, env.task_spec, ("ground", 0), spec)))
    assert lengths == {spec.length}
    assert spec.length == len(spec.names)


def test_feature_vector_keeps_a_coverage_minimum_channel():
    env = _env(defects=())
    up, state = _run(env, [])
    names = feature_dict(state, env.task_spec, ("ground", 0))
    assert "coverage_min" in names and "frac_unobserved" in names
    assert "prior_available" in names, "缺先验必须由标记位区分，不能只填0"


def test_feature_vector_is_identical_for_identical_observations():
    """同一串观测必须给出同一个向量（与底层真值对象无关）。"""
    vectors = []
    for _ in range(2):
        env = _env(defects=(SurfaceDefect("t0", 0.3, 0.3, "crack"),))
        up, state = _run(env, [1])
        vectors.append(feature_vector(state, env.task_spec, ("ground", 0)))
    assert vectors[0] == vectors[1]


def test_fork_hypothetical_is_a_deep_copy():
    """推演分支上的改动不得回流到主本。"""
    env = _env(defects=(SurfaceDefect("t0", 0.3, 0.3, "crack"),))
    up, state = _run(env, [])
    before = state.counts_by_state()
    branch = state.fork_hypothetical()
    for region in branch.regions.values():
        for sample in region.samples.values():
            sample.status = "observed"
            sample.best_quality = 1.0
    assert state.counts_by_state() == before
    assert branch.counts_by_state()["qualified_empty"] >= before["qualified_empty"]


def test_forking_twice_keeps_branches_independent():
    env = _env(defects=())
    up, state = _run(env, [])
    a, b = state.fork_hypothetical(), state.fork_hypothetical()
    a.targets.append(TargetHypothesis(
        hypothesis_id="x", coordinate_frame="f", x_est=0.0, y_est=0.0))
    assert len(b.targets) == len(state.targets)


# ---------------------------------------------------------------------------
# 审计
# ---------------------------------------------------------------------------

def test_update_log_records_provenance_for_every_observation():
    """框架§4.1："每次更新保留观测编号、证据版本、准入理由和时间"。"""
    env = _env(defects=(SurfaceDefect("t0", 0.3, 0.3, "crack"),), max_actions=3)
    up, state = _run(env, [1, 0])
    assert len(state.update_log) == len(state.consumed_observations) == 3
    for record in state.update_log:
        assert record.observation_id and record.wall_time
        assert record.evidence_schema_version.startswith("m2.")


def test_summary_refuses_to_assess_completion():
    """状态层不越权做完成判断——那是 M4 的职责。"""
    env = _env(defects=())
    up, state = _run(env, [])
    summary = state.summary()
    assert summary["task_completion_assessed"] is False
    assert summary["schema_version"] == "pws.v1"
