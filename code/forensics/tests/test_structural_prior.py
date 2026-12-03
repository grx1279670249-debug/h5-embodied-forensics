"""结构先验契约与占位生成器测试（2026-09-27新增）。

覆盖三件事：①契约本身的数据校验（概率归一、长度匹配、缺先验返回None）；
②两个用途接口的数值正确性（不声称统计独立）；③生成器五种条件的语义确实
符合各自定义（这是 M5 先验消融实验能用它当前置条件的前提）。

**不在本文件范围内**：先验如何影响 H5 停止决策——那是 M4/M5 的工作。
"""

from __future__ import annotations

import random

import pytest

from forensics.evidence.structural_prior import (
    DAMAGE_STATE_LABELS, ComponentDamageStatePrior, StructuralPriorTable,
    region_attention_weights, region_check_requirement_scales,
)
from forensics.sim.structural_prior_generator import (
    PRIOR_BIAS_MODES, generate_component_prior, generate_prior_table,
    nominal_damage_state_index,
)


def _prior(component_id: str, probs: tuple[float, ...], **kwargs) -> ComponentDamageStatePrior:
    return ComponentDamageStatePrior(component_id=component_id, damage_state_probs=probs, **kwargs)


# ---------------------------------------------------------------------------
# 契约校验
# ---------------------------------------------------------------------------

def test_probabilities_must_sum_to_one():
    with pytest.raises(ValueError):
        _prior("c1", (0.5, 0.2, 0.1, 0.1, 0.05))  # 合计0.95


def test_probabilities_must_be_within_unit_interval():
    with pytest.raises(ValueError):
        _prior("c1", (-0.1, 0.3, 0.3, 0.3, 0.2))


def test_label_and_probability_lengths_must_match():
    with pytest.raises(ValueError):
        _prior("c1", (0.5, 0.5), damage_state_labels=DAMAGE_STATE_LABELS)


def test_component_id_and_source_are_required():
    with pytest.raises(ValueError):
        _prior("", (1.0, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        _prior("c1", (1.0, 0.0, 0.0, 0.0, 0.0), source="")


def test_all_zero_severity_weights_are_rejected():
    with pytest.raises(ValueError):
        _prior("c1", (1.0, 0.0, 0.0, 0.0, 0.0), severity_weights=(0.0,) * 5)


def test_table_rejects_duplicate_component_ids():
    with pytest.raises(ValueError):
        StructuralPriorTable(
            task_id="t1",
            priors=(_prior("c1", (1.0, 0.0, 0.0, 0.0, 0.0)), _prior("c1", (0.0, 1.0, 0.0, 0.0, 0.0))),
        )


def test_table_for_component_returns_none_when_absent():
    """缺先验必须返回None而不是中性默认值——让调用方显式决定怎么办。"""
    table = StructuralPriorTable(task_id="t1", priors=(_prior("c1", (1.0, 0.0, 0.0, 0.0, 0.0)),))
    assert table.for_component("c1") is not None
    assert table.for_component("c2") is None


# ---------------------------------------------------------------------------
# 两条通道：数值正确性
# ---------------------------------------------------------------------------

def test_attention_weight_is_one_minus_no_damage_probability():
    prior = _prior("c1", (0.4, 0.6, 0.0, 0.0, 0.0))
    assert prior.attention_weight() == pytest.approx(0.6)


def test_check_requirement_scale_is_severity_weighted_expectation():
    # 全部概率在DS2：严重度权重0.5 -> 归一化后0.5
    prior = _prior("c1", (0.0, 0.0, 1.0, 0.0, 0.0))
    assert prior.check_requirement_scale() == pytest.approx(0.5)
    # 全部在DS4：归一化后1.0
    assert _prior("c2", (0.0, 0.0, 0.0, 0.0, 1.0)).check_requirement_scale() == pytest.approx(1.0)
    # 全部在DS0：0.0
    assert _prior("c3", (1.0, 0.0, 0.0, 0.0, 0.0)).check_requirement_scale() == pytest.approx(0.0)


def test_two_channels_are_not_the_same_number():
    """两个用途能给出不同数值，但数值不同不证明统计独立。

    构造：DS1和DS4都以0.7峰值时，attention_weight相同（都是"很可能有损伤"），
    但check_requirement_scale应显著不同（漏掉一个DS4远比漏掉DS1严重）。
    """
    mild = _prior("mild", (0.075, 0.7, 0.075, 0.075, 0.075))
    severe = _prior("severe", (0.075, 0.075, 0.075, 0.075, 0.7))
    assert mild.attention_weight() == pytest.approx(severe.attention_weight())
    assert severe.check_requirement_scale() > mild.check_requirement_scale()


def test_region_fanout_maps_component_prior_to_all_its_regions():
    table = StructuralPriorTable(task_id="t1", priors=(_prior("c1", (0.2, 0.8, 0.0, 0.0, 0.0)),))
    mapping = {"c1": ("r1", "r2"), "c2": ("r3",)}
    attention = region_attention_weights(table, mapping)
    assert attention == {"r1": pytest.approx(0.8), "r2": pytest.approx(0.8), "r3": None}
    scales = region_check_requirement_scales(table, mapping)
    assert set(scales) == {"r1", "r2", "r3"}
    assert scales["r3"] is None


def test_region_fanout_returns_none_not_zero_for_missing_prior():
    """缺先验返回None，不是0.0——0.0会被误读成'先验认为这里没损伤'。"""
    table = StructuralPriorTable(task_id="t1", priors=())
    attention = region_attention_weights(table, {"c1": ("r1",)})
    assert attention["r1"] is None


# ---------------------------------------------------------------------------
# JSON往返
# ---------------------------------------------------------------------------

def test_prior_roundtrip():
    prior = _prior("c1", (0.1, 0.2, 0.3, 0.2, 0.2), source="chapterN:v2")
    assert ComponentDamageStatePrior.from_dict(prior.to_dict()) == prior


def test_table_roundtrip():
    table = StructuralPriorTable(task_id="t1", priors=(
        _prior("c1", (0.1, 0.2, 0.3, 0.2, 0.2)),
        _prior("c2", (0.5, 0.5, 0.0, 0.0, 0.0)),
    ))
    assert StructuralPriorTable.from_dict(table.to_dict()) == table


# ---------------------------------------------------------------------------
# 生成器：接口检查；多种子统计与重叠支持见test_prior_protocol.py
# ---------------------------------------------------------------------------

def test_bias_mode_must_be_known():
    with pytest.raises(ValueError):
        generate_component_prior("c1", true_defect_count=1, bias_mode="optimistic",
                                 rng=random.Random(0))


def test_nominal_state_index_is_monotone_and_clamped():
    assert nominal_damage_state_index(0) == 0
    assert nominal_damage_state_index(1) == 1
    assert nominal_damage_state_index(99) == len(DAMAGE_STATE_LABELS) - 1
    with pytest.raises(ValueError):
        nominal_damage_state_index(-1)


def test_informative_correct_draw_has_shared_public_provenance():
    prior = generate_component_prior("c1", true_defect_count=3, bias_mode="informative",
                                     rng=random.Random(0))
    assert prior.damage_state_probs.index(max(prior.damage_state_probs)) == 3
    assert prior.source == "placeholder_synthetic_v2"


def test_uninformative_mode_has_no_dominant_state_and_is_reproducible():
    first = generate_component_prior("c1", true_defect_count=3, bias_mode="uninformative",
                                     rng=random.Random(0))
    second = generate_component_prior("c1", true_defect_count=3, bias_mode="uninformative",
                                      rng=random.Random(999))  # 不同rng，同component_id
    assert first == second
    assert first.damage_state_probs == (0.2,) * 5


def test_uninformative_mode_is_independent_of_true_damage():
    """无信息先验不能泄漏真实损伤状态——否则M5消融的'无先验'对照组就是假的。"""
    healthy = generate_component_prior("c1", true_defect_count=0, bias_mode="uninformative",
                                       rng=random.Random(0))
    damaged = generate_component_prior("c1", true_defect_count=4, bias_mode="uninformative",
                                       rng=random.Random(0))
    assert healthy == damaged


def test_miscalibrated_mode_peaks_at_a_wrong_state():
    prior = generate_component_prior("c1", true_defect_count=0, bias_mode="miscalibrated",
                                     rng=random.Random(0))
    assert prior.damage_state_probs.index(max(prior.damage_state_probs)) != 0
    # 高置信度：确实很自信地指错了
    assert max(prior.damage_state_probs) >= 0.5


def test_wrong_extreme_states_change_severity_in_the_expected_direction():
    table = generate_prior_table("t1", {"healthy": 0, "damaged": 4},
                                 bias_mode="miscalibrated", seed=0)
    healthy = table.for_component("healthy")
    damaged = table.for_component("damaged")
    assert healthy.check_requirement_scale() > 0.1875
    assert damaged.check_requirement_scale() < 0.8125


def test_oracle_preserves_check_requirement_ranking():
    table = generate_prior_table("t1", {"healthy": 0, "damaged": 4},
                                 bias_mode="oracle_upper_bound", seed=0)
    assert (table.for_component("damaged").check_requirement_scale()
            > table.for_component("healthy").check_requirement_scale())


def test_generated_tables_always_satisfy_the_contract():
    for mode in sorted(PRIOR_BIAS_MODES):
        table = generate_prior_table("t1", {"a": 0, "b": 2, "c": 5}, bias_mode=mode, seed=7)
        assert len(table.priors) == (0 if mode == "disabled" else 3)
        for prior in table.priors:
            assert abs(sum(prior.damage_state_probs) - 1.0) < 1e-9
            assert 0.0 <= prior.attention_weight() <= 1.0
            assert 0.0 <= prior.check_requirement_scale() <= 1.0


def test_generated_prior_carries_no_ground_truth_fields():
    """先验对象不得携带真实病害数/坐标等真值字段（护栏）。"""
    prior = generate_component_prior("c1", true_defect_count=3, bias_mode="informative",
                                     rng=random.Random(0))
    field_names = set(prior.__dataclass_fields__)
    for forbidden in ("true_defect_count", "defect_count", "ground_truth", "instance_id", "u", "v"):
        assert forbidden not in field_names


# ---------------------------------------------------------------------------
# 护栏：契约模块不依赖仿真
# ---------------------------------------------------------------------------

def test_structural_prior_contract_does_not_import_simulator():
    """契约模块必须是场景无关的：不 import 任何仿真代码，也不读取评估真值。

    只检查真正的 import 语句与 ``oracle`` 调用，不做全文子串匹配——docstring
    里提到"本模块不 import forensics.sim"是说明，不是违规。
    """
    import re

    import forensics.evidence.structural_prior as module

    with open(module.__file__, encoding="utf-8") as fh:
        text = fh.read()
    assert not re.search(r"^\s*(from|import)\s+\S*forensics\.sim", text, re.MULTILINE)
    assert not re.search(r"\boracle\s*\(", text)
