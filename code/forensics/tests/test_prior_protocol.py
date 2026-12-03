"""Fixed-seed distribution checks, not just matching implementation formulas."""

from collections import Counter, defaultdict
import json
import random

import pytest

from forensics.evidence.structural_prior import ComponentDamageStatePrior, region_attention_weights
from forensics.sim.structural_prior_generator import (
    generate_component_prior, generate_prior_table, generation_protocol,
)


def _prior(count, mode, seed):
    return generate_prior_table("task", {"same_component": count}, bias_mode=mode, seed=seed).priors[0]


def _top(prior):
    return prior.damage_state_probs.index(max(prior.damage_state_probs))


@pytest.mark.parametrize("mode", ["informative", "miscalibrated"])
def test_output_support_overlaps_between_true_states_and_seeds_are_effective(mode):
    decoded_truths = defaultdict(set)
    for truth in range(5):
        predicted = Counter()
        for seed in range(500):
            prior = _prior(truth, mode, seed)
            predicted[_top(prior)] += 1
            decoded_truths[prior.damage_state_probs].add(truth)
            assert min(prior.damage_state_probs) > 0
        if mode == "informative":
            assert set(predicted) == set(range(5))
            assert 0.68 <= predicted[truth] / 500 <= 0.82
        else:
            assert predicted[truth] == 0  # includes DS2
            assert set(predicted) == set(range(5)) - {truth}
            assert all(0.15 < frequency / 500 < 0.35 for frequency in predicted.values())
    # Identical public probability vectors can arise from multiple true states.
    # This directly rejects the old exact peak-to-truth inverse mapping.
    assert len(decoded_truths) == 5
    assert all(len(truths) == (5 if mode == "informative" else 4) for truths in decoded_truths.values())
    assert _prior(2, mode, 123) == _prior(2, mode, 123)


def test_uniform_is_independent_of_component_identity_truth_and_seed():
    for component in ("a", "b", "pier", "deck"):
        for truth in range(5):
            for seed in (0, 9, 100):
                prior = generate_prior_table("t", {component: truth}, bias_mode="uninformative", seed=seed).priors[0]
                assert prior.damage_state_probs == (0.2,) * 5


def test_disabled_is_missing_prior_not_a_zero_risk_prior():
    table = generate_prior_table("t", {"a": 4}, bias_mode="disabled")
    assert table.priors == ()
    assert region_attention_weights(table, {"a": ("r1",)}) == {"r1": None}


def test_oracle_condition_is_explicitly_privileged():
    for truth in range(5):
        prior = _prior(truth, "oracle_upper_bound", 0)
        assert prior.damage_state_probs[truth] == 1.0
        assert sum(prior.damage_state_probs) == 1.0
    assert generation_protocol(bias_mode="oracle_upper_bound", seed=0)["privileged_upper_bound"]


def test_mode_and_seed_are_not_public_correctness_hints():
    sources = set()
    for mode in ("informative", "miscalibrated", "uninformative", "oracle_upper_bound"):
        prior = _prior(2, mode, 17)
        sources.add(prior.source)
        text = json.dumps(prior.to_dict())
        for forbidden in ("condition", "seed", "true_defect_count", mode):
            assert forbidden not in text
    assert sources == {"placeholder_synthetic_v2"}
    protocol = generation_protocol(bias_mode="informative", seed=17)
    assert protocol["expected_top1_error_rate"] == 0.25
    assert protocol["calibrated_to_real_predictor"] is False


def test_adding_other_components_does_not_change_a_component_random_draw():
    for seed in range(20):
        first = generate_prior_table("t", {"b": 3}, bias_mode="informative", seed=seed)
        added = generate_prior_table("t", {"a": 0, "b": 3}, bias_mode="informative", seed=seed)
        assert first.for_component("b") == added.for_component("b")


@pytest.mark.parametrize("parameters", [
    {"error_rate": 0}, {"error_rate": 0.8}, {"peak": 1}, {"peak": float("nan")},
    {"labels": ("DS0", "DS1")}, {"true_defect_count": 1.5},
])
def test_invalid_or_silent_oracle_protocols_are_rejected(parameters):
    values = dict(true_defect_count=2, bias_mode="informative", rng=random.Random(0))
    values.update(parameters)
    with pytest.raises(ValueError):
        generate_component_prior("a", **values)


def test_damage_free_label_is_not_silently_assumed_to_be_first():
    reordered = ComponentDamageStatePrior("a", (0.8, 0.2), damage_state_labels=("DS1", "DS0"),
                                         severity_weights=(1.0, 0.0))
    assert reordered.attention_weight() == pytest.approx(0.8)
    with pytest.raises(ValueError, match="explicit severity"):
        ComponentDamageStatePrior("a", (0.8, 0.2), damage_state_labels=("DS1", "DS0"))
    with pytest.raises(ValueError, match="DS0"):
        ComponentDamageStatePrior("a", (0.8, 0.2), damage_state_labels=("bad", "good"))
