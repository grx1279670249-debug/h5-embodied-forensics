"""Generation-only synthetic priors, protocol synthetic_prior.v2.

This is not a response/damage prediction model. Counts are a disclosed nominal
DS proxy. Only generation/evaluation code may read them; deployment consumers
receive StructuralPriorTable without condition, seed, or correctness metadata.
Informative priors have overlapping output support for all true states. The
explicit oracle upper bound is privileged and must be reported separately.
"""

from __future__ import annotations

import math
import random

from forensics.evidence.structural_prior import (
    DAMAGE_STATE_LABELS, ComponentDamageStatePrior, StructuralPriorTable,
)

GENERATOR_VERSION = "synthetic_prior.v2"
PRIOR_BIAS_MODES = frozenset({
    "disabled", "uninformative", "informative", "miscalibrated", "oracle_upper_bound",
})
PUBLIC_SOURCE = "placeholder_synthetic_v2"
DEFECT_COUNT_TO_STATE = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
CONFIDENT_PEAK = 0.7
DEFAULT_ERROR_RATE = 0.25


def nominal_damage_state_index(true_defect_count: int) -> int:
    """Development proxy only: 0,1,2,3,4+ instances map to DS0..DS4."""
    if (not isinstance(true_defect_count, int) or isinstance(true_defect_count, bool)
            or true_defect_count < 0):
        raise ValueError("true_defect_count must be a nonnegative integer")
    return DEFECT_COUNT_TO_STATE[min(true_defect_count, 4)]


def _validate_protocol(bias_mode: str, peak: float, error_rate: float,
                       labels: tuple[str, ...]) -> None:
    if bias_mode not in PRIOR_BIAS_MODES:
        raise ValueError(f"bias_mode must be one of {sorted(PRIOR_BIAS_MODES)}")
    if tuple(labels) != DAMAGE_STATE_LABELS:
        raise ValueError("the count-based synthetic generator requires DS0..DS4 in order")
    if not math.isfinite(peak) or not 0.5 < peak < 1.0:
        raise ValueError("peak must be finite and in (0.5, 1), keeping positive support")
    if not math.isfinite(error_rate) or not 0.0 < error_rate < 0.8:
        raise ValueError("error_rate must be in (0, 0.8); use oracle_upper_bound for no error")


def _concentrated_distribution(n_states: int, peak_index: int, peak: float) -> tuple[float, ...]:
    rest = (1.0 - peak) / (n_states - 1)
    return tuple(peak if index == peak_index else rest for index in range(n_states))


def generate_component_prior(
    component_id: str, *, true_defect_count: int, bias_mode: str, rng: random.Random,
    peak: float = CONFIDENT_PEAK, labels: tuple[str, ...] = DAMAGE_STATE_LABELS,
    error_rate: float = DEFAULT_ERROR_RATE,
) -> ComponentDamageStatePrior | None:
    """Return a noisy prior, or None when disabled.

    informative: correct peak with probability 1-error_rate; otherwise uniformly
    choose any other state. miscalibrated: always uniformly choose another state,
    including when truth is DS2. These conditions use the same output vectors;
    output shape/source cannot reveal a per-sample error flag. uninformative is
    exactly uniform; oracle_upper_bound is the separately labeled one-hot truth.
    Parameter probabilities are synthetic, not a real-world calibration claim.
    """
    _validate_protocol(bias_mode, peak, error_rate, labels)
    if not component_id:
        raise ValueError("component_id is required")
    if bias_mode == "disabled":
        return None
    n_states = len(labels)
    if bias_mode == "uninformative":
        probs = (1.0 / n_states,) * n_states
    else:
        true_index = nominal_damage_state_index(true_defect_count)
        if bias_mode == "oracle_upper_bound":
            probs = tuple(float(index == true_index) for index in range(n_states))
        else:
            wrong = bias_mode == "miscalibrated" or rng.random() < error_rate
            predicted = rng.choice([i for i in range(n_states) if i != true_index]) if wrong else true_index
            probs = _concentrated_distribution(n_states, predicted, peak)
    return ComponentDamageStatePrior(
        component_id=component_id, damage_state_probs=probs,
        damage_state_labels=tuple(labels), source=PUBLIC_SOURCE,
    )


def generate_prior_table(
    task_id: str, true_defect_counts: dict[str, int], *, bias_mode: str, seed: int = 0,
    peak: float = CONFIDENT_PEAK, error_rate: float = DEFAULT_ERROR_RATE,
) -> StructuralPriorTable:
    """Generation-only entry point. seed and condition must stay evaluation-side.

    Component-local random streams prevent adding/reordering another component
    from changing this component's prior. Disabled/uniform do not consult counts.
    """
    _validate_protocol(bias_mode, peak, error_rate, DAMAGE_STATE_LABELS)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if bias_mode == "disabled":
        return StructuralPriorTable(task_id=task_id)
    priors = tuple(
        generate_component_prior(
            component_id, true_defect_count=count, bias_mode=bias_mode,
            rng=random.Random(f"{GENERATOR_VERSION}:{seed}:{component_id}"),
            peak=peak, error_rate=error_rate,
        )
        for component_id, count in sorted(true_defect_counts.items())
    )
    return StructuralPriorTable(task_id=task_id, priors=priors)


def generation_protocol(*, bias_mode: str, seed: int, peak: float = CONFIDENT_PEAK,
                         error_rate: float = DEFAULT_ERROR_RATE) -> dict:
    """Evaluation metadata only; never embed this record in the policy table."""
    _validate_protocol(bias_mode, peak, error_rate, DAMAGE_STATE_LABELS)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    return {
        "generator_version": GENERATOR_VERSION, "condition": bias_mode, "seed": seed,
        "configured_error_rate": error_rate, "configured_peak": peak,
        "expected_top1_error_rate": {"informative": error_rate, "miscalibrated": 1.0,
                                    "oracle_upper_bound": 0.0}.get(bias_mode),
        "wrong_state_rule": "uniform among the other four states",
        "nominal_state_mapping": "defect count 0,1,2,3,4+ -> DS0,DS1,DS2,DS3,DS4; proxy only",
        "calibrated_to_real_predictor": False,
        "privileged_upper_bound": bias_mode == "oracle_upper_bound",
        "note": "uniform/disabled have no unique top-1; metadata is evaluation-only",
    }
