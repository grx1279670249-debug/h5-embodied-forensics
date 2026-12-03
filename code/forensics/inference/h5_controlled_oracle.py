"""Independent 128-state oracle for the fixed two-target V/Q diagnosis.

This implementation uses positive closed-form weights for the two-target B
prior, then enumerates complete B1/E1/M1/B2/E2/M2/C states.  It performs no
Gamma integration and imports neither the controlled design nor production
probability kernels.  Only the existing independent public-input parser is
reused.  The full 144-patch area normalization is retained even for no reports.
"""
from decimal import Decimal, DecimalException, ROUND_HALF_EVEN, localcontext
from itertools import product

from .h5_condition_reference import _parse_joint
from .h5_reference import _InputError, _ScopeError


TARGETS = ("P2_C1:shell:r00:s1_1", "P2_C1:shell:r00:s2_1")
_V_CATEGORIES = ("buckling_cue", "suspected", "local_no_detection")
_Q_CATEGORIES = ("supports_condition", "opposes_condition", "unresolved")
_ZERO, _ONE = Decimal(0), Decimal(1)


def _failure(status, message, precision):
    return {"status": status, "log_evidence": None, "targets": None,
            "source_degraded": None,
            "diagnostics": {"precision": precision, "message": message,
                            "method": "positive_prior_finite_128_state_oracle"}}


def _positive_joint_b(areas, structural, mixture, beta):
    a1, a2 = (areas[key] for key in TARGETS)
    s1, s2 = (structural[key] for key in TARGETS)
    shared = beta + a1 + a2
    fallback = {
        (0, 0): beta / shared,
        (1, 0): beta * a1 / ((beta + a2) * shared),
        (0, 1): beta * a2 / ((beta + a1) * shared),
        (1, 1): a1 * a2 * (2 * beta + a1 + a2) /
                ((beta + a1) * (beta + a2) * shared),
    }
    if any(not value.is_finite() or value <= 0 for value in fallback.values()):
        raise ArithmeticError("positive F prior weight lost numerical support")
    joint = {}
    support = {}
    for b1, b2 in product((0, 1), repeat=2):
        first = s1 if b1 else _ONE - s1
        second = s2 if b2 else _ONE - s2
        support[b1, b2] = ((mixture > 0 and first > 0 and second > 0)
                          or mixture < 1)
        value = mixture * first * second + (_ONE - mixture) * fallback[b1, b2]
        if not value.is_finite() or value < 0 or (support[b1, b2] and value == 0):
            raise ArithmeticError("joint B prior lost positive support")
        joint[b1, b2] = value
    return joint, fallback, support


def _checked_factor(value, support, name):
    if not value.is_finite() or not _ZERO <= value <= _ONE:
        raise ArithmeticError(name + " probability is nonfinite or outside [0,1]")
    if support and value == _ZERO:
        raise ArithmeticError(name + " positive probability underflowed")
    return value


def _visual_factor(admitted, outcome, b, e, m, source, model):
    """Direct V formula, separate from both inference implementations."""
    if e:
        rejection = model["false_rejection"]
        if not admitted:
            return rejection
        category = _V_CATEGORIES.index(outcome)
        trigger = model["eligible_mimic_trigger"] if m else _ZERO
        base = model["visual_table"][source][b][category]
        classification = (1 - trigger) * base + (trigger if category == 0 else 0)
        support = (rejection < 1 and ((trigger > 0 and category == 0)
                                     or (trigger < 1 and base > 0)))
        return _checked_factor((1 - rejection) * classification, support, "V")
    trigger = model["joint_mimic_trigger"] if m else _ZERO
    admission = model["false_admission"]
    if not admitted:
        return _checked_factor((1 - trigger) * (1 - admission),
                               trigger < 1 and admission < 1, "V")
    category = _V_CATEGORIES.index(outcome)
    background = model["background"][category]
    value = (trigger if category == 0 else 0) + (1 - trigger) * admission * background
    support = ((trigger > 0 and category == 0)
               or (trigger < 1 and admission > 0 and background > 0))
    return _checked_factor(value, support, "V")


def _condition_factor(outcome, e, m, source, model):
    """Direct three-category Q mixture on the shared E/M/C state."""
    category = _Q_CATEGORIES.index(outcome)
    trigger = model["mimic_trigger"] if m else _ZERO
    base = model["base_table"][source][e][category]
    value = (1 - trigger) * base + (trigger if category == 0 else 0)
    support = ((trigger > 0 and category == 0) or (trigger < 1 and base > 0))
    return _checked_factor(value, support, "Q")


def _multiply(left, right):
    value = left * right
    if not value.is_finite() or (left > 0 and right > 0 and value == 0):
        raise ArithmeticError("positive finite-state mass lost numerical support")
    return value


def infer_finite(payload, *, precision=80):
    """Calculate the two fixed target marginals and shared C by finite sums.

    All numeric values remain Decimal text.  Unsupported targets or histories
    beyond this two-action diagnostic are explicitly out of scope.  No true
    scene, capture identity or evaluation label is accepted as an input.
    """
    if type(precision) is not int or precision < 28:
        return _failure("input_error", "precision must be an integer >= 28", precision)
    try:
        with localcontext() as context:
            context.prec = precision
            context.rounding = ROUND_HALF_EVEN
            (areas, structural, mixture, beta, visual_model, condition_model,
             visual_histories, condition_histories) = _parse_joint(payload)
            if len(areas) != 144 or any(key not in areas for key in TARGETS):
                raise _ScopeError("the oracle requires the complete 144-patch scope and both fixed targets")
            observed = set(visual_histories) | set(condition_histories)
            if not observed <= set(TARGETS):
                raise _ScopeError("reports must address only the two declared targets")
            n_visual = len(payload["visual"]["reports"])
            n_condition = len(payload["condition_reports"])
            if n_visual > 4 or n_condition > 2 or n_visual + n_condition > 4:
                raise _ScopeError("the controlled oracle supports the approved two-action report histories")
            joint_b, fallback, b_support = _positive_joint_b(areas, structural, mixture, beta)
            pe = visual_model["exposure_probability"]
            pc = visual_model["source_degraded_probability"]
            column_mimic = visual_model["column_mimic_probability"]
            if column_mimic in (_ZERO, _ONE):
                mu = [column_mimic, column_mimic]
            else:
                log_absence = (1 - column_mimic).ln()
                mu = [1 - (areas[key] * log_absence).exp() for key in TARGETS]
                if any(not _ZERO < value < _ONE for value in mu):
                    raise ArithmeticError("local mimic probability or complement lost support")

            evidence, prior_mass, c_mass = _ZERO, _ZERO, _ZERO
            query_masses = {key: {name: _ZERO for name in ("event", "eligible", "mimic")}
                            for key in TARGETS}
            positive_prior_states = supported_history_states = 0
            for b1, e1, m1, b2, e2, m2, c in product((0, 1), repeat=7):
                bs, es, ms = (b1, b2), (e1, e2), (m1, m2)
                source = ("normal", "degraded")[c]
                if not b_support[b1, b2]:
                    continue
                factors = [pc if c else 1 - pc]
                for index in range(2):
                    factors += [pe if es[index] else 1 - pe,
                                mu[index] if ms[index] else 1 - mu[index]]
                if any(value == _ZERO for value in factors):
                    continue
                mass = joint_b[b1, b2]
                for factor in factors:
                    mass = _multiply(mass, factor)
                positive_prior_states += 1
                prior_mass += mass
                for index, key in enumerate(TARGETS):
                    for admitted, outcome in visual_histories.get(key, ()):
                        factor = _visual_factor(admitted, outcome, bs[index], es[index], ms[index],
                                                source, visual_model)
                        mass = _multiply(mass, factor)
                    for outcome in condition_histories.get(key, ()):
                        factor = _condition_factor(outcome, es[index], ms[index], source, condition_model)
                        mass = _multiply(mass, factor)
                if mass == _ZERO:
                    continue
                supported_history_states += 1
                evidence += mass
                if c:
                    c_mass += mass
                for index, key in enumerate(TARGETS):
                    for name, value in (("event", bs[index]), ("eligible", es[index]), ("mimic", ms[index])):
                        if value:
                            query_masses[key][name] += mass
            normalization_error = abs(prior_mass - 1)
            if normalization_error > Decimal(10) ** (-precision + 10):
                raise ArithmeticError("finite-state prior does not sum to one at the requested precision")
            if supported_history_states == 0:
                return _failure("model_unsupported", "no prior-supported state explains the complete report history", precision)
            if not evidence.is_finite() or evidence <= _ZERO:
                raise ArithmeticError("positive support but invalid finite-state evidence")
            targets = {key: {name: value / evidence for name, value in row.items()}
                       for key, row in query_masses.items()}
            source_degraded = c_mass / evidence
            values = [source_degraded] + [value for row in targets.values() for value in row.values()]
            if any(not value.is_finite() or not _ZERO <= value <= _ONE for value in values):
                raise ArithmeticError("finite-state posterior is invalid; no clipping applied")
            return {
                "status": "ok", "log_evidence": str(evidence.ln()),
                "targets": {key: {name: str(value) for name, value in row.items()} for key, row in targets.items()},
                "source_degraded": str(source_degraded),
                "diagnostics": {
                    "method": "positive_prior_finite_128_state_oracle", "precision": precision,
                    "state_count": 128, "positive_prior_states": positive_prior_states,
                    "supported_history_states": supported_history_states,
                    "complete_scope_patch_count": len(areas), "observed_positions": len(observed),
                    "visual_report_count": n_visual, "condition_report_count": n_condition,
                    "target_area_shares": {key: str(areas[key]) for key in TARGETS},
                    "target_joint_b_prior": {f"{a}{b}": str(value) for (a, b), value in joint_b.items()},
                    "fallback_joint_b_prior": {f"{a}{b}": str(value) for (a, b), value in fallback.items()},
                    "prior_normalization_error": str(normalization_error),
                    "one_shared_source_state": True, "gamma_integration_performed": False,
                },
            }
    except _InputError as exc:
        return _failure("input_error", str(exc), precision)
    except _ScopeError as exc:
        return _failure("out_of_scope", str(exc), precision)
    except (DecimalException, ArithmeticError) as exc:
        return _failure("numerical_failure", f"{type(exc).__name__}: {exc}", precision)
