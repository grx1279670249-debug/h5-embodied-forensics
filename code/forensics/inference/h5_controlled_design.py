"""Frozen finite report design and independent Decimal generating measure.

These are mathematical histories, never captured evidence.  Only the two
target states are enumerated; all other positions are marginalized under the
unchanged complete-column prior.  No world, action, or inference kernel is run.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path

from .h5_contract import InputError, OutOfScope


TARGETS = ("P2_C1:shell:r00:s1_1", "P2_C1:shell:r00:s2_1")
QUALITIES = ("0.8077297746318891", "0.8141190964215076")
PROFILES = ("I0", "IM", "IC")
BASE_FIXTURE_SHA256 = "4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297"
_BASE_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/h5_offline_v1/public/case_0001.json"
_STATE_BITS = ("b1", "e1", "m1", "b2", "e2", "m2", "c")
_V_OUTCOMES = ("indeterminate", "buckling_cue", "suspected", "local_no_detection")
_Q_OUTCOMES = ("supports_condition", "opposes_condition", "unresolved")
_Q_MODEL = {
    "base_table": {
        "normal": {"eligible": ["0.80", "0.10", "0.10"],
                   "ineligible": ["0.10", "0.80", "0.10"]},
        "degraded": {"eligible": ["0.60", "0.20", "0.20"],
                     "ineligible": ["0.20", "0.60", "0.20"]},
    },
    "mimic_trigger": "0.50",
}


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise InputError(label + ": unexpected or missing fields")


def _precision(value):
    if type(value) is not int:
        raise InputError("precision must be an integer")
    if value not in (60, 80):
        raise OutOfScope("controlled design uses Decimal precision 60 or 80")
    return value


def _profile(value):
    if not isinstance(value, str) or value not in PROFILES:
        raise InputError("unknown controlled inference profile")
    return value


@lru_cache(maxsize=1)
def _frozen_base():
    raw = _BASE_FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_FIXTURE_SHA256:
        raise InputError("frozen public base fixture SHA256 mismatch")
    result = json.loads(raw)
    result["reports"] = []
    if len(result["scope"]["patches"]) != 144:
        raise InputError("frozen base must contain the complete 144-position scope")
    return result


def _validate_visual(visual, allowed_profiles=PROFILES):
    _keys(visual, ("schema_version", "scope", "prior", "model", "reports"), "visual input")
    expected = _frozen_base()
    if (visual["schema_version"] != expected["schema_version"]
            or visual["scope"] != expected["scope"]
            or visual["prior"] != expected["prior"]):
        raise OutOfScope("complete frozen scope, area ordering and B prior are required")
    found = None
    for profile in allowed_profiles:
        model = expected["model"]
        if profile != "I0":
            model = dict(model)
            model[("column_mimic_probability" if profile == "IM"
                   else "source_degraded_probability")] = "0"
        if visual["model"] == model:
            found = profile
            break
    if found is None:
        raise OutOfScope("visual model must equal one declared frozen profile")
    if not isinstance(visual["reports"], list):
        raise InputError("visual reports must be a list")
    return found


def _validate_base(base_visual):
    _validate_visual(base_visual, ("I0",))
    if base_visual["reports"]:
        raise InputError("controlled base must have an empty visual history")


@lru_cache(maxsize=1)
def _catalog():
    """Immutable identity/prefix/category catalogue, with no truth labels."""
    firsts = tuple(itertools.product(range(4), repeat=2))
    rows = [("math_empty", "empty", None, ())]
    for fi, first in enumerate(firsts):
        hid = f"math_V_{fi:02d}"
        rows.append((hid, "V", hid, tuple(("V", i, c) for i, c in enumerate(first))))
    for scheme, size in (("VV", 4), ("VQ", 3)):
        for fi, first in enumerate(firsts):
            first_id = f"math_V_{fi:02d}"
            initial = tuple(("V", i, c) for i, c in enumerate(first))
            for si, second in enumerate(itertools.product(range(size), repeat=2)):
                hid = f"math_{scheme}_{fi * size * size + si:03d}"
                tail = tuple((scheme[1], i, c) for i, c in enumerate(second))
                rows.append((hid, scheme, first_id, initial + tail))
    return tuple(rows)


def build_histories(base_visual):
    """Build exactly 417 independent mathematical inputs in frozen order.

    Repeated report IDs are intentional only for unchanged first-V reports
    shared by a prefix and its counterfactual extensions.  No capture root or
    private state is placed in a public inference payload.
    """
    _validate_base(base_visual)
    histories = []
    for hid, scheme, first_id, observations in _catalog():
        payload = {"schema_version": "h5.condition_joint.v1",
                   "visual": copy.deepcopy(base_visual),
                   "condition_model": copy.deepcopy(_Q_MODEL), "condition_reports": []}
        for index, (channel, target, category) in enumerate(observations):
            prefix = first_id if index < 2 else hid
            report = {
                "id": f"{prefix}:{channel}:target_{target + 1}",
                "patch_id": TARGETS[target], "source_group": "visual_0",
                "repeat_group": "visual_0:" + TARGETS[target],
                "modality": "visual" if channel == "V" else "visual_condition",
                "quality": QUALITIES[target],
            }
            if channel == "V":
                report.update(qualification=category != 0, outcome=_V_OUTCOMES[category])
                payload["visual"]["reports"].append(report)
            else:
                report["outcome"] = _Q_OUTCOMES[category]
                payload["condition_reports"].append(report)
        histories.append({"id": hid, "scheme": scheme, "first_id": first_id,
                          "origin": "enumerated_model_history", "action_executed": False,
                          "payload": payload})
    return histories


def _parse_history(payload, allowed_profiles=PROFILES):
    _keys(payload, ("schema_version", "visual", "condition_model", "condition_reports"),
          "joint mathematical input")
    if payload["schema_version"] != "h5.condition_joint.v1":
        raise InputError("unsupported joint schema")
    _validate_visual(payload["visual"], allowed_profiles)
    if payload["condition_model"] != _Q_MODEL:
        raise OutOfScope("controlled histories require the frozen central Q model")
    v, q = payload["visual"]["reports"], payload["condition_reports"]
    if not isinstance(q, list):
        raise InputError("condition reports must be a list")
    if (len(v), len(q)) not in ((0, 0), (2, 0), (4, 0), (2, 2)):
        raise OutOfScope("only empty, complete first-V, VV or VQ histories are supported")
    ids, observations = set(), []
    for channel, reports in (("V", v), ("Q", q)):
        for index, report in enumerate(reports):
            fields = ("id", "patch_id", "source_group", "repeat_group", "modality", "quality", "outcome")
            _keys(report, (*fields, "qualification") if channel == "V" else fields, "report")
            rid = report["id"]
            if not isinstance(rid, str) or not rid.strip() or rid in ids:
                raise InputError("unique nonempty mathematical report identities required")
            ids.add(rid)
            target = index % 2
            if (report["patch_id"] != TARGETS[target]
                    or report["quality"] != QUALITIES[target]
                    or report["source_group"] != "visual_0"
                    or report["repeat_group"] != "visual_0:" + TARGETS[target]
                    or report["modality"] != ("visual" if channel == "V" else "visual_condition")):
                raise OutOfScope("frozen target order, quality and shared visual source are required")
            outcomes = _V_OUTCOMES if channel == "V" else _Q_OUTCOMES
            if report["outcome"] not in outcomes:
                raise InputError("unknown mathematical report outcome")
            category = outcomes.index(report["outcome"])
            if channel == "V" and (type(report["qualification"]) is not bool
                                    or report["qualification"] != (category != 0)):
                raise InputError("inconsistent joint V outcome")
            observations.append((channel, target, category))
    return tuple(observations)


def profile_payload(joint_payload, profile):
    """Copy a central input and change only the one declared prior scalar."""
    _profile(profile)
    _parse_history(joint_payload, ("I0",))
    result = copy.deepcopy(joint_payload)
    if profile == "IM":
        result["visual"]["model"]["column_mimic_probability"] = "0"
    elif profile == "IC":
        result["visual"]["model"]["source_degraded_probability"] = "0"
    return result


def build_measure(base_visual, precision=80, profile="I0"):
    """Exact-model marginal distribution of the 128 local states.

    I0 is the true evaluating measure. IM/IC are exposed solely for the
    independent finite posterior check; they must not weight the true risk.
    Decimal rounding residuals are retained, never renormalized or clipped.
    """
    _validate_base(base_visual)
    _precision(precision)
    _profile(profile)
    with localcontext() as context:
        context.prec = precision
        prior, model = base_visual["prior"], base_visual["model"]
        areas = {row["id"]: Decimal(row["area_m2"]) for row in base_visual["scope"]["patches"]}
        total = sum(areas.values(), Decimal(0))
        a1, a2 = (areas[pid] / total for pid in TARGETS)
        s1, s2 = (Decimal(prior["structural_probabilities"][pid]) for pid in TARGETS)
        beta, pi = Decimal(prior["gamma_rate"]), Decimal(prior["mixture_weight"])
        pe = Decimal(model["exposure_probability"])
        pm = Decimal(0) if profile == "IM" else Decimal(model["column_mimic_probability"])
        pc = Decimal(0) if profile == "IC" else Decimal(model["source_degraded_probability"])
        mus = [Decimal(0) if pm == 0 else 1 - ((1 - pm).ln() * area).exp() for area in (a1, a2)]
        f00 = beta / (beta + a1 + a2)
        fallback = {(0, 0): f00,
                    (1, 0): beta / (beta + a2) - f00,
                    (0, 1): beta / (beta + a1) - f00,
                    (1, 1): 1 - beta / (beta + a1) - beta / (beta + a2) + f00}
        positive = {(0, 0): f00,
                    (1, 0): beta * a1 / ((beta + a2) * (beta + a1 + a2)),
                    (0, 1): beta * a2 / ((beta + a1) * (beta + a1 + a2)),
                    (1, 1): a1 * a2 * (2 * beta + a1 + a2) /
                    ((beta + a1) * (beta + a2) * (beta + a1 + a2))}
        structural = {(b1, b2): (s1 if b1 else 1 - s1) * (s2 if b2 else 1 - s2)
                      for b1, b2 in itertools.product((0, 1), repeat=2)}
        joint = {key: pi * structural[key] + (1 - pi) * fallback[key] for key in fallback}
        if any(value < 0 or value > 1 for value in (*fallback.values(), *joint.values())):
            raise ArithmeticError("invalid unrounded B joint probability")
        states = []
        for index, bits in enumerate(itertools.product((0, 1), repeat=7)):
            b1, e1, m1, b2, e2, m2, c = bits
            weight = joint[b1, b2] * (pe if e1 else 1 - pe) * (pe if e2 else 1 - pe)
            weight *= (mus[0] if m1 else 1 - mus[0]) * (mus[1] if m2 else 1 - mus[1])
            weight *= pc if c else 1 - pc
            states.append({"id": f"state_{index:03d}", **dict(zip(_STATE_BITS, bits)), "weight": str(weight)})
        expected_b = [pi * s + (1 - pi) * a / (beta + a) for s, a in ((s1, a1), (s2, a2))]
        actual_b = [sum(value for (b1, b2), value in joint.items() if (b1, b2)[i]) for i in range(2)]
        errors = {
            "fallback_normalization": abs(sum(fallback.values()) - 1),
            "joint_normalization": abs(sum(joint.values()) - 1),
            "positive_formula_agreement": max(abs(fallback[k] - positive[k]) for k in fallback),
            "b_marginals": max(abs(a - b) for a, b in zip(actual_b, expected_b)),
            "state_normalization": abs(sum((Decimal(row["weight"]) for row in states), Decimal(0)) - 1),
        }
        checks = [{"name": key, "absolute_error": str(value), "threshold": "1e-30",
                   "passed": value <= Decimal("1e-30")} for key, value in errors.items()]
        count = sum(Decimal(row["weight"]) > 0 for row in states)
        expected_count = {"I0": 128, "IM": 32, "IC": 64}[profile]
        checks.append({"name": "state_support", "positive_count": count,
                       "expected": expected_count, "passed": count == expected_count})
        if not all(row["passed"] for row in checks):
            raise ArithmeticError("controlled state measure failed its normalization/support checks")
        show_joint = lambda values: {str(b1) + str(b2): str(value) for (b1, b2), value in values.items()}
        return {
            "schema_version": "h5.controlled_measure.v1", "origin": "enumerated_model_state_measure",
            "profile": profile, "precision": precision, "states": states, "checks": checks,
            "diagnostics": {
                "full_scope_patch_count": len(areas), "target_ids": list(TARGETS),
                "complete_area_m2": str(total), "target_area_shares": dict(zip(TARGETS, map(str, (a1, a2)))),
                "structural_b_joint": show_joint(structural), "fallback_b_joint": show_joint(fallback),
                "fallback_positive_formula": show_joint(positive), "b_joint": show_joint(joint),
                "b_marginals": dict(zip(TARGETS, map(str, expected_b))),
                "eligibility_probability": str(pe), "mimic_probabilities": dict(zip(TARGETS, map(str, mus))),
                "source_degraded_probability": str(pc), "positive_state_count": count,
                "sum_weights": str(sum((Decimal(row["weight"]) for row in states), Decimal(0))),
                "risk_weight_role": "true_generating_measure" if profile == "I0" else "posterior_check_only",
            },
        }


def _state_bits(state):
    if (not isinstance(state, dict) or not set(_STATE_BITS) <= set(state)
            or set(state) - set(_STATE_BITS) - {"id", "weight"}):
        raise InputError("complete local B/E/M pairs and one shared C required")
    bits = tuple(state[key] for key in _STATE_BITS)
    if any(type(bit) not in (int, bool) or bit not in (0, 1) for bit in bits):
        raise InputError("local state fields must be booleans or integers 0/1")
    return tuple(map(int, bits))


@lru_cache(maxsize=2)
def _local_tables(precision):
    """Independent generating formulas; no call to any inference kernel."""
    _precision(precision)
    vm = _frozen_base()["model"]
    with localcontext() as context:
        context.prec = precision
        u, v, k, h = (Decimal(vm[key]) for key in
                      ("false_admission", "false_rejection", "joint_mimic_trigger", "eligible_mimic_trigger"))
        qh = Decimal(_Q_MODEL["mimic_trigger"])
        result = {}
        for b, e, m, c in itertools.product((0, 1), repeat=4):
            source = ("normal", "degraded")[c]
            table = list(map(Decimal, vm["visual_table"][source][("absent", "present")[b]]))
            background = list(map(Decimal, vm["background"]))
            if e:
                vrow = [v] + [(1 - v) * ((m * h if i == 0 else 0) + (1 - m * h) * value)
                              for i, value in enumerate(table)]
            else:
                vrow = [(1 - m * k) * (1 - u)] + [
                    (m * k if i == 0 else 0) + (1 - m * k) * u * value
                    for i, value in enumerate(background)]
            base = list(map(Decimal, _Q_MODEL["base_table"][source][("ineligible", "eligible")[e]]))
            qrow = [(1 - m * qh) * value + (m * qh if i == 0 else 0) for i, value in enumerate(base)]
            result[b, e, m, c] = (tuple(vrow), tuple(qrow))
        return result


def _likelihood(observations, bits, tables):
    likelihood = Decimal(1)
    for channel, target, category in observations:
        b, e, m = bits[target * 3:target * 3 + 3]
        likelihood *= tables[b, e, m, bits[6]][channel == "Q"][category]
    return likelihood


def history_likelihood(joint_payload, state, precision=80):
    """P_G(history | state); never includes the state's prior weight.

    IM/IC inputs use the same frozen generating table. Their changed priors
    have no role in this conditional report probability.
    """
    _precision(precision)
    observations = _parse_history(joint_payload)
    bits = _state_bits(state)
    tables = _local_tables(precision)
    with localcontext() as context:
        context.prec = precision
        return _likelihood(observations, bits, tables)


def build_likelihoods(histories, states, precision=80):
    """Build the full true-likelihood matrix after one validation per input.

    The bulk path avoids revalidating 144 positions for every state. It still
    validates all 417 frozen history identities and all 128 distinct states.
    It performs no inference and never uses a state weight in a likelihood.
    """
    _precision(precision)
    if not isinstance(histories, list) or len(histories) != 417:
        raise InputError("the complete frozen set of 417 histories is required")
    if not isinstance(states, list) or len(states) != 128:
        raise InputError("the complete set of 128 evaluation states is required")
    parsed, state_rows = [], []
    for history, (hid, scheme, first_id, expected) in zip(histories, _catalog()):
        if (not isinstance(history, dict) or history.get("id") != hid
                or history.get("scheme") != scheme or history.get("first_id") != first_id
                or history.get("origin") != "enumerated_model_history"
                or history.get("action_executed") is not False):
            raise InputError("history order, mathematical identity or prefix metadata changed")
        actual = _parse_history(history.get("payload"), ("I0",))
        if actual != expected:
            raise InputError("frozen history categories or report order changed")
        parsed.append((hid, actual))
    ids, configurations = set(), set()
    for state in states:
        bits = _state_bits(state)
        sid = state.get("id")
        if not isinstance(sid, str) or not sid.strip() or sid in ids or bits in configurations:
            raise InputError("unique state IDs and distinct local states required")
        ids.add(sid)
        configurations.add(bits)
        state_rows.append((sid, bits))
    tables = _local_tables(precision)
    with localcontext() as context:
        context.prec = precision
        return {hid: {sid: str(_likelihood(observations, bits, tables)) for sid, bits in state_rows}
                for hid, observations in parsed}
