"""Joint V/Q inference for the approved finite condition-acquisition pilot.

V retains its original public contract and likelihood.  Q is a separate,
fallible measurement of the same fixed reference condition, sharing E/M/C
with V and having no direct B dependence.  This mathematical entry point does
not certify acquisition provenance, run a policy, or make a stopping claim.
Natural execution separately freezes the complete geometry and centre model;
valid small scopes and boundary probabilities remain available for checks.
"""
from __future__ import annotations

import math
from decimal import Decimal, Inexact, localcontext

import numpy as np

from .h5_contract import (
    InputError,
    OutOfScope,
    _keys,
    _prob,
    validate_payload as validate_visual_payload,
)
from .h5_offline import (
    NumericalFailure,
    _calculate,
    _history_logs as visual_history_logs,
    _model_numbers as visual_model_numbers,
    _number,
    infer as infer_visual,
)


SCHEMA_VERSION = "h5.condition_joint.v1"
Q_OUTCOMES = ("supports_condition", "opposes_condition", "unresolved")
CENTRE_CONDITION_MODEL = {
    "base_table": {
        "normal": {
            "eligible": ["0.80", "0.10", "0.10"],
            "ineligible": ["0.10", "0.80", "0.10"],
        },
        "degraded": {
            "eligible": ["0.60", "0.20", "0.20"],
            "ineligible": ["0.20", "0.60", "0.20"],
        },
    },
    "mimic_trigger": "0.50",
}
_Q_FIELDS = (
    "id", "patch_id", "source_group", "repeat_group", "modality", "quality", "outcome",
)


def _validate_model(model):
    _keys(model, ("base_table", "mimic_trigger"), "condition model")
    _prob(model["mimic_trigger"], "condition mimic trigger")
    table = model["base_table"]
    _keys(table, ("normal", "degraded"), "condition base table")
    for source in ("normal", "degraded"):
        _keys(table[source], ("eligible", "ineligible"), "condition source row")
        for state in ("eligible", "ineligible"):
            row = table[source][state]
            if not isinstance(row, list) or len(row) != 3:
                raise InputError("condition table requires three outcome probabilities")
            exact = [_prob(value, "condition outcome probability") for value in row]
            # Exact positive simplex validation without quietly rounding a
            # tiny extra term away.  Any exact valid row needs at most the
            # supplied coefficient digits plus a carry to sum to one.
            with localcontext() as context:
                context.prec = max(100, sum(len(value.as_tuple().digits) for value in exact) + 3)
                context.traps[Inexact] = True
                try:
                    normalized = sum(exact, Decimal(0)) == 1
                except Inexact:
                    normalized = False
            if not normalized:
                raise InputError("condition outcome probabilities must sum exactly to one")


def validate_payload(payload):
    """Validate the complete public history, without mutation or inference.

    The mathematical interface admits normalized tables, trigger endpoints
    and original prior boundaries for explicitly separate support probes.
    It does not imply that arbitrary settings are approved for natural runs.
    """
    _keys(payload, ("schema_version", "visual", "condition_model", "condition_reports"),
          "condition joint input")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise InputError("unsupported condition joint schema version")
    visual = payload["visual"]
    validate_visual_payload(visual)
    _validate_model(payload["condition_model"])
    reports = payload["condition_reports"]
    if not isinstance(reports, list):
        raise InputError("condition reports must be a list")
    positions = {row["id"] for row in visual["scope"]["patches"]}
    report_ids = {row["id"] for row in visual["reports"]}
    observed = {row["patch_id"] for row in visual["reports"]}
    for report in reports:
        _keys(report, _Q_FIELDS, "condition report")
        rid, pid, source = report["id"], report["patch_id"], report["source_group"]
        if not isinstance(rid, str) or not rid.strip() or rid in report_ids:
            raise InputError("invalid or duplicate report ID across V/Q")
        if not isinstance(pid, str) or pid not in positions:
            raise InputError("condition report has unknown patch ID")
        if not isinstance(source, str) or not source:
            raise InputError("condition source group required")
        if source != "visual_0":
            raise OutOfScope("condition reports share the declared visual_0 source group")
        if report["repeat_group"] != "visual_0:" + pid:
            raise InputError("condition repeat group must identify this source and location")
        if report["modality"] != "visual_condition":
            raise OutOfScope("condition reports require the visual_condition modality")
        quality = _prob(report["quality"], "condition quality")
        if quality < Decimal("0.80"):
            raise OutOfScope("condition channel is defined only for q>=0.80")
        if report["outcome"] not in Q_OUTCOMES:
            raise InputError("unknown condition outcome")
        report_ids.add(rid)
        observed.add(pid)
    if len(observed) > 2:
        raise OutOfScope("condition pilot supports at most two observed positions across V/Q")


def _bits(e, m, c):
    for value in (e, m, c):
        if type(value) not in (bool, int) or value not in (0, 1):
            raise InputError("condition state bits must be booleans or integers 0/1")
    return int(e), int(m), int(c)


def _condition_numbers(model):
    return {
        "mimic_trigger": _number(model["mimic_trigger"]),
        "base_table": {
            source: {state: tuple(_number(value) for value in row)
                     for state, row in states.items()}
            for source, states in model["base_table"].items()
        },
    }


def _checked_probability(model, e, m, c, category):
    trigger = model["mimic_trigger"] if m else 0.0
    base = model["base_table"][("normal", "degraded")[c]][
        ("ineligible", "eligible")[e]][category]
    support = ((trigger > 0 and category == 0) or (trigger < 1 and base > 0))
    complement_support = (trigger < 1 and base < 1) if category == 0 else (trigger > 0 or base < 1)
    value = trigger * (category == 0) + (1 - trigger) * base
    if value == 0 and support:
        raise NumericalFailure("positive condition probability underflowed to zero")
    if value == 1 and complement_support:
        raise NumericalFailure("condition probability rounding erased positive complement support")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise NumericalFailure("condition probability is nonfinite or outside [0,1]")
    return value


def condition_probability(model, *, e, m, c, outcome):
    """Float probability of one Q result; C=0 is normal, C=1 degraded.

    Invalid inputs raise InputError.  Positive support lost in floating point
    raises NumericalFailure rather than being represented as an exact zero.
    """
    _validate_model(model)
    e, m, c = _bits(e, m, c)
    if outcome not in Q_OUTCOMES:
        raise InputError("unknown condition outcome")
    return _checked_probability(_condition_numbers(model), e, m, c, Q_OUTCOMES.index(outcome))


def _joint_history_logs(payload):
    visual = payload["visual"]
    history = visual_history_logs(visual, visual_model_numbers(visual["model"]))
    model = _condition_numbers(payload["condition_model"])
    for report in payload["condition_reports"]:
        category = Q_OUTCOMES.index(report["outcome"])
        values = np.empty((2, 2, 2, 2), dtype=float)  # C, B, E, M
        for c, e, m in np.ndindex((2, 2, 2)):
            probability = _checked_probability(model, e, m, c, category)
            value = math.log(probability) if probability > 0 else -math.inf
            values[c, :, e, m] = value
        history.setdefault(report["patch_id"], np.zeros((2, 2, 2, 2), dtype=float))
        history[report["patch_id"]] += values
    return history


def _diagnostics(payload):
    visual = payload.get("visual") if isinstance(payload, dict) else None
    v_reports = visual.get("reports") if isinstance(visual, dict) else None
    q_reports = payload.get("condition_reports") if isinstance(payload, dict) else None
    counts = [len(rows) if isinstance(rows, list) else None for rows in (v_reports, q_reports)]
    observed = set()
    for reports in (v_reports, q_reports):
        for report in reports if isinstance(reports, list) else ():
            if isinstance(report, dict) and isinstance(report.get("patch_id"), str):
                observed.add(report["patch_id"])
    return {
        "report_count": sum(counts) if all(value is not None for value in counts) else None,
        "visual_report_count": counts[0],
        "condition_report_count": counts[1],
        "observed_locations": len(observed),
        "observed_patch_ids": sorted(observed),
        "input_schema_version": SCHEMA_VERSION,
    }


def _failure(status, message):
    return {"status": status, "log_evidence": None, "global": None, "patches": None,
            "diagnostics": {"message": message}}


def infer(payload, *, refined=False):
    """Recompute all public V/Q evidence through one shared-state model."""
    try:
        validate_payload(payload)
        if type(refined) is not bool:
            raise InputError("refined must be a boolean")
        if not payload["condition_reports"]:
            # The original numerical path is preserved, not approximated by
            # a reconstructed likelihood or a synthetic neutral report.
            result = infer_visual(payload["visual"], refined=refined)
        else:
            result = _calculate(payload["visual"], _joint_history_logs(payload), refined)
            if result["diagnostics"].get("underflowed_local_likelihoods", 0):
                raise NumericalFailure("positive local V/Q likelihood support was erased during scaling")
    except OutOfScope as exc:
        result = _failure("out_of_scope", str(exc))
    except InputError as exc:
        result = _failure("input_error", str(exc))
    except (ArithmeticError, FloatingPointError, ValueError) as exc:
        result = _failure("numerical_failure", str(exc))
    result["diagnostics"].update(_diagnostics(payload))
    return result
