"""Approved short-history residual-correlation sensitivity pilot.

This is an offline mathematical entry point, not a capture/provenance gate.
The original public payload remains unchanged; a full-history sidecar fixes
the grouping before any prefix is selected.  Given the original B/E/M/C
states, each group has its own Dirichlet report-probability vector.

Only the declared r grid, q=0.80 reference condition, and groups of at most
three reports are supported.  Main likelihoods use ordered log-predictive
products, with no multinomial arrangement factor or support-changing epsilon.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import numbers
import re
from decimal import Decimal, InvalidOperation, localcontext

import numpy as np

from .h5_contract import InputError, OutOfScope, decimal_value, validate_payload
from .h5_offline import (
    OUTCOMES,
    NumericalFailure,
    _calculate,
    _checked_joint,
    _failure,
    _model_numbers,
    infer,
)


GROUPING_SCHEMA = "h5.correlation.grouping.v1"
ORIGIN = "offline_assumed_reports"
REFERENCE_CONDITION = "offline_reference_q80"
MAX_GROUP_REPORTS = 3
_STRENGTHS = {
    Decimal("0"): ("0", None),
    Decimal("0.2"): ("0.2", 4.0),
    Decimal("0.5"): ("0.5", 1.0),
    Decimal("0.8"): ("0.8", 0.25),
}
_GROUPING_FIELDS = {
    "schema_version", "origin", "public_input_sha256", "public_payload_sha256",
    "view", "reference_condition", "report_groups",
}


def canonical_payload_sha256(payload):
    """Digest canonical JSON content; raw file-byte verification is external."""
    try:
        content = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InputError("payload cannot be represented by canonical JSON") from exc
    return hashlib.sha256(content).hexdigest()


def _strength(r):
    exact = decimal_value(r, "residual correlation r")
    if not 0 <= exact < 1:
        raise InputError("residual correlation r must be in [0,1)")
    if exact not in _STRENGTHS:
        raise OutOfScope("this pilot supports only r=0, 0.2, 0.5, 0.8")
    return _STRENGTHS[exact]


def _probabilities(probabilities):
    if isinstance(probabilities, (str, bytes, dict)):
        raise InputError("four-category probabilities must be a sequence")
    try:
        supplied = tuple(probabilities)
    except TypeError as exc:
        raise InputError("four-category probabilities must be a sequence") from exc
    if len(supplied) != 4:
        raise InputError("exactly four joint-category probabilities required")
    exact_values, values, has_floating_input = [], [], False
    for value in supplied:
        if isinstance(value, bool) or not isinstance(
                value, (str, Decimal, numbers.Real)):
            raise InputError("probabilities must be numeric scalars or decimal text")
        if isinstance(value, str):
            exact = decimal_value(value, "joint probability")
        elif isinstance(value, Decimal):
            exact = value
        else:
            has_floating_input |= not isinstance(value, numbers.Integral)
            try:
                exact = Decimal(str(value))
            except InvalidOperation as exc:
                raise InputError("numeric probability has no decimal representation") from exc
        if not exact.is_finite() or not 0 <= exact <= 1:
            raise InputError("joint probability must be finite and in [0,1]")
        number = float(exact)
        if exact > 0 and number == 0:
            raise NumericalFailure("positive joint probability is not representable")
        if exact < 1 and number == 1:
            raise NumericalFailure("float conversion erased positive complement support")
        exact_values.append(exact)
        values.append(number)
    if has_floating_input:
        # The joint table consists of floating sums/products.  This validates
        # its rounding residual; it does not renormalize or repair the table.
        if not math.isclose(math.fsum(values), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise InputError("four-category probabilities must sum to one")
    else:
        with localcontext() as context:
            # Every positive entry is already representable as float.  This
            # covers its decimal exponent range and preserves small addends.
            context.prec = max(1100, sum(len(v.as_tuple().digits) for v in exact_values) + 10)
            if sum(exact_values, Decimal(0)) != 1:
                raise InputError("four-category probabilities must sum to one")
    if any(value == 1 for value in values) and sum(value > 0 for value in values) > 1:
        raise NumericalFailure("unit probability coexists with positive complement support")
    return tuple(values)


def _categories(categories):
    if isinstance(categories, (str, bytes, dict)):
        raise InputError("categories must be a sequence of integer indices")
    try:
        result = tuple(categories)
    except TypeError as exc:
        raise InputError("categories must be a sequence of integer indices") from exc
    if any(isinstance(value, bool) or not isinstance(value, numbers.Integral)
           or not 0 <= value < 4 for value in result):
        raise InputError("joint-category indices must be integers from 0 through 3")
    if len(result) > MAX_GROUP_REPORTS:
        raise OutOfScope("this pilot supports at most three reports per residual group")
    return result


def local_log_likelihood(probabilities, categories, r="0"):
    """Log probability of one ordered category history in one residual group.

    Category order is [R=0/indeterminate, R=1/positive, R=1/suspected,
    R=1/no-detection].  Floats and exact decimal inputs are accepted for the
    probability row; r uses the original canonical-decimal-string convention.
    Invalid inputs raise InputError, unapproved scope raises OutOfScope, and
    erased positive floating support raises NumericalFailure.
    """
    _, tau = _strength(r)
    values = _probabilities(probabilities)
    observed = _categories(categories)
    if any(values[category] == 0 for category in observed):
        return -math.inf
    if tau is None:
        return math.fsum(math.log(values[category]) for category in observed)
    counts = [0, 0, 0, 0]
    terms = []
    log_tau = math.log(tau)
    for index, category in enumerate(observed):
        if index == 0:
            # Exact first marginal p, without subtracting two log(tau) terms.
            term = math.log(values[category])
        else:
            prior_log_mass = log_tau + math.log(values[category])
            count = counts[category]
            numerator_log = (
                float(np.logaddexp(prior_log_mass, math.log(count)))
                if count else prior_log_mass
            )
            term = numerator_log - math.log(tau + index)
        if not math.isfinite(term):
            raise NumericalFailure("supported local predictive log probability is nonfinite")
        terms.append(term)
        counts[category] += 1
    result = math.fsum(terms)
    if not math.isfinite(result):
        raise NumericalFailure("supported local history log likelihood is nonfinite")
    return result


def _validate_grouping(payload, grouping):
    if not isinstance(grouping, dict) or set(grouping) != _GROUPING_FIELDS:
        raise InputError("grouping sidecar has unexpected or missing fields")
    if grouping["schema_version"] != GROUPING_SCHEMA:
        raise InputError("unsupported residual-grouping schema")
    if grouping["origin"] != ORIGIN:
        raise OutOfScope("correlation pilot accepts offline_assumed_reports only")
    if grouping["reference_condition"] != REFERENCE_CONDITION:
        raise OutOfScope("only the declared offline_reference_q80 condition is supported")
    if grouping["view"] not in ("same_condition", "singleton"):
        raise InputError("unknown residual-grouping view")
    for name in ("public_input_sha256", "public_payload_sha256"):
        value = grouping[name]
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise InputError(f"{name} must be a lowercase SHA-256 digest")
    if grouping["public_payload_sha256"] != canonical_payload_sha256(payload):
        raise InputError("grouping canonical payload hash does not match full input")
    mapping = grouping["report_groups"]
    report_ids = {report["id"] for report in payload["reports"]}
    if not isinstance(mapping, dict) or set(mapping) != report_ids:
        raise InputError("grouping must cover the full report-ID set exactly")
    if any(not isinstance(value, str) or not value.strip() for value in mapping.values()):
        raise InputError("residual group IDs must be nonempty strings")
    group_scopes, group_counts, scope_groups = {}, {}, {}
    for report in payload["reports"]:
        if decimal_value(report["quality"]) != Decimal("0.80"):
            raise OutOfScope("offline_reference_q80 requires quality exactly 0.80")
        # Group validation reads only public identifiers and the predeclared
        # condition, never qualification, outcome, confidence, or private truth.
        group = mapping[report["id"]]
        scope = (report["source_group"], report["patch_id"])
        if group in group_scopes and group_scopes[group] != scope:
            raise InputError("residual groups cannot cross source or patch boundaries")
        group_scopes[group] = scope
        group_counts[group] = group_counts.get(group, 0) + 1
        scope_groups.setdefault(scope, set()).add(group)
    if grouping["view"] == "same_condition" and any(
            len(groups) != 1 for groups in scope_groups.values()):
        raise InputError("same_condition must use one group per source and patch")
    if grouping["view"] == "singleton" and any(
            count != 1 for count in group_counts.values()):
        raise InputError("singleton requires a different residual group for every report")
    if any(count > MAX_GROUP_REPORTS for count in group_counts.values()):
        raise OutOfScope("this pilot supports at most three reports per residual group")
    return mapping


def _history_logs(payload, mapping, r):
    model = _model_numbers(payload["model"])
    grouped = {}
    for report in payload["reports"]:
        key = (report["patch_id"], mapping[report["id"]])
        category = 0 if not report["qualification"] else 1 + OUTCOMES.index(report["outcome"])
        grouped.setdefault(key, []).append(category)
    if not grouped:
        return {}
    tables = {}
    for c, b, e, m in np.ndindex((2, 2, 2, 2)):
        tables[c, b, e, m] = (
            _checked_joint(model, b, e, m, c, False, "indeterminate"),
            *(_checked_joint(model, b, e, m, c, True, outcome) for outcome in OUTCOMES),
        )
    history = {}
    for (patch, _group), categories in grouped.items():
        logs = np.empty((2, 2, 2, 2), dtype=float)
        for state, probabilities in tables.items():
            logs[state] = local_log_likelihood(probabilities, categories, r)
        history.setdefault(patch, np.zeros((2, 2, 2, 2), dtype=float))
        history[patch] += logs
    return history


def infer_correlated(payload, grouping, *, r="0", prefix_length=None, refined=False):
    """Infer a prefix after validating the complete payload and fixed sidecar.

    The sidecar's canonical payload hash is checked here.  Its original-file
    byte digest is syntax-checked only: the delivery runner must verify it
    against actual original bytes.  Neither digest certifies a new capture.
    """
    full_count = (len(payload["reports"]) if isinstance(payload, dict)
                  and isinstance(payload.get("reports"), list) else None)
    correlation = {
        "origin": grouping.get("origin") if isinstance(grouping, dict) else None,
        "r": r,
        "view": grouping.get("view") if isinstance(grouping, dict) else None,
        "reference_condition": grouping.get("reference_condition") if isinstance(grouping, dict) else None,
        "prefix_length": prefix_length,
        "full_report_count": full_count,
        "full_history_validated": False,
        "raw_file_hash_verified_by_inference": False,
        "provenance_acceptance": False,
    }
    try:
        validate_payload(payload)
        normalized_r, tau = _strength(r)
        mapping = _validate_grouping(payload, grouping)
        if type(refined) is not bool:
            raise InputError("refined must be a boolean")
        length = full_count if prefix_length is None else prefix_length
        if type(length) is not int or not 0 <= length <= full_count:
            raise InputError("prefix_length must be an integer within the full history")
        active_payload = copy.deepcopy(payload)
        active_payload["reports"] = active_payload["reports"][:length]
        correlation.update({
            "r": normalized_r,
            "tau": None if tau is None else str(tau),
            "prefix_length": length,
            "full_history_validated": True,
            "full_group_count": len(set(mapping.values())),
            "active_group_count": len({mapping[report["id"]] for report in active_payload["reports"]}),
            "public_input_sha256": grouping["public_input_sha256"],
            "public_payload_sha256": grouping["public_payload_sha256"],
            "method": "exact_existing_independent_branch" if tau is None else "ordered_log_predictive_dirichlet",
        })
        if tau is None:
            result = infer(active_payload, refined=refined)
        else:
            result = _calculate(active_payload, _history_logs(active_payload, mapping, normalized_r), refined)
            if result["diagnostics"].get("underflowed_local_likelihoods", 0):
                raise NumericalFailure("positive local likelihood support was erased during scaling")
    except OutOfScope as exc:
        result = _failure("out_of_scope", str(exc), payload)
    except InputError as exc:
        result = _failure("input_error", str(exc), payload)
    except (ArithmeticError, FloatingPointError, ValueError) as exc:
        result = _failure("numerical_failure", str(exc), payload)
    result["diagnostics"]["correlation"] = correlation
    return result
