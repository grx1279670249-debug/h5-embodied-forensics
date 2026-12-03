"""Finite mathematical checks for the approved condition-observation pilot.

These are deterministic probability checks, not additional bridge scenarios,
calibration experiments, or evidence of comparative effectiveness.
"""
from __future__ import annotations

import copy
from decimal import Decimal, localcontext
import hashlib
import itertools
import json
import math

from forensics.inference.h5_condition_reference import (
    Q_OUTCOMES, _condition_probability, _parse_condition_model, infer_reference,
)
from forensics.inference.h5_reference import (
    _joint_report, _parse, infer_reference as old_reference,
)
from .h5_offline_delivery import COMPARISONS, _compare, _numerical_view


V_OUTCOMES = ((False, "indeterminate"), (True, "buckling_cue"),
              (True, "suspected"), (True, "local_no_detection"))
_CENTRE_ROWS = {
    (1, 0, 0): (".80", ".10", ".10"), (0, 0, 0): (".10", ".80", ".10"),
    (1, 0, 1): (".60", ".20", ".20"), (0, 0, 1): (".20", ".60", ".20"),
    (1, 1, 0): (".90", ".05", ".05"), (0, 1, 0): (".55", ".40", ".05"),
    (1, 1, 1): (".80", ".10", ".10"), (0, 1, 1): (".60", ".30", ".10"),
}


def _q_report(key, outcome, index=0):
    return {"id": f"math:q:{index}", "patch_id": key, "source_group": "visual_0",
            "repeat_group": "visual_0:" + key, "modality": "visual_condition",
            "quality": "0.80", "outcome": outcome}


def _v_report(key, category, index=0):
    qualification, outcome = V_OUTCOMES[category]
    return {"id": f"math:v:{index}", "patch_id": key, "source_group": "visual_0",
            "repeat_group": "visual_0:" + key, "modality": "visual", "quality": "0.80",
            "qualification": qualification, "outcome": outcome}


def _payload(visual, model, q_reports=()):
    return {"schema_version": "h5.condition_joint.v1", "visual": copy.deepcopy(visual),
            "condition_model": copy.deepcopy(model), "condition_reports": copy.deepcopy(list(q_reports))}


def _call(function, payload, **kwargs):
    try:
        result = function(copy.deepcopy(payload), **kwargs)
        if not isinstance(result, dict):
            raise TypeError("inference must return a dictionary")
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return {"status": "runner_exception", "diagnostics": {
            "exception_type": type(exc).__name__, "message": str(exc)}}


def _identity(result, expected, patch_ids, threshold, *, shift=Decimal(0), keys=None):
    row = {"passed": False, "threshold": threshold}
    try:
        left, left_log = _numerical_view(result, patch_ids)
        right, right_log = _numerical_view(expected, patch_ids)
        selected = list(left) if keys is None else keys
        with localcontext() as ctx:
            ctx.prec = 110
            error = max(abs(left[key] - right[key]) for key in selected)
            log_error = abs(left_log - right_log - shift) if keys is None else None
        row.update(max_posterior_error=str(error),
                   log_evidence_error=None if log_error is None else str(log_error),
                   passed=error <= Decimal(threshold) and
                   (log_error is None or log_error <= Decimal(threshold)))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _marginal_identity(results, baseline, patch_ids, threshold):
    row = {"passed": False, "threshold": threshold, "outcomes": len(results)}
    try:
        original, original_log = _numerical_view(baseline, patch_ids)
        views = [_numerical_view(result, patch_ids) for result in results]
        with localcontext() as ctx:
            ctx.prec = 110
            weights = [log_evidence.exp() for _, log_evidence in views]
            evidence = sum(weights, Decimal(0))
            recovered = {key: sum((weight * values[key] for weight, (values, _) in zip(weights, views)),
                                 Decimal(0)) / evidence for key in original}
            error = max(abs(recovered[key] - original[key]) for key in original)
            log_error = abs(evidence.ln() - original_log)
        row.update(max_posterior_error=str(error), log_evidence_error=str(log_error),
                   passed=error <= Decimal(threshold) and log_error <= Decimal(threshold))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _run_math_checks(base_visual_payload):
    """Return complete, JSON-safe T01--T06 checks without writing any files."""
    from forensics.inference.h5_condition import (
        CENTRE_CONDITION_MODEL, condition_probability, infer,
    )
    from forensics.inference.h5_offline import infer as old_infer, joint_report_probability

    base = copy.deepcopy(base_visual_payload)
    if base.get("reports"):
        raise ValueError("math-check base must contain no visual history")
    with localcontext() as ctx:
        ctx.prec = 80
        _parse(base)
    ids = [patch["id"] for patch in base["scope"]["patches"]]
    if len(ids) < 2:
        raise ValueError("mathematical checks require at least two declared positions")
    patch_ids = set(ids)
    targets = ids[:2]  # Mathematical locations; not an execution-quality decision.
    centre = copy.deepcopy(CENTRE_CONDITION_MODEL)
    configurations = {"centre": centre}
    for name, trigger in (("h0", "0"), ("h1", "1")):
        configurations[name] = {**copy.deepcopy(centre), "mimic_trigger": trigger}
    null = {"mimic_trigger": "0", "base_table": {
        source: {state: ["0.80", "0.10", "0.10"] for state in ("eligible", "ineligible")}
        for source in ("normal", "degraded")}}
    configurations["null"] = null
    checks, kernels, tables, normalizations, comparisons, cases = [], [], [], [], [], []
    cache, old_cache = {}, {}

    def evaluate(payload, label, expected_status="ok"):
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        digest = hashlib.sha256(raw.encode()).hexdigest()
        if digest not in cache:
            routes = {
                "main": _call(infer, payload),
                "refined": _call(infer, payload, refined=True),
                "decimal60": _call(infer_reference, payload, precision=60),
                "decimal80": _call(infer_reference, payload, precision=80),
            }
            record = {"payload_sha256": digest, "payload": copy.deepcopy(payload), "labels": [],
                      "expected_status": expected_status, "routes": routes}
            cases.append(record)
            cache[digest] = record
            checks.append({"check": "numerical_status", "case": digest,
                           "expected_status": expected_status,
                           "statuses": {key: result.get("status") for key, result in routes.items()},
                           "passed": all(result.get("status") == expected_status for result in routes.values())})
            if expected_status == "ok":
                for name, left, right, tolerance in COMPARISONS:
                    comparisons.append({"case": digest, "comparison": name,
                                        **_compare(routes[left], routes[right], tolerance, patch_ids)})
        record = cache[digest]
        if record["expected_status"] != expected_status:
            raise ValueError("the same probe cannot have conflicting expected statuses")
        record["labels"].append(label)
        return record["routes"]

    def baseline(visual):
        key = json.dumps(visual, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if key not in old_cache:
            old_cache[key] = {"main": _call(old_infer, visual),
                              "decimal80": _call(old_reference, visual, precision=80)}
        return old_cache[key]

    with localcontext() as ctx:
        ctx.prec = 80
        v_model = _parse(base)[4]
        for config_name, q_raw in configurations.items():
            q_model = _parse_condition_model(q_raw)
            for e, m, c in itertools.product(range(2), repeat=3):
                source = ("normal", "degraded")[c]
                reference = [_condition_probability(q, e, m, source, q_model) for q in Q_OUTCOMES]
                main = [condition_probability(q_raw, e=e, m=m, c=c, outcome=q) for q in Q_OUTCOMES]
                if config_name == "centre":
                    literal = list(map(Decimal, _CENTRE_ROWS[e, m, c]))
                elif config_name == "h1" and m:
                    literal = [Decimal(1), Decimal(0), Decimal(0)]
                elif config_name == "null":
                    literal = list(map(Decimal, (".8", ".1", ".1")))
                else:
                    literal = list(map(Decimal, _CENTRE_ROWS[e, 0, c]))
                difference = max(abs(Decimal.from_float(float(a)) - b) for a, b in zip(main, reference))
                tables.append({"configuration": config_name, "E": e, "M": m, "C": c,
                               "main": main, "decimal80": list(map(str, reference)),
                               "max_probability_error": str(difference),
                               "passed": reference == literal and sum(reference) == 1 and
                               abs(math.fsum(main) - 1) <= 1e-12 and difference <= Decimal("1e-12")})
            for b, e, m, c in itertools.product(range(2), repeat=4):
                source = ("normal", "degraded")[c]
                v_ref = [_joint_report(q, y, b, e, m, source, v_model) for q, y in V_OUTCOMES]
                v_main = [joint_report_probability(base["model"], b=b, e=e, m=m, c=c,
                                                   qualification=q, outcome=y) for q, y in V_OUTCOMES]
                q_ref = [_condition_probability(q, e, m, source, q_model) for q in Q_OUTCOMES]
                q_main = [condition_probability(q_raw, e=e, m=m, c=c, outcome=q) for q in Q_OUTCOMES]
                for sequence, second_main, second_ref in (("VV", v_main, v_ref), ("VQ", q_main, q_ref)):
                    float_values, decimal_values = [], []
                    for first, second in itertools.product(range(4), range(len(second_ref))):
                        value = v_main[first] * second_main[second]
                        exact = v_ref[first] * second_ref[second]
                        difference = abs(Decimal.from_float(value) - exact)
                        kernels.append({"configuration": config_name, "state": [b, e, m, c],
                                        "sequence": sequence, "outcomes": [first, second],
                                        "main": value, "decimal80": str(exact),
                                        "absolute_error": str(difference),
                                        "passed": difference <= Decimal("1e-12") and
                                        (exact != 0 or value == 0)})
                        float_values.append(value)
                        decimal_values.append(exact)
                    float_error = abs(math.fsum(float_values) - 1)
                    decimal_error = abs(sum(decimal_values) - 1)
                    normalizations.append({"configuration": config_name, "state": [b, e, m, c],
                                           "sequence": sequence, "float_error": float_error,
                                           "decimal80_error": str(decimal_error),
                                           "passed": float_error <= 1e-12 and decimal_error <= Decimal("1e-30")})

    # Identical Q rows are a likelihood equality, not equality of their priors.
    with localcontext() as ctx:
        ctx.prec = 80
        parsed = _parse_condition_model(centre)
        first = [_condition_probability(q, 1, 0, "normal", parsed) for q in Q_OUTCOMES]
        second = [_condition_probability(q, 1, 1, "degraded", parsed) for q in Q_OUTCOMES]
    checks.append({"check": "identical_condition_rows", "passed": first == second,
                   "first": list(map(str, first)), "second": list(map(str, second))})

    histories = [copy.deepcopy(base) for _ in range(6)]
    for index, category in enumerate(range(4), 1):
        histories[index]["reports"] = [_v_report(targets[0], category)]
    histories[5]["reports"] = [_v_report(targets[0], 1), _v_report(targets[1], 0, 1)]
    prior = baseline(base)
    b_queries = ["global/any_event", "global/branch_structural"] + [f"patches/{key}/event" for key in ids]
    for config_name, model in configurations.items():
        for history_index, visual in enumerate(histories):
            routes = evaluate(_payload(visual, model), f"baseline:{config_name}:{history_index}")
            old = baseline(visual)
            for route in ("main", "refined", "decimal80"):
                old_route = "main" if route != "decimal80" else "decimal80"
                tolerance = "1e-8" if route != "decimal80" else "1e-30"
                checks.append({"check": "old_baseline", "configuration": config_name,
                               "history_index": history_index, "route": route,
                               **_identity(routes[route], old[old_route], patch_ids, tolerance)})

        for count in (1, 2):
            # Fixed one/two-target V prefixes; no outcome-based selection.
            visual = histories[2] if count == 1 else histories[5]
            old = baseline(visual)
            outcome_routes = []
            for outcomes in itertools.product(Q_OUTCOMES, repeat=count):
                reports = [_q_report(key, outcome, index) for index, (key, outcome)
                           in enumerate(zip(targets[:count], outcomes))]
                tag = f"{config_name}:{count}:" + ",".join(outcomes)
                routes = evaluate(_payload(visual, model, reports), "marginal:" + tag)
                outcome_routes.append(routes)
                alone = evaluate(_payload(base, model, reports), "q_only:" + tag)
                for route in ("main", "refined", "decimal80"):
                    old_route = "main" if route != "decimal80" else "decimal80"
                    tolerance = "1e-8" if route != "decimal80" else "1e-30"
                    checks.append({"check": "q_only_b_independence", "configuration": config_name,
                                   "outcomes": outcomes, "route": route,
                                   **_identity(alone[route], prior[old_route], patch_ids, tolerance, keys=b_queries)})
                    if config_name == "null":
                        with localcontext() as ctx:
                            ctx.prec = 110
                            shift = sum((Decimal(".8" if q == Q_OUTCOMES[0] else ".1").ln()
                                         for q in outcomes), Decimal(0))
                        checks.append({"check": "null_information", "outcomes": outcomes,
                                       "route": route,
                                       **_identity(routes[route], old[old_route], patch_ids, tolerance, shift=shift)})
                    if config_name == "h1":
                        for key, outcome in zip(targets[:count], outcomes):
                            if outcome == Q_OUTCOMES[0]:
                                continue
                            result = alone[route]
                            valid = result.get("status") == "ok"
                            mass = Decimal(str(result["patches"][key]["mimic"])) if valid else None
                            checks.append({"check": "endpoint_excludes_mimic", "route": route,
                                           "outcomes": outcomes, "patch_id": key,
                                           "mimic_posterior": str(mass), "passed": valid and mass == 0})
            for route in ("main", "refined", "decimal80"):
                old_route = "main" if route != "decimal80" else "decimal80"
                tolerance = "1e-8" if route != "decimal80" else "1e-30"
                checks.append({"check": "q_marginal_recovers_visual", "configuration": config_name,
                               "target_count": count, "route": route,
                               **_marginal_identity([x[route] for x in outcome_routes],
                                                   old[old_route], patch_ids, tolerance)})

    zero = {"mimic_trigger": "0", "base_table": {
        source: {state: ["1", "0", "0"] for state in ("eligible", "ineligible")}
        for source in ("normal", "degraded")}}
    evaluate(_payload(base, zero, [_q_report(targets[0], "unresolved")]),
             "globally_unsupported_unit_probe", expected_status="model_unsupported")
    cardinality = {"configurations": (len(configurations), 4), "condition_table_rows": (len(tables), 32),
                   "local_combination_checks": (len(kernels), 1792),
                   "local_normalization_checks": (len(normalizations), 128),
                   "marginal_identity_checks": (sum(x["check"] == "q_marginal_recovers_visual" for x in checks), 24),
                   "q_only_checks": (sum(x["check"] == "q_only_b_independence" for x in checks), 144),
                   "null_information_checks": (sum(x["check"] == "null_information" for x in checks), 36),
                   "old_baseline_checks": (sum(x["check"] == "old_baseline" for x in checks), 72),
                   "endpoint_mimic_exclusion_checks": (sum(x["check"] == "endpoint_excludes_mimic" for x in checks), 42),
                   "posterior_probes": (len(cases), 121),
                   "numerical_comparisons": (len(comparisons), 480)}
    counts = {name: {"actual": actual, "expected": expected, "passed": actual == expected}
              for name, (actual, expected) in cardinality.items()}
    all_rows = checks + kernels + tables + normalizations + comparisons
    return {
        "schema_version": "h5.condition.math_checks.v1",
        "passed": all(row["passed"] for row in all_rows) and all(row["passed"] for row in counts.values()),
        "counts": counts, "posterior_probe_count": len(cases),
        "posterior_route_calls": len(cases) * 4, "probe_patch_ids": targets,
        "interpretation": "deterministic_mathematical_probes_not_independent_bridge_scenarios",
        "max_errors": {
            "local_kernel": str(max(Decimal(row["absolute_error"]) for row in kernels)),
            "local_float_normalization": max(row["float_error"] for row in normalizations),
            "local_decimal_normalization": str(max(Decimal(row["decimal80_error"]) for row in normalizations)),
            "analytic_decimal80_posterior": str(max((Decimal(row["max_posterior_error"])
                for row in checks if row.get("route") == "decimal80" and "max_posterior_error" in row), default=Decimal(0))),
            "analytic_float_posterior": str(max((Decimal(row["max_posterior_error"])
                for row in checks if row.get("route") in ("main", "refined") and "max_posterior_error" in row), default=Decimal(0))),
            "analytic_decimal80_log_evidence": str(max((Decimal(row["log_evidence_error"])
                for row in checks if row.get("route") == "decimal80" and row.get("log_evidence_error") is not None), default=Decimal(0))),
            "analytic_float_log_evidence": str(max((Decimal(row["log_evidence_error"])
                for row in checks if row.get("route") in ("main", "refined") and row.get("log_evidence_error") is not None), default=Decimal(0))),
        },
        "failed_checks": [row for row in all_rows if not row["passed"]],
        "checks": checks, "condition_table_checks": tables, "local_kernel_checks": kernels,
        "normalization_checks": normalizations, "numerical_comparisons": comparisons,
        "posterior_probes": cases,
    }


def run_math_checks(base_visual_payload):
    """Retain setup/kernel exceptions as an explicit failed-check artifact."""
    try:
        return _run_math_checks(base_visual_payload)
    except Exception as exc:
        return {"schema_version": "h5.condition.math_checks.v1", "passed": False,
                "counts": {}, "max_errors": {},
                "failed_checks": [{"check": "math_checks_exception", "passed": False,
                                   "exception_type": type(exc).__name__, "error": str(exc)}],
                "interpretation": "incomplete_math_checks_not_a_success"}
