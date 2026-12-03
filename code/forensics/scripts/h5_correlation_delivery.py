"""Fixed-input residual-correlation sensitivity pilot; no acquisition or stopping."""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal, localcontext
import hashlib
import inspect
import itertools
import json
import math
from pathlib import Path
import shutil

from .h5_offline_delivery import (
    COMPARISONS, DEFAULT_FIXTURES, _call, _compare, _decimal, _environment,
    _fixture_path, _json_bytes, _load_json, _numerical_view, _sha256, _write_json,
)

R_VALUES = ("0", "0.2", "0.5", "0.8")
VIEWS = ("same_condition", "singleton")
FROZEN_MANIFEST_SHA256 = "9ae657295c21e802f360fd9651b2430b074e82e372712f81c2b23812cfe17fed"
REPORT_TYPES = ((False, "indeterminate"), (True, "buckling_cue"),
                (True, "suspected"), (True, "local_no_detection"))


def build_grouping(payload, raw_sha256, view):
    """Predeclare groups from IDs/source/patch only, without consulting outcomes."""
    if view not in VIEWS:
        raise ValueError("unknown grouping view")
    mapping, seen = {}, {}
    for report in payload["reports"]:
        key = ((report["source_group"], report["patch_id"]) if view == "same_condition"
               else (report["id"],))
        if key not in seen:
            seen[key] = f"group_{len(seen):04d}"
        mapping[report["id"]] = seen[key]
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False).encode()
    return {
        "schema_version": "h5.correlation.grouping.v1",
        "origin": "offline_assumed_reports",
        "public_input_sha256": raw_sha256,
        "public_payload_sha256": hashlib.sha256(canonical).hexdigest(),
        "view": view, "reference_condition": "offline_reference_q80",
        "report_groups": mapping,
    }


def _invariant_check(result, baseline, patch_ids, expected_shift, threshold):
    row = {"passed": False, "expected_log_evidence_shift": str(expected_shift),
           "threshold": threshold}
    try:
        left, ll = _numerical_view(result, patch_ids)
        right, rl = _numerical_view(baseline, patch_ids)
        with localcontext() as ctx:
            ctx.prec = 110
            error = max(abs(left[k] - right[k]) for k in left)
            shift_error = abs(ll - rl - expected_shift)
        row.update(max_posterior_difference=str(error),
                   log_shift_error=str(shift_error),
                   passed=error <= Decimal(threshold) and shift_error <= Decimal(threshold))
    except (ValueError, KeyError, TypeError) as exc:
        row["error"] = str(exc)
    return row


def _expected_invariance(payload, grouping, prefix_length, r):
    if Decimal(r) == 0:
        return "independent_limit", Decimal(0)
    groups = {}
    for report in payload["reports"][:prefix_length]:
        groups.setdefault(grouping["report_groups"][report["id"]], []).append(report)
    if all(len(g) <= 1 for g in groups.values()):
        return "singleton_groups", Decimal(0)
    # An evaluation identity only; outcomes are never used to construct groups.
    if len(groups) == 1:
        reports = next(iter(groups.values()))
        categories = [(x["qualification"], x["outcome"]) for x in reports]
        if len(reports) == 2 and categories[0] != categories[1]:
            with localcontext() as ctx:
                ctx.prec = 100
                return "distinct_pair", (Decimal(1) - Decimal(r)).ln()
    return None, None


def kernel_checks(payload, output):
    """All 85 ordered sequences for each of 16 states and four strengths."""
    from forensics.inference.h5_correlation import local_log_likelihood
    from forensics.inference.h5_correlation_reference import local_likelihood_reference
    from forensics.inference.h5_offline import joint_report_probability
    from forensics.inference.h5_reference import _parse, _joint_report

    sequences = [s for n in range(4) for s in itertools.product(range(4), repeat=n)]
    probability_tables = []
    with localcontext() as ctx:
        ctx.prec = 80
        reference_model = _parse(payload)[4]
        for b, e, m, c in itertools.product(range(2), repeat=4):
            primary = [joint_report_probability(
                payload["model"], b=b, e=e, m=m, c=c, qualification=q, outcome=y)
                for q, y in REPORT_TYPES]
            reference = [str(_joint_report(q, y, b, e, m, ("normal", "degraded")[c],
                                          reference_model)) for q, y in REPORT_TYPES]
            probability_tables.append(({"B": b, "E": e, "M": m, "C": c}, primary, reference))
    # Support-face probes are mathematical inputs, not added bridge scenarios.
    for label, p in (("single_support", ["0", "1", "0", "0"]),
                     ("one_zero", ["0.2", "0", "0.3", "0.5"])):
        probability_tables.append(({"boundary_probe": label}, list(map(float, p)), p))
    rows, normalization = [], []
    max_main_ref = Decimal(0)
    max_ref_diff = Decimal(0)
    max_permutation = 0.
    for state, primary, reference in probability_tables:
        for r in R_VALUES:
            values = {n: [] for n in range(4)}
            counts_seen = {}
            for seq in sequences:
                try:
                    log_value = local_log_likelihood(primary, seq, r)
                    value = math.exp(log_value) if log_value != -math.inf else 0.
                    d60 = local_likelihood_reference(reference, seq, r, precision=60)
                    d80 = local_likelihood_reference(reference, seq, r, precision=80)
                    if not math.isfinite(value) or not d60.is_finite() or not d80.is_finite():
                        raise ArithmeticError("nonfinite local likelihood")
                except Exception as exc:
                    rows.append({"state": state, "r": r, "sequence": seq, "passed": False,
                                 "error": f"{type(exc).__name__}: {exc}"})
                    continue
                with localcontext() as ctx:
                    ctx.prec = 110
                    main_error = abs(Decimal.from_float(value) - d80)
                    ref_error = abs(d60 - d80)
                max_main_ref = max(max_main_ref, main_error)
                max_ref_diff = max(max_ref_diff, ref_error)
                counts = tuple(seq.count(k) for k in range(4))
                earlier = counts_seen.setdefault(counts, value)
                perm_error = abs(value - earlier)
                max_permutation = max(max_permutation, perm_error)
                zero_expected = any(Decimal(reference[k]) == 0 for k in seq)
                passed = (main_error <= Decimal("1e-12") and ref_error <= Decimal("1e-30")
                          and perm_error <= 1e-12
                          and (not zero_expected or value == d60 == d80 == 0))
                rows.append({"state": state, "r": r, "sequence": seq, "main": value,
                             "decimal60": str(d60), "decimal80": str(d80), "passed": passed})
                values[len(seq)].append((value, d80))
            for n, items in values.items():
                with localcontext() as ctx:
                    ctx.prec = 100
                    dec_error = abs(sum((x[1] for x in items), Decimal(0)) - 1)
                float_error = abs(math.fsum(x[0] for x in items) - 1)
                normalization.append({"state": state, "r": r, "length": n,
                                      "float_error": float_error, "decimal80_error": str(dec_error),
                                      "evaluated_sequences": len(items),
                                      "passed": len(items) == 4**n and float_error <= 1e-12
                                      and dec_error <= Decimal("1e-30")})
    summary = {
        "passed": all(x["passed"] for x in rows + normalization),
        "ordered_sequences_per_state_and_strength": len(sequences),
        "hidden_states": 16, "strengths": 4, "state_sequence_configs": 16 * 4 * len(sequences),
        "additional_boundary_probe_configs": 2 * 4 * len(sequences),
        "max_main_decimal80_difference": str(max_main_ref),
        "max_decimal60_decimal80_difference": str(max_ref_diff),
        "max_permutation_difference": max_permutation,
        "max_float_normalization_error": max(x["float_error"] for x in normalization),
        "failed_sequences": [x for x in rows if not x["passed"]],
        "interpretation": "local_likelihood_math_only_not_independent_scenarios",
    }
    _write_json(output / "local_kernel_checks.json", {"summary": summary, "normalization": normalization,
                                                     "sequences": rows})
    return summary


def _triple_checks(cases, baseline, results):
    checks = []
    for case_id, case in cases.items():
        reports = case["payload"]["reports"]
        if len(reports) != 3 or len({(x["patch_id"], x["qualification"], x["outcome"])
                                    for x in reports}) != 1:
            continue
        ids = {p["id"] for p in case["payload"]["scope"]["patches"]}
        for r in R_VALUES:
            row = {"public_id": case_id, "r": r, "passed": False}
            try:
                with localcontext() as ctx:
                    ctx.prec = 100
                    v = Decimal(r)
                    coefficients = (2*v*v/(1+v), 3*v*(1-v)/(1+v), (1-v)**2/(1+v))
                    old = [_numerical_view(baseline[case_id][n]["decimal80"]["result"], ids)
                           for n in (1, 2, 3)]
                    weights = [coef * log_e.exp() for coef, (_, log_e) in zip(coefficients, old)]
                    evidence = sum(weights)
                    expected = {k: sum(w*o[0][k] for w, o in zip(weights, old))/evidence
                                for k in old[0][0]}
                    new, new_log = _numerical_view(
                        results[("same_condition", r)][case_id][3]["decimal80"]["result"], ids)
                    difference = max(abs(new[k]-expected[k]) for k in new)
                    log_difference = abs(new_log-evidence.ln())
                    row.update(max_posterior_difference=str(difference),
                               log_evidence_difference=str(log_difference),
                               passed=difference <= Decimal("1e-30") and
                               log_difference <= Decimal("1e-30"))
            except (ValueError, KeyError, TypeError) as exc:
                row["error"] = str(exc)
            checks.append(row)
    return checks


def deliver(output, fixtures=DEFAULT_FIXTURES):
    from forensics.inference.h5_correlation import infer_correlated
    from forensics.inference.h5_correlation_reference import infer_correlated_reference
    from forensics.inference.h5_offline import infer
    from forensics.inference.h5_reference import infer_reference

    output, fixtures = Path(output).resolve(), Path(fixtures).resolve()
    if output.exists() or output.is_relative_to(fixtures):
        raise ValueError("output must be a new directory outside frozen fixtures")
    manifest = _load_json(fixtures / "manifest.json")
    if _sha256(fixtures / "manifest.json") != FROZEN_MANIFEST_SHA256:
        raise ValueError("manifest differs from the approved frozen input manifest")
    if len(manifest["cases"]) != 15:
        raise ValueError("expected all fifteen fixed variants")
    cases, pairs = {}, {}
    for entry in manifest["cases"]:
        key = entry["public_id"]
        if not key.startswith("case_") or not key[5:].isdigit() or key in cases:
            raise ValueError("invalid or duplicate case identifier")
        public_path = _fixture_path(fixtures, entry["public_file"])
        private_path = _fixture_path(fixtures, entry["private_file"])
        if any(_sha256(path) != entry[field] for path, field in
               ((public_path, "public_sha256"), (private_path, "private_sha256"))):
            raise ValueError("frozen input digest mismatch")
        payload = _load_json(public_path)
        cases[key] = {"payload": payload, "entry": entry,
                      "groups": {v: build_grouping(payload, entry["public_sha256"], v) for v in VIEWS}}
        # Private grouping is used only in the post-hoc isolation audit.
        pair = _load_json(private_path)["private_pair_group"]
        if pair is not None:
            pairs.setdefault(pair, []).append(key)
    if (len(pairs) != 6 or any(len(members) != 2 for members in pairs.values())
            or sum(len(c["payload"]["reports"])+1 for c in cases.values()) != 37):
        raise ValueError("frozen design shape mismatch")
    output.mkdir(parents=True)
    shutil.copytree(fixtures, output / "frozen_inputs")
    # Save every grouping/config before any inference runs.
    for case_id, case in cases.items():
        for view, grouping in case["groups"].items():
            _write_json(output / "groupings" / view / f"{case_id}.json", grouping)
    config = {"schema_version": "h5.correlation.pilot.v1", "r_values": R_VALUES, "views": VIEWS,
              "origin": "offline_assumed_reports", "approved_user_reply": "同意",
              "spec": "任务协议/H5残余相关敏感性_试点规格确认版_v0.1.md",
              "conditional_independence_between_new_group_effects": True,
              "uniform_r_across_hidden_states": True,
              "comparisons": COMPARISONS, "grouping_predeclared": True}
    _write_json(output / "config.json", config)
    environment = _environment()
    environment.update(runner_sha256=_sha256(__file__),
                       fixture_manifest_sha256=_sha256(fixtures / "manifest.json"),
                       inference_sources={Path(inspect.getsourcefile(f)).name:
                                          _sha256(inspect.getsourcefile(f))
                                          for f in (infer, infer_reference, infer_correlated,
                                                    infer_correlated_reference)})
    _write_json(output / "environment.json", environment)
    baseline, results, comparisons, invariants, deltas = {}, {}, [], [], []
    for case_id, case in cases.items():
        baseline[case_id] = []
        payload = case["payload"]
        for n in range(len(payload["reports"])+1):
            prefix = copy.deepcopy(payload)
            prefix["reports"] = prefix["reports"][:n]
            row = {"main": _call(infer, prefix), "decimal80": _call(infer_reference, prefix, precision=80)}
            baseline[case_id].append(row)
            _write_json(output / "baseline" / case_id / f"prefix_{n:04d}.json", row)
    for view in VIEWS:
        for r in R_VALUES:
            tag = f"{view}_r{r}"
            results[(view, r)] = {}
            for case_id, case in cases.items():
                payload, grouping = case["payload"], case["groups"][view]
                ids = {p["id"] for p in payload["scope"]["patches"]}
                history = []
                for n in range(len(payload["reports"])+1):
                    kwargs = {"grouping": copy.deepcopy(grouping), "r": r, "prefix_length": n}
                    paths = {
                        "main": _call(infer_correlated, payload, **kwargs),
                        "refined": _call(infer_correlated, payload, refined=True, **kwargs),
                        "decimal60": _call(infer_correlated_reference, payload, precision=60, **kwargs),
                        "decimal80": _call(infer_correlated_reference, payload, precision=80, **kwargs),
                    }
                    history.append(paths)
                    prefix_dir = output / "results" / tag / case_id / f"prefix_{n:04d}"
                    for route, result in paths.items():
                        _write_json(prefix_dir / (route + ".json"), result)
                    labels = {"view": view, "r": r, "public_id": case_id, "prefix_length": n}
                    for name, left, right, threshold in COMPARISONS:
                        comparisons.append({**labels, "comparison": name,
                                            **_compare(paths[left]["result"], paths[right]["result"],
                                                       threshold, ids)})
                    reason, shift = _expected_invariance(payload, grouping, n, r)
                    if reason:
                        for route in paths:
                            old_route = "main" if route in ("main", "refined") else "decimal80"
                            threshold = "0" if route == "main" and r == "0" else (
                                "1e-9" if old_route == "main" else "1e-30")
                            invariants.append({**labels, "route": route, "identity": reason,
                                               **_invariant_check(paths[route]["result"],
                                                  baseline[case_id][n][old_route]["result"],
                                                  ids, shift, threshold)})
                    try:
                        new, le = _numerical_view(paths["decimal80"]["result"], ids)
                        old, old_le = _numerical_view(baseline[case_id][n]["decimal80"]["result"], ids)
                        with localcontext() as ctx:
                            ctx.prec = 100
                            delta = {key: str(new[key]-old[key]) for key in new}
                            log_delta = str(le-old_le)
                        deltas.append({**labels, "status": "ok", "posterior_delta": delta,
                                       "log_evidence_delta": log_delta})
                    except (ValueError, KeyError, TypeError) as exc:
                        deltas.append({**labels, "status": "failed", "error": str(exc)})
                results[(view, r)][case_id] = history
            print(f"completed {tag}: 15 cases / 37 prefixes / 148 route calls", flush=True)
    pair_checks = []
    for (view, r), config_results in results.items():
        for pair, members in sorted(pairs.items()):
            a, b = members
            ids = {p["id"] for p in cases[a]["payload"]["scope"]["patches"]}
            equal = cases[a]["entry"]["public_sha256"] == cases[b]["entry"]["public_sha256"]
            equal &= cases[a]["groups"][view] == cases[b]["groups"][view]
            equal &= len(config_results[a]) == len(config_results[b])
            tests = [_compare(left[route]["result"], right[route]["result"], "0", ids)["passed"]
                     for left, right in zip(config_results[a], config_results[b])
                     for route in ("main", "refined", "decimal60", "decimal80")]
            pair_checks.append({"view": view, "r": r, "pair": pair, "members": members,
                                "passed": equal and all(tests)})
    triples = _triple_checks(cases, baseline, results)
    try:
        kernels = kernel_checks(next(iter(cases.values()))["payload"], output)
    except Exception as exc:
        kernels = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        _write_json(output / "local_kernel_failure.json", kernels)
    for filename, obj in (("comparisons", comparisons), ("invariants", invariants),
                          ("pair_checks", pair_checks), ("triple_identity_checks", triples),
                          ("baseline_deltas", deltas)):
        _write_json(output / (filename + ".json"), obj)
    failures = {name: [r for r in rows if not r["passed"]] for name, rows in
                (("numerical", comparisons), ("invariance", invariants),
                 ("pairs", pair_checks), ("triples", triples))}
    maxima = {}
    for name, *_ in COMPARISONS:
        rows = [x for x in comparisons if x["comparison"] == name and "error" not in x]
        maxima[name] = {field: str(max(Decimal(x[field]) for x in rows)) if rows else None
                       for field in ("max_probability_absolute_difference", "log_evidence_absolute_difference")}
    counts = {
        "numerical_comparisons": (len(comparisons), 1184),
        "invariance_checks": (len(invariants), 1136),
        "distinct_pair_checks": (sum(x["identity"] == "distinct_pair" for x in invariants), 24),
        "triple_checks": (len(triples), 8),
        "pair_checks": (len(pair_checks), 48),
        "configuration_prefixes": (len(deltas), 296),
    }
    cardinality = {key: {"actual": actual, "expected": expected, "passed": actual == expected}
                   for key, (actual, expected) in counts.items()}
    passed = (not any(failures.values()) and kernels["passed"]
              and all(x["passed"] for x in cardinality.values())
              and all(x["status"] == "ok" for x in deltas))
    summary = {
        "schema_version": "h5.correlation.delivery.v1", "status": "passed" if passed else "failed",
        "case_variants": 15, "prefixes_per_configuration": 37, "configurations": 8,
        "correlated_route_calls": 1184, "baseline_route_calls": 74,
        "numerical_comparisons": len(comparisons), "invariance_checks": len(invariants),
        "paired_configuration_checks": len(pair_checks), "triple_identity_checks": len(triples),
        "local_kernel": kernels, "numerical_maxima": maxima, "failures": failures,
        "cardinality_checks": cardinality,
        "no_actual_acquisition_or_stop_decisions": True, "not_an_effectiveness_or_calibration_study": True,
    }
    _write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    args = parser.parse_args()
    result = deliver(args.output, args.fixtures)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
