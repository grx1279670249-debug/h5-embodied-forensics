"""Nine fixed-report M-prior sensitivity configurations; no new observations."""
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
    COMPARISONS, DEFAULT_FIXTURES, _call, _compare, _environment, _fixture_path,
    _load_json, _numerical_view, _sha256, _write_json,
)

RATES = ("0.01", "0.10", "0.30")
PROFILES = ("area", "priority_tilt", "inverse_priority_tilt")
GEOMETRY_SHA256 = "7d313da868a2d3572c85ca09b366365cbd2cc7da317af57019a3d79b0f472ee1"
REDUCED_SHA256 = "1430a4bf85d6044229b972183de96ac0f48f8624ea0bf0a38fab0fb366980502"
MANIFEST_SHA256 = "9ae657295c21e802f360fd9651b2430b074e82e372712f81c2b23812cfe17fed"
DEFAULT_GEOMETRY = Path(__file__).resolve().parents[3] / "方案重审交付/2026-10-19_H5数值路线确认/公开几何输入核查.json"
ROUTES = ("main", "refined", "decimal60", "decimal80")


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_geometry(path):
    if _sha256(path) != GEOMETRY_SHA256:
        raise ValueError("geometry source differs from the approved frozen artifact")
    source = json.loads(Path(path).read_text(), parse_float=Decimal)
    rows = sorted([{key: str(row[key]) for key in ("id", "area_m2", "priority_overlap")}
                   for row in source["patches"]], key=lambda x: x["id"])
    if _canonical_sha(rows) != REDUCED_SHA256:
        raise ValueError("geometry reduction differs from the approved public fields")
    return rows


def _weights(geometry, profile, precision=80):
    with localcontext() as ctx:
        ctx.prec = precision
        raw = {}
        for row in geometry:
            area, factor = Decimal(row["area_m2"]), 1 + Decimal(row["priority_overlap"])
            raw[row["id"]] = area if profile == "area" else (
                area * factor if profile == "priority_tilt" else area / factor)
        total = sum(raw.values())
        return {key: value / total for key, value in raw.items()}


def build_scenario(payload, raw_sha256, geometry, rate, profile):
    """Construct before inference from public geometry, never report outcomes."""
    if rate not in RATES or profile not in PROFILES:
        raise ValueError("configuration outside approved nine-cell design")
    return {
        "schema_version": "h5.mimic.scenario.v1", "origin": "offline_assumed_reports",
        "public_input_sha256": raw_sha256, "public_payload_sha256": _canonical_sha(payload),
        "geometry_sha256": GEOMETRY_SHA256, "geometry_payload_sha256": _canonical_sha(geometry),
        "geometry": copy.deepcopy(geometry), "column_mimic_probability": rate,
        "profile": profile, "weights": {k: str(v) for k, v in _weights(geometry, profile).items()},
        "extra_residual_correlation": "0",
    }


def _filtered_check(result, baseline, patch_ids, kind, threshold):
    row = {"passed": False, "identity": kind, "threshold": threshold}
    try:
        current, log_current = _numerical_view(result, patch_ids)
        previous, log_previous = _numerical_view(baseline, patch_ids)
        if kind in ("empty_B_E_C_Z", "unobserved_redistribution"):
            keys = [k for k in current if not k.endswith("/mimic")]
        elif kind == "D_B_Z":
            keys = [k for k in current if k.endswith("/event") or
                    k in ("global/any_event", "global/branch_structural")]
        else:
            raise ValueError("unknown invariant")
        with localcontext() as ctx:
            ctx.prec = 110
            maximum = max(abs(current[k]-previous[k]) for k in keys)
            log_difference = abs(log_current-log_previous)
        # D E/M/C and evidence may vary; only the specified B and Z leaves stay.
        passed = maximum <= Decimal(threshold) and (
            kind == "D_B_Z" or log_difference <= Decimal(threshold))
        row.update(checked_probability_leaves=len(keys),
                   max_probability_difference=str(maximum),
                   log_evidence_difference=str(log_difference), passed=passed)
    except (ValueError, KeyError, TypeError) as exc:
        row["error"] = str(exc)
    return row


def _prior_math(geometry, rate, profile, empty_main, empty_reference):
    row = {"rate": rate, "profile": profile, "passed": False}
    try:
        float_raw = {}
        for g in geometry:
            factor = 1 + float(g["priority_overlap"])
            area = float(g["area_m2"])
            float_raw[g["id"]] = area if profile == "area" else (
                area*factor if profile == "priority_tilt" else area/factor)
        norm = math.fsum(float_raw.values())
        fw = {k: v/norm for k, v in float_raw.items()}
        float_mu = {k: -math.expm1(math.log1p(-float(rate))*v) for k, v in fw.items()}
        p0 = math.prod(1-v for v in float_mu.values())
        p1 = p0*math.fsum(v/(1-v) for v in float_mu.values())
        with localcontext() as ctx:
            ctx.prec = 80
            dw = _weights(geometry, profile)
            log_absent = (1-Decimal(rate)).ln()
            dm = {k: 1-(log_absent*w).exp() for k, w in dw.items()}
            dp0 = Decimal(1)
            for value in dm.values():
                dp0 *= 1-value
            dp1 = dp0 * sum((v/(1-v) for v in dm.values()), Decimal(0))
            dp_ge2 = 1-dp0-dp1
            expected_count = sum(dm.values())
            decimal_norm_error = abs(sum(dw.values())-1)
            decimal_rate_error = abs(1-dp0-Decimal(rate))
            ref_error = max(abs(Decimal(empty_reference["patches"][k]["mimic"])-v)
                            for k, v in dm.items())
            main_error = max(abs(Decimal.from_float(empty_main["patches"][k]["mimic"])-v)
                             for k, v in dm.items())
        float_norm_error = abs(math.fsum(fw.values())-1)
        float_rate_error = abs(1-p0-float(rate))
        grouped = {}
        for g in geometry:
            key = (g["area_m2"], g["priority_overlap"])
            grouped.setdefault(key, []).append(g["id"])
        group_rows = [{"area_m2": key[0], "priority_overlap": key[1], "position_count": len(ids),
                       "positions": ids} for key, ids in grouped.items()]
        positive = all(0 < w < 1 for w in dw.values()) and all(0 < v < 1 for v in dm.values())
        row.update(
            passed=positive and float_norm_error <= 1e-12 and float_rate_error <= 1e-12
            and decimal_norm_error <= Decimal("1e-30") and decimal_rate_error <= Decimal("1e-30")
            and ref_error <= Decimal("1e-30") and main_error <= Decimal("1e-12"),
            weight_sum_error_float=float_norm_error, column_rate_error_float=float_rate_error,
            weight_sum_error_decimal80=str(decimal_norm_error),
            column_rate_error_decimal80=str(decimal_rate_error),
            empty_main_mimic_error=str(main_error), empty_reference_mimic_error=str(ref_error),
            positive_support=positive,
            expected_mimic_position_count=str(expected_count),
            exactly_one_mimic_probability=str(dp1), two_or_more_mimic_probability=str(dp_ge2),
            float_count_summary={"expected_count": math.fsum(float_mu.values()),
                                 "exactly_one": p1, "two_or_more": 1-p0-p1},
            geometric_groups=group_rows,
            positions={key: {"weight": str(dw[key]), "mimic_prior": str(dm[key]),
                             "float_weight": fw[key], "float_mimic_prior": float_mu[key]} for key in dw},
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _probe(payload, geometry, output):
    """Swap two unobserved weights at fixed total rate; not a bridge scenario."""
    from forensics.inference.h5_mimic import calculate_with_mimic_probabilities
    from forensics.inference.h5_mimic_reference import calculate_reference_with_mimic_probabilities
    observed = {x["patch_id"] for x in payload["reports"]}
    ids = {x["id"] for x in payload["scope"]["patches"]}
    with localcontext() as ctx:
        ctx.prec = 90
        weights = _weights(geometry, "area", 90)
        candidates = [key for key in weights if key not in observed]
        first = candidates[0]
        second = next(key for key in candidates if weights[key] != weights[first])
        after = dict(weights)
        after[first], after[second] = after[second], after[first]
        zero_log = (1-Decimal("0.10")).ln()
        before_mu = {k: str(1-(zero_log*v).exp()) for k, v in weights.items()}
        after_mu = {k: str(1-(zero_log*v).exp()) for k, v in after.items()}
        setup = {"mathematical_probe_only": True, "column_probability": "0.10",
                 "swapped_unobserved_positions": [first, second],
                 "observed_priors_unchanged": all(before_mu[k] == after_mu[k] for k in observed),
                 "full_weight_sum_difference": str(abs(sum(weights.values())-sum(after.values()))),
                 "full_payload_sha256": _canonical_sha(payload),
                 "before_mimic_priors": before_mu, "after_mimic_priors": after_mu}
    results, checks = {}, []
    for name, function, kwargs in (
        ("main", calculate_with_mimic_probabilities, {}),
        ("refined", calculate_with_mimic_probabilities, {"refined": True}),
        ("decimal60", calculate_reference_with_mimic_probabilities, {"precision": 60}),
        ("decimal80", calculate_reference_with_mimic_probabilities, {"precision": 80}),
    ):
        left = _call(function, payload, mimic_probabilities=before_mu, **kwargs)
        right = _call(function, payload, mimic_probabilities=after_mu, **kwargs)
        threshold = "1e-9" if name in ("main", "refined") else "1e-30"
        check = {"route": name, **_filtered_check(right["result"], left["result"], ids,
                                                 "unobserved_redistribution", threshold)}
        try:
            for pid in candidates:
                value = right["result"]["patches"][pid]["mimic"]
                with localcontext() as ctx:
                    ctx.prec = 110
                    error = abs((Decimal.from_float(value) if isinstance(value, float) else Decimal(value))
                                - Decimal(after_mu[pid]))
                if error > Decimal(threshold):
                    check["passed"] = False
            check["changed_unobserved_M"] = (
                right["result"]["patches"][first]["mimic"] != left["result"]["patches"][first]["mimic"])
            check["passed"] &= check["changed_unobserved_M"]
        except (KeyError, TypeError, ValueError) as exc:
            check.update(passed=False, error=str(exc))
        checks.append(check)
        results[name] = {"before": left, "after": right}
    answer = {"setup": setup, "checks": checks, "results": results,
              "passed": setup["observed_priors_unchanged"]
              and Decimal(setup["full_weight_sum_difference"]) <= Decimal("1e-30")
              and all(c["passed"] for c in checks)}
    _write_json(output / "unobserved_redistribution_probe.json", answer)
    return {"passed": answer["passed"], "checks": checks, "route_calls": 8}


def _effects(results, cases, output):
    rows = []
    for rate, profile in itertools.product(RATES, PROFILES):
        for case_id, case in cases.items():
            ids = {p["id"] for p in case["payload"]["scope"]["patches"]}
            for n in range(len(case["payload"]["reports"])+1):
                labels = {"rate": rate, "profile": profile, "public_id": case_id, "prefix": n}
                try:
                    keys = ((rate, profile), ("0.10", profile), (rate, "area"), ("0.10", "area"))
                    views = [_numerical_view(results[key][case_id][n]["decimal80"]["result"], ids)
                             for key in keys]
                    with localcontext() as ctx:
                        ctx.prec = 100
                        values = [{**v, "log_evidence": e} for v, e in views]
                        current, same_profile_center, same_rate_area, center = values
                        effects = {k: {
                            "delta_from_center": str(current[k]-center[k]),
                            "rate_effect_at_profile": str(current[k]-same_profile_center[k]),
                            "spatial_effect_at_rate": str(current[k]-same_rate_area[k]),
                            "interaction_difference_in_differences":
                                str(current[k]-same_profile_center[k]-same_rate_area[k]+center[k]),
                        } for k in current}
                    rows.append({**labels, "status": "ok", "effects": effects})
                except Exception as exc:
                    rows.append({**labels, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    _write_json(output / "effects.json", {"scale": "probabilities_except_log_evidence",
                                        "not_significance_tests": True, "rows": rows})
    return rows


def deliver(output, fixtures=DEFAULT_FIXTURES, geometry_path=DEFAULT_GEOMETRY):
    from forensics.inference.h5_mimic import infer_mimic
    from forensics.inference.h5_mimic_reference import infer_mimic_reference
    from forensics.inference.h5_offline import infer
    from forensics.inference.h5_reference import infer_reference

    output, fixtures = Path(output).resolve(), Path(fixtures).resolve()
    if output.exists() or output.is_relative_to(fixtures):
        raise ValueError("output must be a new directory outside frozen fixtures")
    geometry = load_geometry(geometry_path)
    if _sha256(fixtures/"manifest.json") != MANIFEST_SHA256:
        raise ValueError("manifest differs from frozen approved fixtures")
    manifest = _load_json(fixtures/"manifest.json")
    cases, pairs = {}, {}
    for entry in manifest["cases"]:
        cid = entry["public_id"]
        if not cid.startswith("case_") or not cid[5:].isdigit() or cid in cases:
            raise ValueError("invalid or repeated case identifier")
        public = _fixture_path(fixtures, entry["public_file"])
        private = _fixture_path(fixtures, entry["private_file"])
        if _sha256(public) != entry["public_sha256"] or _sha256(private) != entry["private_sha256"]:
            raise ValueError("frozen file digest mismatch")
        payload = _load_json(public)
        cases[cid] = {"entry": entry, "payload": payload}
        pair = _load_json(private)["private_pair_group"]
        if pair is not None:
            pairs.setdefault(pair, []).append(cid)
    if (len(cases) != 15 or len(pairs) != 6 or any(len(v) != 2 for v in pairs.values())
            or sum(len(c["payload"]["reports"])+1 for c in cases.values()) != 37):
        raise ValueError("fixed design cardinality mismatch")
    output.mkdir(parents=True)
    shutil.copytree(fixtures, output/"frozen_inputs")
    shutil.copy2(geometry_path, output/"original_public_geometry.json")
    _write_json(output/"reduced_public_geometry.json", geometry)
    scenarios = {}
    for rate, profile in itertools.product(RATES, PROFILES):
        tag = f"{profile}_p{rate}"
        for cid, case in cases.items():
            scenario = build_scenario(case["payload"], case["entry"]["public_sha256"],
                                      geometry, rate, profile)
            scenarios[(rate, profile, cid)] = scenario
            _write_json(output/"scenarios"/tag/f"{cid}.json", scenario)
    _write_json(output/"config.json", {
        "schema_version": "h5.mimic.pilot.v1", "approved_user_reply": "同意",
        "column_rates": RATES, "profiles": PROFILES, "extra_residual_correlation": "0",
        "origin": "offline_assumed_reports", "spec": "任务协议/H5假象总率与空间分配_敏感性试点确认版_v0.1.md",
        "numeric_comparisons": COMPARISONS, "all_scenarios_fixed_before_inference": True,
        "new_observation_generation": False, "physical_geometry_or_B_prior_changed": False,
    })
    environment = _environment()
    environment.update(runner_sha256=_sha256(__file__), geometry_sha256=GEOMETRY_SHA256,
                       reduced_geometry_sha256=REDUCED_SHA256,
                       fixture_manifest_sha256=MANIFEST_SHA256,
                       inference_sources={Path(inspect.getsourcefile(f)).name:
                                          _sha256(inspect.getsourcefile(f)) for f in
                                          (infer, infer_reference, infer_mimic, infer_mimic_reference)})
    _write_json(output/"environment.json", environment)
    baseline = {}
    for cid, case in cases.items():
        baseline[cid] = []
        for n in range(len(case["payload"]["reports"])+1):
            prefix = copy.deepcopy(case["payload"])
            prefix["reports"] = prefix["reports"][:n]
            paths = {"main": _call(infer, prefix), "decimal80": _call(infer_reference, prefix, precision=80)}
            baseline[cid].append(paths)
            _write_json(output/"baseline"/cid/f"prefix_{n:04d}.json", paths)
    results, comparisons, invariants = {}, [], []
    for rate, profile in itertools.product(RATES, PROFILES):
        tag = f"{profile}_p{rate}"
        results[(rate, profile)] = {}
        for cid, case in cases.items():
            payload = case["payload"]
            ids = {p["id"] for p in payload["scope"]["patches"]}
            sequence = []
            for n in range(len(payload["reports"])+1):
                kwargs = {"scenario": copy.deepcopy(scenarios[(rate, profile, cid)]), "prefix_length": n}
                paths = {"main": _call(infer_mimic, payload, **kwargs),
                         "refined": _call(infer_mimic, payload, refined=True, **kwargs),
                         "decimal60": _call(infer_mimic_reference, payload, precision=60, **kwargs),
                         "decimal80": _call(infer_mimic_reference, payload, precision=80, **kwargs)}
                sequence.append(paths)
                labels = {"rate": rate, "profile": profile, "public_id": cid, "prefix": n}
                for route, value in paths.items():
                    _write_json(output/"results"/tag/cid/f"prefix_{n:04d}"/f"{route}.json", value)
                for name, left, right, threshold in COMPARISONS:
                    comparisons.append({**labels, "comparison": name,
                                        **_compare(paths[left]["result"], paths[right]["result"], threshold, ids)})
                for route in ROUTES:
                    old_route = "main" if route in ("main", "refined") else "decimal80"
                    tolerance = "1e-9" if old_route == "main" else "1e-30"
                    if rate == "0.10" and profile == "area":
                        invariants.append({**labels, "route": route, "identity": "center_baseline",
                                           **_compare(paths[route]["result"], baseline[cid][n][old_route]["result"],
                                                      "0" if route == "main" else tolerance, ids)})
                    if n == 0:
                        invariants.append({**labels, "route": route,
                                           **_filtered_check(paths[route]["result"],
                                              baseline[cid][0][old_route]["result"], ids,
                                              "empty_B_E_C_Z", tolerance)})
                    if cid in ("case_0011", "case_0012") and n == 2:
                        invariants.append({**labels, "route": route,
                                           **_filtered_check(paths[route]["result"],
                                              baseline[cid][0][old_route]["result"], ids,
                                              "D_B_Z", tolerance)})
            results[(rate, profile)][cid] = sequence
        print(f"completed {tag}: 15 cases / 37 prefixes / 148 route calls", flush=True)
    pair_checks = []
    for (rate, profile), group in results.items():
        for pair, members in pairs.items():
            a, b = members
            ids = {p["id"] for p in cases[a]["payload"]["scope"]["patches"]}
            equal = cases[a]["entry"]["public_sha256"] == cases[b]["entry"]["public_sha256"]
            equal &= scenarios[(rate, profile, a)] == scenarios[(rate, profile, b)]
            equal &= len(group[a]) == len(group[b])
            equal &= all(_compare(left[route]["result"], right[route]["result"], "0", ids)["passed"]
                         for left, right in zip(group[a], group[b]) for route in ROUTES)
            pair_checks.append({"rate": rate, "profile": profile, "pair": pair, "passed": equal})
    priors = [_prior_math(geometry, rate, profile,
                         results[(rate, profile)]["case_0001"][0]["main"]["result"],
                         results[(rate, profile)]["case_0001"][0]["decimal80"]["result"])
              for rate, profile in itertools.product(RATES, PROFILES)]
    try:
        probe = _probe(cases["case_0015"]["payload"], geometry, output)
    except Exception as exc:
        probe = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        _write_json(output/"unobserved_redistribution_probe_failure.json", probe)
    effects = _effects(results, cases, output)
    for name, data in (("comparisons", comparisons), ("invariants", invariants),
                       ("pair_checks", pair_checks), ("prior_math_checks", priors)):
        _write_json(output/f"{name}.json", data)
    cardinality = {
        "numerical_comparisons": (len(comparisons), 1332),
        "baseline_checks": (sum(x["identity"] == "center_baseline" for x in invariants), 148),
        "empty_checks": (sum(x["identity"] == "empty_B_E_C_Z" for x in invariants), 540),
        "D_checks": (sum(x["identity"] == "D_B_Z" for x in invariants), 72),
        "pair_checks": (len(pair_checks), 54), "prior_math_configs": (len(priors), 9),
        "effects_rows": (len(effects), 333),
    }
    counts = {k: {"actual": a, "expected": e, "passed": a == e} for k, (a, e) in cardinality.items()}
    failures = {name: [x for x in rows if not x["passed"]] for name, rows in
                (("numerical", comparisons), ("invariants", invariants), ("pairs", pair_checks), ("priors", priors))}
    maxima = {}
    for name, *_ in COMPARISONS:
        selected = [x for x in comparisons if x["comparison"] == name and "error" not in x]
        maxima[name] = {field: str(max(Decimal(x[field]) for x in selected)) if selected else None
                       for field in ("max_probability_absolute_difference", "log_evidence_absolute_difference")}
    summary = {
        "schema_version": "h5.mimic.delivery.v1",
        "status": "passed" if not any(failures.values()) and probe["passed"] and
                  all(x["passed"] for x in counts.values()) and
                  all(x["status"] == "ok" for x in effects) else "failed",
        "configurations": 9, "cases": 15, "prefixes_per_config": 37, "core_route_calls": 1332,
        "baseline_route_calls": 74, "unobserved_probe": probe,
        "numerical_maxima": maxima, "cardinality_checks": counts, "failures": failures,
        "no_actual_acquisition_or_stop_decisions": True,
        "not_independent_samples_or_calibration": True,
        "extra_residual_correlation": "0",
    }
    _write_json(output/"summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    args = parser.parse_args()
    answer = deliver(args.output, args.fixtures, args.geometry)
    print(json.dumps(answer, ensure_ascii=False, indent=2))
    return 0 if answer["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
