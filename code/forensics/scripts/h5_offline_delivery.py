"""Run the frozen H5 report fixtures without actions, a simulator, or stopping.

All four numerical paths receive only the same public dictionary. Private
designs are used solely by the delivery harness to check paired inputs/outputs.
These purpose-built fixtures are not independent samples or an effectiveness
benchmark. An input prefix ending is not a task completion or stop decision.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
from importlib import metadata
import inspect
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time


DEFAULT_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "h5_offline_v1"
ROUTES = ("main", "refined", "decimal60", "decimal80")
COMPARISONS = (
    ("main_vs_refined", "main", "refined", "1e-9"),
    ("main_vs_decimal80", "main", "decimal80", "1e-8"),
    ("refined_vs_decimal80", "refined", "decimal80", "1e-8"),
    ("decimal60_vs_decimal80", "decimal60", "decimal80", "1e-30"),
)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode("utf-8")


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fixture_path(root, relative):
    if not isinstance(relative, str):
        raise ValueError("fixture path must be a relative string")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or Path(relative).is_absolute():
        raise ValueError("fixture path escapes the frozen input directory")
    return path


def _decimal(value):
    if isinstance(value, bool):
        raise ValueError("boolean cannot be a numerical result")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite floating result")
        result = Decimal.from_float(value)
    elif isinstance(value, (str, int, Decimal)):
        try:
            result = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("invalid numerical result") from exc
    else:
        raise ValueError("unsupported numerical result type")
    if not result.is_finite():
        raise ValueError("non-finite decimal result")
    return result


def _flatten(value, prefix):
    if isinstance(value, dict):
        result = {}
        for key in sorted(value):
            result.update(_flatten(value[key], prefix + "/" + key))
        return result
    return {prefix: _decimal(value)}


def _numerical_view(result, patch_ids):
    if not isinstance(result, dict):
        raise ValueError("route result must be a dictionary")
    if result.get("status") != "ok":
        raise ValueError("route did not return status=ok: " + str(result.get("status")))
    if set(result.get("patches", {})) != patch_ids:
        raise ValueError("result does not cover the complete fixed patch scope")
    expected_global = {"any_event", "branch_structural", "source_degraded", "branch_source"}
    if set(result.get("global", {})) != expected_global:
        raise ValueError("global posterior fields do not match the public contract")
    if set(result["global"]["branch_source"]) != {"S_normal", "S_degraded", "F_normal", "F_degraded"}:
        raise ValueError("branch/source posterior fields are incomplete")
    for posterior in result["patches"].values():
        if set(posterior) != {"event", "eligible", "mimic"}:
            raise ValueError("local posterior fields are incomplete")
    probabilities = _flatten(result["global"], "global")
    probabilities.update(_flatten(result["patches"], "patches"))
    if any(not Decimal(0) <= value <= Decimal(1) for value in probabilities.values()):
        raise ValueError("posterior lies outside [0,1]; no clipping is permitted")
    return probabilities, _decimal(result["log_evidence"])


def _compare(left, right, threshold, patch_ids):
    row = {"threshold": threshold, "passed": False}
    try:
        left_values, left_log = _numerical_view(left, patch_ids)
        right_values, right_log = _numerical_view(right, patch_ids)
        if left_values.keys() != right_values.keys():
            raise ValueError("posterior leaf keys differ")
        # The Decimal 60/80 comparison never passes through float. Binary
        # outputs are represented exactly by Decimal.from_float as well.
        with localcontext() as context:
            context.prec = 110
            differences = {key: abs(left_values[key] - right_values[key]) for key in left_values}
            worst = max(differences, key=differences.get)
            max_probability = differences[worst]
            log_difference = abs(left_log - right_log)
            row.update(probability_leaf_count=len(differences), worst_probability_path=worst,
                       max_probability_absolute_difference=str(max_probability),
                       log_evidence_absolute_difference=str(log_difference),
                       passed=max_probability <= Decimal(threshold) and log_difference <= Decimal(threshold))
    except (ValueError, KeyError, TypeError, InvalidOperation) as exc:
        row["error"] = str(exc)
    return row


def _call(function, payload, **kwargs):
    # A fresh public-only dictionary for every call prevents accidental
    # cross-route mutation. No private fixture or case identifier is passed.
    started = time.perf_counter()
    try:
        result = function(copy.deepcopy(payload), **kwargs)
        if not isinstance(result, dict):
            raise TypeError("inference result must be a dictionary")
        # Check serializability before accepting a path as recorded.
        _json_bytes(result)
    except Exception as exc:  # preserve failures and continue other fixtures
        result = {"status": "runner_exception", "diagnostics": {
            "exception_type": type(exc).__name__, "message": str(exc)}}
    return {"result": result, "wall_time_s": time.perf_counter() - started}


def _environment():
    packages = {}
    for name in ("numpy", "scipy"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "packages": packages,
            "runner_sha256": _sha256(__file__), "no_simulator_or_action_execution": True}


def _pair_checks(pair_groups, cases, all_results):
    checks = []
    for group in sorted(pair_groups):
        members = pair_groups[group]
        check = {"private_pair_group": group, "cases": members, "passed": False}
        if len(members) != 2:
            check["error"] = "a private pair must contain exactly two cases"
            checks.append(check)
            continue
        first, second = members
        identical = cases[first]["public_bytes"] == cases[second]["public_bytes"]
        check["public_bytes_identical"] = identical
        numerical_equal = True
        details = []
        if len(all_results[first]) != len(all_results[second]):
            numerical_equal = False
        else:
            patch_ids = {patch["id"] for patch in cases[first]["payload"]["scope"]["patches"]}
            for prefix, (left, right) in enumerate(zip(all_results[first], all_results[second])):
                for route in ROUTES:
                    comparison = _compare(left[route]["result"], right[route]["result"], "0", patch_ids)
                    numerical_equal = numerical_equal and comparison["passed"]
                    if not comparison["passed"]:
                        details.append({"prefix_length": prefix, "route": route, **comparison})
        check.update(numerical_outputs_identical=numerical_equal,
                     passed=identical and numerical_equal, failures=details)
        checks.append(check)
    return checks


def deliver(output, fixtures=DEFAULT_FIXTURES):
    """Run each case/prefix independently and preserve all results and errors."""
    fixtures = Path(fixtures).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(fixtures):
        raise ValueError("output must not be inside the frozen fixture directory")
    if output.exists():
        raise FileExistsError("refuse overwrite: " + str(output))
    manifest_path = fixtures / "manifest.json"
    manifest = _load_json(manifest_path)
    entries = manifest["cases"]
    if len(entries) != 15 or len({entry["public_id"] for entry in entries}) != 15:
        raise ValueError("expected the frozen fifteen uniquely named design variants")
    cases = {}
    pair_groups = {}
    for entry in entries:
        case_id = entry["public_id"]
        if not case_id.startswith("case_") or not case_id[5:].isdigit():
            raise ValueError("case output names must be neutral identifiers")
        public_path = _fixture_path(fixtures, entry["public_file"])
        private_path = _fixture_path(fixtures, entry["private_file"])
        if _sha256(public_path) != entry["public_sha256"] or _sha256(private_path) != entry["private_sha256"]:
            raise ValueError("frozen fixture digest mismatch: " + case_id)
        payload = _load_json(public_path)
        private = _load_json(private_path)
        cases[case_id] = {"payload": payload, "public_bytes": public_path.read_bytes(), "entry": entry}
        group = private["private_pair_group"]
        if group is not None:
            pair_groups.setdefault(group, []).append(case_id)
    if len(pair_groups) != 6:
        raise ValueError("expected the six frozen private pair groups")

    output.mkdir(parents=True)
    shutil.copytree(fixtures, output / "frozen_inputs")
    environment = _environment()
    environment.update(fixtures_manifest_sha256=_sha256(manifest_path),
                       output=str(output), fixture_source=str(fixtures))
    _write_json(output / "environment.json", environment)
    try:
        from forensics.inference.h5_offline import infer
        from forensics.inference.h5_reference import infer_reference
    except Exception as exc:
        failure = {"status": "setup_failure", "exception_type": type(exc).__name__, "message": str(exc)}
        _write_json(output / "setup_failure.json", failure)
        return failure
    environment["inference_code"] = {}
    for name, function in (("main", infer), ("reference", infer_reference)):
        source = inspect.getsourcefile(function)
        environment["inference_code"][name] = {"path": source, "sha256": _sha256(source) if source else None}
    inference_directory = Path(inspect.getsourcefile(infer)).resolve().parent
    environment["inference_source_files"] = {
        path.name: _sha256(path) for path in sorted(inference_directory.glob("*.py"))}
    _write_json(output / "environment.json", environment)

    all_results = {}
    differences = []
    prefix_checks = []
    for entry in entries:
        case_id = entry["public_id"]
        payload = cases[case_id]["payload"]
        patch_ids = {patch["id"] for patch in payload["scope"]["patches"]}
        all_results[case_id] = []
        for length in range(len(payload["reports"]) + 1):
            prefix = copy.deepcopy(payload)
            prefix["reports"] = prefix["reports"][:length]
            results = {
                "main": _call(infer, prefix, refined=False),
                "refined": _call(infer, prefix, refined=True),
                "decimal60": _call(infer_reference, prefix, precision=60),
                "decimal80": _call(infer_reference, prefix, precision=80),
            }
            all_results[case_id].append(results)
            prefix_dir = output / "results" / case_id / f"prefix_{length:04d}"
            for route, result in results.items():
                _write_json(prefix_dir / (route + ".json"), result)
            comparisons = []
            for name, left, right, threshold in COMPARISONS:
                row = {"public_id": case_id, "prefix_length": length, "comparison": name,
                       **_compare(results[left]["result"], results[right]["result"], threshold, patch_ids)}
                comparisons.append(row)
                differences.append(row)
            prefix_check = {"public_id": case_id, "prefix_length": length,
                            "public_prefix_sha256": hashlib.sha256(_json_bytes(prefix)).hexdigest(),
                            "route_statuses": {name: result["result"].get("status") for name, result in results.items()},
                            "passed": all(row["passed"] for row in comparisons)}
            prefix_checks.append(prefix_check)
            _write_json(prefix_dir / "comparison.json", {**prefix_check, "comparisons": comparisons})

    paired = _pair_checks(pair_groups, cases, all_results)
    _write_json(output / "private_pair_checks.json", paired)
    _write_json(output / "differences.json", differences)
    fields = ["public_id", "prefix_length", "comparison", "threshold", "passed",
              "probability_leaf_count", "worst_probability_path", "max_probability_absolute_difference",
              "log_evidence_absolute_difference", "error"]
    with (output / "differences.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(differences)
    summary = {
        "schema_version": "h5.offline.delivery.v1",
        "status": "passed" if all(row["passed"] for row in prefix_checks + paired) else "failed",
        "cases": len(entries), "prefixes_including_empty": len(prefix_checks),
        "numerical_route_calls": len(prefix_checks) * len(ROUTES),
        "comparisons": len(differences), "paired_groups": len(paired),
        "failed_prefixes": [row for row in prefix_checks if not row["passed"]],
        "failed_pair_groups": [row for row in paired if not row["passed"]],
        "interpretation": "numerical_consistency_of_fixed_public_report_inputs_only",
        "no_actual_acquisition_or_stop_decisions": True,
        "not_independent_samples_or_error_rate_estimates": True,
        "scope_patch_count": len(cases[entries[0]["public_id"]]["payload"]["scope"]["patches"]),
    }
    _write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    args = parser.parse_args()
    summary = deliver(args.output, args.fixtures)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
