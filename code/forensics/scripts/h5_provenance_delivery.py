"""Deliver synthetic H5 provenance/projection checks without executing actions.

The source records are explicit fixtures, not images, sensor exposures, or
simulator runs. Frozen numerical parameters and the original fifteen fixtures
are preserved. Only declared ready checkpoints request posterior comparisons.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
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


PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = PACKAGE / "fixtures" / "h5_provenance_v1"
OLD_FIXTURES = PACKAGE / "fixtures" / "h5_offline_v1"
REPORT_FIELDS = ("patch_id", "source_group", "repeat_group", "modality", "quality", "qualification", "outcome")


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode("utf-8")


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_bytes(value))


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tree_hashes(directory):
    directory = Path(directory)
    return {str(path.relative_to(directory)): _hash(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _within(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("fixture references must be relative paths")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("fixture reference escapes its package")
    return path


def _guard(label, function, errors, *args, **kwargs):
    try:
        result = function(*args, **kwargs)
        _bytes(result)
        return result
    except Exception as exc:
        error = {"operation": label, "exception_type": type(exc).__name__, "message": str(exc)}
        errors.append(error)
        return {"runner_exception": error}


def _report_meanings(reports):
    if not isinstance(reports, list):
        raise ValueError("projected reports must be a list")
    meanings = [{key: report[key] for key in REPORT_FIELDS} for report in reports]
    # Preserve multiplicity: two distinct acquisitions can have equal meanings.
    return sorted(meanings, key=lambda item: json.dumps(item, sort_keys=True))


def _flatten(value, prefix):
    if isinstance(value, dict):
        result = {}
        for key in sorted(value):
            result.update(_flatten(value[key], prefix + "/" + key))
        return result
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("posterior result is not finite numeric data")
    return {prefix: value}


def _posterior_view(result, patch_ids):
    if not isinstance(result, dict) or result.get("status") != "ok":
        raise ValueError("posterior status is not ok")
    if set(result.get("patches", {})) != patch_ids:
        raise ValueError("posterior lost the complete 144-patch scope")
    values = _flatten(result["global"], "global")
    values.update(_flatten(result["patches"], "patches"))
    values.update(_flatten(result["log_evidence"], "log_evidence"))
    return values


def _compare_posteriors(left, right, patch_ids):
    try:
        a, b = _posterior_view(left, patch_ids), _posterior_view(right, patch_ids)
        if a.keys() != b.keys():
            raise ValueError("posterior numeric fields differ")
        deltas = {key: abs(a[key] - b[key]) for key in a}
        worst = max(deltas, key=deltas.get)
        return {"passed": a == b, "comparison": "exact_numeric_fields_for_same_report_meanings",
                "numeric_fields": len(deltas), "maximum_absolute_difference": deltas[worst],
                "worst_path": worst}
    except (ValueError, KeyError, TypeError) as exc:
        return {"passed": False, "error": str(exc)}


def _snapshot_rows(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and isinstance(value.get("snapshots"), list):
        return value["snapshots"]
    raise ValueError("snapshot history must be a list")


def _checkpoint(check, projection, ledger, base, infer, errors, saved_snapshots):
    result = {"name": check["name"], "after_step": check["after_step"],
              "expected_status": check["expected_status"], "actual_status": projection.get("status"),
              "checks": {"status": projection.get("status") == check["expected_status"]}}
    tests = result["checks"]
    tests["issues_recorded"] = len(projection.get("issues", [])) >= check.get("minimum_issue_count", 0)
    counts = projection.get("counts", {})
    for name, expected in check.get("expected_counts", {}).items():
        tests["count/" + name] = counts.get(name) == expected
    if "expected_reports" in check:
        try:
            actual = projection.get("payload", {}).get("reports")
            tests["selected_report_meanings"] = _report_meanings(actual) == _report_meanings(check["expected_reports"])
            result["projected_report_meanings"] = _report_meanings(actual)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            tests["selected_report_meanings"] = False
            result["report_error"] = str(exc)

    if check.get("require_previous_snapshots_not_current"):
        history = _guard("snapshots_at_conflict", ledger.snapshots, errors)
        try:
            rows = {row["snapshot_id"]: row for row in _snapshot_rows(history)}
            previous_ids = [snapshot["snapshot_id"] for snapshot in saved_snapshots.values()
                            if "snapshot_id" in snapshot]
            tests["previous_snapshots_not_current"] = bool(previous_ids) and all(
                sid in rows and rows[sid].get("current") is False for sid in previous_ids)
        except (ValueError, KeyError, TypeError) as exc:
            tests["previous_snapshots_not_current"] = False
            result["snapshot_history_error"] = str(exc)
        result["snapshot_history_after_conflict"] = history

    if check.get("compute_posterior"):
        # Never ask for new inference on a pending/conflicted/out-of-scope
        # projection; the validity gate remains visible in the delivery log.
        if projection.get("status") != "ready":
            tests["posterior_comparison"] = False
            result["posterior_skipped"] = "projection_not_ready"
        else:
            snapshot = _guard("infer_snapshot", ledger.infer_snapshot, errors)
            saved_snapshots[check["name"]] = snapshot
            result["snapshot"] = snapshot
            tests["snapshot_current"] = snapshot.get("current") is True
            expected = copy.deepcopy(base)
            expected["reports"] = [dict(item, id=f'expected_r{index:04d}')
                                   for index, item in enumerate(check["expected_reports"], 1)]
            expected_result = _guard("direct_expected_report_inference", infer, errors, expected)
            result["expected_public_payload_sha256"] = hashlib.sha256(_bytes(expected)).hexdigest()
            result["direct_expected_posterior"] = expected_result
            comparison = _compare_posteriors(snapshot.get("posterior"), expected_result,
                                              {patch["id"] for patch in base["scope"]["patches"]})
            result["posterior_comparison"] = comparison
            tests["posterior_comparison"] = comparison["passed"]
    result["passed"] = all(tests.values())
    return result


def _environment():
    versions = {}
    for name in ("numpy", "scipy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": versions, "runner_sha256": _hash(__file__),
            "actual_actions_or_sensor_acquisitions": 0, "images_generated": False}


def deliver(output, fixtures=DEFAULT_FIXTURES):
    output, fixtures = Path(output).resolve(), Path(fixtures).resolve()
    if output.exists():
        raise FileExistsError("refuse overwrite: " + str(output))
    if output.is_relative_to(fixtures) or output.is_relative_to(OLD_FIXTURES):
        raise ValueError("output must not be inside either frozen fixture package")
    manifest_path = fixtures / "manifest.json"
    manifest = _read(manifest_path)
    base_path = _within(fixtures, manifest["base_payload"])
    profile_path = _within(fixtures, manifest["profile"])
    if _hash(base_path) != manifest["base_payload_sha256"] or _hash(profile_path) != manifest["profile_sha256"]:
        raise ValueError("frozen base/profile digest mismatch")
    base, profile = _read(base_path), _read(profile_path)
    if base.get("reports") != []:
        raise ValueError("provenance delivery must start with an empty report history")
    old_expected = _read(_within(fixtures, manifest["old_fixture_integrity"]))["files"]
    old_before = _tree_hashes(OLD_FIXTURES)
    if old_before != old_expected:
        raise ValueError("the original fifteen-case fixture package differs from its recorded baseline")
    loaded = []
    for item in manifest["cases"]:
        cid = item["id"]
        if not cid.startswith("case_") or not cid[5:].isdigit():
            raise ValueError("case output directory must use a neutral ID")
        path = _within(fixtures, item["file"])
        if _hash(path) != item["sha256"]:
            raise ValueError("source fixture digest mismatch: " + cid)
        loaded.append((cid, _read(path)))
    if len(loaded) != manifest["case_count"] or len({cid for cid, _ in loaded}) != len(loaded):
        raise ValueError("fixture case inventory is inconsistent")

    output.mkdir(parents=True)
    shutil.copytree(fixtures, output / "frozen_inputs")
    environment = _environment()
    environment["fixture_manifest_sha256"] = _hash(manifest_path)
    _write(output / "environment.json", environment)
    try:
        from forensics.evidence.h5_provenance import ProvenanceLedger
        from forensics.inference.h5_offline import infer
    except Exception as exc:
        failure = {"status": "setup_failure", "exception_type": type(exc).__name__, "message": str(exc)}
        _write(output / "setup_failure.json", failure)
        return failure
    source_paths = {Path(__file__).resolve(), Path(inspect.getsourcefile(ProvenanceLedger)).resolve()}
    source_paths.update((PACKAGE / "inference").glob("*.py"))
    environment["source_code_sha256"] = {str(path.relative_to(PACKAGE)): _hash(path) for path in sorted(source_paths)}
    _write(output / "environment.json", environment)
    case_summaries = []
    all_checkpoints = []
    started = time.perf_counter()
    for cid, fixture in loaded:
        case_dir = output / "cases" / cid
        errors, saved_snapshots, checkpoints = [], {}, []
        ledger = ProvenanceLedger(copy.deepcopy(base), scope_ref=fixture["scope_ref"], profile=copy.deepcopy(profile))
        by_step = {}
        for check in fixture["checkpoints"]:
            by_step.setdefault(check["after_step"], []).append(check)
        if any(step < 1 or step > len(fixture["events"]) for step in by_step):
            raise ValueError("checkpoint does not reference an actual fixture log step")
        for step, event in enumerate(fixture["events"], 1):
            receipt = _guard("receive", ledger.receive, errors, event["message_id"], copy.deepcopy(event["record"]))
            projection = _guard("project", ledger.project, errors)
            step_checks = []
            for check in by_step.get(step, []):
                checked = _checkpoint(check, projection, ledger, base, infer, errors, saved_snapshots)
                step_checks.append(checked)
                checkpoints.append(checked)
                all_checkpoints.append({"case_id": cid, **checked})
            audit = _guard("audit", ledger.audit, errors)
            snapshots = _guard("snapshots", ledger.snapshots, errors)
            _write(case_dir / "steps" / f'step_{step:04d}.json', {
                "step": step, "delivered": event, "receive_result": receipt,
                "projection": projection, "audit": audit, "snapshots": snapshots,
                "checkpoint_results": step_checks})
        relations = []
        patch_ids = {patch["id"] for patch in base["scope"]["patches"]}
        for relation in fixture.get("posterior_relations", []):
            if relation["relation"] != "equal":
                raise ValueError("only predetermined equality controls are supported")
            left = saved_snapshots.get(relation["left"], {}).get("posterior")
            right = saved_snapshots.get(relation["right"], {}).get("posterior")
            relations.append({**relation, **_compare_posteriors(left, right, patch_ids)})
        final_projection = _guard("final_project", ledger.project, errors)
        final_audit = _guard("final_audit", ledger.audit, errors)
        final_snapshots = _guard("final_snapshots", ledger.snapshots, errors)
        deliveries_preserved = final_projection.get("counts", {}).get("deliveries") == len(fixture["events"])
        case_summary = {
            "case_id": cid, "coverage": fixture["name"], "events": len(fixture["events"]),
            "checkpoints": len(checkpoints), "posterior_checkpoints": len(saved_snapshots),
            "final_status": final_projection.get("status"), "final_counts": final_projection.get("counts"),
            "deliveries_preserved": deliveries_preserved, "runner_errors": errors,
            "failed_checkpoints": [check["name"] for check in checkpoints if not check["passed"]],
            "posterior_relations": relations,
            "passed": not errors and deliveries_preserved and all(check["passed"] for check in checkpoints)
                      and all(relation["passed"] for relation in relations)}
        _write(case_dir / "checkpoints.json", checkpoints)
        _write(case_dir / "final_state.json", {"projection": final_projection, "audit": final_audit,
                                                "snapshots": final_snapshots})
        _write(case_dir / "summary.json", case_summary)
        case_summaries.append(case_summary)

    old_after = _tree_hashes(OLD_FIXTURES)
    baseline_unchanged = old_after == old_before == old_expected
    _write(output / "old_fixture_integrity_check.json", {
        "unchanged": baseline_unchanged, "before": old_before, "after": old_after,
        "expected": old_expected, "source_directory": str(OLD_FIXTURES)})
    summary = {
        "schema_version": "h5.provenance.delivery.v1",
        "status": "passed" if baseline_unchanged and all(case["passed"] for case in case_summaries) else "failed",
        "cases": len(case_summaries), "events": sum(case["events"] for case in case_summaries),
        "checkpoints": len(all_checkpoints),
        "posterior_checkpoints": sum(case["posterior_checkpoints"] for case in case_summaries),
        "failed_cases": [case["case_id"] for case in case_summaries if not case["passed"]],
        "old_fifteen_fixtures_unchanged": baseline_unchanged,
        "elapsed_s": time.perf_counter()-started,
        "interpretation": "synthetic_source_identity_projection_checks_not_effectiveness_or_error_rate_estimates",
        "actual_actions_or_sensor_acquisitions": 0, "new_probability_parameters": False,
        "no_statistical_independence_claim_from_new_acquisition_ids": True}
    _write(output / "checkpoints.json", all_checkpoints)
    _write(output / "case_summaries.json", case_summaries)
    _write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES, type=Path)
    args = parser.parse_args()
    summary = deliver(args.output, args.fixtures)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
