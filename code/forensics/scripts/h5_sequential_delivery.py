"""Run the approved fixed-action acquisition/provenance/inference pilot.

Natural development episodes and directed contract fixtures are recorded
separately. No posterior controls an action, completion claim or fixture
selection. Private world state is never an inference input.
"""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal, localcontext
import hashlib
import inspect
import itertools
import json
from pathlib import Path
import shutil

from forensics.evidence.h5_provenance import ProvenanceLedger
from forensics.inference.h5_offline import infer
from forensics.inference.h5_reference import infer_reference
from forensics.sim.h5_reference_world import ReferenceWorld, JOINT_OUTCOMES, joint_probabilities
from forensics.sim.h5_sequential_env import SequentialEnv, SequentialConfig, SCOPE_REF
from .h5_offline_delivery import (
    COMPARISONS, DEFAULT_FIXTURES, _call, _compare, _environment,
    _json_bytes, _load_json, _sha256, _write_json,
)

SOURCE_SHA256 = "4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297"
SEEDS = tuple(range(20000, 20010))
ACTION = "visual_action_0004"
EMPTY_ACTION = "visual_action_0001"
TARGETS = ("P2_C1:shell:r00:s1_1", "P2_C1:shell:r00:s2_1")
PRIVATE_KEYS = {
    "seed", "private", "world", "world_draw_audit", "observation_audits", "uniform",
    "uniform_overrides", "fixture_overrides", "cell_overrides", "source_degraded_override",
    "execution_uniform_overrides", "observation_uniform_overrides", "rng_namespace",
    "lambda", "b", "e", "m", "direct_support",
}


def _private_paths(value, prefix=""):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            path = prefix + "/" + str(key)
            if key in PRIVATE_KEYS:
                found.append(path)
            found.extend(_private_paths(item, path))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found.extend(_private_paths(item, prefix + "/" + str(i)))
    return found


def _forced_success(n):
    return {i: {"route": 0.999, "acquisition": 0.999} for i in range(1, n+1)}


def _plans(base):
    """Fix every scenario before generating a world or executing an action."""
    geometry_only = SequentialEnv(base)
    post_capture_budget = geometry_only.nominal_action_costs(ACTION)["total"] - 0.2
    natural = [{"id": f"episode_{i:04d}", "seed": seed, "actions": [ACTION]*3,
                "config": {}, "reset": {}, "kind": "natural_development"}
               for i, seed in enumerate(SEEDS)]
    fixtures = []
    specifications = [
        ("single_success", [ACTION], {}, {"execution_uniform_overrides": _forced_success(1)}),
        ("three_new_captures", [ACTION]*3, {}, {"execution_uniform_overrides": _forced_success(3)}),
        ("eligible_rejection", [ACTION], {}, {
            "execution_uniform_overrides": _forced_success(1),
            "cell_overrides": {p: {"b": False, "e": True, "m": False} for p in TARGETS},
            "source_degraded_override": False,
            "observation_uniform_overrides": {1: {p: {"eligibility_rejection": 0.0} for p in TARGETS}}}),
        ("joint_mimic_admission", [ACTION], {}, {
            "execution_uniform_overrides": _forced_success(1),
            "cell_overrides": {p: {"b": False, "e": False, "m": True} for p in TARGETS},
            "source_degraded_override": False,
            "observation_uniform_overrides": {1: {p: {"ineligible_mimic_trigger": 0.0} for p in TARGETS}}}),
        ("ordinary_false_admission", [ACTION], {}, {
            "execution_uniform_overrides": _forced_success(1),
            "cell_overrides": {p: {"b": False, "e": False, "m": False} for p in TARGETS},
            "source_degraded_override": False,
            "observation_uniform_overrides": {1: {p: {
                "ordinary_admission": 0.0, "background_classification": 0.0} for p in TARGETS}}}),
        ("zero_target_capture", [EMPTY_ACTION], {}, {"execution_uniform_overrides": _forced_success(1)}),
        ("route_abort", [ACTION], {}, {"execution_uniform_overrides": {1: {"route": 0.0}}}),
        ("acquisition_failure", [ACTION], {}, {
            "execution_uniform_overrides": {1: {"route": 0.999, "acquisition": 0.0}}}),
        ("budget_before_request", [ACTION], {"time_budget_s": 0.4}, {}),
        ("budget_after_capture", [ACTION], {"time_budget_s": post_capture_budget}, {
            "execution_uniform_overrides": _forced_success(1)}),
    ]
    for i, (purpose, actions, config, reset) in enumerate(specifications):
        fixtures.append({"id": f"case_{i:04d}", "seed": 24000+i, "actions": actions,
                         "config": config, "reset": reset, "kind": "directed_contract_fixture",
                         "purpose": purpose})
    return {"natural": natural, "fixtures": fixtures,
            "post_capture_budget_basis": "public successful first-action nominal total minus 0.2 seconds",
            "post_capture_budget_s": post_capture_budget}


def _numeric_check(snapshot, output, label):
    """Do not infer from an incomplete/out-of-scope projection."""
    if snapshot["status"] != "ready":
        record = {"label": label, "status": "blocked_as_recorded", "passed": snapshot["posterior"] is None,
                  "projection_status": snapshot["projection"]["status"],
                  "issues": snapshot["projection"]["issues"], "route_calls": 0}
        _write_json(output/(label+".json"), record)
        return record
    payload = snapshot["projection"]["payload"]
    ids = {p["id"] for p in payload["scope"]["patches"]}
    routes = {
        "main": _call(infer, payload),
        "refined": _call(infer, payload, refined=True),
        "decimal60": _call(infer_reference, payload, precision=60),
        "decimal80": _call(infer_reference, payload, precision=80),
    }
    comparisons = [{"comparison": name, **_compare(routes[a]["result"], routes[b]["result"], threshold, ids)}
                   for name, a, b, threshold in COMPARISONS]
    online = _compare(snapshot["posterior"], routes["main"]["result"], "0", ids)
    record = {"label": label, "status": "checked", "report_count": len(payload["reports"]),
              "payload_sha256": hashlib.sha256(_json_bytes(payload)).hexdigest(),
              "passed": online["passed"] and all(x["passed"] for x in comparisons),
              "online_vs_fresh_main": online, "comparisons": comparisons,
              "routes": routes, "route_calls": 4}
    _write_json(output/(label+".json"), record)
    return record


def _stage_checks(record):
    checks = []
    stages = record["stages"]
    start = [s for s in stages if s["type"] == "observation_sample_started"]
    selected = [s for s in stages if s["type"] == "provenance_delivered"
                and s["record_kind"] == "selection"]
    frozen = [s for s in stages if s["type"] == "targets_frozen"]
    finals = [s for s in stages if s["type"] == "execution_finalized"]
    snapshots = [s for s in stages if s["type"] == "action_snapshot_published"]
    checks.append({"name": "single_final_execution_and_snapshot",
                   "passed": len(finals) == len(snapshots) == 1 and finals[0]["sequence"] < snapshots[0]["sequence"]})
    if record["acquisition"] and record["acquisition"]["status"] == "captured":
        recomputed = [row["patch_id"] for row in record["quality_rows"]
                      if row["geometric_status"] == "observed" and row["quality_proxy"] is not None
                      and row["quality_proxy"] >= .80]
        checks.append({"name": "all_public_quality_targets_without_outcome_filter",
                       "passed": len(record["quality_rows"]) == 144 and recomputed == record["target_ids"]})
        if record["execution"]["processing_completed"]:
            checks.append({"name": "all_frozen_targets_returned",
                           "passed": [x["patch_id"] for x in record["reports"]] == record["target_ids"]})
            checks.append({"name": "one_sampler_boundary_for_nonempty_targets",
                           "passed": len(start) == (1 if record["target_ids"] else 0)})
        if record["execution"]["cost_s"]["processing"] == 0:
            checks.append({"name": "no_sampling_before_processing",
                           "passed": not start and not record["reports"]})
        if record["target_ids"]:
            ordering = (len(frozen) == 1 and len(selected) == len(record["target_ids"])
                        and frozen[0]["sequence"] < min(x["sequence"] for x in selected))
            if start:
                ordering &= max(x["sequence"] for x in selected) < start[0]["sequence"]
            checks.append({"name": "selection_before_observer", "passed": ordering})
        for report in record["reports"]:
            quality = next(r["quality_proxy"] for r in record["quality_rows"] if r["patch_id"] == report["patch_id"])
            checks.append({"name": "original_quality_and_shared_source",
                           "passed": report["quality"] == str(quality)
                           and report["source_group"] == "visual_0"
                           and report["repeat_group"] == "visual_0:"+report["patch_id"]})
    else:
        checks.append({"name": "no_target_reports_without_capture",
                       "passed": not record["reports"] and not record["quality_rows"]})
    return checks


def _replay(base, profile, deliveries, records, initial_snapshot, output):
    ledger = ProvenanceLedger(base, scope_ref=SCOPE_REF, profile=profile)
    ids = {p["id"] for p in base["scope"]["patches"]}
    at_end = {r["delivery_range"]["last"]: r for r in records}
    replay_initial = ledger.infer_snapshot()
    initial_same = (replay_initial["status"] == initial_snapshot["status"]
                    and replay_initial["projection"] == initial_snapshot["projection"]
                    and _compare(replay_initial["posterior"], initial_snapshot["posterior"], "0", ids)["passed"])
    checks = [{"name": "same_initial_prior_snapshot", "passed": initial_same}]
    for delivery in deliveries:
        receipt = ledger.receive(delivery["message_id"], delivery["record"])
        checks.append({"name": "same_receipt", "sequence": delivery["sequence"],
                       "passed": receipt["status"] == delivery["status"]})
        if delivery["sequence"] in at_end:
            actual = at_end[delivery["sequence"]]["provenance_snapshot"]
            replayed = ledger.infer_snapshot()
            same = (replayed["status"] == actual["status"]
                    and replayed["projection"]["payload"] == actual["projection"]["payload"]
                    and replayed["projection"]["counts"] == actual["projection"]["counts"]
                    and replayed["projection"]["issues"] == actual["projection"]["issues"])
            if actual["status"] == "ready":
                same &= _compare(replayed["posterior"], actual["posterior"], "0", ids)["passed"]
            else:
                same &= replayed["posterior"] is None and actual["posterior"] is None
            checks.append({"name": "same_action_snapshot", "sequence": delivery["sequence"], "passed": same})
    answer = {"passed": all(x["passed"] for x in checks), "checks": checks,
              "final_projection": ledger.project(), "snapshots": ledger.snapshots()}
    _write_json(output/"replay.json", answer)
    return answer


def run_episode(plan, base, output):
    """Save public/private outputs to distinct directories; no private evaluator."""
    env = SequentialEnv(copy.deepcopy(base), config=SequentialConfig(**plan["config"]))
    start = env.reset(plan["seed"], episode_id=plan["id"], **copy.deepcopy(plan["reset"]))
    start["execution_script"] = list(plan["actions"])
    start["script_basis"] = "predeclared_runner_protocol_not_posterior_feedback"
    output = Path(output)
    _write_json(output/"public/start.json", start)
    numeric = [_numeric_check(start["provenance_snapshot"], output/"checks/numerical", "prefix_0000")]
    records, checks = [], []
    for i, action in enumerate(plan["actions"], 1):
        row = env.step({"action_id": action})
        records.append(row)
        checks.extend({"step": i, **c} for c in _stage_checks(row))
        _write_json(output/"public/actions"/f"{i:04d}.json", row)
        numeric.append(_numeric_check(row["provenance_snapshot"], output/"checks/numerical", f"prefix_{i:04d}"))
        if row["ended"]:
            break
    end = env.finish()
    deliveries = env.deliveries()
    private = env.private_snapshot()
    _write_json(output/"public/end.json", end)
    _write_json(output/"public/provenance_deliveries.json", deliveries)
    _write_json(output/"public/provenance_audit.json", env.ledger.audit())
    _write_json(output/"public/snapshots.json", env.ledger.snapshots())
    _write_json(output/"private/truth_and_sampler_audit.json", private)
    _write_json(output/"private/plan.json", plan)
    replay = _replay(base, env.profile, deliveries, records, start["provenance_snapshot"], output/"checks")
    public = {"start": start, "records": records, "end": end, "deliveries": deliveries}
    forbidden = _private_paths(public)
    checks.append({"name": "no_private_fields_in_public", "passed": not forbidden, "paths": forbidden})
    checks.append({"name": "script_only_no_feedback",
                   "passed": [r["execution"]["action_id"] for r in records] == plan["actions"][:len(records)]
                   and end["completion_claim"] is None and end["full_task_complete"] is False})
    expected_budget = plan.get("purpose") in ("budget_before_request", "budget_after_capture")
    expected_end = "budget_exhausted" if expected_budget else "sequence_exhausted"
    checks.append({"name": "no_unexpected_interface_or_analysis_failure",
                   "passed": end["end_reason"] == expected_end
                   and len(records) == len(plan["actions"])
                   and not any(r["execution"]["failure_reason"] == "execution_interface_error" for r in records)})
    checks.append({"name": "complete_quality_scope",
                   "passed": all({q["patch_id"] for q in r["quality_rows"]}
                                 == {p["id"] for p in base["scope"]["patches"]}
                                 for r in records if r["execution"]["acquisition_success"])})
    executions = [d["record"] for d in deliveries if d["record"]["kind"] == "execution"]
    cost = sum((Decimal(x["cost_s"]) for x in executions), Decimal(0))
    checks.append({"name": "unique_final_costs", "passed":
                   len(executions) == len(records) == len({x["id"] for x in executions})
                   and abs(cost-Decimal(str(end["simulated_s"]))) <= Decimal("1e-9")})
    captured = sum(r["acquisition"] is not None and r["acquisition"]["status"] == "captured" for r in records)
    attempted = sum(r["acquisition"] is not None for r in records)
    report_count = sum(len(r["reports"]) for r in records)
    blocked = [n["label"] for n in numeric if n["status"] == "blocked_as_recorded"]
    answer = {"id": plan["id"], "kind": plan["kind"], "purpose": plan.get("purpose"),
              "passed": all(c["passed"] for c in checks) and all(n["passed"] for n in numeric) and replay["passed"],
              "actions": len(records), "attempted_captures": attempted, "successful_captures": captured,
              "delivered_target_reports": report_count, "end_reason": end["end_reason"],
              "simulated_s": end["simulated_s"], "cost_decimal_s": str(cost),
              "posterior_status": end["provenance_snapshot"]["status"],
              "checks": checks, "numeric_prefixes": [
                  {k: v for k, v in n.items() if k not in ("routes",)} for n in numeric],
              "blocked_prefixes": blocked, "replay_passed": replay["passed"],
              "no_completion_claim": True}
    _write_json(output/"checks/summary.json", answer)
    return answer, {"start": start, "records": records, "end": end,
                    "deliveries": deliveries, "private": private}


def _fixture_expectations(plan, episode):
    rows, private = episode["records"], episode["private"]["world"]
    first, end = rows[0], episode["end"]
    purpose = plan["purpose"]
    status = end["provenance_snapshot"]["status"]
    reports = first["reports"]
    paths = [x["path"] for x in private["observation_audits"]]
    if purpose == "single_success":
        passed = len(reports) == 2 and status == "ready"
    elif purpose == "three_new_captures":
        passed = (len(rows) == 3 and sum(len(x["reports"]) for x in rows) == 6
                  and len({x["acquisition"]["id"] for x in rows}) == 3 and status == "ready")
    elif purpose == "eligible_rejection":
        passed = (len(reports) == 2 and all(not x["qualification"] and x["outcome"] == "indeterminate" for x in reports)
                  and paths == ["eligible_rejected"]*2 and status == "ready")
    elif purpose == "joint_mimic_admission":
        passed = (len(reports) == 2 and all(x["qualification"] and x["outcome"] == "buckling_cue" for x in reports)
                  and paths == ["ineligible_joint_mimic_trigger"]*2 and status == "ready")
    elif purpose == "ordinary_false_admission":
        passed = (len(reports) == 2 and all(x["qualification"] and x["outcome"] == "buckling_cue" for x in reports)
                  and paths == ["ineligible_ordinary_admission"]*2 and status == "ready")
    elif purpose == "zero_target_capture":
        passed = (first["acquisition"]["status"] == "captured" and not reports
                  and len(first["quality_rows"]) == 144 and not first["target_ids"]
                  and status == "ready" and end["simulated_s"] > 0
                  and not any(d["record"]["kind"] == "processing_request" for d in episode["deliveries"]))
    elif purpose == "route_abort":
        passed = first["execution"]["failure_reason"] == "route_aborted_before_departure" and first["acquisition"] is None
    elif purpose == "acquisition_failure":
        passed = (first["execution"]["failure_reason"] == "acquisition_failure"
                  and first["acquisition"]["status"] == "failed" and not reports
                  and not any(d["record"]["kind"] == "data" for d in episode["deliveries"]))
    elif purpose == "budget_before_request":
        passed = first["acquisition"] is None and end["end_reason"] == "budget_exhausted" and end["simulated_s"] == 0
    elif purpose == "budget_after_capture":
        passed = (first["acquisition"]["status"] == "captured" and not reports
                  and not first["execution"]["processing_completed"]
                  and first["execution"]["acquisition_success"] and status == "pending"
                  and end["provenance_snapshot"]["posterior"] is None
                  and end["end_reason"] == "budget_exhausted")
    else:
        passed = False
    return {"purpose": purpose, "passed": bool(passed)}


def _contract_variants(base, episode, output):
    """Fault injection into a recorded contract, explicitly not new captures."""
    ids = {p["id"] for p in base["scope"]["patches"]}
    profile = episode["start"]["profile"]
    original = copy.deepcopy(episode["deliveries"])
    reference = episode["end"]["provenance_snapshot"]
    checks = []

    def ledger_from(tape):
        ledger = ProvenanceLedger(copy.deepcopy(base), scope_ref=SCOPE_REF, profile=copy.deepcopy(profile))
        for d in tape:
            ledger.receive(d["message_id"], d["record"])
        return ledger

    def save(name, ledger, condition, extra=None):
        snapshot = ledger.infer_snapshot()
        result = {"name": name, "kind": "directed_provenance_contract_fixture",
                  "passed": bool(condition(snapshot)), "snapshot": snapshot,
                  "snapshots": ledger.snapshots(), "audit": ledger.audit(), "extra": extra}
        _write_json(output/f"{name}.json", result)
        checks.append({"name": name, "passed": result["passed"], "status": snapshot["status"]})

    def unchanged(snapshot):
        return (snapshot["status"] == "ready"
                and _compare(snapshot["posterior"], reference["posterior"], "0", ids)["passed"]
                and snapshot["projection"]["payload"] == reference["projection"]["payload"]
                and [(x["processing_id"], x["report_id"]) for x in snapshot["projection"]["selected"]]
                == [(x["processing_id"], x["report_id"]) for x in reference["projection"]["selected"]]
                and snapshot["projection"]["counts"]["known_execution_cost_s"]
                == reference["projection"]["counts"]["known_execution_cost_s"])

    ledger = ledger_from(original)
    before = ledger.infer_snapshot()
    for d in original:
        ledger.receive(d["message_id"], d["record"])
    save("retransmission", ledger, unchanged, {"prior_snapshot_id": before["snapshot_id"]})

    ledger = ledger_from(original)
    report = copy.deepcopy(next(d["record"] for d in original if d["record"]["kind"] == "report"))
    report["id"] += ":alias"
    ledger.receive("contract:alias", report)
    save("report_alias", ledger, unchanged)

    # A deliberately different alternate result arrives before the main result.
    # This tests selection policy, not a new implemented observation algorithm.
    request = copy.deepcopy(next(d["record"] for d in original if d["record"]["kind"] == "processing_request"))
    request["id"] += ":alternate"
    request["profile"]["version"] = "contract_fixture_alternate"
    extra_records = [request, {"kind": "processing_result", "id": request["id"]+":result",
                              "processing_id": request["id"], "status": "completed", "completed_at": None}]
    for i, d in enumerate(x for x in original if x["record"]["kind"] == "report"):
        alternate = copy.deepcopy(d["record"])
        alternate.update(id=request["id"]+f":report{i}", processing_id=request["id"],
                         qualification=True, outcome="buckling_cue")
        extra_records.append(alternate)
    tape = []
    inserted = False
    for d in original:
        if not inserted and d["record"]["kind"] == "processing_result":
            tape.extend({"message_id": f"contract:alternate:{i}", "record": r} for i, r in enumerate(extra_records))
            inserted = True
        tape.append(d)
    save("alternate_result_cannot_replace_main", ledger_from(tape), unchanged)
    failed_main = copy.deepcopy(tape)
    original_processing = next(d["record"]["id"] for d in original
                               if d["record"]["kind"] == "processing_request")
    failed_main = [d for d in failed_main if not (
        d["record"]["kind"] == "report" and d["record"]["processing_id"] == original_processing)]
    for d in failed_main:
        if d["record"]["kind"] == "processing_result" and d["record"]["processing_id"] == original_processing:
            d["record"]["status"] = "failed"
    save("failed_main_no_alternate_fallback", ledger_from(failed_main),
         lambda s: s["status"] == "pending" and s["posterior"] is None)

    # Missing one main target must block a current action-level posterior.
    report_indices = [i for i, d in enumerate(original) if d["record"]["kind"] == "report"]
    partial = [d for i, d in enumerate(original) if i != report_indices[-1]]
    save("partial_capture_reports", ledger_from(partial),
         lambda s: s["status"] == "pending" and s["posterior"] is None)

    selections = [d for d in original if d["record"]["kind"] == "selection"]
    late = [d for d in original if d["record"]["kind"] != "selection"] + selections
    save("late_main_selection", ledger_from(late),
         lambda s: s["status"] == "conflict" and s["posterior"] is None)

    reports_first = [d for d in original if d["record"]["kind"] == "report"]
    reports_first += [d for d in original if d["record"]["kind"] != "report"]
    save("report_before_request", ledger_from(reports_first),
         lambda s: s["status"] == "conflict" and s["posterior"] is None)

    ledger = ledger_from(original)
    stored = ledger.infer_snapshot()
    collision = copy.deepcopy(next(d["record"] for d in original if d["record"]["kind"] == "report"))
    collision["qualification"] = True
    collision["outcome"] = "suspected" if collision["outcome"] != "suspected" else "buckling_cue"
    ledger.receive("contract:collision", collision)
    def conflicted(s):
        history = ledger.snapshots()
        old = next(x for x in history if x["snapshot_id"] == stored["snapshot_id"])
        return s["status"] == "conflict" and s["posterior"] is None and old["needs_review"] and not old["current"] and old["valid_at_creation"]
    save("immutable_report_conflict", ledger, conflicted)

    for name, changes in (
        ("unassessed_not_rejection", {"assessment": "not_assessed", "qualification": None, "outcome": "indeterminate"}),
        ("selected_low_quality_not_dropped", {"quality": "0.79"}),
    ):
        tape = copy.deepcopy(original)
        next(d["record"] for d in tape if d["record"]["kind"] == "report").update(changes)
        save(name, ledger_from(tape), lambda s: s["status"] == "out_of_scope" and s["posterior"] is None)
    _write_json(output/"summary.json", {"passed": len(checks) == 10 and all(x["passed"] for x in checks), "checks": checks})
    return checks


def _joint_checks(base, output):
    """Independent Decimal equation check; staged sampler tests run in pytest."""
    from forensics.inference.h5_reference import _joint_report, _parse
    rows = []
    with localcontext() as ctx:
        ctx.prec = 80
        model = _parse(base)[4]
        for b, e, m, c in itertools.product((0, 1), repeat=4):
            generated = joint_probabilities(base["model"], b=b, e=e, m=m, c=c)
            expected = [_joint_report(q, y, b, e, m, ("normal", "degraded")[c], model)
                        for q, y in JOINT_OUTCOMES]
            error = max(abs(Decimal.from_float(x)-y) for x, y in zip(generated, expected))
            rows.append({"state": {"b": b, "e": e, "m": m, "c": c},
                         "generator_path_sum": generated, "independent_decimal": list(map(str, expected)),
                         "max_error": str(error), "passed": error <= Decimal("1e-12")})
    _write_json(output/"joint_probability_checks.json", rows)
    return rows


def deliver(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("refuse overwrite: "+str(output))
    source = DEFAULT_FIXTURES/"public/case_0001.json"
    if _sha256(source) != SOURCE_SHA256:
        raise ValueError("approved source fixture differs")
    base = _load_json(source)
    base["reports"] = []
    plans = _plans(base)
    output.mkdir(parents=True)
    shutil.copy2(source, output/"original_public_input.json")
    _write_json(output/"public_base_payload.json", base)
    _write_json(output/"private/development_manifest.json", plans)
    _write_json(output/"protocol.json", {
        "schema_version": "h5.sequential.delivery.v1", "user_confirmation": "确认",
        "source_sha256": SOURCE_SHA256, "spec": "任务协议/第5章采集与概率更新_顺序接入试点确认版_v0.1.md",
        "plan_fixed_before_world_generation": True, "natural_episode_count": 10,
        "fixture_episode_count": 10, "public_action_sequence": [ACTION]*3,
        "new_observations_from_state_level_simulation": True, "posterior_feedback": False,
        "positive_or_negative_completion_claims": False, "effective_support_evaluation": False,
    })
    environment = _environment()
    environment.update(no_simulator_or_action_execution=False,
                       simulation_kind="state_level_reference_acquisition",
                       real_hardware_execution=False,
                       runner_sha256=_sha256(__file__), source_sha256=SOURCE_SHA256,
                       source_files={str(Path(inspect.getsourcefile(f)).resolve()):
                                     _sha256(inspect.getsourcefile(f)) for f in
                                     (ReferenceWorld, SequentialEnv, ProvenanceLedger, infer, infer_reference)})
    _write_json(output/"environment.json", environment)
    summaries, episode_data, failures = [], {}, []
    for group in ("natural", "fixtures"):
        for plan in plans[group]:
            try:
                summary, data = run_episode(plan, base, output/group/plan["id"])
                if group == "fixtures":
                    expected = _fixture_expectations(plan, data)
                    summary["fixture_expectation"] = expected
                    summary["passed"] &= expected["passed"]
                    _write_json(output/group/plan["id"]/"checks/summary.json", summary)
                summaries.append(summary)
                episode_data[(group, plan["id"])] = data
                print(f"{group}/{plan['id']}: actions={summary['actions']} captured={summary['successful_captures']} "
                      f"reports={summary['delivered_target_reports']} status={summary['posterior_status']} "
                      f"checks={'passed' if summary['passed'] else 'failed'}", flush=True)
            except Exception as exc:
                failure = {"id": plan["id"], "group": group, "passed": False,
                           "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                _write_json(output/group/plan["id"]/"runner_failure.json", failure)
    try:
        contracts = _contract_variants(base, episode_data[("fixtures", "case_0000")], output/"contract_variants")
    except Exception as exc:
        contracts = []
        failures.append({"kind": "contract_variants", "passed": False, "error": f"{type(exc).__name__}: {exc}"})
    try:
        joint = _joint_checks(base, output)
    except Exception as exc:
        joint = []
        failures.append({"kind": "joint_checks", "passed": False, "error": f"{type(exc).__name__}: {exc}"})
    numeric = [n for s in summaries for n in s["numeric_prefixes"]]
    numeric_rows = [r for n in numeric if n["status"] == "checked" for r in n["comparisons"]]
    maxima = {}
    for name, *_ in COMPARISONS:
        rows = [x for x in numeric_rows if x["comparison"] == name and "error" not in x]
        maxima[name] = {key: str(max(Decimal(x[key]) for x in rows)) if rows else None for key in
                       ("max_probability_absolute_difference", "log_evidence_absolute_difference")}
    natural = [s for s in summaries if s["kind"] == "natural_development"]
    fixed = [s for s in summaries if s["kind"] == "directed_contract_fixture"]
    cardinality = {"natural_episodes": len(natural) == 10, "directed_episodes": len(fixed) == 10,
                   "contract_variants": len(contracts) == 10, "joint_states": len(joint) == 16}
    passed = (all(cardinality.values()) and not failures and all(s["passed"] for s in summaries)
              and all(x["passed"] for x in contracts+joint))
    answer = {
        "schema_version": "h5.sequential.delivery.v1", "status": "passed" if passed else "failed",
        "cardinality_checks": cardinality, "episode_summaries": summaries,
        "natural_run_counts": {"episodes": len(natural),
            "actions": sum(s["actions"] for s in natural),
            "successful_captures": sum(s["successful_captures"] for s in natural),
            "target_reports": sum(s["delivered_target_reports"] for s in natural)},
        "directed_run_counts": {"episodes": len(fixed),
            "actions": sum(s["actions"] for s in fixed),
            "successful_captures": sum(s["successful_captures"] for s in fixed),
            "target_reports": sum(s["delivered_target_reports"] for s in fixed)},
        "numerical_prefix_count": len(numeric),
        "available_numerical_prefixes": sum(n["status"] == "checked" for n in numeric),
        "recorded_blocked_prefixes": sum(n["status"] == "blocked_as_recorded" for n in numeric),
        "fresh_numerical_route_calls": sum(n["route_calls"] for n in numeric),
        "numerical_maxima": maxima, "contract_checks": contracts,
        "joint_table_max_error": str(max(Decimal(x["max_error"]) for x in joint)) if joint else None,
        "failures": failures,
        "interpretation": "sequential_interface_and_numerical_consistency_only",
        "not_feedback_policy_or_effectiveness_or_calibration": True,
    }
    _write_json(output/"summary.json", answer)
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = deliver(args.output)
    compact = {k: v for k, v in result.items() if k != "episode_summaries"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
