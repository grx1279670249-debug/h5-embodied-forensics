"""Read-only task-state sidecar over trusted public V/Q execution records.

The caller authenticates archive files or its owned live environment before
calling this module.  Content hashes bind those supplied objects; they are not
physical-truth certificates.  This adapter only replays receive/project/audit.
It never runs inference, imports a simulator, or turns a belief into evidence.
"""
from __future__ import annotations

import copy
from decimal import Decimal, InvalidOperation
import re

from forensics.evidence.h5_condition_provenance import ConditionLedger
from forensics.evidence.task_contract import FrozenTaskBundle, canonical_hash, validate_bundle


SCHEMA_VERSION = "m3.h5_task_state.v1"
_PRIVATE_KEYS = {
    "seed", "seeds", "pair_seed", "truth", "ground_truth", "true_b", "true_e", "true_m", "true_c",
    "private", "private_world", "private_state", "world", "world_draw_audit", "observation_audits",
    "condition_observations", "cell_overrides", "fixture_overrides", "uniform", "uniform_overrides",
    "source_degraded_override", "execution_uniform_overrides", "observation_uniform_overrides",
    "condition_uniform_overrides", "sampling_key", "private_sampling_key",
    "rng_namespace", "lambda", "b", "e", "m", "c", "direct_support",
}
_ANALYSIS_ORIGINS = {"enumerated_model_history", "enumerated_model_state_measure", "offline_assumed_reports"}


class TaskStateError(ValueError):
    """Invalid task/source binding, distinct from an inference failure."""


def _need(condition, message):
    if not condition:
        raise TaskStateError(message)


def _same(left, right):
    return canonical_hash(left) == canonical_hash(right)


def _public(value, path="public"):
    if isinstance(value, dict):
        for key, item in value.items():
            _need(str(key).lower() not in _PRIVATE_KEYS, f"private field at {path}/{key}")
            if key == "source_degraded":
                _need(path.endswith("/posterior/global") and not isinstance(item, bool),
                      "source_degraded is allowed only as the model posterior probability")
            if key == "is_hypothetical":
                _need(item is not True, "hypothetical branches are not acquired task evidence")
            _public(item, path + "/" + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _public(item, path + "/" + str(index))
    elif isinstance(value, str):
        _need(value not in _ANALYSIS_ORIGINS, "mathematical histories cannot become acquisition facts")


def _number(value, label):
    _need(not isinstance(value, bool) and isinstance(value, (str, int, float)), label + " must be a finite number")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise TaskStateError(label + " is not decimal data") from exc
    _need(parsed.is_finite(), label + " must be finite")
    return parsed


def _hash(value, label):
    _need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
          label + " must be a lowercase SHA256")


def _checkpoint_kind(checkpoint):
    _need(isinstance(checkpoint, dict), "checkpoint must be an object")
    _need(checkpoint.get("schema_version") == "h5.condition_sequential.v1", "only actual V/Q execution checkpoints are supported")
    _need(isinstance(checkpoint.get("provenance_snapshot"), dict), "checkpoint lacks its recorded provenance snapshot")
    if "execution" in checkpoint:
        return "action"
    if "task" in checkpoint and "episode_id" in checkpoint:
        return "start"
    if "end_reason" in checkpoint and "actions" in checkpoint and "episode_id" in checkpoint:
        return "end"
    raise TaskStateError("checkpoint must be a public start, action or end")


def _episode_id(checkpoint, kind):
    return checkpoint["execution"]["episode_id"] if kind == "action" else checkpoint["episode_id"]


def _snapshot_sequence(snapshot):
    try:
        count = snapshot["projection"]["counts"]["deliveries"]
    except (KeyError, TypeError) as exc:
        raise TaskStateError("snapshot lacks its delivery-prefix count") from exc
    _need(type(count) is int and count >= 0, "invalid snapshot delivery count")
    if "view_at_delivery_sequence" in snapshot:
        _need(snapshot["view_at_delivery_sequence"] == count,
              "snapshot view sequence differs from its projected delivery prefix")
    return count


def _posterior_shape(posterior, patch_ids):
    _need(isinstance(posterior, dict) and posterior.get("status") == "ok", "usable belief requires an ok posterior")
    _need(isinstance(posterior.get("patches"), dict) and set(posterior["patches"]) == set(patch_ids),
          "posterior must preserve the complete task scope")
    global_values = posterior.get("global")
    _need(isinstance(global_values, dict) and set(global_values) == {
        "any_event", "branch_structural", "source_degraded", "branch_source"}, "invalid global posterior fields")
    _need(isinstance(global_values["branch_source"], dict) and set(global_values["branch_source"]) == {
        "S_normal", "S_degraded", "F_normal", "F_degraded"}, "invalid branch/source posterior fields")
    values = [global_values[key] for key in ("any_event", "branch_structural", "source_degraded")]
    values += list(global_values["branch_source"].values())
    for row in posterior["patches"].values():
        _need(isinstance(row, dict) and set(row) == {"event", "eligible", "mimic"}, "invalid local posterior fields")
        values += list(row.values())
    _need(all(0 <= _number(value, "posterior probability") <= 1 for value in values),
          "posterior probability lies outside [0,1]")
    _number(posterior.get("log_evidence"), "log evidence")


def _validate_snapshot(snapshot, projection, patch_ids, *, historical=False):
    _need(_same(snapshot.get("projection"), projection), "snapshot projection is not the exact replayed prefix")
    _snapshot_sequence(snapshot)
    status = snapshot.get("status")
    if projection["status"] != "ready":
        _need(status == projection["status"] and snapshot.get("posterior") is None
              and snapshot.get("current") is False and snapshot.get("snapshot_id") is None,
              "blocked projection cannot expose a current or substituted posterior")
        return False
    if status == "ready":
        _posterior_shape(snapshot.get("posterior"), patch_ids)
        _need(snapshot.get("snapshot_id") == "snapshot:" + projection["projection_id"], "snapshot identity does not bind its projection")
        _need(snapshot.get("valid_at_creation") is True, "usable stored belief lacks valid-at-creation status")
        if not historical:
            _need(snapshot.get("current") is True and snapshot.get("needs_review") is False,
                  "a noncurrent or disputed snapshot cannot be presented as current")
        return not historical
    _need(status in {"input_error", "out_of_scope", "model_unsupported", "numerical_failure"}, "unrecognized inference status")
    _need(snapshot.get("current") is False and isinstance(snapshot.get("posterior"), dict)
          and snapshot["posterior"].get("status") == status,
          "failed inference must preserve its failure, never an old posterior")
    return False


def _source_binding(binding, bundle, checkpoint, deliveries, actions, historical, episode):
    _need(isinstance(binding, dict), "an externally authenticated source binding is required")
    _need(binding.get("binding_mode") == bundle["binding_mode"], "source/task binding modes differ")
    expected_basis = ("frozen_archive_manifest" if bundle["binding_mode"] == "retrospective_review"
                      else "owned_live_environment")
    _need(binding.get("trust_basis") == expected_basis, "source trust boundary does not match the task mode")
    for key, value in (("checkpoint_sha256", checkpoint), ("deliveries_sha256", deliveries),
                       ("action_history_sha256", actions), ("historical_snapshots_sha256", historical)):
        _hash(binding.get(key), key)
        _need(binding[key] == canonical_hash(value), "source binding differs from " + key)
    if expected_basis == "frozen_archive_manifest":
        _hash(binding.get("trusted_manifest_sha256"), "trusted_manifest_sha256")
    else:
        _need(binding.get("online_capture_id") == episode, "owned live binding does not name this episode")
    for key in ("checkpoint_file_sha256", "bundle_sha256"):
        if key in binding:
            _hash(binding[key], key)
    if "bundle_sha256" in binding:
        _need(binding["bundle_sha256"] == canonical_hash(bundle), "source binding names another task bundle")


def _check_actions(actions, checkpoint, kind, bundle, projection, audit):
    contract = bundle["execution_contract"]
    episode = _episode_id(checkpoint, kind)
    _need(isinstance(episode, str) and bool(episode), "nonempty episode identity is required")
    _need(len(actions) <= len(contract["action_ids"]), "more actions than the frozen script")
    execution_records = {row["record"]["id"]: row["record"] for row in audit["records"]
                         if row["record"]["kind"] == "execution"}
    _need(len(execution_records) == len(actions), "the complete action history and execution ledger differ")
    _need(_number(projection["counts"]["known_execution_cost_s"], "incurred cost") <=
          _number(contract["time_budget_s"], "task budget") + Decimal("1e-9"),
          "incurred execution costs exceed the frozen task budget")
    seen = set()
    for index, action in enumerate(actions, 1):
        _need(_checkpoint_kind(action) == "action", "action history contains a non-action checkpoint")
        execution = action["execution"]
        _need(execution.get("episode_id") == episode and execution.get("step_index") == index,
              "action history is not this episode's complete ordered prefix")
        _need(execution.get("action_id") == contract["action_ids"][index - 1], "action differs from the frozen script")
        identity = execution.get("id")
        _need(identity not in seen and identity in execution_records, "duplicate or missing execution identity")
        seen.add(identity)
        record = execution_records[identity]
        _need(record["action_ref"] == execution["action_id"], "execution reference changed")
        costs = execution.get("cost_s")
        _need(isinstance(costs, dict) and set(costs) == {"request_checks", "movement", "preparation", "acquisition", "processing"},
              "complete phase-cost decomposition is required")
        amounts = [_number(value, "phase cost") for value in costs.values()]
        _need(all(value >= 0 for value in amounts), "negative incurred phase cost")
        if record["cost_s"] is not None:
            _need(abs(sum(amounts, Decimal(0)) - _number(record["cost_s"], "execution total")) <= Decimal("1e-9"),
                  "phase costs disagree with the immutable execution total")
        _need(action.get("full_task_complete") is False, "an action cannot smuggle a completion declaration")
        _need(action["delivery_range"]["last"] <= projection["counts"]["deliveries"], "future action in the current prefix")
    if kind == "start":
        _need(not actions and projection["counts"]["deliveries"] == 0, "start cannot contain later execution evidence")
        task = checkpoint["task"]
        _need(task.get("component_id") == bundle["task"]["component_id"] and
              task.get("scope_ref") == bundle["task"]["scope_ref"], "start task scope differs")
        _need(_same(checkpoint.get("base_payload"), bundle["base_visual"]), "start base input differs")
        _need(_same(task.get("condition_model"), bundle["condition_model"]), "start Q model differs")
        _need(task.get("max_actions") == contract["max_actions"] and
              _number(task.get("time_budget_s"), "start budget") == _number(contract["time_budget_s"], "task budget"),
              "start action/budget bounds differ")
        _need(task.get("main_script") == contract["action_ids"] and
              checkpoint.get("execution_script", contract["action_ids"]) == contract["action_ids"], "start script differs")
    elif kind == "action":
        _need(bool(actions) and _same(actions[-1], checkpoint), "current action is absent from the trusted action prefix")
        _need(checkpoint["delivery_range"]["last"] == projection["counts"]["deliveries"], "current action has a stale delivery prefix")
    else:
        _need(checkpoint.get("actions") == len(actions), "end action count differs")
        _need(checkpoint.get("completion_claim") is None and checkpoint.get("full_task_complete") is False,
              "end cannot declare engineering completion")
        _need(abs(_number(checkpoint.get("simulated_s"), "end cost") -
                  _number(projection["counts"]["known_execution_cost_s"], "ledger cost")) <= Decimal("1e-9"),
              "end cost differs from unique execution costs")
        if checkpoint.get("end_reason") == "sequence_exhausted":
            _need(len(actions) == len(contract["action_ids"]), "normal sequence end omitted a scheduled action")
    return episode


def adapt_task_state(bundle, *, base_visual, condition_model, deliveries, checkpoint,
                     trusted_checkpoint, historical_snapshots=(), source_binding=None,
                     action_history=(), trusted_action_history=()):
    """Bind already-calculated beliefs to a task without calculating beliefs.

    ``trusted_checkpoint`` and ``trusted_action_history`` must be obtained by
    the outer trusted loader/owned-environment wrapper, independently of the
    objects being checked.  Historical snapshots likewise come only from that
    boundary.  This function authenticates no arbitrary caller-owned manifest.
    All deliveries must form the complete prefix for this checkpoint.
    """
    data = bundle.to_dict() if isinstance(bundle, FrozenTaskBundle) else copy.deepcopy(bundle)
    validated = validate_bundle(data, expected_base=base_visual, expected_condition_model=condition_model)
    _need(validated["valid"], "invalid task bundle: " + ", ".join(row["code"] for row in validated["errors"]))
    _need(_same(checkpoint, trusted_checkpoint), "checkpoint differs from its independently trusted complete object")
    actions, trusted_actions = list(action_history), list(trusted_action_history)
    _need(_same(actions, trusted_actions), "action history differs from its independently trusted objects")
    _need(isinstance(deliveries, list), "complete ordered public deliveries are required")
    historical = list(historical_snapshots)
    for label, value in (("checkpoint", checkpoint), ("actions", actions), ("deliveries", deliveries),
                         ("historical_snapshots", historical), ("source_binding", source_binding)):
        _public(value, label)
    kind = _checkpoint_kind(checkpoint)
    episode = _episode_id(checkpoint, kind)
    _source_binding(source_binding, data, checkpoint, deliveries, actions, historical, episode)
    snapshot = checkpoint["provenance_snapshot"]
    _need(_snapshot_sequence(snapshot) == len(deliveries), "snapshot is not bound to the supplied complete prefix")
    patch_ids = [row["id"] for row in base_visual["scope"]["patches"]]
    profiles = data["execution_contract"]["processing_profiles"]
    ledger = ConditionLedger(copy.deepcopy(base_visual), condition_model=copy.deepcopy(condition_model),
                             scope_ref=data["task"]["scope_ref"], visual_profile=profiles["V"],
                             condition_profile=profiles["Q"])
    needed = {0, len(deliveries)}
    for row in historical:
        sequence = _snapshot_sequence(row)
        _need(sequence <= len(deliveries), "future snapshot cannot annotate a past checkpoint")
        needed.add(sequence)
    for action in actions:
        needed.add(_snapshot_sequence(action["provenance_snapshot"]))
    projections = {0: ledger.project()}
    for index, delivery in enumerate(deliveries, 1):
        _need(isinstance(delivery, dict) and delivery.get("sequence") == index,
              "delivery sequence is incomplete or reordered")
        _need({"message_id", "record", "status"} <= set(delivery), "incomplete public delivery envelope")
        record = delivery["record"]
        _need(not (isinstance(record, dict) and record.get("kind") == "acquisition"
                   and record.get("basis") == "offline_assumed"), "offline assumptions are not new captures")
        receipt = ledger.receive(delivery["message_id"], copy.deepcopy(record))
        _need(receipt["status"] == delivery["status"], "recorded delivery status differs from deterministic replay")
        if index in needed:
            projections[index] = ledger.project()
    projection, audit = projections[len(deliveries)], ledger.audit()
    _check_actions(actions, checkpoint, kind, data, projection, audit)
    for action in actions:
        sequence = _snapshot_sequence(action["provenance_snapshot"])
        _need(sequence == action["delivery_range"]["last"], "action snapshot is not its recorded prefix")
        _validate_snapshot(action["provenance_snapshot"], projections[sequence], patch_ids)
    current = _validate_snapshot(snapshot, projection, patch_ids)

    history_output = []
    conflict_keys = {key for issue in projection["issues"] if issue["severity"] == "conflict"
                     for key in issue["record_keys"]}
    for old in historical:
        sequence = _snapshot_sequence(old)
        _validate_snapshot(old, projections[sequence], patch_ids, historical=True)
        saved = copy.deepcopy(old)
        saved["current"] = False
        affected = bool(set(old["projection"]["record_keys"]) & conflict_keys)
        saved["needs_review"] = bool(old.get("needs_review") or affected)
        history_output.append({"role": "historical_snapshot_not_current", "as_of_delivery_sequence": sequence,
                               "original_current_flag": old.get("current"),
                               "original_needs_review_flag": old.get("needs_review"),
                               "review_as_of_delivery_sequence": len(deliveries),
                               "affected_by_current_source_conflict": affected, "snapshot": saved})

    unique_records = [copy.deepcopy(row["record"]) for row in audit["records"]]
    by_kind = {name: [row for row in unique_records if row["kind"] == name]
               for name in ("execution", "acquisition", "data", "processing_request", "selection", "processing_result", "report")}
    selected = projection["selected"]
    channels = {pid: {"V": [], "Q": []} for pid in patch_ids}
    for item in selected:
        report = item["report"]
        channel = "Q" if report["modality"] == "visual_condition" else "V"
        channels[report["patch_id"]][channel].append(copy.deepcopy(item))
    quality = {pid: [] for pid in patch_ids}
    failures = []
    facts_actions = []
    for action in actions:
        execution = action["execution"]
        rows = action.get("quality_rows")
        _need(isinstance(rows, list), "action quality log must be explicit")
        if rows:
            _need(len(rows) == len(patch_ids) and {row["patch_id"] for row in rows} == set(patch_ids),
                  "a recorded quality view must retain all 144 positions")
        for row in rows:
            quality[row["patch_id"]].append({"execution_id": execution["id"], "action_id": execution["action_id"],
                                             "quality_record": copy.deepcopy(row)})
        if execution.get("failure_reason") is not None:
            failures.append({"rule_ids": ["K1", "P"], "execution_id": execution["id"],
                             "reason": execution["failure_reason"], "actual_cost_s": copy.deepcopy(execution["cost_s"])})
        facts_actions.append({"execution": copy.deepcopy(execution), "acquisition": copy.deepcopy(action.get("acquisition")),
                              "target_ids": copy.deepcopy(action.get("target_ids", [])),
                              "quality_rows": copy.deepcopy(rows), "checkpoint_sha256": canonical_hash(action)})
    patch_states, variations = {}, []
    for pid in patch_ids:
        v, q = channels[pid]["V"], channels[pid]["Q"]
        v_values = {(item["report"]["qualification"], item["report"]["outcome"]) for item in v}
        q_values = {item["report"]["outcome"] for item in q}
        if len(v_values) > 1 or len(q_values) > 1:
            variations.append({"patch_id": pid, "rule_ids": ["K3", "K4"],
                               "kind": "report_outcome_variation_not_source_conflict",
                               "V_values": [list(value) for value in sorted(v_values)], "Q_values": sorted(q_values)})
        patch_states[pid] = {
            "rule_ids": ["K2", "K3", "K4", "P"],
            "identity_basis": "ideal_registered_discrete_task_patches", "rebar_identity_calibrated": False,
            "V": {"has_selected_report": bool(v), "selected_report_count": len(v),
                  "source_report_ids": [item["report_id"] for item in v],
                  "reported_qualification_rejections": [item["report_id"] for item in v if not item["report"]["qualification"]],
                  "reported_outcomes": [copy.deepcopy(item["report"]) for item in v]},
            "Q": {"has_selected_report": bool(q), "selected_report_count": len(q),
                  "source_report_ids": [item["report_id"] for item in q],
                  "reported_unresolved": [item["report_id"] for item in q if item["report"]["outcome"] == "unresolved"],
                  "reported_outcomes": [copy.deepcopy(item["report"]) for item in q]},
            "quality_history": quality[pid],
            "no_capture_quality_record": not quality[pid],
            "model_out_of_scope_quality_records": [copy.deepcopy(row) for row in quality[pid]
                                                   if not row["quality_record"]["model_scope_supported"]],
            "belief_available": current, "engineering_sufficiency": "not_assessed",
        }
    absent_v = [pid for pid in patch_ids if not channels[pid]["V"]]
    absent_q = [pid for pid in patch_ids if not channels[pid]["Q"]]
    return {
        "schema_version": SCHEMA_VERSION, "task_id": data["task"]["task_id"], "episode_id": episode,
        "binding_mode": data["binding_mode"], "task_bundle_sha256": validated["bundle_hash"],
        "checkpoint_kind": kind, "as_of_delivery_sequence": len(deliveries),
        "basis": {"projection_id": projection["projection_id"], "snapshot_id": snapshot.get("snapshot_id"),
                  "rule_ids": [row["rule_id"] for row in data["rules"]],
                  "source_binding": copy.deepcopy(source_binding), "model_bindings": copy.deepcopy(data["bindings"]),
                  "source_authentication_responsibility": "outer_trusted_loader_or_owned_environment",
                  "self_declared_hashes_do_not_authenticate_sources": True,
                  "adapter_authenticates_physical_capture": False},
        "task": copy.deepcopy(data["task"]), "task_obligations": copy.deepcopy(data["task"]["obligations"]),
        "facts": {"actions": facts_actions, "acquisitions": by_kind["acquisition"],
                  "processing_requests": by_kind["processing_request"], "processing_results": by_kind["processing_result"],
                  "selections": by_kind["selection"], "data_records": by_kind["data"],
                  "received_report_records": by_kind["report"], "selected_report_units": copy.deepcopy(selected),
                  "semantic_report_count": len(selected), "execution_count": len(by_kind["execution"]),
                  "known_incurred_cost_s": projection["counts"]["known_execution_cost_s"],
                  "unknown_cost_executions": projection["counts"]["unknown_cost_executions"],
                  "report_contents_are_not_hidden_truth": True, "report_aliases_are_not_extra_measurements": True},
        "belief": {"status": snapshot["status"], "current": current,
                   "posterior": copy.deepcopy(snapshot["posterior"]) if current else None,
                   "historical_snapshots": history_output,
                   "failed_numerical_result": copy.deepcopy(snapshot["posterior"]) if
                   projection["status"] == "ready" and snapshot["status"] != "ready" else None,
                   "no_inference_recomputed_by_adapter": True},
        "process": {"projection_status": projection["status"], "snapshot_status": snapshot["status"],
                    "issues": copy.deepcopy(projection["issues"]), "counts": copy.deepcopy(projection["counts"]),
                    "source_conflicts": copy.deepcopy(audit["conflicts"]), "execution_failures": failures},
        "coverage": {"full_scope_patch_count": len(patch_ids), "full_scope_patch_ids": patch_ids,
                     "patches": patch_states, "without_selected_V_report": absent_v,
                     "without_selected_Q_report": absent_q,
                     "channel_absence_is_not_a_completion_rule": True,
                     "all_patch_posteriors_do_not_imply_all_patch_observation": True},
        "gaps": {"engineering_and_materials": copy.deepcopy(validated["gaps"]),
                 "unresolved_task_items": copy.deepcopy(data["unresolved"]),
                 "processing_and_source_issues": copy.deepcopy(projection["issues"]),
                 "execution_failures": failures, "report_variations": variations,
                 "overlapping_categories_not_disjoint_counts": True},
        "engineering_declaration": copy.deepcopy(data["task"]["declaration_policy"]),
        "sufficiency": "not_assessed", "completion_claim": None, "full_task_complete": False,
        "next_action": None, "predicted_evidence_added": False,
        "interpretation": "traceable_task_state_not_engineering_confirmation_or_stopping",
    }
