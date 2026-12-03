"""Execution/provenance integration tests for the approved fixed-action pilot.

Private controls below are declared before execution. They exercise interface
boundaries, and are not natural episode samples or policy inputs.
"""

import copy
import json
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from forensics.evidence.h5_provenance import ProvenanceLedger
from forensics.inference.h5_offline import infer
from forensics.inference.h5_reference import infer_reference
from forensics.sim.h5_reference_world import ReferenceWorld
from forensics.sim.h5_sequential_env import SequentialConfig, SequentialEnv


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "h5_offline_v1"
PATCH = "P2_C1:shell:r00:s1_1"
SECOND = "P2_C1:shell:r00:s2_1"
TARGETS = {PATCH, SECOND}
SUCCESS = {index: {"route": 0.999, "acquisition": 0.999} for index in range(1, 5)}


def _base():
    payload = json.loads((FIXTURES / "public" / "case_0007.json").read_text())
    payload["reports"] = []
    return payload


def _env(config=None, **private):
    env = SequentialEnv(_base(), config=config)
    private.setdefault("execution_uniform_overrides", SUCCESS)
    reset = env.reset(88712, episode_id="test-sequential", **private)
    return env, reset


def _step(env, action="visual_action_0004"):
    return env.step({"action_id": action})


def _records(env, kind=None):
    records = [row["record"] for row in env.deliveries()]
    return [record for record in records if kind is None or record["kind"] == kind]


def _numbers(result):
    assert result["status"] == "ok", result
    result_values = {"log_evidence": result["log_evidence"]}

    def visit(value, prefix):
        for key, item in value.items():
            if isinstance(item, dict):
                visit(item, prefix + "." + key)
            else:
                result_values[prefix + "." + key] = item

    visit(result["global"], "global")
    visit(result["patches"], "patches")
    return result_values


def _same_posterior(actual, expected, tolerance=1e-8):
    left, right = _numbers(actual), _numbers(expected)
    assert left.keys() == right.keys()
    for key in left:
        assert float(left[key]) == pytest.approx(float(right[key]), abs=tolerance, rel=0), key


def _all_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _all_keys(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _all_keys(child)


def _without_snapshots(value):
    if isinstance(value, dict):
        return {key: _without_snapshots(child) for key, child in value.items()
                if key != "provenance_snapshot"}
    if isinstance(value, list):
        return [_without_snapshots(child) for child in value]
    return value


def test_actual_selection_is_received_before_observation_and_final_cost_is_registered_once(monkeypatch):
    env, _ = _env()
    observe = ReferenceWorld.observe
    checked = []

    def observing(world, acquisition_id, patch_id, quality, **kwargs):
        tape = _records(env)
        acquisition = next(row for row in tape if row["kind"] == "acquisition"
                           and row["id"] == acquisition_id)
        data = next(row for row in tape if row["kind"] == "data"
                    and row["acquisition_id"] == acquisition_id)
        requests = [row for row in tape if row["kind"] == "processing_request"
                    and data["id"] in row["inputs"]]
        assert len(requests) == 1
        request = requests[0]
        assert {target["patch_id"] for target in request["targets"]} == TARGETS
        selections = [row for row in tape if row["kind"] == "selection"
                      and row["processing_id"] == request["id"]]
        assert {row["patch_id"] for row in selections} == TARGETS
        assert not any(row["kind"] == "execution" and row["id"] == acquisition["execution_ref"]
                       for row in tape)
        # Even if the first report already exists, the completed acquisition
        # cannot publish a current posterior before the final execution cost.
        assert env.ledger.project()["status"] == "pending"
        checked.append((acquisition_id, patch_id))
        return observe(world, acquisition_id, patch_id, quality, **kwargs)

    monkeypatch.setattr(ReferenceWorld, "observe", observing)
    result = _step(env)
    assert {patch for _, patch in checked} == TARGETS
    assert len(checked) == 2
    assert result["provenance_snapshot"]["current"]
    executions = _records(env, "execution")
    assert len(executions) == 1
    assert executions[0]["id"] == result["execution"]["id"]
    assert float(executions[0]["cost_s"]) == pytest.approx(
        result["execution"]["elapsed_s"])
    assert float(executions[0]["cost_s"]) == pytest.approx(
        sum(result["execution"]["cost_s"].values()))
    assert Decimal(env.ledger.project()["counts"]["known_execution_cost_s"]) == Decimal(
        executions[0]["cost_s"])


def test_three_real_captures_preserve_scope_source_and_match_independent_prefix_recalculation():
    base = _base()
    env, reset = _env()
    original_model = copy.deepcopy(base["model"])
    original_prior = copy.deepcopy(base["prior"])
    initial = env.private_snapshot()
    snapshots = [reset["provenance_snapshot"]]
    outputs = [_step(env) for _ in range(3)]
    snapshots.extend(output["provenance_snapshot"] for output in outputs)
    assert len(_records(env, "acquisition")) == 3
    assert len({row["id"] for row in _records(env, "acquisition")}) == 3
    assert len(_records(env, "report")) == 6
    assert len(_records(env, "execution")) == 3
    for count, snapshot in enumerate(snapshots):
        assert snapshot["current"]
        payload = snapshot["projection"]["payload"]
        assert len(payload["scope"]["patches"]) == 144
        assert payload["scope"] == base["scope"]
        assert payload["prior"] == original_prior
        assert payload["model"] == original_model
        assert len(payload["reports"]) == count*2
        assert {row["source_group"] for row in payload["reports"]} <= {"visual_0"}
        assert all(row["repeat_group"] == "visual_0:" + row["patch_id"]
                   for row in payload["reports"])
        _same_posterior(snapshot["posterior"], infer(payload), 1e-9)
        _same_posterior(snapshot["posterior"], infer(payload, refined=True), 1e-9)
        low = infer_reference(payload, precision=60)
        high = infer_reference(payload, precision=80)
        _same_posterior(snapshot["posterior"], high)
        low_numbers, high_numbers = _numbers(low), _numbers(high)
        with localcontext() as context:
            context.prec = 90
            assert all(abs(Decimal(low_numbers[key])-Decimal(high_numbers[key]))
                       <= Decimal("1e-30") for key in low_numbers)
    assert [output["execution"]["elapsed_s"] for output in outputs[1:]] == pytest.approx(
        [3.2, 3.2])
    final = env.finish()
    assert final["end_reason"] == "sequence_exhausted"
    assert len(env.ledger.project()["payload"]["reports"]) == 6
    # Private world facts must survive new acquisition IDs without redrawing.
    after = env.private_snapshot()
    assert initial["world"]["cells"] == after["world"]["cells"]
    assert initial["world"]["source_degraded"] == after["world"]["source_degraded"]


def test_reference_quality_keeps_all_positions_and_does_not_drop_rejected_targets():
    controls = {1: {patch: {"eligibility_rejection": 0.01} for patch in TARGETS}}
    cells = {patch: {"e": True} for patch in TARGETS}
    env, _ = _env(cell_overrides=cells, observation_uniform_overrides=controls)
    result = _step(env)
    rows = result["quality_rows"]
    assert len(rows) == 144
    assert set(result["target_ids"]) == TARGETS
    reports = result["provenance_snapshot"]["projection"]["payload"]["reports"]
    assert len(reports) == 2
    assert all(not row["qualification"] and row["outcome"] == "indeterminate" for row in reports)
    qualities = {row["patch_id"]: float(row["quality"]) for row in reports}
    assert qualities[PATCH] == pytest.approx(0.8077297746318891, abs=1e-14)
    assert qualities[SECOND] == pytest.approx(0.8141190964215076, abs=1e-14)
    assert all(row["quality"] != "0.80" for row in reports)
    assert len(result["provenance_snapshot"]["posterior"]["patches"]) == 144
    assert not any(row["kind"] == "report" and row["patch_id"] not in TARGETS
                   for row in _records(env))
    assert {row["patch_id"] for row in rows if row["assessment"] == "assessed"} == TARGETS
    assert all(row["assessment"] == "not_assessed" for row in rows
               if row["patch_id"] not in TARGETS)
    assert all(row["geometric_status"] == "observed" and row["quality_proxy"] >= 0.8
               for row in rows if row["patch_id"] in TARGETS)
    assert len(result["model_view"]["never_reported_patch_ids"]) == 142
    assert len(result["model_view"]["no_qualified_report_patch_ids"]) == 144
    assert not result["full_task_complete"]


def test_zero_targets_retains_successful_capture_full_quality_and_cost_without_empty_request():
    env, reset = _env()
    result = _step(env, "visual_action_0001")
    assert result["acquisition"]["status"] == "captured"
    assert len(result["quality_rows"]) == 144
    assert result["target_ids"] == []
    assert result["reports"] == []
    assert len(_records(env, "acquisition")) == len(_records(env, "data")) == 1
    assert _records(env, "processing_request") == []
    assert _records(env, "selection") == []
    assert _records(env, "report") == []
    assert result["execution"]["elapsed_s"] > 0
    _same_posterior(result["provenance_snapshot"]["posterior"],
                    reset["provenance_snapshot"]["posterior"], 0)
    assert len(result["provenance_snapshot"]["projection"]["payload"]["scope"]["patches"]) == 144


def test_delivery_replay_duplicates_and_report_aliases_preserve_likelihood_and_cost():
    env, _ = _env()
    result = _step(env)
    baseline = result["provenance_snapshot"]
    original_cost = env.ledger.project()["counts"]["known_execution_cost_s"]
    original_payload = copy.deepcopy(baseline["projection"]["payload"])
    original_posterior = copy.deepcopy(baseline["posterior"])
    tape = env.deliveries()
    replay = ProvenanceLedger(_base(), scope_ref="P2_C1:grid.v1", profile=env.profile)
    for item in tape:
        replay.receive(item["message_id"], item["record"])
    replayed = replay.infer_snapshot()
    assert replayed["projection"]["payload"] == original_payload
    _same_posterior(replayed["posterior"], original_posterior, 0)
    for record in _records(env):
        env.deliver(record)
    alias = copy.deepcopy(_records(env, "report")[0])
    alias["id"] += ":retransmission-alias"
    env.deliver(alias)
    after = env.ledger.infer_snapshot()
    assert after["projection"]["payload"] == original_payload
    _same_posterior(after["posterior"], original_posterior, 0)
    assert after["projection"]["counts"]["known_execution_cost_s"] == original_cost
    assert len(after["projection"]["payload"]["reports"]) == 2
    assert len(env.private_snapshot()["world"]["observation_audits"]) == 2


@pytest.mark.parametrize("fault", ("route", "acquisition"))
def test_execution_failures_do_not_become_negative_reports_or_false_capture_roots(fault):
    overrides = {1: {"route": 0 if fault == "route" else 0.999,
                     "acquisition": 0 if fault == "acquisition" else 0.999}}
    env, reset = _env(execution_uniform_overrides=overrides)
    result = _step(env)
    assert result["reports"] == []
    assert result["quality_rows"] == []
    assert _records(env, "data") == []
    assert _records(env, "processing_request") == []
    assert _records(env, "report") == []
    assert len(_records(env, "execution")) == 1
    if fault == "route":
        assert result["acquisition"] is None
        assert _records(env, "acquisition") == []
    else:
        assert result["acquisition"]["status"] == "failed"
        assert len(_records(env, "acquisition")) == 1
    assert result["execution"]["elapsed_s"] > 0
    _same_posterior(result["provenance_snapshot"]["posterior"],
                    reset["provenance_snapshot"]["posterior"], 0)


def test_processing_budget_failure_preserves_capture_and_pending_declared_targets():
    reference, _ = _env()
    successful = _step(reference)
    cost = successful["execution"]["elapsed_s"]
    env, _ = _env(config=SequentialConfig(time_budget_s=cost-0.1))
    result = _step(env)
    assert result["acquisition"]["status"] == "captured"
    assert len(result["quality_rows"]) == 144
    assert set(result["target_ids"]) == TARGETS
    assert len(_records(env, "data")) == 1
    assert len(_records(env, "processing_request")) == 1
    assert len(_records(env, "selection")) == 2
    assert _records(env, "report") == []
    assert result["reports"] == []
    assert env.ledger.project()["status"] == "pending"
    assert not result["provenance_snapshot"]["current"]
    assert result["execution"]["elapsed_s"] == pytest.approx(cost-0.4)
    assert result["ended"]
    assert "budget" in result["end_reason"]


def test_budget_before_any_capture_records_execution_without_generating_truth_reports():
    env, _ = _env(config=SequentialConfig(time_budget_s=0.1))
    result = _step(env)
    assert result["acquisition"] is None
    assert result["reports"] == result["quality_rows"] == []
    assert _records(env, "acquisition") == []
    assert _records(env, "data") == []
    assert len(_records(env, "execution")) == 1
    assert result["execution"]["elapsed_s"] <= 0.1
    assert result["ended"]
    assert "budget" in result["end_reason"]


@pytest.mark.parametrize("action", (
    {}, {"action_id": "visual_action_unknown"}, {"action_id": "visual_action_0004", "seed": 1},
    {"action_id": "visual_action_0004", "qualification": True},
    {"action_id": 4}, None,
))
def test_invalid_actions_cannot_charge_cost_or_change_world_and_ledger(action):
    env, _ = _env()
    before = (env.deliveries(), env.public_history(), env.private_snapshot(), env.public_task())
    with pytest.raises((ValueError, TypeError)):
        env.step(action)
    assert (env.deliveries(), env.public_history(), env.private_snapshot(), env.public_task()) == before


def test_public_task_and_execution_history_exclude_actual_hidden_state_and_sampling_controls():
    env, reset = _env(
        cell_overrides={PATCH: {"b": True, "e": False, "m": True}},
        source_degraded_override=True,
        observation_uniform_overrides={1: {PATCH: {"ineligible_mimic_trigger": 0.01}}},
    )
    result = _step(env)
    forbidden = {
        "seed", "branch", "lambda", "cells", "b", "e", "m", "c", "source_degraded",
        "world_draw_audit", "observation_audits", "uniform", "uniform_overrides",
        "execution_uniform_overrides", "observation_uniform_overrides", "cell_overrides",
        "source_degraded_override", "path", "private_truth", "direct_support",
    }
    # Posterior query names are allowed in snapshots, but actual world labels
    # and the private path are absent from policy-facing task/history/records.
    for public in (env.public_task(), env.public_history(), env.deliveries()):
        assert not (set(_all_keys(_without_snapshots(public))) & forbidden)
    for public in (reset, result):
        without_snapshot = {key: value for key, value in public.items()
                            if key != "provenance_snapshot"}
        assert not (set(_all_keys(without_snapshot)) & forbidden)
    assert set(result["provenance_snapshot"]["projection"]["payload"]) == {
        "schema_version", "scope", "prior", "model", "reports",
    }


def test_conflicting_redelivery_invalidates_current_snapshot_without_erasing_history():
    env, _ = _env()
    first = _step(env)["provenance_snapshot"]
    historical_id = first["snapshot_id"]
    bad = copy.deepcopy(_records(env, "report")[0])
    bad["qualification"] = True
    bad["outcome"] = "suspected" if bad["outcome"] != "suspected" else "buckling_cue"
    env.deliver(bad)
    assert env.ledger.project()["status"] == "conflict"
    current = env.ledger.infer_snapshot()
    assert not current["current"]
    historical = next(row for row in env.ledger.snapshots()
                      if row["snapshot_id"] == historical_id)
    assert historical["posterior"] == first["posterior"]
    assert not historical["current"]
    assert historical["needs_review"]


def test_mid_processing_exception_retains_capture_and_cost_but_publishes_no_partial_action(monkeypatch):
    env, _ = _env()
    original = ReferenceWorld.observe
    seen = []

    def fail_second(world, acquisition_id, patch_id, quality, **kwargs):
        seen.append(patch_id)
        if len(seen) == 2:
            raise RuntimeError("fixture text containing private B/E/M must not escape")
        return original(world, acquisition_id, patch_id, quality, **kwargs)

    monkeypatch.setattr(ReferenceWorld, "observe", fail_second)
    result = _step(env)
    assert len(seen) == 2
    assert result["acquisition"]["status"] == "captured"
    assert result["reports"] == []
    assert _records(env, "report") == []
    assert len(_records(env, "execution")) == 1
    assert len(_records(env, "data")) == 1
    assert len(_records(env, "processing_request")) == 1
    assert len(_records(env, "selection")) == 2
    assert _records(env, "processing_result")[0]["status"] == "failed"
    assert result["execution"]["cost_s"]["processing"] == 0.4
    assert not result["provenance_snapshot"]["current"]
    assert result["ended"]
    assert result["end_reason"] == "execution_error"
    assert len(env.private_snapshot()["world"]["observation_audits"]) == 1
    assert "private B/E/M" not in json.dumps(result)
    assert set(result["target_ids"]) == TARGETS
