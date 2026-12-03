"""Bounded engineering checks for separated Model A configuration ownership.

These are deterministic regression fixtures, not new performance experiments.
The posterior checks below use the real ModelALedger/SH implementation: no
stubbed posterior is counted as a scientific compatibility result. Comparisons
use completed executable prefixes only; a blocked inference cannot be skipped
to manufacture a longer common history.
"""
from __future__ import annotations

import copy
from decimal import Decimal

import pytest

from forensics.evidence.h5_model_a_provenance import ModelALedger
from forensics.scripts.h5_model_a_design import base_payload
from forensics.scripts.h5_prior_mismatch import mismatch_prior
from forensics.sim.h5_model_a_env import ModelAConfig, ModelAEnv
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_separated_env import SeparatedModelAEnv


SEED = 9921  # Existing execution-regression fixture, not a selected new world.
EPISODE = "separation-regression"
SUCCESS = {i: {"acquisition": .999} for i in range(1, 9)}
PUBLIC_METADATA = {"configuration_semantics", "profile_semantics", "engine_schema_version"}


@pytest.fixture(scope="module")
def geometry():
    return get_geometry()


def separated(geometry, *, world=None, agent=None, budget=600.):
    world = base_payload() if world is None else world
    agent = copy.deepcopy(world) if agent is None else agent
    return SeparatedModelAEnv(
        world_base_payload=world, agent_base_payload=agent, geometry=geometry,
        config=ModelAConfig(time_budget_s=budget))


def run(environment, actions, **controls):
    controls.setdefault("execution_uniform_overrides", SUCCESS)
    start = environment.reset(SEED, episode_id=EPISODE, **controls)
    assert start["provenance_snapshot"]["current"] is True
    assert start["provenance_snapshot"]["posterior"]["status"] == "ok"
    steps = []
    for index, action_id in enumerate(actions):
        row = environment.step({"action_id": action_id})
        steps.append(row)
        assert row["provenance_snapshot"]["current"] is True
        assert row["provenance_snapshot"]["posterior"]["status"] == "ok"
        if index < len(actions) - 1:
            assert not row["ended"], "never extend a failed/blocked common prefix"
    return {"start": start, "steps": steps, "end": environment.finish(),
            "private": environment.private_snapshot(),
            "deliveries": environment.deliveries(),
            "history": environment.public_history()}


def outcome_view(run_result):
    """All execution, geometric opportunity and delivered R/Y science fields."""
    return [{name: row[name] for name in
             ("execution", "acquisition", "quality_rows", "target_ids", "reports",
              "ended", "end_reason", "full_task_complete")}
            for row in run_result["steps"]]


def probability_view(snapshot):
    posterior = snapshot["posterior"]
    assert snapshot["current"] and posterior["status"] == "ok"
    return {"global": posterior["global"], "patches": posterior["patches"]}


def assert_public_compatible(actual, expected, path=()):
    """Permit only declared wrapper metadata, not arbitrary scientific keys."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        added = set(actual) - set(expected)
        assert added <= PUBLIC_METADATA, (path, added)
        assert set(expected) <= set(actual), path
        if "engine_schema_version" in added:
            assert actual["engine_schema_version"] == expected["schema_version"], path
        for key, value in expected.items():
            # New wrapper schemas and task identity are explicitly versioned.
            if key == "schema_version" and path in ((), ("task",)):
                assert isinstance(actual[key], str) and actual[key]
                continue
            if key == "id" and path == ("task",):
                assert isinstance(actual[key], str) and actual[key]
                continue
            assert_public_compatible(actual[key], value, path + (key,))
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected)):
            assert_public_compatible(left, right, path + (index,))
    else:
        assert actual == expected, (path, actual, expected)


@pytest.fixture(scope="module")
def short_runs(geometry):
    actions = geometry.fixed_sequence()[:2]
    world = base_payload()
    variants = {"center": copy.deepcopy(world),
                "low": mismatch_prior(world, "0.25"),
                "high": mismatch_prior(world, "4")}
    noise = copy.deepcopy(world)
    noise["observation_model"]["noise_distribution"] = ["0.25"] * 4
    variants["agent_noise_only"] = noise
    return {key: run(separated(geometry, world=world, agent=agent), actions)
            for key, agent in variants.items()}


@pytest.mark.parametrize("variant", ["low", "high"])
def test_prior_change_preserves_truth_reports_rng_geometry_and_costs(short_runs, variant):
    center, changed = short_runs["center"], short_runs[variant]
    assert changed["private"]["world"] == center["private"]["world"]
    assert changed["private"]["execution_random_audits"] == center["private"]["execution_random_audits"]
    assert outcome_view(changed) == outcome_view(center)
    for key in ("world_config_sha256", "world_group_sha256", "world_state_sha256"):
        assert changed["private"]["separation"][key] == center["private"]["separation"][key]
    assert changed["private"]["separation"]["agent_config_sha256"] != center["private"]["separation"]["agent_config_sha256"]
    for where in ("start", "end"):
        assert probability_view(changed[where]["provenance_snapshot"]) != probability_view(center[where]["provenance_snapshot"])
        projected = changed[where]["provenance_snapshot"]["projection"]["payload"]
        assert projected["prior"] == changed["start"]["base_payload"]["prior"]
        assert projected["prior"] != center["start"]["base_payload"]["prior"]


def test_agent_observation_assumption_does_not_change_sensor(short_runs):
    center, changed = short_runs["center"], short_runs["agent_noise_only"]
    assert changed["private"]["world"] == center["private"]["world"]
    assert changed["private"]["execution_random_audits"] == center["private"]["execution_random_audits"]
    assert outcome_view(changed) == outcome_view(center)
    assert probability_view(changed["start"]["provenance_snapshot"]) == probability_view(center["start"]["provenance_snapshot"])
    assert probability_view(changed["end"]["provenance_snapshot"]) != probability_view(center["end"]["provenance_snapshot"])
    audit = changed["private"]["separation"]
    assert audit["world_base_payload"]["observation_model"]["noise_distribution"] == ["0.50", "0.05", "0.40", "0.05"]
    assert audit["agent_base_payload"]["observation_model"]["noise_distribution"] == ["0.25"] * 4
    projection = changed["end"]["provenance_snapshot"]["projection"]["payload"]
    assert projection["observation_model"] == audit["agent_base_payload"]["observation_model"]


def test_matched_full_eight_step_path_preserves_legacy_science(geometry):
    actions = geometry.fixed_sequence()
    assert len(actions) == 8
    legacy = run(ModelAEnv(base_payload(), geometry=geometry), actions)
    current = run(separated(geometry), actions)
    for where in ("start", "end"):
        assert_public_compatible(current[where], legacy[where])
    for actual, expected in zip(current["steps"], legacy["steps"]):
        assert_public_compatible(actual, expected)
    assert current["history"] == current["steps"]
    assert current["deliveries"] == legacy["deliveries"]
    assert set(current["private"]) == set(legacy["private"]) | {"separation", "engine_schema_version"}
    assert current["private"]["engine_schema_version"] == legacy["private"]["schema_version"]
    for key in legacy["private"]:
        if key != "schema_version":
            assert current["private"][key] == legacy["private"][key], key


def test_public_interface_carries_agent_assumptions_not_true_configuration(short_runs):
    forbidden = {"world_base_payload", "world_config_sha256", "world_group_sha256",
                 "world_state_sha256", "world_draw_audit", "fixture_overrides",
                 "seed", "lambda", "observation_audits", "execution_random_audits"}

    def inspect(value):
        if isinstance(value, dict):
            assert not set(value) & forbidden
            for child in value.values():
                inspect(child)
        elif isinstance(value, list):
            for child in value:
                inspect(child)

    for result in short_runs.values():
        for key in ("start", "steps", "end", "deliveries", "history"):
            inspect(result[key])
        start = result["start"]
        assert start["base_payload"] == result["private"]["separation"]["agent_base_payload"]
        assert start["task"]["observation_model"] == start["base_payload"]["observation_model"]
        assert len(start["base_payload"]["scope"]["patches"]) == 144


def test_inputs_and_returned_configuration_are_not_live_aliases(geometry, short_runs):
    world = base_payload()
    agent = mismatch_prior(world, "4")
    original_world, original_agent = copy.deepcopy(world), copy.deepcopy(agent)
    environment = separated(geometry, world=world, agent=agent)
    world["prior"]["structural_probabilities"].clear()
    world["model"]["exposure_probability"] = "0"
    agent["prior"]["structural_probabilities"].clear()
    agent["observation_model"]["noise_distribution"] = ["0.25"] * 4
    result = run(environment, geometry.fixed_sequence()[:2])
    assert result["start"]["base_payload"] == original_agent
    assert result["private"]["separation"]["world_base_payload"] == original_world
    assert result["private"]["separation"]["agent_base_payload"] == original_agent
    assert result["private"]["world"] == short_runs["high"]["private"]["world"]
    assert outcome_view(result) == outcome_view(short_runs["high"])
    old_projection = environment.ledger.project()
    old_task = environment.public_task()
    result["start"]["base_payload"]["prior"].clear()
    result["private"]["separation"]["world_base_payload"].clear()
    public_task = environment.public_task()
    public_task["observation_model"].clear()
    returned_projection = environment.ledger.project()
    returned_projection["payload"]["model"].clear()
    assert environment.public_task() == old_task
    assert environment.ledger.project() == old_projection
    assert environment.private_snapshot()["separation"]["world_base_payload"] == original_world


def malformed(payload, problem):
    result = copy.deepcopy(payload)
    pid = result["scope"]["patches"][0]["id"]
    if problem == "missing_cell":
        result["scope"]["patches"].pop(0)
        result["prior"]["structural_probabilities"].pop(pid)
    elif problem == "wrong_area":
        result["scope"]["patches"][0]["area_m2"] = "0.001"
    elif problem == "private_top_level":
        result["world_truth"] = {"b": True}
    elif problem == "private_model_field":
        result["model"]["source_degraded_override"] = True
    elif problem == "nonempty_history":
        result["reports"] = [dict(id="already-seen", patch_id=pid,
            source_group="visual_0", repeat_group="visual_0:" + pid,
            modality="visual", quality="0.80", qualification=True,
            outcome="buckling_cue")]
    else:
        raise AssertionError(problem)
    return result


@pytest.mark.parametrize("side", ["world", "agent"])
@pytest.mark.parametrize("problem", ["missing_cell", "wrong_area", "private_top_level",
                                     "private_model_field", "nonempty_history"])
def test_scope_and_payload_boundaries_rejected_before_execution(geometry, side, problem):
    payloads = {"world": base_payload(), "agent": base_payload()}
    payloads[side] = malformed(payloads[side], problem)
    with pytest.raises(ValueError):
        separated(geometry, **payloads)


def test_illumination_is_one_shared_public_condition(geometry):
    with pytest.raises(ValueError):
        separated(geometry, world=base_payload("1"), agent=base_payload("0.20"))
    # Decimal spelling alone must not invent a different physical condition.
    environment = separated(geometry, world=base_payload("1"), agent=base_payload("1.0"))
    assert Decimal(environment.public_task()["observation_model"]["illumination"]) == 1


def test_unsupported_true_model_is_not_silently_replaced_by_agent_model(geometry):
    world = base_payload()
    world["model"]["exposure_probability"] = "0.60"
    with pytest.raises(ValueError):
        separated(geometry, world=world, agent=base_payload())


def test_retransmission_is_not_an_extra_capture_or_inference_observation(geometry):
    environment = separated(geometry, agent=mismatch_prior(base_payload(), "4"))
    environment.reset(SEED, episode_id=EPISODE, execution_uniform_overrides=SUCCESS)
    row = environment.step({"action_id": geometry.fixed_sequence()[0]})
    assert row["reports"]
    before_private = environment.private_snapshot()
    before_projection = environment.ledger.project()
    before_posterior = environment.ledger.infer_snapshot()["posterior"]
    report = copy.deepcopy(row["reports"][0])
    receipt = environment.deliver(report)
    assert receipt["status"] == "duplicate"
    after_projection = environment.ledger.project()
    assert after_projection["payload"] == before_projection["payload"]
    assert after_projection["counts"]["projected_reports"] == before_projection["counts"]["projected_reports"]
    assert environment.ledger.infer_snapshot()["posterior"] == before_posterior
    assert environment.private_snapshot() == before_private


def test_capture_failure_preserves_world_and_paid_execution(geometry):
    environment = separated(geometry, agent=mismatch_prior(base_payload(), "0.25"))
    environment.reset(SEED, episode_id=EPISODE, execution_uniform_overrides={
        1: {"acquisition": 0.}, 2: {"acquisition": .999}})
    initial = environment.private_snapshot()
    action = {"action_id": geometry.fixed_sequence()[0]}
    failed = environment.step(action)
    assert failed["execution"]["failure_reason"] == "acquisition_failure"
    assert not failed["reports"] and not failed["ended"]
    assert failed["execution"]["cost_s"]["acquisition"] == 2.
    assert failed["execution"]["cost_s"]["processing"] == 0.
    assert failed["provenance_snapshot"]["current"] is True
    after = environment.private_snapshot()
    assert after["world"] == initial["world"]
    assert after["separation"]["world_state_sha256"] == initial["separation"]["world_state_sha256"]
    second = environment.step(action)
    assert second["reports"] and second["execution"]["processing_completed"]
    assert second["execution"]["cost_s"]["movement"] == 0.


def test_captured_but_unprocessed_is_pending_not_old_current_belief(geometry):
    action_id = geometry.fixed_sequence()[0]
    budget = geometry.nominal_action_costs(action_id)["total"] - .1
    environment = separated(geometry, agent=mismatch_prior(base_payload(), "4"), budget=budget)
    environment.reset(SEED, episode_id=EPISODE, execution_uniform_overrides=SUCCESS)
    row = environment.step({"action_id": action_id})
    assert row["execution"]["acquisition_success"]
    assert not row["execution"]["processing_completed"] and not row["reports"]
    assert row["end_reason"] == "processing_pending"
    snapshot = row["provenance_snapshot"]
    assert snapshot["status"] == "pending" and snapshot["current"] is False
    assert snapshot["posterior"] is None
    assert not environment.private_snapshot()["world"]["observation_audits"]
    end = environment.finish()
    assert end["provenance_snapshot"]["current"] is False
    assert end["completion_claim"] is None and end["full_task_complete"] is False


def test_public_action_cannot_smuggle_world_or_agent_configuration(geometry):
    environment = separated(geometry)
    environment.reset(SEED, episode_id=EPISODE)
    before = environment.private_snapshot()
    for extra in ({"world_base_payload": base_payload()},
                  {"agent_base_payload": mismatch_prior(base_payload(), "4")},
                  {"cell_overrides": {}}, {"source_degraded_override": True}):
        with pytest.raises(ValueError):
            environment.step({"action_id": geometry.fixed_sequence()[0], **extra})
    assert environment.private_snapshot() == before
    assert environment.public_history() == [] and environment.deliveries() == []


@pytest.mark.parametrize("field", ["_base", "profile", "_task"])
def test_mutated_internal_configuration_fails_closed(geometry, field):
    environment = separated(geometry)
    getattr(environment, field).clear()
    with pytest.raises(ValueError, match="mutated"):
        environment.public_task()


def test_declared_agent_numerical_failure_stops_common_executable_prefix(geometry):
    # This injected failure tests control flow only. It does not replace any
    # posterior in the real-SH scientific checks above.
    class FailAfterReportLedger(ModelALedger):
        def infer_snapshot(self):
            projection = self.project()
            if not projection["payload"]["reports"]:
                return super().infer_snapshot()
            return {"status": "numerical_failure", "current": False,
                    "projection": projection, "snapshot_id": None,
                    "needs_review": False,
                    "posterior": {"status": "numerical_failure", "global": None,
                                  "patches": None, "log_evidence": None}}

    environment = SeparatedModelAEnv(
        world_base_payload=base_payload(), agent_base_payload=mismatch_prior(base_payload(), "4"),
        geometry=geometry, ledger_factory=FailAfterReportLedger)
    start = environment.reset(SEED, episode_id=EPISODE, execution_uniform_overrides=SUCCESS)
    assert start["provenance_snapshot"]["current"] is True
    action = {"action_id": geometry.fixed_sequence()[0]}
    row = environment.step(action)
    assert row["reports"] and row["execution"]["processing_completed"]
    assert row["ended"] and row["end_reason"] == "analysis_blocked"
    assert row["provenance_snapshot"]["current"] is False
    assert row["provenance_snapshot"]["posterior"]["global"] is None
    before = environment.private_snapshot()
    with pytest.raises(RuntimeError):
        environment.step(action)
    assert environment.private_snapshot() == before
    assert len(environment.public_history()) == 1
    end = environment.finish()
    assert end["completion_claim"] is None
    assert end["provenance_snapshot"]["current"] is False
