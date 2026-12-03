"""Approved paired V/Q execution, with typed provenance and shared world.

Only public geometry is reused from the legacy environment. No legacy world,
capture, private eligibility or validity evaluator is invoked. The new world is
private; the public provenance ledger sees only actual stage deliveries.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from decimal import Decimal

from forensics.evidence.h5_condition_provenance import (
    ConditionLedger, VISUAL_PROFILE, CONDITION_PROFILE,
)
from forensics.inference.h5_contract import InputError, validate_payload
from forensics.sim.bridge_damage import rng_for
from forensics.sim.bridge_observation import ObservationConfig, ObservationModel
from forensics.sim.buckling_env import BucklingConfig, BucklingEnv, route_failure_probability
from forensics.sim.h5_reference_world import ReferenceWorld, STAGES
from forensics.sim.h5_condition_world import ConditionWorld, DEFAULT_MODEL, Q_STAGES


VERSION = "h5.condition_sequential.v1"
PROPERTY = 'buckling_presence'
Q_PROPERTY = 'direct_morphology_eligibility'
SCOPE_REF = "P2_C1:grid.v1"
ACTION_IDS = ("visual_action_0004", "visual_action_0001")
MAIN_SEQUENCE = ("visual_action_0004", "condition_action_0004")
PROFILE = {
    "id": "h5_reference_visual.v1",
    "processor_id": "h5_reference_joint_observer",
    "version": "1",
    "config_ref": "h5_centre_reference_q_ge_080.v1",
    "quality_basis": "public_nominal_geometric_proxy",
}


@dataclass(frozen=True)
class ConditionSequentialConfig:
    """Only finite action/time caps may be changed for budget-boundary fixtures."""

    max_actions: int = 2
    time_budget_s: float = 600.0

    def __post_init__(self):
        if type(self.max_actions) is not int or not 1 <= self.max_actions <= 2:
            raise InputError("action cap must be an integer between 1 and 2")
        if (type(self.time_budget_s) not in (int, float)
                or not math.isfinite(self.time_budget_s)
                or not 0 < self.time_budget_s <= 600):
            raise InputError("time cap must be finite, positive and at most 600 seconds")


class _PublicGeometryQuality:
    """Reuse only the deterministic public point-quality calculation."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.config = ObservationConfig()
        self.occluders = ()

    def point_quality(self, *args):
        return ObservationModel.point_quality(self, *args)


def _uniform(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
        raise InputError("private uniform fixture values must be finite in [0,1)")
    return float(value)


def _indexed_map(value, name):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise InputError(name + " must be an integer-indexed mapping")
    if any(type(index) is not int or not 1 <= index <= 2 for index in value):
        raise InputError(name + " indices must be integers between 1 and 2")
    return value


class ConditionSequentialEnv:
    """Execute public visual actions, then publish one complete-action snapshot.

    Runner-only fixture parameters belong to reset, never to step or public
    task data. This class performs no file I/O. Its public outputs are copies.
    """

    def __init__(self, base_payload, *, config=None, condition_model=None):
        validate_payload(base_payload)
        if base_payload["reports"]:
            raise InputError("sequential base payload must have no previous reports")
        self.config = config if config is not None else ConditionSequentialConfig()
        if not isinstance(self.config, ConditionSequentialConfig):
            raise InputError("ConditionSequentialConfig required")
        self._condition_model = copy.deepcopy(DEFAULT_MODEL if condition_model is None else condition_model)
        # __init__ builds only the old public geometry, task and movement graph.
        # Its reset/_capture/private world methods are deliberately never used.
        geometry_env = BucklingEnv(BucklingConfig(
            ultrasound_enabled=False, max_actions=self.config.max_actions,
            time_budget_s=self.config.time_budget_s))
        self._geometry = geometry_env._geometry
        self._agent = geometry_env._agent
        self._graph = geometry_env._graph
        self._surface = geometry_env._surface
        self._patches = copy.deepcopy(geometry_env._patches)
        self._quality = _PublicGeometryQuality(self._geometry)
        self._actions = {key: copy.deepcopy(geometry_env._actions[key]) for key in ACTION_IDS}
        for key in ACTION_IDS:
            q_key = key.replace('visual_', 'condition_', 1)
            self._actions[q_key] = copy.deepcopy(self._actions[key])
            self._actions[q_key]['id'] = q_key
            self._actions[q_key]['modality'] = 'visual_condition'
        supplied = {row["id"]: Decimal(row["area_m2"]) for row in base_payload["scope"]["patches"]}
        expected = {key: Decimal(str(row["area_m2"])) for key, row in self._patches.items()}
        if len(supplied) != 144 or supplied != expected:
            raise InputError("complete current public 144-patch geometry and exact areas required")
        self._base = copy.deepcopy(base_payload)
        self.profile = copy.deepcopy(VISUAL_PROFILE)
        self.condition_profile = copy.deepcopy(CONDITION_PROFILE)
        expected_quality = {'P2_C1:shell:r00:s1_1': 0.8077297746318891,
                            'P2_C1:shell:r00:s2_1': 0.8141190964215076}
        calculated = {row['patch_id']: row['quality_proxy'] for row in
                      self._quality_rows(self._actions['visual_action_0004'])
                      if row['model_scope_supported']}
        if set(calculated) != set(expected_quality) or any(
                abs(calculated[pid] - value) > 1e-14 for pid, value in expected_quality.items()):
            raise InputError('approved target geometry or quality drifted')
        self._task = {
            "schema_version": VERSION,
            "id": "p2_c1_condition_comparison_v1",
            "component_id": "P2_C1",
            "scope_ref": SCOPE_REF,
            "time_semantics": "inspection_snapshot_static",
            "source_kind": "synthetic_state",
            "image": None,
            "full_scope_patch_ids": sorted(self._patches),
            "patches": copy.deepcopy(list(self._patches.values())),
            "actions": copy.deepcopy(list(self._actions.values())),
            "nominal_graph": copy.deepcopy(geometry_env._task["nominal_graph"]),
            "max_actions": self.config.max_actions,
            "time_budget_s": self.config.time_budget_s,
            "main_script": list(MAIN_SEQUENCE),
            "allowed_scripts": [['visual_action_0004', 'visual_action_0004'], list(MAIN_SEQUENCE)],
            "condition_model": copy.deepcopy(self._condition_model),
            "model_quality_threshold": 0.80,
            "target_rule": "all_geometrically_observed_patches_with_q_ge_080",
            "quality_basis": PROFILE["quality_basis"],
            "position_basis": "ideal_registered_discrete_task_patches",
            "motion_protocol": "distance_hazard_route_abort_before_departure_v1",
            "model_assumptions": {
                "static_local_eligibility_and_mimic": True,
                "one_shared_visual_source_state": True,
                "extra_residual_correlation": "0",
                "frame_level_extra_state": False,
                "condition_has_direct_b_dependence": False,
            },
            "execution_parameters": {
                "request_checks_s": 0.5, "visual_preparation_s": 0.3,
                "visual_acquisition_s": 2.0, "processing_s": 0.4,
                "condition_processing_per_capture_s": 0.8,
                "navigation_failure_per_m": 0.005, "acquisition_failure": 0.02,
                "basis": "approved_synthetic_condition_pilot_2026_10_21",
                "visual_parameter_basis": "reused_synthetic_development_configuration",
                "condition_parameter_basis": "newly_approved_synthetic_development_assumptions",
            },
            "posterior_feedback_enabled": False,
            "completion_rule_enabled": False,
            "effective_confirmation_evaluation_enabled": False,
        }
        self._active = False
        self._finished = False

    def public_task(self):
        return copy.deepcopy(self._task)

    def nominal_action_costs(self, action_id):
        """Public graph-based successful-action costs, without random outcomes."""
        if action_id not in self._actions:
            raise InputError("approved visual action ID required")
        path = self._graph.shortest_path(
            getattr(self, "_node", self._graph.start), self._actions[action_id]["node_id"])
        if path is None:
            raise InputError("no nominal path for this action")
        costs = {
            "request_checks": 0.5, "movement": sum(edge.time_s for edge in path),
            "preparation": 0.3, "acquisition": 2.0,
            "processing": 0.8 if action_id.startswith('condition_') else 0.4,
        }
        return {**costs, "total": sum(costs.values())}

    def reset(self, seed=0, *, episode_id="episode_000", cell_overrides=None,
              source_degraded_override=None, execution_uniform_overrides=None,
              observation_uniform_overrides=None, condition_uniform_overrides=None):
        if type(seed) is not int or not isinstance(episode_id, str) or not episode_id:
            raise InputError("private integer seed and neutral nonempty episode ID required")
        execution_overrides = {}
        for index, values in _indexed_map(execution_uniform_overrides, "execution fixtures").items():
            if not isinstance(values, dict) or set(values) - {"route", "acquisition"}:
                raise InputError("unknown execution uniform fixture stage")
            execution_overrides[index] = {key: _uniform(value) for key, value in values.items()}
        observation_overrides = {}
        for index, patches in _indexed_map(observation_uniform_overrides, "observation fixtures").items():
            if not isinstance(patches, dict) or set(patches) - set(self._patches):
                raise InputError("unknown observation fixture patch")
            observation_overrides[index] = {}
            for pid, values in patches.items():
                if not isinstance(values, dict) or set(values) - set(STAGES):
                    raise InputError("unknown observation uniform fixture stage")
                observation_overrides[index][pid] = {key: _uniform(value) for key, value in values.items()}
        # Validate all fixtures before changing the live episode.
        condition_overrides = {}
        for index, patches in _indexed_map(condition_uniform_overrides, 'condition fixtures').items():
            if not isinstance(patches, dict) or set(patches) - set(self._patches):
                raise InputError('unknown condition fixture patch')
            condition_overrides[index] = {}
            for pid, values in patches.items():
                if not isinstance(values, dict) or set(values) - set(Q_STAGES):
                    raise InputError('unknown condition uniform fixture stage')
                condition_overrides[index][pid] = {key: _uniform(value) for key, value in values.items()}
        world = ConditionWorld(copy.deepcopy(self._base), seed, condition_model=self._condition_model,
                               cell_overrides=cell_overrides,
                               source_degraded_override=source_degraded_override)
        self._world = world
        self._seed = seed
        self._episode_id = episode_id
        self._execution_overrides = execution_overrides
        self._observation_overrides = observation_overrides
        self._condition_overrides = condition_overrides
        self._private_fixtures = {
            "cell_overrides": copy.deepcopy(cell_overrides or {}),
            "source_degraded_override": source_degraded_override,
            "execution_uniform_overrides": copy.deepcopy(execution_overrides),
            "observation_uniform_overrides": copy.deepcopy(observation_overrides),
            "condition_uniform_overrides": copy.deepcopy(condition_overrides),
        }
        self._step = 0
        self._capture_count = 0
        self._elapsed = 0.0
        self._node = self._graph.start
        self._history = []
        self._stages = []
        self._end_reason = None
        self._finished = False
        self._active = True
        self._source_alias = {
            "original_source_id": episode_id + ":visual:source0",
            "model_source_group": "visual_0",
            "scope": "this_episode_only",
        }
        self.ledger = ConditionLedger(copy.deepcopy(self._base), scope_ref=SCOPE_REF,
                                      condition_model=copy.deepcopy(self._condition_model),
                                      visual_profile=copy.deepcopy(self.profile),
                                      condition_profile=copy.deepcopy(self.condition_profile))
        self._initial_snapshot = self.ledger.infer_snapshot()
        return copy.deepcopy({
            "schema_version": VERSION, "episode_id": episode_id, "task": self._task,
            "base_payload": self._base, "profile": self.profile,
            "source_alias": self._source_alias,
            "agent": {"id": "spatial", "node_id": self._node},
            "provenance_snapshot": self._initial_snapshot,
            "full_task_complete": False,
        })

    def _stage(self, stage, **fields):
        row = {"sequence": len(self._stages) + 1, "step_index": self._step,
               "type": stage, **copy.deepcopy(fields)}
        self._stages.append(row)
        return row

    def deliver(self, record, message_id=None):
        """Deliver now; retransmissions are recorded without execution charges."""
        if not hasattr(self, "ledger"):
            raise RuntimeError("reset required")
        if message_id is None:
            message_id = f"{self._episode_id}:message{len(self.ledger.audit()['deliveries']) + 1:05d}"
        receipt = self.ledger.receive(message_id, copy.deepcopy(record))
        self._stage("provenance_delivered", message_id=message_id,
                    record_kind=record.get("kind"), record_id=record.get("id"),
                    delivery_sequence=receipt["sequence"], receipt_status=receipt["status"])
        return copy.deepcopy(receipt)

    def _checkpoint(self, stage):
        projection = self.ledger.project()
        self._stage("projection_checkpoint", phase=stage, status=projection["status"],
                    issue_codes=sorted({issue["code"] for issue in projection["issues"]}),
                    projected_report_count=projection["counts"]["projected_reports"])

    def _execution_uniform(self, stage):
        fixture = self._execution_overrides.get(self._step, {})
        if stage in fixture:
            return fixture[stage]
        return rng_for(self._seed, "h5_condition_pair_execution_v1", "execution",
                       self._step, stage).random()

    def _observation_uniforms(self, pid, channel):
        stages = Q_STAGES if channel == 'Q' else STAGES
        values = {stage: rng_for(self._seed, 'h5_condition_pair_observation_v1',
                                self._step, pid, channel, stage).random() for stage in stages}
        fixtures = self._condition_overrides if channel == 'Q' else self._observation_overrides
        values.update(fixtures.get(self._step, {}).get(pid, {}))
        return values

    def _quality_rows(self, action):
        rows = []
        for pid, patch in self._patches.items():
            geometric, quality = self._quality.point_quality(
                tuple(action["camera_position_m"]), tuple(action["forward"]),
                self._surface, *patch["uv_m"], self._agent)
            target = geometric == "observed" and quality is not None and quality >= 0.80
            rows.append({
                "patch_id": pid, "geometric_status": geometric,
                "quality_proxy": quality, "model_scope_supported": target,
                "assessment": "pending" if target else "not_assessed",
                "view_reason": "predeclared_reference_quality_target" if target else
                               "quality_below_model_range" if geometric == "observed" else geometric,
            })
        return rows

    def step(self, action):
        if not self._active:
            raise RuntimeError("reset required or episode ended")
        if (not isinstance(action, dict) or set(action) != {"action_id"}
                or not isinstance(action["action_id"], str)
                or action["action_id"] not in self._actions):
            raise InputError("choose exactly one approved public visual action ID")
        candidate = self._actions[action["action_id"]]
        condition_action = candidate['id'].startswith('condition_')
        property_id = Q_PROPERTY if condition_action else PROPERTY
        profile = self.condition_profile if condition_action else self.profile
        processing_cost = 0.8 if condition_action else 0.4
        self._step += 1
        execution_id = f"{self._episode_id}:exec{self._step:04d}"
        first_stage = len(self._stages)
        first_delivery = len(self.deliveries())
        self._stage("execution_started", execution_id=execution_id, action_id=candidate["id"])
        costs = {"request_checks": 0.0, "movement": 0.0, "preparation": 0.0,
                 "acquisition": 0.0, "processing": 0.0}
        before = self._elapsed
        failure = None
        traversed = []
        acquisition = None
        quality_rows = []
        target_ids = []
        reports = []
        processing_id = None
        processing_finished = False

        def pay(stage, amount):
            nonlocal failure
            if self._elapsed + amount > self.config.time_budget_s + 1e-9:
                failure = "insufficient_time_for_next_phase"
                self._end_reason = "budget_exhausted"
                self._stage("phase_not_started", execution_id=execution_id, phase=stage,
                            reason="insufficient_time_for_next_phase")
                return False
            self._elapsed += amount
            costs[stage] += amount
            self._stage("phase_paid", execution_id=execution_id, phase=stage,
                        cost_s=amount, cumulative_s=self._elapsed)
            return True

        try:
            path = self._graph.shortest_path(self._node, candidate["node_id"])
            can_capture = pay("request_checks", 0.5)
            if can_capture and path is None:
                failure = "no_nominal_path"
                can_capture = False
            if can_capture:
                distance = sum(edge.length_m for edge in path)
                if self._execution_uniform("route") < route_failure_probability(distance, 0.005):
                    failure = "route_aborted_before_departure"
                    can_capture = False
                else:
                    for edge in path:
                        if not pay("movement", edge.time_s):
                            can_capture = False
                            break
                        traversed.append(edge.edge_id)
                        self._node = edge.end
            if can_capture:
                can_capture = pay("preparation", 0.3)
            if can_capture:
                can_capture = pay("acquisition", 2.0)
            if can_capture:
                capture_failed = self._execution_uniform("acquisition") < 0.02
                acquisition_id = execution_id + ":capture"
                acquisition = {
                    "kind": "acquisition", "id": acquisition_id,
                    "producer_id": self._source_alias["original_source_id"],
                    "basis": "simulated", "status": "failed" if capture_failed else "captured",
                    "execution_ref": execution_id, "captured_at": None, "pose": None,
                }
                self.deliver(acquisition)
                self._stage("capture_failed" if capture_failed else "capture_succeeded",
                            acquisition_id=acquisition_id, execution_id=execution_id)
                if capture_failed:
                    failure = "acquisition_failure"
                else:
                    self._capture_count += 1
                    data_id = acquisition_id + ":data"
                    self.deliver({"kind": "data", "id": data_id,
                                  "acquisition_id": acquisition_id, "parents": [], "digest": None})
                    quality_rows = self._quality_rows(candidate)
                    target_ids = [row["patch_id"] for row in quality_rows if row["model_scope_supported"]]
                    self._stage("targets_frozen", acquisition_id=acquisition_id,
                                target_ids=target_ids, complete_quality_row_count=len(quality_rows))
                    if target_ids:
                        processing_id = acquisition_id + ":primary"
                        targets = [{"scope_ref": SCOPE_REF, "patch_id": pid,
                                    "property_id": property_id} for pid in target_ids]
                        self.deliver({
                            "kind": "processing_request", "id": processing_id,
                            "inputs": [data_id], "profile": copy.deepcopy(profile),
                            "requested_at": None, "targets": targets,
                        })
                        for index, target in enumerate(targets):
                            self.deliver({"kind": "selection",
                                          "id": processing_id + f":selection{index:03d}",
                                          "processing_id": processing_id, **target})
                        self._checkpoint("all_targets_preselected")
                    if pay("processing", processing_cost):
                        # This is a real software boundary before the first call
                        # into the private observer, after every selection.
                        self._stage("observation_sample_started" if target_ids else
                                    "processing_completed_without_targets", acquisition_id=acquisition_id,
                                    processing_id=processing_id, target_ids=target_ids)
                        quality_by_id = {row["patch_id"]: row["quality_proxy"] for row in quality_rows}
                        for index, pid in enumerate(target_ids):
                            if condition_action:
                                observed = self._world.observe_condition(
                                    acquisition_id, pid, quality_by_id[pid],
                                    uniform_overrides=self._observation_uniforms(pid, 'Q'))
                            else:
                                observed = self._world.observe(
                                    acquisition_id, pid, quality_by_id[pid],
                                    uniform_overrides=self._observation_uniforms(pid, 'V'))
                            report = {
                                "kind": "report", "id": processing_id + f":report{index:03d}",
                                "processing_id": processing_id, "scope_ref": SCOPE_REF,
                                "patch_id": pid, "property_id": property_id, "source_group": "visual_0",
                                "repeat_group": "visual_0:" + pid,
                                "modality": "visual_condition" if condition_action else "visual",
                                "quality": str(quality_by_id[pid]), "assessment": "assessed",
                            }
                            report.update(observed)
                            reports.append(report)
                        if processing_id is not None:
                            self.deliver({"kind": "processing_result", "id": processing_id + ":result",
                                          "processing_id": processing_id, "status": "completed",
                                          "completed_at": None})
                            processing_finished = True
                            for report in reports:
                                self.deliver(report)
                        for row in quality_rows:
                            if row["model_scope_supported"]:
                                row["assessment"] = "assessed"
                        self._checkpoint("complete_target_reports_received")
        except Exception as exc:
            # Preserve completed stages and immutable lineage; do not expose
            # exception text that could contain private fixture/world values.
            failure = "execution_interface_error"
            self._end_reason = "execution_error"
            self._stage("execution_interface_error", execution_id=execution_id,
                        exception_type=type(exc).__name__)
            if processing_id is not None and not processing_finished:
                self.deliver({"kind": "processing_result", "id": processing_id + ":result",
                              "processing_id": processing_id, "status": "failed", "completed_at": None})
            # In-memory samples generated before a fault are not delivered
            # reports and are kept exclusively in the private observer audit.
            # The ledger is the authority for what was actually published.
            # This also covers an exception during report delivery after the
            # processing_result was registered as completed.
            sampled_ids = {report['id'] for report in reports}
            reports = [copy.deepcopy(delivery['record'])
                       for delivery in self.deliveries()[first_delivery:]
                       if delivery['record']['kind'] == 'report'
                       and delivery['record']['id'] in sampled_ids]

        self._elapsed = before + sum(costs.values())
        execution = {
            "id": execution_id, "episode_id": self._episode_id, "step_index": self._step,
            "action_id": candidate["id"],
            "modality": "visual_condition" if condition_action else "visual", "actual_node": self._node,
            "traversed_edges": traversed,
            "nominal_camera_pose": {
                "position_m": copy.deepcopy(candidate["camera_position_m"]),
                "forward": copy.deepcopy(candidate["forward"]),
                "basis": "public_nominal_action_not_measured_pose",
            },
            "acquisition_success": acquisition is not None and acquisition["status"] == "captured",
            "processing_completed": processing_finished if target_ids else
                                    acquisition is not None and acquisition["status"] == "captured"
                                    and costs["processing"] > 0,
            "report_delivery_complete": processing_finished and len(reports) == len(target_ids),
            "failure_reason": failure, "cost_s": costs,
            "elapsed_s": sum(costs.values()), "cumulative_s": self._elapsed,
        }
        # Only one immutable final execution total, after all incurred costs.
        self.deliver({"kind": "execution", "id": execution_id,
                      "action_ref": candidate["id"], "cost_s": str(sum(costs.values()))})
        self._stage("execution_finalized", execution_id=execution_id)
        snapshot = self.ledger.infer_snapshot()
        self._stage("action_snapshot_published", execution_id=execution_id,
                    status=snapshot["status"], snapshot_id=snapshot["snapshot_id"],
                    current=snapshot["current"], delivery_sequence=len(self.deliveries()))
        if self._end_reason is None and snapshot["status"] != "ready":
            self._end_reason = "analysis_blocked"
        if self._end_reason is None and self._step >= self.config.max_actions:
            self._end_reason = 'sequence_exhausted'
        if self._end_reason is None and self._elapsed >= self.config.time_budget_s - 1e-9:
            self._end_reason = 'budget_exhausted'
        self._active = self._end_reason is None
        result = {
            "schema_version": VERSION, "execution": execution, "acquisition": acquisition,
            "quality_rows": quality_rows, "target_ids": target_ids, "reports": reports,
            "stages": copy.deepcopy(self._stages[first_stage:]),
            "delivery_range": {"first": first_delivery + 1, "last": len(self.deliveries())},
            "source_alias": copy.deepcopy(self._source_alias),
            "provenance_snapshot": snapshot,
            "snapshot_semantics": "as_returned_at_action_completion; later_validity_in_ledger_snapshots",
            "model_view": self._coverage(snapshot),
            "ended": not self._active, "end_reason": self._end_reason,
            "full_task_complete": False,
        }
        self._history.append(copy.deepcopy(result))
        return copy.deepcopy(result)

    def _coverage(self, snapshot):
        payload = snapshot['projection']['payload']
        reports = payload['visual']['reports']
        q_reports = payload['condition_reports']
        visual_seen = {row["patch_id"] for row in reports}
        condition_seen = {row['patch_id'] for row in q_reports}
        seen = visual_seen | condition_seen
        qualified = {row["patch_id"] for row in reports if row["qualification"]}
        return {
            "full_scope_patch_count": len(self._patches),
            "projected_report_count": len(reports) + len(q_reports),
            "visual_report_count": len(reports),
            "condition_report_count": len(q_reports),
            "condition_reported_patch_ids": sorted(condition_seen),
            "visual_reported_patch_ids": sorted(visual_seen),
            "visual_never_reported_patch_ids": sorted(set(self._patches) - visual_seen),
            "qualification_channel": "visual_only",
            "reported_patch_ids": sorted(seen),
            "never_reported_patch_ids": sorted(set(self._patches) - seen),
            "no_qualified_report_patch_ids": sorted(set(self._patches) - qualified),
            "complete_received_history_supported": snapshot["projection"]["status"] == "ready",
            "model_scope_supported": snapshot["status"] == "ready" and snapshot["current"],
            "full_task_complete": False,
            "sufficiency_not_evaluated": True,
        }

    def finish(self):
        if not hasattr(self, "ledger") or self._finished:
            raise RuntimeError("reset required or already finalized")
        snapshot = self.ledger.infer_snapshot()
        if self._end_reason is None:
            self._end_reason = "sequence_exhausted" if snapshot["status"] == "ready" else "analysis_blocked"
        self._active = False
        self._finished = True
        self._stage("episode_finished", end_reason=self._end_reason)
        return copy.deepcopy({
            "schema_version": VERSION, "episode_id": self._episode_id,
            "end_reason": self._end_reason, "actions": self._step,
            "simulated_s": self._elapsed, "provenance_snapshot": snapshot,
            "model_view": self._coverage(snapshot), "completion_claim": None,
            "full_task_complete": False,
        })

    def public_history(self):
        if not hasattr(self, "_history"):
            raise RuntimeError("reset required")
        return copy.deepcopy(self._history)

    def deliveries(self):
        if not hasattr(self, "ledger"):
            raise RuntimeError("reset required")
        return self.ledger.audit()["deliveries"]

    def private_snapshot(self):
        if not hasattr(self, "_world"):
            raise RuntimeError("reset required")
        return copy.deepcopy({
            "schema_version": VERSION + ".private",
            "seed": self._seed, "world": self._world.snapshot(),
            "fixture_overrides": self._private_fixtures,
            "environment_config": asdict(self.config),
        })
