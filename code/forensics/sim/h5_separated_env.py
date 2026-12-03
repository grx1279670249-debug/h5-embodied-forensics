"""Model-A execution with separately frozen world and agent configurations.

Only the runner constructs this environment. A policy receives copies of its
public returns, never this object or ``private_snapshot()``. The existing world,
movement, acquisition, report sampler, ledger and inference are unchanged.

The old ledger's processing profile necessarily binds the full *agent* input.
Here that profile is explicitly an assumed-model/projection binding, not a
disclosure or attestation of the simulator's private generating configuration.
Changing an agent assumption may change profile IDs, projections and beliefs;
it cannot change the world or the R/Y sampler for the same executed history.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
from decimal import Decimal
import hashlib
import json

from forensics.evidence.h5_model_a_provenance import ModelALedger, make_profile
from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.inference.h5_model_a_contract import validate_payload
from forensics.sim.h5_model_a_env import (
    ModelAEnv, SCOPE_REF, VERSION as ENGINE_VERSION, _indexed, _uniform,
)
from forensics.sim.h5_model_a_geometry import boxes_from_records
from forensics.sim.h5_model_a_world import ModelAWorld, A_STAGES
from forensics.sim.h5_reference_world import _CENTRE, _equal_numbers
from forensics.sim.motion_protocol import Polyline


VERSION = "h5.separated_model_a_execution.v1"
PROFILE_SEMANTICS = "public_agent_assumption_and_projection_binding_not_private_generator"
CONFIGURATION_SEMANTICS = "private_world_generation_separate_from_public_agent_assumptions"


def _canonical(value):
    """Immutable JSON bytes; hashes identify exact declared configurations."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _scope(payload):
    return (payload["scope"]["component_id"],
            {p["id"]: Decimal(p["area_m2"]) for p in payload["scope"]["patches"]})


def _validate_world(payload):
    # Mirror the unchanged reference generator's executable support without
    # drawing a throwaway world. Its own reset-time validation remains in force.
    validate_payload(payload)
    if payload["reports"]:
        raise InputError("world configuration requires empty initial reports")
    prior = payload["prior"]
    if not (_equal_numbers(payload["model"], _CENTRE)
            and Decimal(prior["mixture_weight"]) == Decimal("0.5")
            and Decimal(prior["gamma_shape"]) == 1
            and Decimal(prior["gamma_rate"]) == 1):
        raise OutOfScope("world generation retains the original centre model and S/F settings")
    if Decimal(payload["observation_model"]["illumination"]) == 0:
        raise OutOfScope("zero illumination is mathematical only, not executable")


class SeparatedModelAEnv(ModelAEnv):
    """Same finite execution API; only world/agent configuration wiring differs.

    ``world_base_payload`` is private runner input. ``agent_base_payload`` is
    the public assumed model consumed by the existing ledger. Both must have
    the same full scope and known illumination; their priors, permitted assumed
    model parameters and permitted noise settings need not match. No mismatch
    flag, private configuration hash, seed or realised state is published.

    The supplied public geometry remains the old approved 144-patch/402-action
    graph. Caller-owned dictionaries are never retained. Frozen JSON bytes are
    the authoritative copies; mutation of inherited configuration fields fails
    closed rather than silently changing an active episode.
    """

    def __init__(self, *, world_base_payload, agent_base_payload, config=None,
                 geometry=None, ledger_factory=ModelALedger):
        _validate_world(world_base_payload)
        validate_payload(agent_base_payload)
        if agent_base_payload["reports"]:
            raise InputError("agent configuration requires empty initial reports")
        if _scope(world_base_payload) != _scope(agent_base_payload):
            raise InputError("world and agent must declare the same complete scope and areas")
        if (Decimal(world_base_payload["observation_model"]["illumination"])
                != Decimal(agent_base_payload["observation_model"]["illumination"])):
            raise InputError("world and agent must share the known public illumination")
        self.__world_configuration = _canonical(world_base_payload)
        self.__agent_configuration = _canonical(agent_base_payload)
        # Never pass the private world payload to the inherited public setup.
        super().__init__(json.loads(self.__agent_configuration), config=config,
                         geometry=geometry, ledger_factory=ledger_factory)
        if len(self.geometry.actions) != 402 or self.geometry.agent.agent_id != "spatial":
            raise InputError("separated execution retains the approved spatial 402-action geometry")
        self._task.update(schema_version=VERSION, engine_schema_version=ENGINE_VERSION,
                          id="p2_c1_separated_model_a_v1",
                          configuration_semantics=CONFIGURATION_SEMANTICS,
                          profile_semantics=PROFILE_SEMANTICS)
        self.__task_configuration = _canonical(self._task)
        self.__execution_configuration = _canonical(asdict(self.config))

    def _assert_configuration_integrity(self):
        agent = json.loads(self.__agent_configuration)
        if (_canonical(self._base) != self.__agent_configuration
                or self.profile != make_profile(agent)
                or _canonical(self._task) != self.__task_configuration
                or _canonical(asdict(self.config)) != self.__execution_configuration):
            raise InputError("frozen separated environment configuration was mutated")

    @staticmethod
    def _public_version(record):
        record = copy.deepcopy(record)
        record["engine_schema_version"] = ENGINE_VERSION
        record["schema_version"] = VERSION
        return record

    def public_task(self):
        self._assert_configuration_integrity()
        return super().public_task()

    def reset(self, seed=0, *, episode_id="episode_0000", cell_overrides=None,
              source_degraded_override=None, execution_uniform_overrides=None,
              observation_uniform_overrides=None, obstacles=(), start_node=None,
              no_path_action_ids=(), route_overrides=None):
        """Validate fixtures, draw one private world, and open an agent ledger.

        Fixture validation and execution initialization follow the unchanged
        ModelAEnv.reset. The two constructor calls below are the substantive
        change: each receives only its own frozen configuration.
        """
        self._assert_configuration_integrity()
        if type(seed) is not int or not isinstance(episode_id, str) or not episode_id:
            raise InputError("private integer seed and nonempty neutral episode ID required")
        node = self.geometry.start if start_node is None else start_node
        if node not in self.geometry.nodes:
            raise InputError("unknown initial public node")
        boxes = boxes_from_records(obstacles)
        position = self.geometry.nodes[node]
        if any(box.intersects(position, position, margin=self.geometry.agent.radius_m,
                              open_ends=False) for box in boxes):
            raise InputError("initial platform envelope intersects a private obstacle")
        no_path = tuple(no_path_action_ids)
        if (len(no_path) != len(set(no_path))
                or any(aid not in self.geometry.actions for aid in no_path)):
            raise InputError("no-path fixture requires distinct known action IDs")
        routes = {} if route_overrides is None else copy.deepcopy(route_overrides)
        if not isinstance(routes, dict) or set(routes) - set(self.geometry.actions):
            raise InputError("route fixtures require known action IDs")
        routes = {aid: route if isinstance(route, Polyline)
                  else Polyline(tuple(tuple(p) for p in route))
                  for aid, route in routes.items()}
        execution = _indexed(execution_uniform_overrides, "execution fixtures")
        for index, controls in execution.items():
            if not isinstance(controls, dict) or set(controls) - {"acquisition"}:
                raise InputError("core execution fixtures support acquisition only")
            execution[index] = {name: _uniform(value) for name, value in controls.items()}
        observation = _indexed(observation_uniform_overrides, "observation fixtures")
        for index, patches in observation.items():
            if not isinstance(patches, dict) or set(patches) - set(self.geometry.patches):
                raise InputError("unknown observation fixture position")
            for pid, controls in patches.items():
                if not isinstance(controls, dict) or set(controls) - set(A_STAGES):
                    raise InputError("unknown observation fixture stage")
                observation[index][pid] = {name: _uniform(value)
                                           for name, value in controls.items()}
        world = ModelAWorld(json.loads(self.__world_configuration), seed,
                            cell_overrides=cell_overrides,
                            source_degraded_override=source_degraded_override)
        ledger = self._ledger_factory(json.loads(self.__agent_configuration),
                                       scope_ref=SCOPE_REF, profile=copy.deepcopy(self.profile))
        # Bind grouping only to private generating inputs, never agent beliefs.
        group = dict(world_config_sha256=hashlib.sha256(self.__world_configuration).hexdigest(),
                     seed=seed, cell_overrides=copy.deepcopy(cell_overrides or {}),
                     source_degraded_override=source_degraded_override)
        static = world.snapshot()
        state = {key: static[key] for key in ("branch", "lambda", "source_degraded", "cells")}
        self.__world_group_sha256 = _digest(group)
        self.__world_state_sha256 = _digest(state)
        self._world, self.ledger = world, ledger
        self._seed, self._episode_id = seed, episode_id
        self._boxes, self._no_path, self._route_overrides = boxes, frozenset(no_path), routes
        self._execution_overrides, self._observation_overrides = execution, observation
        self._node, self._last_reached_node, self._position = node, node, position
        self._elapsed, self._step, self._capture_count = 0., 0, 0
        self._stages, self._history, self._execution_audits = [], [], []
        self._end_reason, self._execution_pending = None, None
        self._active, self._finished = True, False
        self._source_alias = dict(original_source_id=episode_id + ":visual:source0",
                                  model_source_group="visual_0", scope="this_episode_only")
        self._private_fixtures = dict(cell_overrides=copy.deepcopy(cell_overrides or {}),
            source_degraded_override=source_degraded_override,
            execution_uniform_overrides=copy.deepcopy(execution),
            observation_uniform_overrides=copy.deepcopy(observation),
            obstacles=[asdict(box) for box in boxes], initial_node=node,
            no_path_action_ids=list(no_path),
            route_overrides={aid: [list(p) for p in route.points] for aid, route in routes.items()})
        initial = self._snapshot()
        return self._public_version(dict(episode_id=episode_id,
            task=self._task, base_payload=json.loads(self.__agent_configuration), profile=self.profile,
            source_alias=self._source_alias,
            agent=dict(id="spatial", node_id=self._node, actual_position_m=list(self._position)),
            provenance_snapshot=initial, full_task_complete=False))

    def step(self, action):
        self._assert_configuration_integrity()
        result = self._public_version(super().step(action))
        self._history[-1] = copy.deepcopy(result)
        return result

    def finish(self):
        self._assert_configuration_integrity()
        return self._public_version(super().finish())

    def private_snapshot(self):
        """Evaluator-only audit; no field in ``separation`` enters public IO."""
        self._assert_configuration_integrity()
        result = super().private_snapshot()
        result["engine_schema_version"] = ENGINE_VERSION + ".private"
        result["schema_version"] = VERSION + ".private"
        result["separation"] = dict(
            schema_version="h5.separated_configuration_audit.v1",
            world_base_payload=json.loads(self.__world_configuration),
            agent_base_payload=json.loads(self.__agent_configuration),
            world_config_sha256=hashlib.sha256(self.__world_configuration).hexdigest(),
            agent_config_sha256=hashlib.sha256(self.__agent_configuration).hexdigest(),
            world_group_sha256=self.__world_group_sha256,
            world_state_sha256=self.__world_state_sha256,
            profile_semantics=PROFILE_SEMANTICS,
            group_basis="world_config_sha256, seed, cell_overrides, source_degraded_override",
            state_basis="static branch, lambda, source_degraded, cells; no observation audits",
            execution_fixtures_grouped=False)
        return result
