"""Pointwise engineering-risk execution, retaining the reliable core channel.

The new class overrides configuration binding and private world construction.
Movement, fees, capture failure, report lineage, 432-request software envelope,
32-report numerical gate, pose cap, scope gaps and handoff are inherited.
No old ReliableCoreEnv method or source configuration is modified.
"""
from __future__ import annotations
from collections import Counter
import copy
from dataclasses import asdict
import hashlib
import json

from forensics.evidence.h5_model_a_provenance import ModelALedger, make_profile
from forensics.inference.h5_contract import InputError
from forensics.inference.h5_model_a_contract import MAX_REPORTS_PER_POSITION
from forensics.inference.h5_engineering_prior import validate_engineering_payload, VERSION as PRIOR_VERSION
from forensics.sim.h5_model_a_env import ModelAEnv, SCOPE_REF, VERSION as ENGINE_VERSION, _uniform
from forensics.sim.h5_model_a_geometry import boxes_from_records
from forensics.sim.h5_reliable_core_world import OBSERVATION_STAGES
from forensics.sim.h5_reliable_core_env import (
    ReliableCoreEnv, ReliableCoreConfig, ReliableCoreGeometry, _scope, _canonical,
    _indexed_core, QUALITY_MIN, POSE_REQUEST_CAP, PROFILE_SEMANTICS,
)
from forensics.sim.h5_engineering_core_world import EngineeringCoreWorld
from forensics.sim.motion_protocol import Polyline

VERSION = 'h5.engineering_core_execution.v1'
EngineeringCoreConfig = ReliableCoreConfig


class EngineeringCoreEnv(ReliableCoreEnv):
    """Independent frozen world/agent wiring over the legacy reliable mechanics."""
    def __init__(self, *, world_base_payload, agent_base_payload, config=None,
                 geometry=None, ledger_factory=ModelALedger):
        validate_engineering_payload(world_base_payload, world=True)
        validate_engineering_payload(agent_base_payload, world=False)
        if _scope(world_base_payload) != _scope(agent_base_payload):
            raise InputError('world and agent require exactly the same complete scope and areas')
        if (world_base_payload['model'] != agent_base_payload['model']
                or world_base_payload['observation_model'] != agent_base_payload['observation_model']):
            raise InputError('reliable core keeps the declared observation contract matched')
        self.__world_configuration = _canonical(world_base_payload)
        self.__agent_configuration = _canonical(agent_base_payload)
        config = ReliableCoreConfig() if config is None else config
        if type(config) is not ReliableCoreConfig:
            raise InputError('explicit ReliableCoreConfig required')
        geometry = geometry if isinstance(geometry, ReliableCoreGeometry) else ReliableCoreGeometry(geometry)
        ModelAEnv.__init__(self, json.loads(self.__agent_configuration), config=config,
                         geometry=geometry, ledger_factory=ledger_factory)
        self._task.update(schema_version=VERSION, engine_schema_version=ENGINE_VERSION,
            id='p2_c1_engineering_core_v1', planned_script=None,
            configuration_semantics='private_world_separate_from_agent_prior',
            engineering_prior_contract=PRIOR_VERSION,
            engineering_risk_basis='public_pointwise_priority_union_not_realised_B_or_calibrated_response',
            profile_semantics=PROFILE_SEMANTICS,
            evidence_condition='declared_E1_M0_normal_source_bright_reference_kernel',
            evidence_reliability_basis='synthetic_existing_normal_reference_table_not_field_calibration',
            max_requests_per_nominal_pose=POSE_REQUEST_CAP,
            numerical_max_reports_per_position=MAX_REPORTS_PER_POSITION,
            handoff_semantics='request_only_no_external_measurement_or_completion',
            model_assumptions=dict(local_eligibility=True, local_mimic=False,
                source_degraded=False, qualified_capture_min_q=QUALITY_MIN,
                known_illumination=1., reference_capture_residual_errors=True,
                additional_noise_mixture_on_qualified_capture=False))
        self.__task_configuration = _canonical(self._task)
        self.__execution_configuration = _canonical(asdict(self.config))

    def _assert_configuration_integrity(self):
        agent = json.loads(self.__agent_configuration)
        if (_canonical(self._base) != self.__agent_configuration or self.profile != make_profile(agent)
                or _canonical(self._task) != self.__task_configuration
                or _canonical(asdict(self.config)) != self.__execution_configuration):
            raise InputError('frozen reliable-core configuration was mutated')

    def _public_version(self, record):
        result = copy.deepcopy(record)
        result.update(schema_version=VERSION, engine_schema_version=ENGINE_VERSION)
        if 'provenance_snapshot' in result:
            result['scope_status'] = self._scope_status(result['provenance_snapshot'])
        # Ledger projections retain tuples internally. The new public channel
        # explicitly returns detached plain JSON, without relaxing a policy's
        # input validator or changing the scientific numbers/report content.
        return json.loads(_canonical(result))

    def reset(self, seed=0, *, episode_id='episode_0000', cell_overrides=None,
              execution_uniform_overrides=None, observation_uniform_overrides=None,
              obstacles=(), start_node=None, no_path_action_ids=(), route_overrides=None):
        self._assert_configuration_integrity()
        if type(seed) is not int or type(episode_id) is not str or not episode_id:
            raise InputError('private integer seed and neutral nonempty episode ID required')
        node = self.geometry.start if start_node is None else start_node
        if node not in self.geometry.nodes:
            raise InputError('unknown initial public node')
        boxes = boxes_from_records(obstacles)
        position = self.geometry.nodes[node]
        if any(box.intersects(position, position, margin=self.geometry.agent.radius_m, open_ends=False) for box in boxes):
            raise InputError('initial platform envelope intersects a private obstacle')
        no_path = tuple(no_path_action_ids)
        if len(no_path) != len(set(no_path)) or any(aid not in self.geometry.actions for aid in no_path):
            raise InputError('no-path fixture requires distinct known action IDs')
        routes = {} if route_overrides is None else copy.deepcopy(route_overrides)
        if type(routes) is not dict or set(routes)-set(self.geometry.actions):
            raise InputError('route fixture requires known action IDs')
        routes = {aid: route if isinstance(route, Polyline) else Polyline(tuple(tuple(p) for p in route))
                  for aid,route in routes.items()}
        execution = _indexed_core(execution_uniform_overrides, self.config.max_actions, 'execution fixtures')
        for index,controls in execution.items():
            if type(controls) is not dict or set(controls)-{'acquisition'}:
                raise InputError('only acquisition uniforms are supported')
            execution[index] = {name:_uniform(value) for name,value in controls.items()}
        observation = _indexed_core(observation_uniform_overrides, self.config.max_actions, 'observation fixtures')
        for index,patches in observation.items():
            if type(patches) is not dict or set(patches)-set(self.geometry.patches):
                raise InputError('unknown observation fixture position')
            for pid,controls in patches.items():
                if type(controls) is not dict or set(controls)-set(OBSERVATION_STAGES):
                    raise InputError('unsupported reliable observation fixture stage')
                observation[index][pid] = {name:_uniform(value) for name,value in controls.items()}
        world = EngineeringCoreWorld(json.loads(self.__world_configuration), seed, cell_overrides=cell_overrides)
        ledger = self._ledger_factory(json.loads(self.__agent_configuration), scope_ref=SCOPE_REF,
                                       profile=copy.deepcopy(self.profile))
        group = dict(world_config_sha256=hashlib.sha256(self.__world_configuration).hexdigest(),
                     seed=seed, cell_overrides=copy.deepcopy(cell_overrides or {}))
        static = world.snapshot()
        self.__world_group_sha256 = hashlib.sha256(_canonical(group)).hexdigest()
        self.__world_state_sha256 = hashlib.sha256(_canonical({k:static[k] for k in
            ('branch','lambda','source_degraded','cells')})).hexdigest()
        self._world, self.ledger = world, ledger
        self._seed, self._episode_id = seed, episode_id
        self._boxes, self._no_path, self._route_overrides = boxes, frozenset(no_path), routes
        self._execution_overrides, self._observation_overrides = execution, observation
        self._node, self._last_reached_node, self._position = node, node, position
        self._elapsed, self._step, self._capture_count = 0., 0, 0
        self._stages, self._history, self._execution_audits = [], [], []
        self._end_reason, self._execution_pending = None, None
        self._active, self._finished = True, False
        self._pose_requests, self._handoff = Counter(), None
        self._source_alias = dict(original_source_id=episode_id+':visual:source0',
                                  model_source_group='visual_0', scope='this_episode_only')
        self._private_fixtures = dict(cell_overrides=copy.deepcopy(cell_overrides or {}),
            execution_uniform_overrides=copy.deepcopy(execution),
            observation_uniform_overrides=copy.deepcopy(observation),
            obstacles=[asdict(box) for box in boxes], initial_node=node,
            no_path_action_ids=list(no_path),
            route_overrides={aid:[list(p) for p in route.points] for aid,route in routes.items()})
        initial = self._snapshot()
        return self._public_version(dict(episode_id=episode_id, task=self._task,
            base_payload=json.loads(self.__agent_configuration), profile=self.profile,
            source_alias=self._source_alias,
            agent=dict(id='spatial', node_id=self._node, actual_position_m=list(self._position)),
            provenance_snapshot=initial, full_task_complete=False))

    def private_snapshot(self):
        self._assert_configuration_integrity()
        result = ModelAEnv.private_snapshot(self)
        result.update(schema_version=VERSION+'.private', engine_schema_version=ENGINE_VERSION+'.private')
        result['separation'] = dict(world_base_payload=json.loads(self.__world_configuration),
            agent_base_payload=json.loads(self.__agent_configuration),
            world_config_sha256=hashlib.sha256(self.__world_configuration).hexdigest(),
            agent_config_sha256=hashlib.sha256(self.__agent_configuration).hexdigest(),
            world_group_sha256=self.__world_group_sha256, world_state_sha256=self.__world_state_sha256,
            profile_semantics=PROFILE_SEMANTICS, execution_fixtures_grouped=False)
        result['handoff'] = copy.deepcopy(self._handoff)
        return result
