"""Versioned reliable visual evidence condition over the old execution engine.

Only actual visible q>=.8 positions produce reports. Motion, phase costs,
acquisition failure, lineage and SH remain the old implementations. A missing
visual opportunity remains a task gap, never a negative report or a fictitious
external measurement. World generation and agent assumptions are frozen apart.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
import json
import math

from forensics.evidence.h5_model_a_provenance import ModelALedger, make_profile
from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.inference.h5_model_a_contract import MAX_REPORTS_PER_POSITION
from forensics.sim.h5_model_a_env import ModelAEnv, ModelAConfig, SCOPE_REF, VERSION as ENGINE_VERSION, _uniform
from forensics.sim.h5_model_a_geometry import get_geometry, boxes_from_records
from forensics.sim.h5_reliable_core_world import (
    ReliableCoreWorld, validate_reliable_payload, OBSERVATION_STAGES,
)
from forensics.sim.motion_protocol import Polyline


VERSION = 'h5.reliable_core_execution.v1'
GEOMETRY_VERSION = 'h5.reliable_core_geometry.v1'
QUALITY_MIN = .80
POSE_REQUEST_CAP = 3
# Full 144-position scope times at most three attempts for one representative
# action per position. This is a software envelope, not a method budget or a
# promise that the unsupported positions have a measurement channel.
MAX_CORE_REQUESTS = 144 * POSE_REQUEST_CAP
PROFILE_SEMANTICS = 'agent_assumption_projection_binding_not_private_world'


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def _scope(payload):
    return (payload['scope']['component_id'],
            {p['id']: Decimal(p['area_m2']) for p in payload['scope']['patches']})


def _indexed_core(value, limit, name):
    result = {} if value is None else copy.deepcopy(value)
    if (type(result) is not dict or any(type(k) is not int or not 1 <= k <= limit for k in result)):
        raise InputError(name+' require request-slot keys within the configured cap')
    return result


@dataclass(frozen=True)
class ReliableCoreConfig(ModelAConfig):
    """Internal execution envelope; the runner freezes a justified budget.

    Default 8/600 is a compatibility default, not the new research budget.
    Coverage certificates select their actual cap from public routes only;
    432 is the full-scope conservative software envelope (144 x 3).
    """
    max_actions: int = 8
    time_budget_s: float = 600.

    def __post_init__(self):
        if type(self.max_actions) is not int or not 1 <= self.max_actions <= MAX_CORE_REQUESTS:
            raise InputError('reliable core allows 1..432 declared requests')
        if (type(self.time_budget_s) not in (int, float)
                or not math.isfinite(self.time_budget_s) or not 0 < self.time_budget_s <= 7200):
            raise InputError('reliable core budget must be finite, positive and at most 7200 seconds')


class ReliableCoreGeometry:
    """Public geometry adapter; never mutate the cached old model-A object."""
    def __init__(self, geometry=None):
        self._original = get_geometry() if geometry is None else geometry
        if len(self._original.actions) != 402 or len(self._original.patches) != 144:
            raise InputError('reliable core retains the full 402 actions and 144 patches')
        maximum = {p: 0. for p in self._original.patches}
        for aid in sorted(self._original.actions):
            for row in self.quality_rows(aid):
                if row['model_scope_supported']:
                    maximum[row['patch_id']] = max(maximum[row['patch_id']], row['quality_proxy'])
        self._supported = tuple(sorted(p for p,q in maximum.items() if q >= QUALITY_MIN))
        self._unsupported = tuple(sorted(set(maximum)-set(self._supported)))

    def __getattr__(self, name):
        return getattr(self._original, name)

    @property
    def supported_patch_ids(self):
        return tuple(self._supported)

    @property
    def unsupported_patch_ids(self):
        return tuple(self._unsupported)

    def quality_rows(self, action_id, occluders=()):
        rows = self._original.quality_rows(action_id, occluders)
        for row in rows:
            q = row['quality_proxy']
            qualified = row['geometric_status'] == 'observed' and q is not None and q >= QUALITY_MIN
            row['model_scope_supported'] = qualified
            row['assessment'] = 'pending' if qualified else 'not_assessed'
            row['view_reason'] = ('reliable_core_qualified_target' if qualified else
                                  'quality_precondition_insufficient' if row['geometric_status'] == 'observed'
                                  else row['geometric_status'])
        return rows

    def public_task_geometry(self):
        result = self._original.public_task_geometry()
        result['schema_version'] = GEOMETRY_VERSION
        result['legacy_reference_script'] = result.pop('main_script')
        result.pop('model_quality_lower_exclusive', None)
        result.update(model_quality_min_inclusive=QUALITY_MIN,
            qualified_visual_patch_ids=list(self._supported),
            unsupported_visual_patch_ids=list(self._unsupported),
            unsupported_scope_retained=True,
            unsupported_scope_disposition='unresolved_requires_external_review_not_synthetic_measurement')
        return result


class ReliableCoreEnv(ModelAEnv):
    """New evidence condition, old movement/cost/ledger implementation.

    The runner alone owns this object and private fixtures. Policy code only
    receives copied public returns. E=1/M=0/C=normal is a declared channel
    condition for both damaged and undamaged positions, not disclosed B truth.
    """
    def __init__(self, *, world_base_payload, agent_base_payload, config=None,
                 geometry=None, ledger_factory=ModelALedger):
        validate_reliable_payload(world_base_payload, world=True)
        validate_reliable_payload(agent_base_payload, world=False)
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
        super().__init__(json.loads(self.__agent_configuration), config=config,
                         geometry=geometry, ledger_factory=ledger_factory)
        self._task.update(schema_version=VERSION, engine_schema_version=ENGINE_VERSION,
            id='p2_c1_reliable_core_v1', planned_script=None,
            configuration_semantics='private_world_separate_from_agent_prior',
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

    def public_task(self):
        self._assert_configuration_integrity()
        return json.loads(_canonical(super().public_task()))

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
        world = ReliableCoreWorld(json.loads(self.__world_configuration), seed, cell_overrides=cell_overrides)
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

    def _scope_status(self, snapshot):
        projection = snapshot.get('projection', {})
        reports = projection.get('payload', {}).get('reports', [])
        seen = {r['patch_id'] for r in reports}
        qualified = {r['patch_id'] for r in reports if r['qualification']}
        unsupported = list(self.geometry.unsupported_patch_ids)
        return dict(full_scope_patch_count=144, full_scope_retained=True,
            channel_supported_patch_ids=list(self.geometry.supported_patch_ids),
            channel_unsupported_patch_ids=unsupported,
            unresolved_scope_patch_ids=unsupported,
            unresolved_scope_basis='public_visual_opportunity_gaps_not_a_sufficiency_decision',
            no_received_report_patch_ids=sorted(set(self.geometry.patches)-seen),
            no_qualified_report_patch_ids=sorted(set(self.geometry.patches)-qualified),
            report_projection_ready=projection.get('status')=='ready',
            handoff_required_to_resolve_full_scope=bool(unsupported),
            external_review_executed=False, engineering_sufficiency_evaluated=False,
            full_task_complete=False)

    def _coverage(self, snapshot):
        return {**super()._coverage(snapshot), 'scope_status':self._scope_status(snapshot)}

    def step(self, action):
        self._assert_configuration_integrity()
        if not self._active:
            raise RuntimeError('reset required or episode ended')
        if (type(action) is not dict or set(action) != {'action_id'}
                or type(action['action_id']) is not str or action['action_id'] not in self.geometry.actions):
            raise InputError('choose exactly one declared public action_id')
        candidate = self.geometry.actions[action['action_id']]
        pose = tuple(candidate['camera_position_m']), tuple(candidate['forward'])
        if self._pose_requests[pose] >= POSE_REQUEST_CAP:
            raise InputError('same nominal pose already used the three-request cap')
        reports = self.ledger.project()['payload']['reports']
        counts = Counter(r['patch_id'] for r in reports)
        nominal = self.geometry.quality_rows(action['action_id'])
        if any(row['model_scope_supported'] and counts[row['patch_id']] >= MAX_REPORTS_PER_POSITION for row in nominal):
            raise OutOfScope('requested observation could exceed the unchanged per-position numerical report cap')
        self._pose_requests[pose] += 1
        result = self._public_version(super().step(action))
        self._history[-1] = copy.deepcopy(result)
        return result

    def finish(self):
        self._assert_configuration_integrity()
        if not hasattr(self, '_world') or self._finished:
            raise RuntimeError('reset required or episode already finished')
        if self._end_reason is None:
            self._end_reason = 'controller_stopped'
        result = self._public_version(super().finish())
        result['handoff'] = copy.deepcopy(self._handoff)
        return result

    def request_handoff(self, reason='unsupported_visual_scope'):
        """Record an unperformed external review request, then end this episode.

        This is a controller terminal operation, not a measurement or a claim
        that an external worker can inspect the occluded region. It adds no
        acquisition request, simulated charge or report, and preserves a prior
        budget/pending termination reason when one already exists.
        """
        self._assert_configuration_integrity()
        if not hasattr(self, '_world') or self._finished or self._handoff is not None:
            raise RuntimeError('one live unfinalized episode required for handoff')
        if reason not in ('unsupported_visual_scope','budget_or_evidence_gap','operator_requested'):
            raise InputError('unsupported handoff reason')
        prior_reason = self._end_reason
        self._handoff = dict(status='requested_not_executed', reason=reason,
            scope_patch_ids=sorted(self.geometry.patches),
            unsupported_patch_ids=list(self.geometry.unsupported_patch_ids),
            prior_end_reason=prior_reason, request_slot=self._step, simulated_s=self._elapsed,
            counts_as_acquisition_request=False, added_simulated_cost_s=0., new_reports=0,
            completion_claim=None)
        self._stage('external_review_requested', **self._handoff)
        if self._end_reason is None:
            self._end_reason = 'handoff_requested'
        self._active = False
        return self.finish()

    def private_snapshot(self):
        self._assert_configuration_integrity()
        result = super().private_snapshot()
        result.update(schema_version=VERSION+'.private', engine_schema_version=ENGINE_VERSION+'.private')
        result['separation'] = dict(world_base_payload=json.loads(self.__world_configuration),
            agent_base_payload=json.loads(self.__agent_configuration),
            world_config_sha256=hashlib.sha256(self.__world_configuration).hexdigest(),
            agent_config_sha256=hashlib.sha256(self.__agent_configuration).hexdigest(),
            world_group_sha256=self.__world_group_sha256, world_state_sha256=self.__world_state_sha256,
            profile_semantics=PROFILE_SEMANTICS, execution_fixtures_grouped=False)
        result['handoff'] = copy.deepcopy(self._handoff)
        return result
