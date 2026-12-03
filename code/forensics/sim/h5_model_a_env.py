"""Finite model-A multi-view execution with explicit provenance and costs.

Versioned independently of the old two-action pilot. Only reset accepts private
fixture controls. Step accepts a public action ID and never a desired report,
hidden cell state, illumination change, or externally supplied posterior.
Actual execution uniforms, failure outcomes and slot keys are retained only in
private_snapshot().execution_random_audits. Public stages contain costs and
delivered outcomes, never the private uniforms or undiscovered obstacle map.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from decimal import Decimal
import math

from forensics.evidence.h5_model_a_provenance import ModelALedger, make_profile, PROPERTY
from forensics.inference.h5_model_a_contract import validate_payload
from forensics.inference.h5_contract import InputError
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_model_a_geometry import get_geometry, boxes_from_records, first_obstacle_stop
from forensics.sim.h5_model_a_world import ModelAWorld, A_STAGES
from forensics.sim.motion_protocol import Polyline, advance_with_budget


VERSION = 'h5.model_a_execution.v1'
SCOPE_REF = 'P2_C1:grid.v1'
TIME_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ModelAConfig:
    max_actions: int = 8
    time_budget_s: float = 600.

    def __post_init__(self):
        if type(self.max_actions) is not int or not 1 <= self.max_actions <= 8:
            raise InputError('model-A execution allows 1..8 requests')
        if (type(self.time_budget_s) not in (int, float)
                or not math.isfinite(self.time_budget_s) or not 0 < self.time_budget_s <= 600):
            raise InputError('model-A execution budget must be positive and at most 600 seconds')


def _indexed(value, name):
    value = {} if value is None else copy.deepcopy(value)
    if not isinstance(value, dict) or any(type(i) is not int or not 1 <= i <= 8 for i in value):
        raise InputError(name + ' requires request-slot keys in [1,8]')
    return value


def _uniform(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
        raise InputError('fixture uniform must be finite in [0,1)')
    return float(value)


class ModelAEnv:
    def __init__(self, base_payload, *, config=None, geometry=None, ledger_factory=ModelALedger):
        validate_payload(base_payload)
        if base_payload['reports']:
            raise InputError('execution requires empty initial report history')
        self.config = ModelAConfig() if config is None else config
        if not isinstance(self.config, ModelAConfig):
            raise InputError('ModelAConfig required')
        self.geometry = get_geometry() if geometry is None else geometry
        self._base = copy.deepcopy(base_payload)
        supplied = {p['id']: Decimal(p['area_m2']) for p in base_payload['scope']['patches']}
        expected = {pid: Decimal(str(p['area_m2'])) for pid, p in self.geometry.patches.items()}
        if len(supplied) != 144 or supplied != expected:
            raise InputError('complete approved 144-patch scope and exact areas required')
        if Decimal(base_payload['observation_model']['illumination']) not in {
                Decimal('1'), Decimal('.6'), Decimal('.2')}:
            raise InputError('g=0 is mathematical only, not executable illumination')
        self._ledger_factory = ledger_factory
        self.profile = make_profile(base_payload)
        self._task = {**self.geometry.public_task_geometry(),
            'schema_version': VERSION, 'id': 'p2_c1_model_a_fixed_sequence_v1',
            'time_semantics': 'inspection_snapshot_static', 'source_kind': 'synthetic_state',
            'image': None, 'max_actions': self.config.max_actions,
            'time_budget_s': self.config.time_budget_s,
            'observation_model': copy.deepcopy(base_payload['observation_model']),
            'motion_protocol': 'continuous_distance_core_v1',
            'execution_parameters': dict(request_checks_s=.5, preparation_s=.3,
                acquisition_s=2., processing_s=.4, acquisition_failure=.02,
                navigation_profile='core', speed_m_s=1.5, time_multiplier=1.5,
                basis='approved_synthetic_development_configuration'),
            'posterior_feedback_enabled': False, 'completion_rule_enabled': False,
            'effective_confirmation_evaluation_enabled': False,
            'model_assumptions': dict(static_local_eligibility_and_mimic=True,
                one_shared_visual_source_state=True,
                conditional_capture_position_residual_independence=True,
                frame_level_extra_state=False)}
        self._active = False
        self._finished = False

    def public_task(self):
        return copy.deepcopy(self._task)

    def nominal_action_costs(self, action_id, from_node=None):
        node = from_node if from_node is not None else getattr(self, '_node', self.geometry.start)
        if node is None:
            raise InputError('mid-route terminal state has no nominal starting node')
        return self.geometry.nominal_action_costs(action_id, node)

    def reset(self, seed=0, *, episode_id='episode_0000', cell_overrides=None,
              source_degraded_override=None, execution_uniform_overrides=None,
              observation_uniform_overrides=None, obstacles=(), start_node=None,
              no_path_action_ids=(), route_overrides=None):
        if type(seed) is not int or not isinstance(episode_id, str) or not episode_id:
            raise InputError('private integer seed and nonempty neutral episode ID required')
        node = self.geometry.start if start_node is None else start_node
        if node not in self.geometry.nodes:
            raise InputError('unknown initial public node')
        boxes = boxes_from_records(obstacles)
        position = self.geometry.nodes[node]
        if any(box.intersects(position, position, margin=self.geometry.agent.radius_m,
                              open_ends=False) for box in boxes):
            raise InputError('initial platform envelope intersects a private obstacle')
        no_path = tuple(no_path_action_ids)
        if (len(no_path) != len(set(no_path)) or
                any(aid not in self.geometry.actions for aid in no_path)):
            raise InputError('no-path fixture requires distinct known action IDs')
        routes = {} if route_overrides is None else copy.deepcopy(route_overrides)
        if not isinstance(routes, dict) or set(routes) - set(self.geometry.actions):
            raise InputError('route fixtures require known action IDs')
        routes = {aid: route if isinstance(route, Polyline) else Polyline(tuple(tuple(p) for p in route))
                  for aid, route in routes.items()}
        execution = _indexed(execution_uniform_overrides, 'execution fixtures')
        for index, controls in execution.items():
            if not isinstance(controls, dict) or set(controls) - {'acquisition'}:
                raise InputError('core execution fixtures support acquisition only')
            execution[index] = {name: _uniform(value) for name, value in controls.items()}
        observation = _indexed(observation_uniform_overrides, 'observation fixtures')
        for index, patches in observation.items():
            if not isinstance(patches, dict) or set(patches) - set(self.geometry.patches):
                raise InputError('unknown observation fixture position')
            for pid, controls in patches.items():
                if not isinstance(controls, dict) or set(controls) - set(A_STAGES):
                    raise InputError('unknown observation fixture stage')
                observation[index][pid] = {name: _uniform(value) for name, value in controls.items()}
        # All fixture validation precedes changing a live execution.
        world = ModelAWorld(self._base, seed, cell_overrides=cell_overrides,
                            source_degraded_override=source_degraded_override)
        ledger = self._ledger_factory(copy.deepcopy(self._base), scope_ref=SCOPE_REF,
                                       profile=copy.deepcopy(self.profile))
        self._world, self.ledger = world, ledger
        self._seed, self._episode_id = seed, episode_id
        self._boxes, self._no_path, self._route_overrides = boxes, frozenset(no_path), routes
        self._execution_overrides, self._observation_overrides = execution, observation
        self._node, self._last_reached_node, self._position = node, node, position
        self._elapsed, self._step, self._capture_count = 0., 0, 0
        self._stages, self._history, self._execution_audits = [], [], []
        self._end_reason, self._execution_pending = None, None
        self._active, self._finished = True, False
        self._source_alias = dict(original_source_id=episode_id + ':visual:source0',
                                  model_source_group='visual_0', scope='this_episode_only')
        self._private_fixtures = dict(cell_overrides=copy.deepcopy(cell_overrides or {}),
            source_degraded_override=source_degraded_override,
            execution_uniform_overrides=copy.deepcopy(execution),
            observation_uniform_overrides=copy.deepcopy(observation),
            obstacles=[asdict(box) for box in boxes], initial_node=node,
            no_path_action_ids=list(no_path),
            route_overrides={aid:[list(p) for p in route.points] for aid,route in routes.items()})
        initial = self._snapshot()
        return copy.deepcopy(dict(schema_version=VERSION, episode_id=episode_id,
            task=self._task, base_payload=self._base, profile=self.profile,
            source_alias=self._source_alias,
            agent=dict(id='spatial', node_id=self._node, actual_position_m=list(self._position)),
            provenance_snapshot=initial, full_task_complete=False))

    def _stage(self, kind, **fields):
        row = dict(sequence=len(self._stages)+1, step_index=self._step, type=kind, **copy.deepcopy(fields))
        self._stages.append(row)
        return row

    def deliver(self, record, message_id=None):
        if not hasattr(self, 'ledger'):
            raise RuntimeError('reset required')
        if message_id is None:
            message_id = f'{self._episode_id}:message{len(self.deliveries())+1:06d}'
        receipt = self.ledger.receive(message_id, copy.deepcopy(record))
        self._stage('provenance_delivered', message_id=message_id, record_kind=record.get('kind'),
                    record_id=record.get('id'), receipt_status=receipt['status'],
                    delivery_sequence=receipt['sequence'])
        return copy.deepcopy(receipt)

    def _snapshot(self):
        if self._execution_pending == 'no_target_check':
            return dict(status='pending', projection=self.ledger.project(), posterior=None,
                snapshot_id=None, current=False, needs_review=False,
                execution_gate=dict(status='processing_pending', subtype='no_target_check'),
                view_at_delivery_sequence=len(self.deliveries()))
        return self.ledger.infer_snapshot()

    def _checkpoint(self, phase):
        projection = self.ledger.project()
        self._stage('projection_checkpoint', phase=phase, status=projection['status'],
                    issue_codes=sorted({i['code'] for i in projection['issues']}),
                    projected_report_count=projection['counts']['projected_reports'])

    def step(self, action):
        if not self._active:
            raise RuntimeError('reset required or episode ended')
        if (not isinstance(action, dict) or set(action) != {'action_id'}
                or not isinstance(action['action_id'], str)
                or action['action_id'] not in self.geometry.actions):
            raise InputError('choose exactly one declared public action_id')
        self._step += 1
        candidate = self.geometry.actions[action['action_id']]
        execution_id = f'{self._episode_id}:exec{self._step:04d}'
        first_stage, first_delivery = len(self._stages), len(self.deliveries())
        self._stage('execution_started', execution_id=execution_id, action_id=candidate['id'])
        costs = dict(request_checks=0., movement=0., preparation=0., acquisition=0., processing=0.)
        before = self._elapsed
        acquisition, processing_id = None, None
        quality_rows, target_ids, reports = [], [], []
        processing_finished, failure, subtype = False, None, None
        distance, traversed_nodes, actual_route = 0., [], None

        def pay(stage, amount):
            nonlocal failure, subtype
            available = self.config.time_budget_s-self._elapsed
            if available + TIME_TOLERANCE < amount:
                failure = 'insufficient_time_for_next_phase'
                self._end_reason = 'budget_exhausted'
                if stage == 'processing':
                    self._end_reason, failure = 'processing_pending', 'processing_pending'
                    if not target_ids:
                        subtype = self._execution_pending = 'no_target_check'
                self._stage('phase_not_started', phase=stage, required_s=amount,
                            available_s=available, reason=failure)
                return False
            # Preserve declared stage charge; sub-tolerance binary arithmetic
            # discrepancy is logged and the episode cannot spend it again.
            self._elapsed += amount
            costs[stage] += amount
            self._stage('phase_paid', phase=stage, cost_s=amount, available_before_s=available,
                        tolerance_s=TIME_TOLERANCE, cumulative_s=self._elapsed)
            return True

        try:
            can_capture = pay('request_checks', .5)
            route = (None if candidate['id'] in self._no_path else
                     self._route_overrides.get(candidate['id']) or
                     self.geometry.route(self._node, candidate['id']))
            if can_capture and route is None:
                failure = self._end_reason = 'no_known_path'
                can_capture = False
            if can_capture:
                actual_route = route
                if (route.points[0] != self._position
                        or route.points[-1] != tuple(candidate['platform_position_m'])
                        or not self.geometry.route_is_publicly_clear(route)):
                    failure, self._end_reason, can_capture = 'public_path_rejected', 'analysis_blocked', False
                    self._stage('public_path_rejected', execution_id=execution_id)
            if can_capture:
                stop = first_obstacle_stop(route, self._boxes, self.geometry.agent.radius_m)
                advance = advance_with_budget(route,
                    budget_s=max(0., self.config.time_budget_s-self._elapsed),
                    speed_m_s=self.geometry.agent.speed_m_s,
                    time_multiplier=self.geometry.agent.time_multiplier,
                    request_cost_s=0., external_stop_distance_m=stop)
                self._position = advance.position_m
                distance = advance.travelled_distance_m
                costs['movement'] = advance.movement_cost_s
                self._elapsed += advance.movement_cost_s
                route_nodes = self.geometry.route_nodes(self._node, candidate['id'])
                if candidate['id'] not in self._route_overrides and route_nodes:
                    traversed = 0.
                    traversed_nodes = [route_nodes[0]]
                    for first, second in zip(route_nodes, route_nodes[1:]):
                        traversed += math.dist(self.geometry.nodes[first], self.geometry.nodes[second])
                        if traversed <= distance + 1e-12:
                            traversed_nodes.append(second)
                    self._last_reached_node = traversed_nodes[-1]
                self._node = (candidate['node_id'] if advance.status == 'reached_goal'
                              else next((n for n in traversed_nodes
                                         if self.geometry.nodes[n] == self._position), None))
                if self._node is not None:
                    self._last_reached_node = self._node
                # Do not expose future private obstacle position when the
                # budget stopped before discovery.
                self._stage('movement_finished', status=advance.status,
                            travelled_distance_m=distance, cost_s=advance.movement_cost_s,
                            actual_position_m=list(self._position), actual_node=self._node)
                if advance.status != 'reached_goal':
                    failure = self._end_reason = ('obstacle_blocked' if advance.status == 'external_stop'
                                                  else 'budget_exhausted')
                    can_capture = False
                    if failure == 'obstacle_blocked':
                        self._stage('local_obstacle_discovered', safe_position_m=list(self._position))
            if can_capture:
                can_capture = pay('preparation', .3)
            if can_capture:
                can_capture = pay('acquisition', 2.)
            if can_capture:
                draw = self._execution_overrides.get(self._step, {}).get('acquisition')
                if draw is None:
                    draw = rng_for(self._seed, 'h5_model_a_v1', 'execution', self._step, 'acquisition').random()
                failed = draw < .02
                acquisition_id = execution_id + ':capture'
                self._execution_audits.append(dict(request_slot=self._step,
                    acquisition_id=acquisition_id, stage='acquisition', uniform=draw,
                    probability_failure=.02, failed=failed,
                    origin='fixture' if 'acquisition' in self._execution_overrides.get(self._step,{}) else 'rng',
                    rng_namespace='h5_model_a_v1', rng_key=['execution',self._step,'acquisition']))
                acquisition = dict(kind='acquisition', id=acquisition_id,
                    producer_id=self._source_alias['original_source_id'], basis='simulated',
                    status='failed' if failed else 'captured', execution_ref=execution_id,
                    captured_at=None, pose=None)
                self.deliver(acquisition)
                self._stage('capture_failed' if failed else 'capture_succeeded', acquisition_id=acquisition_id)
                if failed:
                    failure = 'acquisition_failure'
                else:
                    self._capture_count += 1
                    data_id = acquisition_id + ':data'
                    self.deliver(dict(kind='data', id=data_id, acquisition_id=acquisition_id,
                                      parents=[], digest=None))
                    quality_rows = self.geometry.quality_rows(candidate['id'], self._boxes)
                    target_ids = [row['patch_id'] for row in quality_rows if row['model_scope_supported']]
                    self._stage('targets_frozen', acquisition_id=acquisition_id,
                                target_ids=target_ids, complete_quality_row_count=144)
                    if target_ids:
                        processing_id = acquisition_id + ':primary'
                        targets = [dict(scope_ref=SCOPE_REF, patch_id=pid, property_id=PROPERTY) for pid in target_ids]
                        self.deliver(dict(kind='processing_request', id=processing_id, inputs=[data_id],
                                          profile=copy.deepcopy(self.profile), requested_at=None, targets=targets))
                        for index, target in enumerate(targets):
                            self.deliver(dict(kind='selection', id=processing_id+f':selection{index:03d}',
                                              processing_id=processing_id, **target))
                        self._checkpoint('all_targets_preselected')
                    if pay('processing', .4):
                        self._stage('observation_sample_started' if target_ids else
                                    'processing_completed_without_targets', acquisition_id=acquisition_id,
                                    processing_id=processing_id, target_ids=target_ids)
                        quality_by_id = {row['patch_id']:row['quality_proxy'] for row in quality_rows}
                        for index, pid in enumerate(target_ids):
                            observed = self._world.observe(acquisition_id, pid, quality_by_id[pid],
                                slot_index=self._step,
                                uniform_overrides=self._observation_overrides.get(self._step,{}).get(pid))
                            reports.append(dict(kind='report', id=processing_id+f':report{index:03d}',
                                processing_id=processing_id, scope_ref=SCOPE_REF, patch_id=pid,
                                property_id=PROPERTY, source_group='visual_0', repeat_group='visual_0:'+pid,
                                modality='visual', quality=str(quality_by_id[pid]), assessment='assessed',
                                qualification=observed['qualification'], outcome=observed['outcome']))
                        if target_ids:
                            self.deliver(dict(kind='processing_result', id=processing_id+':result',
                                processing_id=processing_id, status='completed', completed_at=None))
                            for report in reports:
                                self.deliver(report)
                        processing_finished = True
                        for row in quality_rows:
                            if row['model_scope_supported']:
                                row['assessment'] = 'assessed'
                        self._checkpoint('complete_target_reports_received')
        except Exception as exc:
            failure, self._end_reason = 'execution_interface_error', 'analysis_blocked'
            self._stage('execution_interface_error', exception_type=type(exc).__name__)
            if processing_id is not None and not processing_finished:
                self.deliver(dict(kind='processing_result', id=processing_id+':result',
                                  processing_id=processing_id, status='failed', completed_at=None))
                reports = []
        self._elapsed = before + math.fsum(costs.values())
        execution = dict(id=execution_id, episode_id=self._episode_id, step_index=self._step,
            action_id=candidate['id'], modality='visual', actual_node=self._node,
            actual_position_m=list(self._position), last_reached_node=self._last_reached_node,
            traversed_nodes=traversed_nodes, travelled_distance_m=distance,
            nominal_camera_pose=dict(position_m=copy.deepcopy(candidate['camera_position_m']),
                forward=copy.deepcopy(candidate['forward']), basis='public_nominal_action_not_measured_pose'),
            acquisition_success=acquisition is not None and acquisition['status']=='captured',
            processing_completed=processing_finished, failure_reason=failure,
            failure_subtype=subtype, cost_s=costs, elapsed_s=math.fsum(costs.values()),
            cumulative_s=self._elapsed)
        self.deliver(dict(kind='execution', id=execution_id, action_ref=candidate['id'],
                          cost_s=str(math.fsum(costs.values()))))
        self._stage('execution_finalized', execution_id=execution_id)
        snapshot = self._snapshot()
        self._stage('action_snapshot_published', status=snapshot['status'],
                    snapshot_id=snapshot['snapshot_id'], current=snapshot['current'])
        if self._end_reason is None and snapshot['status'] != 'ready':
            self._end_reason = 'analysis_blocked'
        if self._end_reason is None and self._elapsed >= self.config.time_budget_s-TIME_TOLERANCE:
            self._end_reason = 'budget_exhausted'
        if self._end_reason is None and self._step >= self.config.max_actions:
            self._end_reason = 'action_cap_reached'
        self._active = self._end_reason is None
        result = dict(schema_version=VERSION, execution=execution, acquisition=acquisition,
            quality_rows=quality_rows, target_ids=target_ids, reports=reports,
            stages=copy.deepcopy(self._stages[first_stage:]),
            delivery_range=dict(first=first_delivery+1,last=len(self.deliveries())),
            source_alias=copy.deepcopy(self._source_alias), provenance_snapshot=snapshot,
            snapshot_semantics='as_returned_at_action_completion; execution_gate_is_additional_to_lineage',
            model_view=self._coverage(snapshot), ended=not self._active,
            end_reason=self._end_reason, full_task_complete=False)
        self._history.append(copy.deepcopy(result))
        return copy.deepcopy(result)

    def _coverage(self, snapshot):
        reports = snapshot['projection']['payload']['reports']
        seen = {row['patch_id'] for row in reports}
        qualified = {row['patch_id'] for row in reports if row['qualification']}
        return dict(full_scope_patch_count=144, projected_report_count=len(reports),
            reported_patch_ids=sorted(seen), never_reported_patch_ids=sorted(set(self.geometry.patches)-seen),
            no_qualified_report_patch_ids=sorted(set(self.geometry.patches)-qualified),
            complete_received_history_supported=snapshot['projection']['status']=='ready',
            model_scope_supported=snapshot['status']=='ready' and snapshot['current'],
            full_task_complete=False, sufficiency_not_evaluated=True)

    def finish(self):
        if not hasattr(self, '_world') or self._finished:
            raise RuntimeError('reset required or already finished')
        snapshot = self._snapshot()
        if self._end_reason is None:
            self._end_reason = 'sequence_exhausted' if snapshot['status']=='ready' else 'analysis_blocked'
        self._active, self._finished = False, True
        self._stage('episode_finished', end_reason=self._end_reason)
        return copy.deepcopy(dict(schema_version=VERSION, episode_id=self._episode_id,
            end_reason=self._end_reason, actions=self._step, simulated_s=self._elapsed,
            actual_position_m=list(self._position), actual_node=self._node,
            provenance_snapshot=snapshot, model_view=self._coverage(snapshot),
            completion_claim=None, full_task_complete=False))

    def public_history(self):
        if not hasattr(self, '_history'):
            raise RuntimeError('reset required')
        return copy.deepcopy(self._history)

    def deliveries(self):
        if not hasattr(self, 'ledger'):
            raise RuntimeError('reset required')
        return self.ledger.audit()['deliveries']

    def private_snapshot(self):
        if not hasattr(self, '_world'):
            raise RuntimeError('reset required')
        return copy.deepcopy(dict(schema_version=VERSION+'.private', seed=self._seed,
            world=self._world.snapshot(), fixture_overrides=self._private_fixtures,
            execution_random_audits=self._execution_audits,
            environment_config=asdict(self.config)))
