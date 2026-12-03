"""Single-column three-layer environment on the existing bridge geometry.

Navigation is a declared route-level abort-before-departure approximation.
Its failure probability depends on distance, not the number of graph edges.
Ultrasound is requested from an external assistant, not performed by the camera.
"""
from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass, field, asdict

from forensics.evidence.buckling_contract import VERSION, END_REASONS, validate_start, validate_result
from forensics.evidence.bridge_state_contract import public_copy
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_geometry import build_bridge, add, mul
from forensics.sim.bridge_agents import platforms
from forensics.sim.bridge_motion import build_graph
from forensics.sim.bridge_tasks import build_task
from forensics.sim.bridge_observation import ObservationModel, ObservationConfig
from forensics.sim.bridge_damage import rng_for
from forensics.sim.buckling_world import WorldConfig, generate_world, observe_cell


@dataclass(frozen=True)
class BucklingConfig:
    samples_per_axis: int = 3
    max_actions: int = 32
    time_budget_s: float = 600.
    quality_threshold: float = .3
    ultrasound_enabled: bool = True
    assistant_height_m: float = 1.5
    baseline_available: bool = False
    navigation_failure_per_m: float = .005
    acquisition_failure: float = .02
    visual_acquisition_s: float = 2.
    ultrasound_preparation_s: float = 20.
    ultrasound_acquisition_s: float = 30.
    ultrasound_processing_s: float = 5.
    world: WorldConfig = field(default_factory=WorldConfig)

    def __post_init__(self):
        if not isinstance(self.max_actions, int) or self.max_actions < 1:
            raise ValueError('positive action limit required')
        if not isinstance(self.samples_per_axis, int) or not 2 <= self.samples_per_axis <= 20:
            raise ValueError('unsupported finite sampling density')
        for k, v in asdict(self).items():
            if k in {'world', 'ultrasound_enabled', 'baseline_available'}:
                continue
            if not math.isfinite(v) or v < 0:
                raise ValueError('invalid environment parameter: ' + k)
        if self.time_budget_s <= 0 or not 0 <= self.acquisition_failure <= 1 or not 0 <= self.quality_threshold <= 1:
            raise ValueError('invalid budget, failure or quality parameter')


def route_failure_probability(distance_m, hazard_per_m):
    if not math.isfinite(distance_m + hazard_per_m) or min(distance_m, hazard_per_m) < 0:
        raise ValueError('nonnegative finite route parameters required')
    return -math.expm1(-distance_m * hazard_per_m)


class BucklingEnv:
    def __init__(self, config=None, *, occluders=()):
        self.config = config or BucklingConfig()
        self._geometry = build_bridge(DrawingBridgeConfig())
        self._agent = platforms(('spatial',))[0]
        self._graph = build_graph(self._geometry, self._agent, self._geometry.config.axes_x[2], scope='p2_c1')
        base = build_task(self._geometry, (self._agent,), {'spatial':self._graph}, scope='p2_c1',
            samples_per_axis=self.config.samples_per_axis, max_actions=self.config.max_actions,
            time_budget_s=self.config.time_budget_s, quality_threshold=self.config.quality_threshold)
        self._base_task = base
        self._surface = self._geometry.surface('P2_C1:shell')
        self._occluders = tuple(occluders)
        patches = [dict(id=p['id'], region_id=r['id'], uv_m=p['uv_m'], area_m2=p['area_m2'],
                        priority_overlap=r['synthetic_priority']['overlap_fraction'])
                   for r in base['regions'] for p in r['samples']]
        actions = [dict(c, id='visual_' + c['id'], modality='visual', method='direct_morphology')
                   for c in base['candidates'] if c['mode'] == 'confirm']
        self._patches = {p['id']:p for p in patches}
        if self.config.ultrasound_enabled:
            reachable = sorted(self._graph.reachable())
            for i, patch in enumerate(patches):
                u, v = patch['uv_m']; point = self._surface.point(u, v)
                normal = self._surface.normal(u, v)
                near = add(point, mul(normal, .02)); far = add(point, mul(normal, .5))
                contact = v <= self.config.assistant_height_m and not self._geometry.blocked(far, near)
                node = min(reachable, key=lambda n:(math.dist(self._graph.nodes[n].position, far), n))
                for method in ('current_local_anomaly', 'relative_change'):
                    actions.append(dict(id=f'ultrasound_{i:04d}_{method}', modality='ultrasound',
                        method=method, patch_id=patch['id'], region_id=patch['region_id'],
                        component_id='P2_C1', node_id=node, agent_id='spatial',
                        executor='external_assistant', nominal_contact_available=contact,
                        baseline_available=self.config.baseline_available))
        self._task = dict(schema_version=VERSION, id='p2_c1_buckling_snapshot_v1', component_id='P2_C1',
            time_semantics='inspection_snapshot_static', allow_negative_declaration=False,
            statement='at_least_one_longitudinal_rebar_buckling_event_in_declared_scope',
            max_actions=self.config.max_actions, time_budget_s=self.config.time_budget_s,
            quality_threshold=self.config.quality_threshold, patches=patches, actions=actions,
            regions=[{k:r[k] for k in ('id','surface_id','component_id','bounds_uv_m','area_m2')}
                     for r in base['regions']],
            surfaces=[{k:s[k] for k in ('id','component_id','kind','width_m','height_m','radius_m','frame')}
                      for s in base['surfaces']], bridge_config=base['bridge_config'],
            nominal_graph=base['nominal_graphs']['spatial'], priority_zones=base['priority_zones'],
            position_basis='ideal_registered_discrete_task_patches',
            sampling_semantics='local_patch_events_not_continuous_rebar_mesh_or_full_surface_exclusion',
            assistant=dict(executor='external_assistant', height_above_column_base_m=self.config.assistant_height_m,
                           basis='synthetic_access_envelope_not_hardware_certification'),
            motion_protocol='distance_hazard_route_abort_before_departure_v1',
            source_kind='synthetic_state', image=None)
        self._actions = {a['id']:a for a in actions}
        self._opportunity_cache = {}
        self._active = False

    def reset(self, seed=0, *, episode_id='episode_000', prior_mode='informative', cell_overrides=None):
        """Overrides are runner-only fixtures, never accepted by step or policy."""
        if not isinstance(seed, int) or not episode_id:
            raise ValueError('private integer seed and neutral episode id required')
        self._private, prior = generate_world(self._task, seed, self.config.world, prior_mode)
        allowed = {'buckled', 'exposed', 'internal_damage', 'persistent_mimic', 'contact_ok'}
        for pid, values in (cell_overrides or {}).items():
            if pid not in self._patches or set(values) - allowed or any(type(v) is not bool for v in values.values()):
                raise ValueError('invalid private fixture override')
            self._private['cells'][pid].update(values)
        self._private['fixture_overrides'] = copy.deepcopy(cell_overrides or {})
        self._private['episode_id'] = episode_id
        self._private['environment_config'] = asdict(self.config)
        self._sensor = ObservationModel(self._geometry, ObservationConfig(), seed, (self._agent,),
                                        self._base_task['regions'], self._occluders)
        # Evaluation-only geometric upper bound, never release hypothetical
        # observations or these private masks to a policy.
        threshold = self.config.quality_threshold
        if threshold not in self._opportunity_cache:
            opportunity = set()
            for a in self._task['actions']:
                if a['modality'] != 'visual': continue
                for p in self._task['patches']:
                    status, q = self._sensor.point_quality(tuple(a['camera_position_m']), tuple(a['forward']),
                        self._surface, *p['uv_m'], self._agent)
                    if status == 'observed' and q >= threshold:
                        opportunity.add(p['id'])
            self._opportunity_cache[threshold] = opportunity
        self._private['nominal_direct_opportunity_patch_ids'] = sorted(
            pid for pid in self._opportunity_cache[threshold] if self._private['cells'][pid]['exposed'])
        self._episode_id = episode_id; self._seed = seed; self._step = 0; self._elapsed = 0.
        self._node = self._graph.start; self._occurrences = Counter(); self._records = []
        self._end_reason = None; self._finished = False; self._active = True
        start = public_copy(dict(schema_version=VERSION, episode_id=episode_id, task=self._task,
            prior=prior, observations=[], agent=dict(id='spatial', node_id=self._node)))
        validate_start(start)
        return start

    def step(self, action):
        if not self._active:
            raise RuntimeError('reset required or episode ended')
        if not isinstance(action, dict) or set(action) != {'action_id'} or action['action_id'] not in self._actions:
            raise ValueError('choose exactly one public action_id')
        candidate = self._actions[action['action_id']]
        self._step += 1; self._occurrences[candidate['id']] += 1
        occurrence = self._occurrences[candidate['id']]
        exid = f'{self._episode_id}:exec{self._step:04d}'
        costs = dict(request_checks=0., movement=0., preparation=0., acquisition=0., processing=0.)
        before = self._elapsed; failure = None; observations = []; traversed = []

        def pay(stage, amount):
            nonlocal failure
            if self._elapsed + amount > self.config.time_budget_s + 1e-9:
                failure = 'insufficient_time_for_next_phase'; self._end_reason = 'budget_exhausted'
                return False
            self._elapsed += amount; costs[stage] += amount
            return True

        path = self._graph.shortest_path(self._node, candidate['node_id'])
        if pay('request_checks', .5):
            if path is None:
                failure = 'no_nominal_path'
            elif candidate['modality'] == 'ultrasound' and not candidate['nominal_contact_available']:
                failure = 'assistant_contact_unavailable'
            elif candidate['method'] == 'relative_change' and not candidate['baseline_available']:
                failure = 'matched_baseline_unavailable'
            else:
                distance = sum(e.length_m for e in path)
                r = rng_for(self._seed, 'buckling_route', candidate['id'], occurrence)
                if r.random() < route_failure_probability(distance, self.config.navigation_failure_per_m):
                    failure = 'route_aborted_before_departure'
                else:
                    for edge in path:
                        a, b = self._graph.nodes[edge.start].position, self._graph.nodes[edge.end].position
                        if any(o.intersects(a, b, margin=self._agent.radius_m, open_ends=False) for o in self._occluders):
                            failure = 'path_blocked'; break
                        if not pay('movement', edge.time_s): break
                        traversed.append(edge.edge_id); self._node = edge.end
                    if failure is None:
                        visual = candidate['modality'] == 'visual'
                        phases = [('preparation', .3 if visual else self.config.ultrasound_preparation_s),
                                  ('acquisition', self.config.visual_acquisition_s if visual else self.config.ultrasound_acquisition_s)]
                        for stage, cost in phases:
                            if not pay(stage, cost): break
                        if failure is None:
                            r = rng_for(self._seed, 'buckling_acquisition', candidate['id'], occurrence)
                            if r.random() < self.config.acquisition_failure:
                                failure = 'acquisition_failure'
                            elif pay('processing', .4 if visual else self.config.ultrasound_processing_s):
                                observations = [self._capture(candidate, occurrence, exid)]
        self._elapsed = before + sum(costs.values())
        if self._step >= self.config.max_actions or self._elapsed >= self.config.time_budget_s - 1e-9:
            self._end_reason = 'budget_exhausted'
        self._active = self._end_reason is None
        result = public_copy(dict(schema_version=VERSION,
            execution=dict(id=exid, episode_id=self._episode_id, step_index=self._step,
                action_id=candidate['id'], modality=candidate['modality'], actual_node=self._node,
                traversed_edges=traversed, acquisition_success=bool(observations), failure_reason=failure,
                cost_s=costs, elapsed_s=sum(costs.values()), cumulative_s=self._elapsed),
            observations=observations, ended=not self._active, end_reason=self._end_reason))
        validate_result(self._task, result); self._records.append(result)
        return copy.deepcopy(result)

    def _capture(self, action, occurrence, exid):
        modality = action['modality']; readings = []
        patches = self._task['patches'] if modality == 'visual' else [self._patches[action['patch_id']]]
        for index, patch in enumerate(patches):
            pid = patch['id']; cell = self._private['cells'][pid]
            if modality == 'visual':
                geometric, quality = self._sensor.point_quality(tuple(action['camera_position_m']),
                    tuple(action['forward']), self._surface, *patch['uv_m'], self._agent)
                quality = quality or 0.
            else:
                geometric, quality = 'contact_scan', .85
            if geometric not in {'observed', 'contact_scan'} or quality < self.config.quality_threshold:
                outcome, eligible, reason = 'indeterminate', False, geometric if geometric != 'observed' else 'low_quality'
            else:
                outcome, eligible, reason = observe_cell(cell, modality, quality, self.config.world,
                    self._private['source_degraded'][modality], self._seed, action['id'], occurrence)
            rid = f'{exid}:reading{index:04d}'
            source = f'{self._episode_id}:{modality}:source0'
            reading = dict(id=rid, patch_id=pid, effective_scope=[pid], outcome=outcome, eligible=eligible,
                geometric_status=geometric, quality_proxy=quality, reason=reason,
                source_group=source, repeat_group=source+':'+pid)
            readings.append(reading)
            self._private['audits'].append(dict(reading_id=rid, execution_id=exid, patch_id=pid,
                component_id=cell['component_id'], modality=modality, outcome=outcome,
                eligible=eligible, buckled=cell['buckled'], exposed=cell['exposed'],
                source_record_id=exid+':obs0',
                direct_support=modality == 'visual' and eligible and cell['buckled'] and outcome == 'buckling_cue'
                               and not cell['persistent_mimic']))
        return dict(id=exid+':obs0', execution_id=exid, component_id='P2_C1', modality=modality,
            method=action['method'], source_kind='synthetic', calibrated=False,
            executor='spatial_camera' if modality == 'visual' else 'external_assistant',
            source_record_id=exid+':obs0', processing_version='buckling_synthetic_observer.v1', readings=readings)

    def finish(self, decision, report):
        if not hasattr(self, '_episode_id') or self._finished:
            raise RuntimeError('reset required or already finalized')
        if decision not in END_REASONS:
            raise ValueError('negative completion is not an allowed declaration')
        if self._end_reason is not None and decision != self._end_reason:
            raise ValueError('cannot overwrite a budget termination')
        if decision == 'budget_exhausted' and self._end_reason is None:
            raise ValueError('budget termination belongs to the environment')
        if report.get('judgment') not in {'positive_claim', 'undetermined'}:
            raise ValueError('only positive claim and undetermined judgments are enabled')
        if decision == 'positive_declared' and report['judgment'] != 'positive_claim':
            raise ValueError('a declaration needs an explicit judgment')
        self._active = False; self._finished = True; self._end_reason = decision
        return public_copy(dict(schema_version=VERSION, episode_id=self._episode_id,
            end_reason=decision, report=report, actions=self._step, simulated_s=self._elapsed))

    def _evaluation_snapshot(self):
        return copy.deepcopy(self._private)
