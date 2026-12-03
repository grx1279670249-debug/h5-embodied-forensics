"""Versioned public whole-bridge registry with one spatial execution graph.

Only public geometry is used.  No world, observation, prior, or inference is
constructed here.  The six severe-event grids retain the canonical 144-point
topology; inventory has independent finite .2 m quadrature grids.  Covered or
unreachable points remain obligations.  This version does not promise complete
surface observation, field calibration, damage grading, or engineering safety.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
import copy
import hashlib
import heapq
import json
import math

import numpy as np

from forensics.sim.bridge_agents import platforms
from forensics.sim.bridge_geometry import build_bridge, sub, unit
from forensics.sim.bridge_motion import build_graph
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_scope import column_priority_zones, full_column_partitions
from forensics.sim.h5_bridge_surface_scope import classify_surface_point
from forensics.sim.column_view_candidates import _Connections
from forensics.sim.h5_inventory_geometry_v2 import PublicQualityBatch, STATUS_NAMES
from forensics.sim.h5_mixed_geometry import (
    INVENTORY_PROPERTIES, MixedGeometry, TASK_SCOPE_POLICY, _phase_costs,
    _surface_record,
)
from forensics.sim.h5_model_a_geometry import boxes_from_records
from forensics.sim.h5_sequential_env import _PublicGeometryQuality
from forensics.sim.motion_protocol import Polyline, travel_time_s
from forensics.policies.h5_feedback_policy import pose_group_id


VERSION = 'h5.whole_bridge_public_geometry.v1'
CATALOG_VERSION = 'h5.whole_bridge_public_catalog.v1'
COLUMN_IDS = tuple(f'P{p}_C{c}' for p in (1, 2, 3) for c in (1, 2))
BEARING_IDS = tuple(f'{p}_B_G{g}' for p in ('A0', 'P1', 'P2', 'P3', 'A4') for g in (1, 2, 3, 4))
RAIL_IDS = ('RAIL_L', 'RAIL_R')
INVENTORY_IDS = COLUMN_IDS + RAIL_IDS
COMPONENT_IDS = COLUMN_IDS
QUALITY_MIN = {'severe': .8, 'inventory': .75, 'bearing': .6}


def _need(value, message):
    if not value:
        raise ValueError(message)


def _digest(value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class WholeBridgeGeometryConfig:
    """Bounded, public candidate design; changes require a new frozen catalog."""
    motion_max_step_m: float = 4.
    inventory_grid_step_m: float = .2
    column_offsets_m: tuple = (.5, 1., 1.5)
    column_inventory_extra_limit: int = 0
    max_inventory_actions_per_component: int = 800
    rail_candidate_step_m: float = .75
    rail_candidate_heights_m: tuple = (.35, .75)
    rail_candidate_offset_m: float = 1.
    route_cache_starts: int = 1

    def __post_init__(self):
        _need(.5 <= self.motion_max_step_m <= 8., 'bounded public motion spacing required')
        _need(self.inventory_grid_step_m == .2, 'v1 inventory quadrature is fixed at .2 m')
        _need(tuple(self.column_offsets_m) == (.5, 1., 1.5), 'v1 column offsets are frozen')
        _need(type(self.column_inventory_extra_limit) is int and 0 <= self.column_inventory_extra_limit <= 128,
              'bounded optional public-grid additions required')
        _need(type(self.max_inventory_actions_per_component) is int and 1 <= self.max_inventory_actions_per_component <= 800,
              'inventory action cap must be within 800')
        _need(type(self.route_cache_starts) is int and 1 <= self.route_cache_starts <= 4, 'bounded route cache required')
        _need(self.rail_candidate_step_m == .75 and tuple(self.rail_candidate_heights_m) == (.35, .75)
              and self.rail_candidate_offset_m == 1., 'v1 rail proposal family is frozen')


def inventory_grid(surface, step_m=.2):
    """Area-preserving cell centres; only cylindrical u is periodic."""
    _need(type(step_m) in (int, float) and math.isfinite(step_m) and step_m > 0., 'positive finite grid spacing required')
    _need(surface.kind in ('cylinder', 'plane'), 'registered plane or cylinder required')
    nu, nv = max(1, math.ceil(surface.width / step_m)), max(1, math.ceil(surface.height / step_m))
    du, dv = surface.width / nu, surface.height / nv
    rows = []
    for j in range(nv):
        for i in range(nu):
            rows.append(dict(id=f'{surface.component_id}:inventory.bridge.v1:u{i:04d}:v{j:03d}',
                             component_id=surface.component_id, surface_id=surface.surface_id,
                             uv_m=[(i + .5) * du, (j + .5) * dv], area_m2=du * dv))
    _need(abs(math.fsum(p['area_m2'] for p in rows) - surface.width * surface.height) <= 1e-9,
          'inventory grid does not preserve declared surface area')
    return rows, dict(grid_kind='half_cell_offset', requested_max_pitch_m=step_m,
                      actual_pitch_uv_m=[du, dv], periodic_u=surface.kind == 'cylinder', periodic_v=False,
                      boundary_rule='cell centres, no duplicated boundary nodes',
                      interpretation='finite public quadrature, not a continuous-surface completeness guarantee')


def column_patches(surface, cfg):
    """Use the exact public region/sample arithmetic of the frozen SH grid."""
    rows = {}
    zones, _ = column_priority_zones(surface, cfg)
    for index, (u0, u1, v0, v1) in enumerate(full_column_partitions(surface, cfg)):
        rid = surface.surface_id + f':r{index:02d}'
        intervals = []
        for zone in zones:
            lo, hi = max(v0, zone['bounds_uv_m'][2]), min(v1, zone['bounds_uv_m'][3])
            if hi > lo:
                intervals.append((lo, hi))
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        priority = sum(hi - lo for lo, hi in merged) / (v1 - v0)
        for j in range(3):
            for i in range(3):
                pid = rid + f':s{j}_{i}'
                rows[pid] = dict(id=pid, component_id=surface.component_id, surface_id=surface.surface_id,
                                 region_id=rid, uv_m=[u0 + (i + .5) * (u1 - u0) / 3,
                                                     v0 + (j + .5) * (v1 - v0) / 3],
                                 area_m2=(u1 - u0) * (v1 - v0) / 9, priority_overlap=priority)
    _need(len(rows) == 144, 'whole-bridge severe task requires the unchanged 144-point column topology')
    return rows, zones


class WholeBridgeGeometry(MixedGeometry):
    """34 typed scopes, one spatial platform, bounded array quality caches.

    ``components`` contains only column entries accepted by ComponentBinding.
    No old P2 constructor runs.  Inheritance shares the public point/reference
    kernel only; all scope, candidate, route, and catalog methods are versioned.
    """
    def __init__(self, config=None):
        self.config = WholeBridgeGeometryConfig() if config is None else config
        _need(type(self.config) is WholeBridgeGeometryConfig, 'explicit whole-bridge config required')
        self.geometry = build_bridge(DrawingBridgeConfig())
        self.agent = platforms(('spatial',))[0]
        self.legacy_graph = build_graph(self.geometry, self.agent, self.geometry.config.axes_x[2],
                                        scope='whole_bridge', max_step_m=self.config.motion_max_step_m)
        self.start = self.legacy_graph.start
        self.nodes = {nid: tuple(n.position) for nid, n in self.legacy_graph.nodes.items()}
        self._adjacency = {nid: [] for nid in self.nodes}
        for edge in self.legacy_graph.edges.values():
            self._adjacency[edge.start].append((edge.end, edge.length_m, edge.edge_id))
        self._public_quality = _PublicGeometryQuality(self.geometry)
        # Compatibility with the pure geometry helper; no nested P2 object.
        self.column_geometry = self
        self.components, self.tasks, self.actions, self.surfaces, self.patches = {}, {}, {}, {}, {}
        self.patch_owners, self._quality_arrays, self._task_engines = {}, {}, {}
        self._task_patch_ids, self._bearing_visibility = {}, {}
        self._trees = OrderedDict()
        self._pose_nodes = {}
        self.candidate_diagnostics = {}
        self.bearing_candidate_diagnostics = {}
        self._connector = _Connections(self.geometry, self.legacy_graph, self.agent.radius_m)
        for cid in COLUMN_IDS:
            self._build_column(cid)
            self._connector.cache.clear()
        for cid in RAIL_IDS:
            self._build_rail(cid)
            self._connector.cache.clear()
        for cid in BEARING_IDS:
            self._build_bearing(cid)
            self._connector.cache.clear()
        self.adjacency = {nid: tuple(sorted(edges, key=lambda e: (e[0], e[2])))
                          for nid, edges in self._adjacency.items()}
        del self._adjacency, self._connector
        self._finish_support()
        self.clear_route_cache()

    def _task(self, cid, kind, surface, patches, **extra):
        tid = f'{kind}:{cid}'
        public_surface = _surface_record(surface)
        self.surfaces[surface.surface_id] = public_surface
        scope = cid + (':grid.v1' if kind == 'severe' else ':inventory.bridge.grid.v1'
                       if kind == 'inventory' else ':relative_measurement.v1')
        task = dict(task_id=tid, task_kind=kind, component_id=cid, surface_id=surface.surface_id,
                    scope_ref=scope, surface=copy.deepcopy(public_surface), patches=patches,
                    full_scope_patch_ids=sorted(patches), supported_patch_ids=[], unsupported_patch_ids=[],
                    action_ids=[], quality_min_inclusive=QUALITY_MIN[kind], physical_area_m2=surface.width * surface.height,
                    semantic_declaration={'severe': 'at_least_one_severe_buckling_event',
                                          'inventory': 'unknown_surface_instance_inventory',
                                          'bearing': 'known_bearing_relative_quantification'}[kind],
                    required_properties=(['buckling_presence'] if kind == 'severe' else
                                         copy.deepcopy(INVENTORY_PROPERTIES) if kind == 'inventory' else ['offset_m', 'gap_m']),
                    reference_id=None, property_contracts={}, engineering_completion_enabled=False,
                    damage_grade=None, safety_assessment=None,
                    coverage_basis='finite public registered samples; full nominal surface remains required',
                    scope_exclusions=[], **extra)
        if kind == 'inventory':
            task.update(qualification_basis='continuous_instance_centre', registered_support_required=False,
                        geometry_version='whole_bridge_v1')
        self.tasks[tid] = task
        self.patches.update(patches)
        self.patch_owners.update({pid: cid for pid in patches})
        self._task_patch_ids[tid] = tuple(sorted(patches))
        self._task_engines[tid] = PublicQualityBatch(self, surface, [patches[p] for p in self._task_patch_ids[tid]])
        return task

    def _build_column(self, cid):
        surface = self.geometry.surface(cid + ':shell')
        patches, zones = column_patches(surface, self.geometry.config)
        severe = self._task(cid, 'severe', surface, patches)
        grid, grid_info = inventory_grid(surface, self.config.inventory_grid_step_m)
        inventory = self._task(cid, 'inventory', surface, {p['id']: p for p in grid}, support_grid=grid_info)
        canonical = {'P2_C1' + pid[len(cid):]: pid for pid in patches}
        self.components[cid] = dict(component_id=cid, surface_id=surface.surface_id, scope_ref=cid + ':grid.v1',
                                    patches=patches, priority_zones=zones, canonical_to_global_patch_ids=canonical,
                                    global_to_canonical_patch_ids={v: k for k, v in canonical.items()},
                                    local_to_global_action_ids={}, global_to_local_action_ids={}, action_ids=[],
                                    total_area_m2=math.fsum(p['area_m2'] for p in patches.values()),
                                    target_scope_policy='requested_component_only; other components are not assessed, never negative')
        counter = Counter()
        for index, patch in enumerate(patches.values()):
            for oi, offset in enumerate(self.config.column_offsets_m):
                local = f'column_view_{index:04d}_{oi:02d}'
                row = self._normal_candidate(surface, patch['uv_m'], offset, local, .8, counter)
                if row is None:
                    continue
                row['proposal_target_patch_id'] = patch['id']
                self._register(row, severe['task_id'], local)
                if len(inventory['action_ids']) < self.config.max_inventory_actions_per_component:
                    self._register(row, inventory['task_id'], local)
        supplement = self._supplement_inventory(surface, inventory, counter) if self.config.column_inventory_extra_limit else None
        added = 0 if supplement is None else len(supplement['accepted_action_ids'])
        self.candidate_diagnostics[cid] = dict(proposal_counts=dict(counter), added_public_grid_actions=added,
            inventory_cap=self.config.max_inventory_actions_per_component,
            inventory_cap_is_not_a_coverage_target=True, completeness_assessed=False,
            public_geometry_only=True, no_candidate_is_not_physical_infeasibility=True)
        if supplement is not None:
            self.candidate_diagnostics[cid]['public_external_supplement'] = supplement

    def _normal_candidate(self, surface, uv, offset, local, quality_min, counter, *, camera_dz=0., diagnostic=None):
        counter['proposed'] += 1
        target, normal = surface.point(*uv), surface.normal(*uv)
        camera = tuple(a + offset * b for a, b in zip(target, normal))
        camera = (camera[0], camera[1], camera[2] + camera_dz)
        forward = unit(sub(target, camera))
        if diagnostic is not None:
            diagnostic.update(camera_position_m=list(camera), forward=list(forward), offset_m=offset,
                              camera_world_z_shift_m=camera_dz, status='rejected')
        if self._connector.blocked(camera, camera):
            counter['pose_collision'] += 1
            if diagnostic is not None:
                diagnostic['reason'] = 'pose_collision'
            return None
        status, q = self._public_quality.point_quality(camera, forward, surface, *uv, self.agent)
        if diagnostic is not None:
            diagnostic.update(target_geometric_status=status, target_quality=q)
        if status != 'observed' or q is None or q < quality_min:
            counter['target_' + status if status != 'observed' else 'target_low_quality'] += 1
            if diagnostic is not None:
                diagnostic['reason'] = 'target_' + status if status != 'observed' else 'target_low_quality'
            return None
        node = self._connect(camera, surface.component_id, local)
        if node is None:
            counter['no_connection_in_axis_family'] += 1
            if diagnostic is not None:
                diagnostic['reason'] = 'no_connection_in_axis_family'
            return None
        counter['accepted'] += 1
        if diagnostic is not None:
            diagnostic.update(status='accepted', reason=None, node_id=node)
        return dict(component_id=surface.component_id, surface_id=surface.surface_id,
                    node_id=node, camera_position_m=list(camera), platform_position_m=list(camera),
                    forward=list(forward), agent_id='spatial', modality='visual', mode='confirm')

    def _nominal_arrays(self, action_id):
        if action_id not in self._quality_arrays:
            action = self.actions[action_id]
            statuses, qualities = self._task_engines[action['task_id']].one(action)
            statuses.setflags(write=False)
            qualities.setflags(write=False)
            self._quality_arrays[action_id] = (statuses, qualities)
        return self._quality_arrays[action_id]

    def _supplement_inventory(self, surface, task, counter):
        """One frozen public-only pass: zero-opportunity, then <3 poses.

        For each external quadrature point, at most nine distinct proposals
        are tried across both passes: three normal offsets, then the same
        offsets at fixed positive and negative world-z camera shifts.  The
        target never moves and all collision, quality and route gates remain.
        """
        ids = self._task_patch_ids[task['task_id']]
        index_of = {pid: i for i, pid in enumerate(ids)}
        counts = np.zeros(len(ids), dtype=np.int32)
        seen_poses = set()
        for aid in sorted(task['action_ids']):
            action = self.actions[aid]
            if action['pose_group_id'] in seen_poses:
                continue
            statuses, qualities = self._nominal_arrays(aid)
            counts += (statuses == 2) & (qualities >= .75)
            seen_poses.add(action['pose_group_id'])
        classes = {pid: classify_surface_point(self.geometry, surface, task['patches'][pid]['uv_m'],
                                              tolerance_m=1e-6)['classification'] for pid in ids}
        external = sorted(pid for pid in ids if classes[pid] == 'external')
        initial = counts.copy()
        accepted, proposals, attempted = [], [], set()
        cap = min(self.config.column_inventory_extra_limit,
                  max(0, self.config.max_inventory_actions_per_component - len(task['action_ids'])))
        dz = self.agent.radius_m + .05
        family = [(offset, shift, label, oi, zi)
                  for zi, (shift, label) in enumerate(((0., 'normal'), (dz, 'positive_world_z_pitch'),
                                                      (-dz, 'negative_world_z_pitch')))
                  for oi, offset in enumerate(self.config.column_offsets_m)]
        for target_count, stage in ((1, 'zero_opportunity'), (3, 'less_than_three_distinct_poses')):
            for pid in external:
                index = index_of[pid]
                if counts[index] >= target_count:
                    continue
                for offset, shift, label, oi, zi in family:
                    if len(accepted) >= cap or counts[index] >= target_count:
                        break
                    proposal_key = (pid, oi, zi)
                    if proposal_key in attempted:
                        continue
                    attempted.add(proposal_key)
                    uv = task['patches'][pid]['uv_m']
                    target, normal = surface.point(*uv), surface.normal(*uv)
                    camera = tuple(a + offset * b for a, b in zip(target, normal))
                    camera = (camera[0], camera[1], camera[2] + shift)
                    pose = pose_group_id(camera, unit(sub(target, camera)))
                    record = dict(stage=stage, target_public_point_id=pid, target_uv_m=list(uv),
                                  target_public_classification='external', family=label, offset_m=offset,
                                  camera_world_z_shift_m=shift, pose_group_id=pose,
                                  target_pose_count_before=int(counts[index]), source_kind='public_geometry_only')
                    if pose in seen_poses:
                        record.update(status='rejected', reason='already_registered_physical_pose')
                        proposals.append(record)
                        continue
                    local = f'public_external_{index:04d}_{oi:02d}_{zi:02d}'
                    row = self._normal_candidate(surface, uv, offset, local, .75, counter,
                                                 camera_dz=shift, diagnostic=record)
                    if row is not None:
                        row.update(proposal_target_public_point_id=pid, public_candidate_family=label,
                                   public_candidate_camera_world_z_shift_m=shift)
                        aid = self._register(row, task['task_id'], local)
                        statuses, qualities = self._nominal_arrays(aid)
                        mask = (statuses == 2) & (qualities >= .75)
                        _need(bool(mask[index]), 'public supplement lost its qualified design point')
                        counts += mask
                        seen_poses.add(pose)
                        accepted.append(aid)
                        record.update(action_id=aid, target_pose_count_after=int(counts[index]),
                                      newly_supported_public_sample_count=int(np.count_nonzero(mask & (counts == 1))))
                    proposals.append(record)
                if len(accepted) >= cap:
                    break
            if len(accepted) >= cap:
                break
        summary = lambda values: dict(external_samples=len(external),
            zero_opportunity_count=sum(values[index_of[pid]] == 0 for pid in external),
            below_three_pose_count=sum(values[index_of[pid]] < 3 for pid in external),
            distinct_pose_histogram={str(int(k)): int(v) for k, v in
                                    sorted(Counter(int(values[index_of[pid]]) for pid in external).items())})
        # Convert NumPy scalar sums before the public JSON boundary.
        before, after = summary(initial), summary(counts)
        for value in (before, after):
            value['zero_opportunity_count'] = int(value['zero_opportunity_count'])
            value['below_three_pose_count'] = int(value['below_three_pose_count'])
        return dict(version='public_external_opportunity_supplement.v1',
            selection='stable external point ID order: zero qualified poses first, then fewer than three; update support after each accepted action',
            scope_source='public analytic geometry classification; no private instance or observation input',
            classification_tolerance_m=1e-6, target_quality_min_inclusive=.75,
            proposal_family=dict(normal_offsets_m=list(self.config.column_offsets_m),
                                 camera_world_z_shifts_m=[0., dz, -dz],
                                 aim='original public point', max_distinct_proposals_per_point=9),
            accepted_limit=cap, accepted_action_ids=accepted, proposals=proposals,
            initial_external_opportunities=before, final_external_opportunities=after,
            unresolved_zero_opportunity_point_ids=[pid for pid in external if counts[index_of[pid]] == 0],
            unresolved_below_three_pose_point_ids=[pid for pid in external if counts[index_of[pid]] < 3],
            cap_reached=len(accepted) >= cap,
            full_grid_scope_preserved=True, nonexternal_points_removed=False,
            independent_validation_grid_assessed=False, continuous_surface_completeness_claimed=False)

    def _connect(self, camera, cid, local):
        # Identical platform locations share the same physical node.
        if camera in self._pose_nodes:
            return self._pose_nodes[camera]
        connection, _ = self._connector.find(camera)
        if connection is None:
            return None
        previous = connection['anchor_node_id']
        for index, raw in enumerate(connection['polyline_m'][1:], 1):
            point = tuple(raw)
            if point == self.nodes[previous]:
                continue
            node = f'whole_bridge:{cid}:{local}:p{index:02d}'
            _need(node not in self.nodes, 'duplicate whole-bridge connector node')
            # _Connections certified these exact closed-endpoint segments.
            self.nodes[node] = point
            self._adjacency[node] = []
            length = math.dist(self.nodes[previous], point)
            self._adjacency[previous].append((node, length, previous + '>' + node))
            self._adjacency[node].append((previous, length, node + '>' + previous))
            previous = node
        _need(self.nodes[previous] == camera, 'connected endpoint differs from camera/platform')
        self._pose_nodes[camera] = previous
        return previous

    def _register(self, row, tid, local):
        task = self.tasks[tid]
        cid, kind = task['component_id'], task['task_kind']
        aid = (cid + '::' + local if kind != 'inventory' else 'inventory:' + cid + '::' + local)
        _need(aid not in self.actions, 'duplicate global action')
        action = copy.deepcopy(row)
        action.update(id=aid, action_id=aid, task_id=tid, task_kind=kind, local_action_id=local,
                      scope_ref=task['scope_ref'], quality_min_inclusive=QUALITY_MIN[kind],
                      method={'severe': 'direct_morphology', 'inventory': 'unknown_instance_inventory',
                              'bearing': 'registered_relative_measurement'}[kind],
                      target_scope_policy='requested task surface and declared reference only',
                      task_scope_policy=TASK_SCOPE_POLICY, phase_costs=_phase_costs(kind),
                      pose_group_id=pose_group_id(action['camera_position_m'], action['forward']))
        if kind == 'inventory':
            action.update(qualification_basis='continuous_instance_centre', registered_support_required=False)
        self.actions[aid] = action
        task['action_ids'].append(aid)
        if kind == 'severe':
            entry = self.components[cid]
            entry['action_ids'].append(aid)
            entry['local_to_global_action_ids'][local] = aid
            entry['global_to_local_action_ids'][aid] = local
        return aid

    def _build_rail(self, cid):
        surface = self.geometry.surface(cid + ':inner')
        grid, grid_info = inventory_grid(surface, self.config.inventory_grid_step_m)
        task = self._task(cid, 'inventory', surface, {p['id']: p for p in grid}, support_grid=grid_info)
        counter = Counter()
        count = math.ceil(surface.width / self.config.rail_candidate_step_m)
        for index in range(count):
            for zi, v in enumerate(self.config.rail_candidate_heights_m):
                if len(task['action_ids']) >= self.config.max_inventory_actions_per_component:
                    break
                u = (index + .5) * surface.width / count
                local = f'rail_normal_{index:04d}_{zi:02d}'
                row = self._normal_candidate(surface, (u, v), self.config.rail_candidate_offset_m, local, .75, counter)
                if row is not None:
                    self._register(row, task['task_id'], local)
        self.candidate_diagnostics[cid] = dict(proposal_counts=dict(counter),
            u_step_max_m=self.config.rail_candidate_step_m, v_levels_m=list(self.config.rail_candidate_heights_m),
            offset_m=self.config.rail_candidate_offset_m, inventory_cap=self.config.max_inventory_actions_per_component,
            execution_platform='single_spatial_abstraction', public_geometry_only=True,
            completeness_assessed=False, no_candidate_is_not_physical_infeasibility=True)

    def _build_bearing(self, cid):
        surface = self.geometry.surface(cid + ':front')
        reference_id = surface.reference_surface
        _need(reference_id == cid + '_PED:front', 'bearing reference identity differs')
        reference = self.geometry.surface(reference_id)
        self.surfaces[reference_id] = _surface_record(reference)
        target = surface.point(surface.width / 2, surface.height / 2)
        ref = reference.point(reference.width / 2, reference.height / 2)
        _need(surface.normal(surface.width / 2, surface.height / 2) == (-1., 0., 0.), 'flat west-facing bearing front required')
        cfg = self.geometry.config
        contact_z, reference_z = cfg.girder_bottom - cfg.bearing_height_m, cfg.cap_top + cfg.pedestal_height_m
        _need(abs(contact_z - reference_z) <= 1e-12 and abs(target[1] - ref[1]) <= 1e-12, 'nominal bearing contact/centres differ')
        contracts = {
            'offset_m': dict(axis='world_y_positive', axis_vector_world=[0., 1., 0.], reference_id=reference_id,
                nominal_value=0., unit='m', target_feature='registered_bearing_front_centre',
                reference_feature='registered_pedestal_front_centre', nominal_target_position_m=list(target),
                nominal_reference_position_m=list(ref),
                definition='transverse signed target-minus-reference centre displacement after subtracting the nominal aligned value'),
            'gap_m': dict(axis='world_z_positive', axis_vector_world=[0., 0., 1.], reference_id=reference_id,
                nominal_value=0., unit='m', target_feature='bearing_bottom_contact_plane',
                reference_feature='pedestal_top_contact_plane', nominal_target_plane_z_m=contact_z,
                nominal_reference_plane_z_m=reference_z,
                definition='nonnegative true local opening of the specified bottom/top contact planes; noisy estimates may be negative'),
        }
        for contract in contracts.values():
            contract.update(measurement_basis='synthetic_geometry_assisted_relative_measurement_with_declared_scale_and_registration',
                            actual_pixel_metrology_or_field_calibration=False, longitudinal_x_displacement_in_scope=False,
                            latent_attribute_does_not_deform_collision_geometry=True)
        patches = {}
        for j in range(3):
            for i in range(3):
                pid = surface.surface_id + f':r00:s{j}_{i}'
                patches[pid] = dict(id=pid, component_id=cid, surface_id=surface.surface_id,
                                   region_id=surface.surface_id + ':r00', uv_m=[(i + .5) * surface.width / 3, (j + .5) * surface.height / 3],
                                   area_m2=surface.width * surface.height / 9)
        task = self._task(cid, 'bearing', surface, patches)
        task.update(reference_id=reference_id, property_contracts=contracts,
                    reference_surface=copy.deepcopy(self.surfaces[reference_id]),
                    reference_observed_means='reference centre geometrically observed with quality at least .6',
                    measurement_qualification='both registered target and reference centres observed at quality at least .6',
                    coverage_basis='target front samples; reference is supporting geometry, not another asset obligation')
        focus = tuple((a + b) / 2 for a, b in zip(target, ref))
        records, index = [], 0
        for x_offset in (1., 1.5, 2.):
            for side in (-1., 1.):
                for dz in (-.05, 0., .05):
                    local = f'joint_reference_{index:03d}'
                    index += 1
                    camera = (ref[0] - x_offset, target[1] + side * .9, focus[2] + dz)
                    forward = unit(sub(focus, camera))
                    record = dict(local_action_id=local, camera_position_m=list(camera), forward=list(forward))
                    if self._connector.blocked(camera, camera):
                        records.append(dict(record, status='rejected_camera_collision'))
                        continue
                    visible = self._reference_quality(camera, forward, surface, reference, ())
                    if not visible['measurement_qualified']:
                        records.append(dict(record, status='rejected_joint_quality', reference_visibility=visible))
                        continue
                    node = self._connect(camera, cid, local)
                    if node is None:
                        records.append(dict(record, status='rejected_public_connection'))
                        continue
                    row = dict(component_id=cid, surface_id=surface.surface_id, node_id=node, agent_id='spatial',
                               modality='visual', mode='measure', platform_position_m=list(camera), camera_position_m=list(camera),
                               forward=list(forward), reference_id=reference_id, reference_visibility=visible)
                    aid = self._register(row, task['task_id'], local)
                    self._bearing_visibility[aid] = visible
                    records.append(dict(record, status='accepted', action_id=aid))
        self.bearing_candidate_diagnostics[cid] = dict(proposals=records, nominal_candidates=len(task['action_ids']),
            no_candidate_is_not_global_infeasibility_proof=True)

    def _finish_support(self):
        for tid, task in self.tasks.items():
            task['action_ids'].sort()
            supported = set()
            for aid in task['action_ids']:
                action = self.actions[aid]
                statuses, qualities = self._nominal_arrays(aid)
                valid = np.flatnonzero((statuses == 2) & (qualities >= task['quality_min_inclusive']))
                ids = self._task_patch_ids[tid]
                action['qualified_patch_ids'] = [ids[int(i)] for i in valid]
                action['support'] = [dict(patch_id=ids[int(i)], quality=float(qualities[i])) for i in valid]
                supported.update(action['qualified_patch_ids'])
            task['supported_patch_ids'] = sorted(supported)
            task['unsupported_patch_ids'] = sorted(set(task['full_scope_patch_ids']) - supported)
            if task['task_kind'] == 'severe':
                entry = self.components[task['component_id']]
                entry['supported_patch_ids'] = list(task['supported_patch_ids'])
                entry['unsupported_patch_ids'] = list(task['unsupported_patch_ids'])
                entry['action_ids'].sort()
        self.supported_patch_ids = tuple(sorted({p for t in self.tasks.values() for p in t['supported_patch_ids']}))
        self.unsupported_patch_ids = tuple(sorted(set(self.patches) - set(self.supported_patch_ids)))

    def quality_rows(self, action_id, occluders=()):
        _need(action_id in self.actions, 'unknown whole-bridge action')
        action = self.actions[action_id]
        task = self.tasks[action['task_id']]
        ids = self._task_patch_ids[action['task_id']]
        statuses, qualities = self._quality_arrays[action_id]
        boxes = boxes_from_records(occluders)
        surface = self.geometry.surface(action['surface_id'])
        rows = []
        for index, pid in enumerate(ids):
            status = STATUS_NAMES[int(statuses[index])]
            q = None if not np.isfinite(qualities[index]) else float(qualities[index])
            if status == 'observed' and any(b.intersects(tuple(action['camera_position_m']), surface.point(*task['patches'][pid]['uv_m'])) for b in boxes):
                status, q = 'occluded', None
            supported = status == 'observed' and q is not None and q >= task['quality_min_inclusive']
            rows.append(dict(component_id=action['component_id'], patch_id=pid, geometric_status=status,
                             quality_proxy=q, model_scope_supported=supported,
                             assessment='pending' if supported else 'not_assessed',
                             view_reason='whole_bridge_qualified_sample' if supported else
                             'quality_precondition_insufficient' if status == 'observed' else status))
        return rows

    def severe_quality_rows(self, action_id, occluders=()):
        _need(self.actions[action_id]['task_kind'] == 'severe', 'severe action required')
        return self.quality_rows(action_id, occluders)

    def _quality_rows(self, action_id, boxes):
        """Keep the existing executor's internal boxed-occluder entry point."""
        return self.quality_rows(action_id, boxes)

    def inventory_point_quality(self, action_id, uv_m, occluders=()):
        _need(action_id in self.actions and self.actions[action_id]['task_kind'] == 'inventory', 'inventory action required')
        action = self.actions[action_id]
        surface = self.geometry.surface(action['surface_id'])
        _need(len(uv_m) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in uv_m), 'finite inventory UV required')
        u, v = uv_m
        _need(0 <= u < surface.width if surface.kind == 'cylinder' else 0 <= u <= surface.width,
              'inventory u outside declared surface')
        _need(0 <= v <= surface.height, 'inventory v outside declared surface')
        return self._point_quality(action['camera_position_m'], action['forward'], surface, uv_m, boxes_from_records(occluders))

    def _tree(self, start):
        _need(start in self.nodes, 'unknown whole-bridge route start')
        if start in self._trees:
            self._trees.move_to_end(start)
            return self._trees[start]
        distances, previous, queue = {start: 0.}, {start: None}, [(0., start)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance != distances[node]:
                continue
            for after, length, _ in self.adjacency[node]:
                total = distance + length
                if total < distances.get(after, math.inf):
                    distances[after], previous[after] = total, node
                    heapq.heappush(queue, (total, after))
        self._trees[start] = (distances, previous)
        while len(self._trees) > self.config.route_cache_starts:
            self._trees.popitem(last=False)
        return distances, previous

    def route_nodes(self, start_node, action_id):
        _need(action_id in self.actions, 'unknown whole-bridge action')
        distances, previous = self._tree(start_node)
        node = self.actions[action_id]['node_id']
        if node not in distances:
            return None
        path = []
        while node is not None:
            path.append(node)
            node = previous[node]
        return tuple(reversed(path))

    def nominal_action_costs(self, action_id, from_node=None):
        _need(action_id in self.actions, 'unknown whole-bridge action')
        distances, _ = self._tree(self.start if from_node is None else from_node)
        length = distances.get(self.actions[action_id]['node_id'])
        if length is None:
            return None
        phases = copy.deepcopy(self.actions[action_id]['phase_costs'])
        phases['movement'] = travel_time_s(length, speed_m_s=self.agent.speed_m_s, time_multiplier=self.agent.time_multiplier)
        return {**phases, 'distance_m': length, 'total': math.fsum(phases.values())}

    def clear_route_cache(self):
        count = len(self._trees)
        self._trees.clear()
        return count

    def diagnostics(self):
        distance, _ = self._tree(self.start)
        counts = Counter(t['task_kind'] for t in self.tasks.values())
        return copy.deepcopy(dict(schema_version=VERSION + '.diagnostics', public_geometry_only=True,
            task_counts=dict(counts), tasks=len(self.tasks), physical_components=len(COLUMN_IDS + RAIL_IDS + BEARING_IDS),
            graph_nodes=len(self.nodes), directed_graph_edges=sum(map(len, self.adjacency.values())),
            unreachable_action_ids=[aid for aid, a in sorted(self.actions.items()) if a['node_id'] not in distance],
            tasks_without_actions=[tid for tid, t in sorted(self.tasks.items()) if not t['action_ids']],
            action_counts_by_task={tid: len(t['action_ids']) for tid, t in sorted(self.tasks.items())},
            support_counts_by_task={tid: dict(full=len(t['full_scope_patch_ids']), supported=len(t['supported_patch_ids']),
                                            unsupported=len(t['unsupported_patch_ids'])) for tid, t in sorted(self.tasks.items())},
            array_quality_cache_bytes=sum(a.nbytes + b.nbytes for a, b in self._quality_arrays.values()),
            cached_quality_format='uint8 status plus float64 quality per action; no dense dictionary matrix',
            route_cache='bounded single-source distance and predecessor trees; path materialized only for execution',
            candidate_generation=self.candidate_diagnostics, bearings=self.bearing_candidate_diagnostics,
            no_worlds_or_observations=True, damage_grade=None, safety_assessment=None))

    def public_catalog(self):
        target_surfaces = {t['surface_id'] for t in self.tasks.values()}
        target_components = {t['component_id'] for t in self.tasks.values()}
        reference_components = {self.geometry.surface(t['reference_id']).component_id
                                for t in self.tasks.values() if t['reference_id'] is not None}
        solid_components = {s.component_id for s in self.geometry.solids}
        roles = {}
        for component in self.geometry.components:
            cid = component['component_id']
            roles[cid] = dict(component, role='inspection_target' if cid in target_components else
                             'measurement_reference_only' if cid in reference_components else
                             'context_geometry_only', diagnostic_task_registered=cid in target_components,
                             registered_task_ids=sorted(tid for tid, t in self.tasks.items() if t['component_id'] == cid),
                             collision_solid_present=cid in solid_components,
                             excluded_from_diagnostic_completion=cid not in target_components)
        value = dict(schema_version=CATALOG_VERSION, scope_ref='whole_bridge:typed_tasks.v1',
            tasks=self.tasks, surfaces=self.surfaces, patches=self.patches, actions=self.actions,
            component_ids=list(COLUMN_IDS + RAIL_IDS + BEARING_IDS), column_component_ids=list(COLUMN_IDS),
            inventory_component_ids=list(INVENTORY_IDS), bearing_component_ids=list(BEARING_IDS),
            component_roles=roles, bridge_config=asdict(self.geometry.config),
            geometry_configuration=asdict(self.config), geometry_revision=self.geometry.config.geometry_revision,
            nominal_graph=dict(start=self.start, nodes=[dict(id=n, position_m=list(p)) for n, p in sorted(self.nodes.items())],
                edges=[dict(id=eid, start=n, end=other, length_m=length)
                       for n, edges in sorted(self.adjacency.items()) for other, length, eid in edges],
                one_start=True, weight='physical_length_m', hidden_obstacles_used=False,
                scope='whole_bridge_single_spatial_platform', discretization=self.legacy_graph.discretization),
            execution_parameters=dict(speed_m_s=self.agent.speed_m_s, time_multiplier=self.agent.time_multiplier,
                phase_cost_basis='declared synthetic acquisition/processing profile, not field timing calibration'),
            physical_scope_patch_ids=sorted(self.patches),
            physical_scope_area_m2=math.fsum(self.surfaces[s]['width_m'] * self.surfaces[s]['height_m'] for s in target_surfaces),
            physical_area_aggregation='sum unique task target surfaces; overlapping severe/inventory grids counted once',
            same_surface_shared_across_tasks_is_not_double_physical_area=True, overlapping_task_discretizations=True,
            task_scope_policy=TASK_SCOPE_POLICY, source_id='visual_0', source_changes_on_task_switch=False,
            camera_calibration='not_field_calibrated', position_basis='ideal_registered_surface_coordinates',
            engineering_completion_enabled=False, bridge_probability_enabled=False,
            damage_grade=None, safety_assessment=None,
            candidate_design=dict(column_offsets_m=list(self.config.column_offsets_m),
                column_inventory_extra_limit=self.config.column_inventory_extra_limit,
                inventory_cap=self.config.max_inventory_actions_per_component,
                rail_candidate_step_m=self.config.rail_candidate_step_m, public_geometry_only=True,
                complete_surface_coverage_claimed=False, graph_version_changed_from_P2=True),
            inventory_geometry_configuration=dict(grid_step_m=.2, quality_min=.75, registered_support_required=False))
        if self.config.column_inventory_extra_limit:
            value['candidate_design']['public_external_supplement'] = dict(
                version='public_external_opportunity_supplement.v1', accepted_limit_per_column=self.config.column_inventory_extra_limit,
                classification='external', classification_tolerance_m=1e-6,
                ordered_targets=['zero_qualified_poses', 'fewer_than_three_distinct_qualified_poses'],
                point_order='stable public point ID', normal_offsets_m=list(self.config.column_offsets_m),
                camera_world_z_shifts_m=[0., self.agent.radius_m + .05, -(self.agent.radius_m + .05)],
                max_distinct_proposals_per_point=9, quality_collision_and_path_checks_unchanged=True,
                private_instances_or_observations_used=False)
        value = copy.deepcopy(value)
        value['catalog_sha256'] = _digest(value)
        return value


BridgeGeometryConfig = WholeBridgeGeometryConfig
H5BridgeGeometry = WholeBridgeGeometry
