"""Public model-A candidate graph plus limited private box execution adapter.

Catalog construction uses public geometry only. Boxes are separately supplied
to executed movement/visibility and never enter nominal route construction.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache
import heapq
import math

from forensics.sim.buckling_env import BucklingConfig, BucklingEnv
from forensics.sim.column_view_candidates import build_column_candidates
from forensics.sim.h5_sequential_env import _PublicGeometryQuality
from forensics.sim.motion_protocol import Polyline, travel_time_s


VERSION = 'h5.model_a_geometry.v1'


def _point(value):
    if not isinstance(value, (tuple, list)) or len(value) != 3 or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in value):
        raise ValueError('finite three-dimensional coordinate required')
    return tuple(float(x) for x in value)


@dataclass(frozen=True)
class AxisAlignedBox:
    """Private static obstacle. Radius expansion is a conservative box envelope."""
    lower_m: tuple[float, float, float]
    upper_m: tuple[float, float, float]

    def __post_init__(self):
        lower, upper = _point(self.lower_m), _point(self.upper_m)
        if any(a >= b for a, b in zip(lower, upper)):
            raise ValueError('box lower bounds must be strictly below upper bounds')
        object.__setattr__(self, 'lower_m', lower)
        object.__setattr__(self, 'upper_m', upper)

    def entry_fraction(self, start, end, *, margin=0., open_ends=False):
        start, end = _point(start), _point(end)
        if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
            raise ValueError('finite nonnegative box margin required')
        lo, hi = 0., 1.
        for a, b, lower, upper in zip(start, end, self.lower_m, self.upper_m):
            d = b - a
            lower -= margin
            upper += margin
            if d == 0:
                if not lower <= a <= upper:
                    return None
            else:
                first, last = sorted(((lower - a) / d, (upper - a) / d))
                lo, hi = max(lo, first), min(hi, last)
                if lo > hi:
                    return None
        if open_ends:
            length = math.dist(start, end)
            epsilon = min(1e-5, 1e-7 / max(length, 1e-7))
            lo, hi = max(lo, epsilon), min(hi, 1. - epsilon)
            if lo > hi:
                return None
        return lo

    def intersects(self, start, end, *, margin=0., open_ends=True):
        return self.entry_fraction(start, end, margin=margin, open_ends=open_ends) is not None


def boxes_from_records(records):
    if not isinstance(records, (tuple, list)):
        raise ValueError('private obstacle list required')
    result = []
    for value in records:
        if isinstance(value, AxisAlignedBox):
            result.append(value)
        elif isinstance(value, dict) and set(value) == {'lower_m', 'upper_m'}:
            result.append(AxisAlignedBox(**value))
        else:
            raise ValueError('box requires only lower_m and upper_m')
    return tuple(result)


def first_obstacle_stop(route, boxes, radius):
    """Return first safe stopping arc length, with the declared 1e-6 m gap."""
    if not isinstance(route, Polyline):
        raise ValueError('Polyline required')
    distance = 0.
    if any(box.intersects(route.points[0], route.points[0], margin=radius,
                          open_ends=False) for box in boxes):
        raise ValueError('initial platform envelope overlaps a private obstacle')
    for start, end, length in zip(route.points, route.points[1:], route.segment_lengths_m):
        entries = [entry for box in boxes
                   if (entry := box.entry_fraction(start, end, margin=radius)) is not None]
        if entries:
            return max(0., distance + min(entries) * length - 1e-6)
        distance += length
    return None


class ModelAGeometry:
    def __init__(self):
        # Only __init__; neither old reset nor old capture ever runs.
        env = BucklingEnv(BucklingConfig(ultrasound_enabled=False))
        self.geometry, self.surface, self.agent = env._geometry, env._surface, env._agent
        self.patches = copy.deepcopy(env._patches)
        self.legacy_graph = env._graph
        self.start = env._graph.start
        self.nodes = {key: tuple(node.position) for key, node in env._graph.nodes.items()}
        self.adjacency = {key: [] for key in self.nodes}
        self.actions = copy.deepcopy(env._actions)
        self._public_quality = _PublicGeometryQuality(self.geometry)
        self._trees, self._nominal_rows = {}, {}
        self._fixed_sequence = None
        self._old_task = copy.deepcopy(env._task)
        for edge in sorted(env._graph.edges.values(), key=lambda e: e.edge_id):
            self.adjacency[edge.start].append((edge.end, edge.length_m, edge.edge_id))
        design = build_column_candidates(self.geometry, self.surface, env._task['patches'],
            env._graph, self.agent, offsets_m=(.5, 1., 1.5), q_min=.8)
        if len(self.actions) != 42 or len(design['candidates']) != 360 or len(self.patches) != 144:
            raise ValueError('approved geometry/candidate count changed')
        self.candidate_design = design
        for candidate in design['candidates']:
            aid = candidate['id']
            connection = candidate['connection']
            previous = connection['anchor_node_id']
            if tuple(connection['polyline_m'][0]) != self.nodes[previous]:
                raise ValueError('candidate connection does not start at its anchor')
            for index, point in enumerate(connection['polyline_m'][1:], 1):
                point = _point(point)
                if point == self.nodes[previous]:
                    continue
                nid = f'model_a:{aid}:p{index:02d}'
                self.nodes[nid] = point
                self.adjacency[nid] = []
                length = math.dist(self.nodes[previous], point)
                if self.geometry.blocked(self.nodes[previous], point,
                                         margin=self.agent.radius_m, navigation=True):
                    raise ValueError('candidate connection intersects public geometry')
                self.adjacency[previous].append((nid, length, previous + '>' + nid))
                self.adjacency[nid].append((previous, length, nid + '>' + previous))
                previous = nid
            if self.nodes[previous] != tuple(candidate['camera_position_m']):
                raise ValueError('candidate endpoint differs from camera/platform')
            self.actions[aid] = dict(id=aid, modality='visual', method='direct_morphology',
                agent_id='spatial', node_id=previous, platform_position_m=list(self.nodes[previous]),
                camera_position_m=copy.deepcopy(candidate['camera_position_m']),
                forward=copy.deepcopy(candidate['forward']), component_id='P2_C1',
                surface_id=self.surface.surface_id, proposal_target_patch_id=candidate['patch_id'])
        self.adjacency = {key: tuple(sorted(value, key=lambda x: (x[0], x[2])))
                          for key, value in self.adjacency.items()}
        for aid in sorted(self.actions):
            self._nominal_rows[aid] = self._quality_rows(aid, ())

    def _tree(self, start):
        if start not in self.nodes:
            raise ValueError('unknown start node')
        if start in self._trees:
            return self._trees[start]
        distance, paths = {start: 0.}, {start: (start,)}
        queue = [(0., start)]
        while queue:
            cost, node = heapq.heappop(queue)
            if cost != distance[node]:
                continue
            for other, length, edge in self.adjacency[node]:
                total = cost + length
                if total < distance.get(other, math.inf):
                    distance[other], paths[other] = total, paths[node] + (other,)
                    heapq.heappush(queue, (total, other))
        self._trees[start] = distance, paths
        return self._trees[start]

    def route_nodes(self, start_node, action_id):
        if action_id not in self.actions:
            raise ValueError('unknown visual action')
        _, paths = self._tree(start_node)
        return paths.get(self.actions[action_id]['node_id'])

    def route(self, start_node, action_id):
        nodes = self.route_nodes(start_node, action_id)
        return None if nodes is None else Polyline(tuple(self.nodes[n] for n in nodes))

    def nominal_action_costs(self, action_id, from_node=None):
        route = self.route(self.start if from_node is None else from_node, action_id)
        if route is None:
            return None
        movement = travel_time_s(route.length_m, speed_m_s=self.agent.speed_m_s,
                                 time_multiplier=self.agent.time_multiplier)
        costs = dict(request_checks=.5, movement=movement, preparation=.3,
                     acquisition=2., processing=.4)
        return {**costs, 'distance_m': route.length_m, 'total': math.fsum(costs.values())}

    def _quality_rows(self, action_id, boxes):
        action = self.actions[action_id]
        camera, forward = tuple(action['camera_position_m']), tuple(action['forward'])
        result = []
        for pid, patch in sorted(self.patches.items()):
            status, q = self._public_quality.point_quality(camera, forward, self.surface,
                                                          *patch['uv_m'], self.agent)
            if status == 'observed' and any(box.intersects(camera, self.surface.point(*patch['uv_m']))
                                            for box in boxes):
                status, q = 'occluded', None
            supported = status == 'observed' and q is not None and q > .30
            result.append(dict(patch_id=pid, geometric_status=status, quality_proxy=q,
                model_scope_supported=supported, assessment='pending' if supported else 'not_assessed',
                view_reason='declared_model_a_target' if supported else
                    'quality_precondition_insufficient' if status == 'observed' else status))
        return result

    def quality_rows(self, action_id, occluders=()):
        if action_id not in self.actions:
            raise ValueError('unknown visual action')
        return (self._quality_rows(action_id, boxes_from_records(occluders)) if occluders
                else copy.deepcopy(self._nominal_rows[action_id]))

    def route_is_publicly_clear(self, route):
        return all(not self.geometry.blocked(a, b, margin=self.agent.radius_m, navigation=True)
                   for a, b in (list(zip(route.points, route.points[1:]))
                                or [(route.points[0], route.points[0])]))

    def fixed_sequence(self):
        if self._fixed_sequence is not None:
            return list(self._fixed_sequence)
        def factors(aid):
            return {r['patch_id']: min(1., (r['quality_proxy']-.30)/.50)
                    for r in self._nominal_rows[aid] if r['model_scope_supported']}
        factor = {aid: factors(aid) for aid in self.actions}
        area = {pid: p['area_m2'] for pid, p in self.patches.items()}
        intermediate = [aid for aid in sorted(self._old_task_action_ids())
                        if any(r['geometric_status']=='observed' and r['quality_proxy']>.30
                               for r in self._nominal_rows[aid])
                        and not any(r['geometric_status']=='observed' and r['quality_proxy']>=.80
                                    for r in self._nominal_rows[aid])]
        if len(intermediate) != 18:
            raise ValueError('approved 18 intermediate old actions changed')
        first = 'visual_action_0004'
        at = self.actions[first]['node_id']
        def score(aid, origin, previous=None):
            costs = self.nominal_action_costs(aid, origin)
            if costs is None:
                return -math.inf
            gain = math.fsum(area[pid] * (f if previous is None else max(0., f-previous.get(pid,0.)))
                             for pid, f in factor[aid].items())
            return gain / costs['total']
        second = min(intermediate, key=lambda aid: (-score(aid, at), aid))
        sequence, seen = [first, second, first], {}
        for aid in sequence:
            for pid, value in factor[aid].items():
                seen[pid] = max(seen.get(pid, 0.), value)
        at = self.actions[first]['node_id']
        while len(sequence) < 8:
            chosen = min(self.actions, key=lambda aid: (-score(aid, at, seen), aid))
            if score(chosen, at, seen) <= 0:
                break
            sequence.append(chosen)
            for pid, value in factor[chosen].items():
                seen[pid] = max(seen.get(pid,0.), value)
            at = self.actions[chosen]['node_id']
        self._fixed_sequence = tuple(sequence)
        return list(sequence)

    def _old_task_action_ids(self):
        return [a['id'] for a in self._old_task['actions']]

    def public_task_geometry(self):
        return dict(schema_version=VERSION, component_id='P2_C1', scope_ref='P2_C1:grid.v1',
            full_scope_patch_ids=sorted(self.patches), patches=copy.deepcopy(list(self.patches.values())),
            actions=copy.deepcopy([self.actions[aid] for aid in sorted(self.actions)]),
            geometry_revision=self.geometry.config.geometry_revision,
            nominal_graph=dict(start=self.start, nodes=[dict(id=n,position_m=list(p)) for n,p in sorted(self.nodes.items())],
                edges=[dict(id=eid,start=n,end=other,length_m=length)
                       for n,edges in sorted(self.adjacency.items()) for other,length,eid in edges],
                weight='physical_length_m', hidden_obstacles_used=False),
            main_script=self.fixed_sequence(), model_quality_lower_exclusive=.30,
            camera_calibration='not_provided', gsd='not_assessed',
            position_basis='ideal_registered_discrete_task_patches')


@lru_cache(maxsize=1)
def get_geometry():
    """Reuse only public immutable-by-convention geometry; outputs are copies."""
    return ModelAGeometry()
