"""Public nominal viewing opportunities, without worlds or acquisitions.

Offsets and the quality threshold are explicit development-design inputs. The
unchanged rational geometry proxy is not a detector probability or a calibration.
Candidates share the spatial platform/camera centre and point at public surface
samples. Their connections are a finite family of axis-aligned polylines to the
existing reachable graph, not a complete planner or a physical infeasibility
proof. No environment reset/step, random sampling, reports or inference occur.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import copy
from itertools import permutations
import math

from forensics.evidence.observation_conditions import geometry_quality, PROFILE
from forensics.sim.bridge_agents import AgentConfig
from forensics.sim.bridge_geometry import BridgeGeometry, Surface
from forensics.sim.bridge_motion import MotionGraph
from forensics.sim.motion_protocol import Polyline


SCHEMA_VERSION = "column_view_candidates.v1"
_AXIS_ORDERS = tuple(permutations(range(3)))
_PATCH_REQUIRED = {"id", "uv_m", "area_m2"}
_PATCH_OPTIONAL = {"region_id", "surface_id", "priority_overlap"}


def _number(value, name, *, minimum=None, positive=False, maximum=None):
    if type(value) not in (int, float):
        raise ValueError(f"{name} requires a finite number, not bool")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} is below its supported range")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} exceeds its supported range")
    return value


def _identity(value, name):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{name} requires a nonempty unpadded string")
    return value


def _sequence(value, name):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} requires a sequence")
    return value


def _vector(value, name, dimension=3):
    value = _sequence(value, name)
    if len(value) != dimension:
        raise ValueError(f"{name} must have {dimension} coordinates")
    return tuple(_number(v, name) for v in value)


def _patches(rows, surface):
    rows = _sequence(rows, "patches")
    if not rows:
        raise ValueError("the declared scope must contain at least one patch")
    normalized, ids, positions = [], set(), set()
    for row in rows:
        if (type(row) is not dict or not _PATCH_REQUIRED <= row.keys()
                or row.keys() - _PATCH_REQUIRED - _PATCH_OPTIONAL):
            raise ValueError("patch has missing or unsupported public fields")
        pid = _identity(row['id'], "patch id")
        uv = _vector(row['uv_m'], "patch uv_m", 2)
        if not 0 <= uv[0] <= surface.width or not 0 <= uv[1] <= surface.height:
            raise ValueError("patch lies outside the declared surface")
        # On a cylinder u=0 and u=width denote the same physical seam.
        position_key = ((uv[0] % surface.width, uv[1]) if surface.kind == 'cylinder' else uv)
        if pid in ids or position_key in positions:
            raise ValueError("duplicate patch id or physical sample position")
        ids.add(pid); positions.add(position_key)
        result = dict(id=pid, uv_m=list(uv), area_m2=_number(row['area_m2'], "area_m2", positive=True))
        for key in ('region_id', 'surface_id'):
            if key in row:
                result[key] = _identity(row[key], key)
        if 'surface_id' in result and result['surface_id'] != surface.surface_id:
            raise ValueError("patch ownership differs from the supplied surface")
        if 'priority_overlap' in row:
            result['priority_overlap'] = _number(row['priority_overlap'], "priority_overlap", minimum=0., maximum=1.)
        normalized.append(result)
    return sorted(normalized, key=lambda row: row['id'])


def _axis_polyline(start, goal, order):
    points = [start]
    point = list(start)
    for axis in order:
        point[axis] = goal[axis]
        item = tuple(point)
        if item != points[-1]:
            points.append(item)
    return tuple(points)


class _Connections:
    """Cache only public segment collision queries for one build invocation."""

    def __init__(self, geometry, graph, radius):
        self.geometry, self.radius = geometry, radius
        self.cache = {}
        if graph.start not in graph.nodes:
            raise ValueError("graph start is missing")
        for key, node in graph.nodes.items():
            if _identity(key, "node id") != node.node_id:
                raise ValueError("graph node identity mismatch")
            _vector(node.position, "node position")
        for edge in graph.edges.values():
            if edge.start not in graph.nodes or edge.end not in graph.nodes:
                raise ValueError("graph edge endpoint is missing")
        reachable = graph.reachable()
        self.anchors = tuple((nid, _vector(graph.nodes[nid].position, "anchor position"))
                             for nid in sorted(reachable))

    def blocked(self, first, last):
        key = tuple(sorted((first, last)))
        if key not in self.cache:
            self.cache[key] = self.geometry.blocked(first, last, margin=self.radius, navigation=True)
        return self.cache[key]

    def find(self, goal):
        attempted_anchors, attempted_paths = 0, 0
        for _, nid, start in sorted((math.dist(point, goal), nid, point) for nid, point in self.anchors):
            attempted_anchors += 1
            for order in _AXIS_ORDERS:
                attempted_paths += 1
                points = _axis_polyline(start, goal, order)
                if any(self.blocked(a, b) for a, b in zip(points, points[1:])):
                    continue
                # The zero-length case still has a platform envelope.
                if len(points) == 1 and self.blocked(start, start):
                    continue
                route = Polyline(points)
                return dict(anchor_node_id=nid, polyline_m=[list(p) for p in points],
                            length_m=route.length_m, axis_order=''.join('xyz'[a] for a in order),
                            attempted_anchor_count=attempted_anchors, attempted_axis_path_count=attempted_paths,
                            selection='first_feasible_euclidean_anchor_then_axis_order',
                            globally_shortest_assessed=False), dict(
                                attempted_anchor_count=attempted_anchors, attempted_axis_path_count=attempted_paths)
        return None, dict(attempted_anchor_count=attempted_anchors, attempted_axis_path_count=attempted_paths)


def build_column_candidates(geometry, surface, patches, graph, agent, *, offsets_m, q_min):
    """Build all proposals from public scope, preserving rejected samples.

    ``patches`` is a sequence of public dictionaries with id/uv_m/area_m2 and
    optional region_id/surface_id/priority_overlap. Unknown fields are rejected;
    no truth, risk prior, E/M/C state, or scene seed is accepted.

    Input ordering is canonicalized. Every patch/offset has a proposal record.
    A failed connection means only that all currently reachable anchors and six
    axis orders failed, not that the position is physically unreachable. The old
    graph is an input reachability certificate, not rebuilt or modified here.

    Target visibility uses the existing open-endpoint ray convention so target
    surface contact at the endpoint is not an occluder. Collision feasibility
    tests use closed endpoints and the platform radius. Neither reports the
    identity/position of the first ray hit. Offsets do not certify camera GSD.
    """
    if not isinstance(geometry, BridgeGeometry) or not isinstance(surface, Surface):
        raise ValueError("public BridgeGeometry and Surface are required")
    if not isinstance(graph, MotionGraph) or not isinstance(agent, AgentConfig):
        raise ValueError("public MotionGraph and AgentConfig are required")
    if agent.agent_id != 'spatial':
        raise ValueError("camera=platform near-column proposals require the spatial abstraction")
    try:
        owned = geometry.surface(surface.surface_id)
    except StopIteration as exc:
        raise ValueError("surface is not in the supplied geometry") from exc
    if owned != surface:
        raise ValueError("surface differs from its geometry record")
    radius = _number(agent.radius_m, "platform radius", positive=True)
    max_range = _number(agent.max_range_m, "max_range_m", positive=True)
    fov = _number(agent.fov_deg, "fov_deg", positive=True)
    if fov >= 180:
        raise ValueError("fov_deg must be below 180")
    multiplier = _number(agent.quality_multiplier, "quality_multiplier", minimum=0.)
    threshold = _number(q_min, "q_min", positive=True, maximum=1.)
    offsets = tuple(sorted(_number(value, "offset_m", positive=True)
                           for value in _sequence(offsets_m, "offsets_m")))
    if not offsets or len(set(offsets)) != len(offsets):
        raise ValueError("offsets must be nonempty and distinct")
    scope = _patches(patches, surface)
    try:
        area = math.fsum(p['area_m2'] for p in scope)
    except OverflowError as exc:
        raise ValueError("scope area must be finite") from exc
    if not math.isfinite(area):
        raise ValueError("scope area must be finite")
    search = _Connections(geometry, graph, radius)
    proposals, candidates = [], []
    for patch_index, patch in enumerate(scope):
        uv = patch['uv_m']
        target = _vector(surface.point(*uv), "target position")
        normal = _vector(surface.normal(*uv), "surface normal")
        normal_length = math.hypot(*normal)
        if normal_length == 0 or not math.isfinite(normal_length):
            raise ValueError("surface normal must have positive finite norm")
        normal = tuple(v / normal_length for v in normal)
        for offset_index, offset in enumerate(offsets):
            camera = _vector(tuple(p + offset * n for p, n in zip(target, normal)), "camera position")
            delta = tuple(p - c for p, c in zip(target, camera))
            distance = math.hypot(*delta)
            if not math.isfinite(distance) or distance <= 1e-9:
                raise ValueError("offset cannot produce a finite nonzero viewing distance")
            forward = tuple(v / distance for v in delta)
            incidence = min(1., max(-1., math.fsum(-v * n for v, n in zip(forward, normal))))
            cosine = math.fsum(v * v for v in forward)
            row = dict(id=f'column_view_{patch_index:04d}_{offset_index:02d}',
                       patch_id=patch['id'], surface_id=surface.surface_id, component_id=surface.component_id,
                       agent_id=agent.agent_id, offset_m=offset, platform_position_m=list(camera),
                       camera_position_m=list(camera), forward=list(forward), target_position_m=list(target),
                       target_distance_m=distance, target_incidence_cos=incidence,
                       target_geometric_status='not_assessed', target_quality_proxy=None,
                       status='rejected', rejection_reason=None, connection=None,
                       connection_search=dict(attempted_anchor_count=0, attempted_axis_path_count=0))
            if search.blocked(camera, camera):
                row['rejection_reason'] = 'pose_collision'
            elif distance > max_range or cosine < math.cos(math.radians(fov / 2)) or incidence <= 0:
                row.update(target_geometric_status='out_of_view', rejection_reason='out_of_view')
            elif geometry.blocked(camera, target):
                row.update(target_geometric_status='occluded', rejection_reason='target_occluded')
            else:
                quality = geometry_quality(distance_m=distance, incidence_cos=incidence,
                                           quality_scale=1., platform_multiplier=multiplier, decay_length_m=5.)
                row.update(target_geometric_status='observed', target_quality_proxy=quality)
                if quality < threshold:
                    row['rejection_reason'] = 'quality_unsupported'
                else:
                    connection, diagnostics = search.find(camera)
                    row['connection_search'] = diagnostics
                    if connection is None:
                        row['rejection_reason'] = 'no_connection_in_tested_family'
                    else:
                        row.update(status='accepted', connection=connection)
                        candidates.append(copy.deepcopy(row))
            proposals.append(row)
    accepted_patches = {row['patch_id'] for row in candidates}
    return dict(
        schema_version=SCHEMA_VERSION,
        generation_contract=dict(
            source_kind='public_geometry_development_sampling', offsets_m=list(offsets), q_min=threshold,
            quality_profile=PROFILE, quality_scale=1., decay_length_m=5., platform_multiplier=multiplier,
            quality_meaning='geometry_proxy_not_detection_probability',
            platform_radius_m=radius, camera_equals_platform=True, max_range_m=max_range, fov_deg=fov,
            connection_family='reachable_old_graph_anchors_six_axis_orders',
            connection_failure_meaning='no_connection_in_tested_family_not_physical_unreachability',
            counts_as_acquired_evidence=False, actual_qualification_assessed=False,
            completion_assessed=False, camera_calibration='not_provided', gsd='not_assessed',
            geometry_revision=getattr(geometry.config, 'geometry_revision', None)),
        scope=dict(surface_id=surface.surface_id, component_id=surface.component_id,
                   patch_count=len(scope), patch_ids=[p['id'] for p in scope], patches=copy.deepcopy(scope),
                   total_sample_area_m2=area, required_scope_preserved=True),
        proposals=proposals, candidates=candidates,
        summary=dict(proposal_count=len(proposals), accepted_candidate_count=len(candidates),
                     accepted_target_patch_count=len(accepted_patches),
                     no_accepted_target_patch_ids=[p['id'] for p in scope if p['id'] not in accepted_patches],
                     rejection_counts=dict(sorted(Counter(r['rejection_reason'] for r in proposals
                                                          if r['status'] == 'rejected').items())),
                     reachable_anchor_count=len(search.anchors)))
