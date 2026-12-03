"""Candidate design tests: public geometry only, no reset or acquisitions."""
import ast
import copy
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from forensics.sim.bridge_agents import AgentConfig, platforms
from forensics.sim.bridge_geometry import BridgeConfig, BridgeGeometry, Frame, IDENTITY, Solid, Surface
from forensics.sim.bridge_motion import Edge, MotionGraph, Node, build_graph, edge_id
from forensics.sim.bridge_reference import DrawingBridgeConfig, build_drawing_bridge
from forensics.sim.bridge_observation import ObservationConfig, ObservationModel
from forensics.sim.bridge_tasks import build_task
from forensics.sim.column_view_candidates import build_column_candidates


def graph_for(points, links=()):
    nodes = {name: Node(name, tuple(point), 'air') for name, point in points.items()}
    edges = {}
    for a, b in links:
        for first, last in ((a, b), (b, a)):
            length = math.dist(nodes[first].position, nodes[last].position)
            eid = edge_id(first, last)
            edges[eid] = Edge(eid, first, last, length, length)
    return MotionGraph(nodes, edges, next(iter(nodes)))


def simple_inputs(*, extra_solids=(), graph=None):
    # Surface faces +z, with physical material strictly below its target plane.
    surface = Surface('column:surface', 'column', 'plane', Frame((.3, -1., 0.), IDENTITY),
                      2., 2., ('crack',))
    solid = Solid('column:body', 'column', 'box', Frame((1.3, 0., -.5), IDENTITY), (2., 2., 1.))
    geometry = BridgeGeometry(BridgeConfig(), (solid, *extra_solids), (surface,), ())
    graph = graph or graph_for({'anchor': (3., 0., 1.)})
    agent = AgentConfig('spatial', radius_m=.25, quality_multiplier=.9)
    patches = [dict(id='patch0', uv_m=[1., 1.], area_m2=1.)]
    return geometry, surface, patches, graph, agent


def build(inputs, **overrides):
    return build_column_candidates(*inputs, **dict(offsets_m=(1.,), q_min=.8, **overrides))


def test_target_self_surface_endpoint_is_visible_and_zero_length_connection_is_valid():
    inputs = simple_inputs(graph=graph_for({'anchor': (1.3, 0., 1.)}))
    result = build(inputs)
    candidate = result['candidates'][0]
    assert candidate['target_geometric_status'] == 'observed'
    assert candidate['target_quality_proxy'] == pytest.approx(.9 / 1.04)
    assert candidate['connection']['length_m'] == 0
    assert candidate['connection']['polyline_m'] == [[1.3, 0., 1.]]
    assert not result['generation_contract']['counts_as_acquired_evidence']


def test_nearest_blocked_anchor_falls_back_to_another_reachable_anchor():
    wall = Solid('wall', 'wall', 'box', Frame((.9, 0., 1.), IDENTITY), (.2, 1., 2.))
    graph = graph_for({'nearest': (0., 0., 1.), 'up0': (0., 2., 1.),
                       'up1': (3., 2., 1.), 'other': (3., 0., 1.)},
                      [('nearest', 'up0'), ('up0', 'up1'), ('up1', 'other')])
    inputs = simple_inputs(extra_solids=(wall,), graph=graph)
    candidate = build(inputs)['candidates'][0]
    assert candidate['connection']['anchor_node_id'] == 'other'
    assert candidate['connection_search']['attempted_anchor_count'] == 2
    assert candidate['connection_search']['attempted_axis_path_count'] == 7
    assert candidate['connection']['length_m'] == pytest.approx(1.7)
    assert not candidate['connection']['globally_shortest_assessed']


def test_connection_crossing_obstacle_is_rejected_without_erasing_scope():
    wall = Solid('wall', 'wall', 'box', Frame((.9, 0., 1.), IDENTITY), (.2, 1., 2.))
    inputs = simple_inputs(extra_solids=(wall,), graph=graph_for({'only': (0., 0., 1.)}))
    result = build(inputs)
    assert not result['candidates']
    row = result['proposals'][0]
    assert row['target_geometric_status'] == 'observed'
    assert row['rejection_reason'] == 'no_connection_in_tested_family'
    assert row['connection_search']['attempted_axis_path_count'] == 6
    assert result['scope']['patch_ids'] == ['patch0']
    assert result['scope']['total_sample_area_m2'] == 1.
    assert result['summary']['no_accepted_target_patch_ids'] == ['patch0']


def test_a_later_axis_order_can_avoid_a_midsegment_obstacle():
    obstacle = Solid('block', 'block', 'box', Frame((1.3, 1., 1.), IDENTITY), (.2, .2, .2))
    inputs = simple_inputs(extra_solids=(obstacle,), graph=graph_for({'a': (3., 2., 1.)}))
    row = build(inputs)['candidates'][0]
    assert row['connection']['axis_order'] == 'yxz'
    assert row['connection']['polyline_m'] == [[3., 2., 1.], [3., 0., 1.], [1.3, 0., 1.]]
    assert row['connection']['length_m'] == pytest.approx(3.7)


def test_pose_ray_range_and_quality_failures_remain_distinct():
    ray_block = Solid('screen', 'screen', 'box', Frame((1.3, 0., .5), IDENTITY), (.2, .2, .1))
    assert build(simple_inputs(extra_solids=(ray_block,)))['proposals'][0]['rejection_reason'] == 'target_occluded'
    pose_block = Solid('at_camera', 'at_camera', 'box', Frame((1.3, 0., 1.), IDENTITY), (.2, .2, .2))
    assert build(simple_inputs(extra_solids=(pose_block,)))['proposals'][0]['rejection_reason'] == 'pose_collision'
    inputs = list(simple_inputs()); inputs[-1] = replace(inputs[-1], max_range_m=.9)
    assert build(inputs)['proposals'][0]['rejection_reason'] == 'out_of_view'
    assert build_column_candidates(*simple_inputs(), offsets_m=(3.,), q_min=.8)['proposals'][0]['rejection_reason'] == 'quality_unsupported'


def test_target_geometry_matches_existing_observation_quality_without_sensor_construction():
    inputs = simple_inputs()
    geometry, surface, patches, _, agent = inputs
    quality_context = SimpleNamespace(geometry=geometry, config=ObservationConfig(), occluders=())
    result = build_column_candidates(*inputs, offsets_m=(.5, 1., 1.5, 3.), q_min=.8)
    for row in result['proposals']:
        status, quality = ObservationModel.point_quality(
            quality_context, tuple(row['camera_position_m']), tuple(row['forward']),
            surface, *patches[0]['uv_m'], agent)
        assert row['target_geometric_status'] == status
        assert row['target_quality_proxy'] == pytest.approx(quality, abs=1e-14)


def test_disconnected_anchor_is_not_used():
    wall = Solid('wall', 'wall', 'box', Frame((.9, 0., 1.), IDENTITY), (.2, 1., 2.))
    graph = graph_for({'start': (0., 0., 1.), 'disconnected': (1.3, 0., 1.)})
    result = build(simple_inputs(extra_solids=(wall,), graph=graph))
    assert result['summary']['reachable_anchor_count'] == 1
    assert result['proposals'][0]['rejection_reason'] == 'no_connection_in_tested_family'


def test_deterministic_canonical_input_order_and_no_input_mutation():
    inputs = list(simple_inputs())
    inputs[2].append(dict(id='patch1', uv_m=[1.5, 1.], area_m2=2.))
    original = copy.deepcopy(inputs)
    first = build_column_candidates(*inputs, offsets_m=(1.5, .5, 1.), q_min=.8)
    inputs[2] = list(reversed(inputs[2]))
    second = build_column_candidates(*inputs, offsets_m=(.5, 1., 1.5), q_min=.8)
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(second, sort_keys=True, allow_nan=False)
    inputs[2] = list(reversed(inputs[2]))
    assert inputs == original
    assert first['summary']['proposal_count'] == 6
    first['candidates'][0]['camera_position_m'][0] = 999
    assert first['proposals'][0]['camera_position_m'][0] != 999


@pytest.mark.parametrize('field,value', [('truth_id', 'private'), ('buckled', True), ('E', True),
                                       ('M', False), ('C', False), ('seed', 2), ('prior', .8)])
def test_private_or_unrecognized_patch_fields_are_rejected(field, value):
    inputs = list(simple_inputs()); inputs[2][0][field] = value
    with pytest.raises(ValueError, match='unsupported'):
        build(inputs)


@pytest.mark.parametrize('offsets', [(), (.5, .5), (True,), (0.,), (-1.,), (math.nan,), (math.inf,), '1'])
def test_invalid_offsets_are_rejected(offsets):
    with pytest.raises(ValueError):
        build_column_candidates(*simple_inputs(), offsets_m=offsets, q_min=.8)


@pytest.mark.parametrize('quality', [True, 0, -1, 1.1, math.nan, math.inf, '.8'])
def test_invalid_quality_thresholds_are_rejected(quality):
    with pytest.raises(ValueError):
        build_column_candidates(*simple_inputs(), offsets_m=(1.,), q_min=quality)


@pytest.mark.parametrize('mutation', ['duplicate_id', 'duplicate_uv', 'outside', 'bool_uv', 'negative_area',
                                     'wrong_surface', 'missing_area', 'bad_graph_start', 'ground_agent'])
def test_invalid_public_inputs_are_rejected(mutation):
    inputs = list(simple_inputs())
    if mutation == 'duplicate_id':
        inputs[2].append(dict(id='patch0', uv_m=[.5, .5], area_m2=1.))
    elif mutation == 'duplicate_uv':
        inputs[2].append(dict(id='different', uv_m=[1., 1.], area_m2=1.))
    elif mutation == 'outside': inputs[2][0]['uv_m'] = [3., 1.]
    elif mutation == 'bool_uv': inputs[2][0]['uv_m'] = [True, 1.]
    elif mutation == 'negative_area': inputs[2][0]['area_m2'] = -1.
    elif mutation == 'wrong_surface': inputs[2][0]['surface_id'] = 'other'
    elif mutation == 'missing_area': del inputs[2][0]['area_m2']
    elif mutation == 'bad_graph_start': inputs[3].start = 'missing'
    elif mutation == 'ground_agent': inputs[-1] = AgentConfig('ground')
    with pytest.raises(ValueError):
        build(inputs)


def test_source_has_no_world_environment_or_inference_dependency():
    path = Path(__file__).parents[1] / 'sim/column_view_candidates.py'
    tree = ast.parse(path.read_text())
    imports = [node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any('world' in name or 'inference' in name or name.endswith('_env') for name in imports)
    forbidden_calls = {'reset', 'step', 'infer', 'capture', 'generate_world'}
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr in forbidden_calls for node in ast.walk(tree))


def test_current_p2_c1_geometry_integrates_all_public_patches_without_world():
    geometry = build_drawing_bridge(DrawingBridgeConfig())
    agent = platforms(('spatial',))[0]
    graph = build_graph(geometry, agent, geometry.config.axes_x[2], scope='p2_c1')
    task = build_task(geometry, (agent,), {'spatial': graph}, scope='p2_c1')
    patches = [dict(id=p['id'], uv_m=p['uv_m'], area_m2=p['area_m2'], region_id=r['id'])
               for r in task['regions'] for p in r['samples']]
    result = build_column_candidates(geometry, geometry.surface('P2_C1:shell'), patches, graph, agent,
                                     offsets_m=(.5, 1., 1.5), q_min=.8)
    assert result['scope']['patch_count'] == 144
    assert result['scope']['total_sample_area_m2'] == pytest.approx(2 * math.pi * .6 * 7.)
    assert len(result['proposals']) == 432
    assert result['candidates']
    assert len(result['candidates']) + sum(result['summary']['rejection_counts'].values()) == 432
    for row in result['candidates']:
        assert row['target_quality_proxy'] >= .8
        assert row['connection']['anchor_node_id'] in graph.reachable()
        points = row['connection']['polyline_m']
        assert points[-1] == row['platform_position_m'] == row['camera_position_m']
        for first, last in zip(points, points[1:]):
            assert sum(a != b for a, b in zip(first, last)) == 1
            assert not geometry.blocked(tuple(first), tuple(last), margin=.25, navigation=True)
    assert result['generation_contract']['geometry_revision'] == 'mid_tie_column7_2026_10_14'
