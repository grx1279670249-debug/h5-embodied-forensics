"""Public whole-bridge geometry tests; no worlds, observations or inference."""
from collections import Counter
from copy import deepcopy
import math

import numpy as np
import pytest

from forensics.inference.h5_component_core import ComponentBinding
from forensics.sim.bridge_geometry import Frame, Surface
from forensics.sim.h5_bridge_geometry import (
    BEARING_IDS, COLUMN_IDS, INVENTORY_IDS, RAIL_IDS,
    WholeBridgeGeometry, WholeBridgeGeometryConfig, inventory_grid,
)
from forensics.sim.h5_model_a_geometry import AxisAlignedBox
from forensics.state.h5_inventory_state_v2 import MixedEvidenceState


@pytest.fixture(scope='module')
def geometry():
    value = WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))
    yield value
    value.clear_route_cache()


def test_public_grid_plane_boundaries_and_area_do_not_wrap():
    surface = Surface('RAIL_X:inner', 'RAIL_X', 'plane', Frame((0., 0., 0.)),
                      2.1, 1.1, ('crack', 'spall', 'rust'))
    rows, metadata = inventory_grid(surface)
    assert len(rows) == 11 * 6
    assert metadata['periodic_u'] is False
    assert metadata['periodic_v'] is False
    assert math.fsum(p['area_m2'] for p in rows) == pytest.approx(2.31)
    assert all(0 < p['uv_m'][0] < 2.1 and 0 < p['uv_m'][1] < 1.1 for p in rows)
    assert max(metadata['actual_pitch_uv_m']) <= .2
    with pytest.raises(ValueError, match='positive finite'):
        inventory_grid(surface, float('nan'))


def test_configuration_is_bounded_before_geometry_construction():
    assert WholeBridgeGeometryConfig().column_inventory_extra_limit == 0
    for kwargs in ({'max_inventory_actions_per_component': 801}, {'column_inventory_extra_limit': -1},
                   {'column_inventory_extra_limit': 129},
                   {'route_cache_starts': 5}, {'motion_max_step_m': float('inf')},
                   {'inventory_grid_step_m': .4}):
        with pytest.raises(ValueError):
            WholeBridgeGeometryConfig(**kwargs)


def test_external_supplement_has_bounded_public_proposals_and_keeps_severe_actions(geometry):
    g = geometry
    for cid in COLUMN_IDS:
        severe, inventory = g.tasks['severe:' + cid], g.tasks['inventory:' + cid]
        diagnostic = g.candidate_diagnostics[cid]['public_external_supplement']
        assert len(severe['action_ids']) == 360
        assert len(diagnostic['accepted_action_ids']) <= 128
        assert len(inventory['action_ids']) == 360 + len(diagnostic['accepted_action_ids']) <= 800
        assert set(diagnostic['accepted_action_ids']) <= set(inventory['action_ids'])
        assert not set(diagnostic['accepted_action_ids']) & set(severe['action_ids'])
        before = diagnostic['initial_external_opportunities']
        after = diagnostic['final_external_opportunities']
        assert before['external_samples'] == after['external_samples'] == 630
        assert after['zero_opportunity_count'] <= before['zero_opportunity_count']
        assert after['below_three_pose_count'] <= before['below_three_pose_count']
        proposals = diagnostic['proposals']
        counts = Counter(p['target_public_point_id'] for p in proposals)
        assert all(n <= 9 for n in counts.values())
        assert all(p['source_kind'] == 'public_geometry_only' and p['target_public_classification'] == 'external'
                   for p in proposals)
        assert {p['family'] for p in proposals} <= {'normal', 'positive_world_z_pitch', 'negative_world_z_pitch'}
        assert all(p['camera_world_z_shift_m'] in (0., .3, -.3) for p in proposals)
        assert {p['action_id'] for p in proposals if p['status'] == 'accepted'} == set(diagnostic['accepted_action_ids'])
        assert diagnostic['full_grid_scope_preserved'] and not diagnostic['nonexternal_points_removed']
        assert len(inventory['full_scope_patch_ids']) == 665


def test_registered_objects_and_typed_obligations_are_complete(geometry):
    g = geometry
    assert len(g.tasks) == 34
    assert Counter(t['task_kind'] for t in g.tasks.values()) == {'severe': 6, 'inventory': 8, 'bearing': 20}
    assert set(g.components) == set(COLUMN_IDS)
    assert {t['component_id'] for t in g.tasks.values()} == set(COLUMN_IDS + RAIL_IDS + BEARING_IDS)
    assert g.agent.agent_id == 'spatial'
    assert all(a['agent_id'] == 'spatial' for a in g.actions.values())
    assert len({t['reference_id'] for t in g.tasks.values() if t['task_kind'] == 'bearing'}) == 20
    assert all(not t['component_id'].endswith('_PED') for t in g.tasks.values())
    assert not any(t['component_id'] in ('DECK', 'GROUND', 'G1', 'P2_TIE2') for t in g.tasks.values())
    assert all(not t['engineering_completion_enabled'] and t['damage_grade'] is None
               and t['safety_assessment'] is None for t in g.tasks.values())


def test_all_six_severe_entries_bind_to_the_frozen_kernel_without_inference(geometry):
    g = geometry
    for cid in COLUMN_IDS:
        binding = ComponentBinding(g.components[cid])
        severe = g.tasks['severe:' + cid]
        inventory = g.tasks['inventory:' + cid]
        assert len(binding.global_patch_ids) == len(severe['full_scope_patch_ids']) == 144
        assert len(inventory['full_scope_patch_ids']) == 665
        assert set(severe['full_scope_patch_ids']).isdisjoint(inventory['full_scope_patch_ids'])
        assert severe['scope_ref'] == cid + ':grid.v1'
        assert severe['quality_min_inclusive'] == .8
        assert inventory['quality_min_inclusive'] == .75
        assert inventory['qualification_basis'] == 'continuous_instance_centre'
        assert inventory['registered_support_required'] is False
        assert set(binding.global_patch_ids) == set(severe['patches'])
        assert set(severe['supported_patch_ids']) | set(severe['unsupported_patch_ids']) == set(severe['full_scope_patch_ids'])
        assert set(severe['supported_patch_ids']).isdisjoint(severe['unsupported_patch_ids'])


def test_unique_physical_area_and_typed_consumer_accept_both_grid_topologies(geometry):
    g = geometry
    for cid in INVENTORY_IDS:
        task = g.tasks['inventory:' + cid]
        surface = g.geometry.surface(task['surface_id'])
        assert math.fsum(p['area_m2'] for p in task['patches'].values()) == pytest.approx(surface.width * surface.height)
        assert task['surface']['periodic_u'] is (cid in COLUMN_IDS)
        assert len(task['action_ids']) <= 800
    typed = MixedEvidenceState(g.tasks, surfaces=g.surfaces, patches=g.patches)
    snapshot = typed.snapshot()
    assert len(snapshot['tasks']) == 28
    assert set(snapshot['tasks']) == {tid for tid, t in g.tasks.items() if t['task_kind'] != 'severe'}
    catalog = g.public_catalog()
    surfaces = {t['surface_id'] for t in g.tasks.values()}
    expected = math.fsum(g.surfaces[s]['width_m'] * g.surfaces[s]['height_m'] for s in surfaces)
    assert catalog['physical_scope_area_m2'] == pytest.approx(expected)
    assert catalog['physical_scope_area_m2'] < math.fsum(t['physical_area_m2'] for t in g.tasks.values())


def test_global_routes_pay_physical_distances_and_cache_predecessors(geometry):
    g = geometry
    current = g.start
    for cid in ('P1_C1', 'P3_C2', 'RAIL_L', 'RAIL_R', 'P2_C1'):
        ids = g.tasks['inventory:' + cid]['action_ids']
        assert ids, cid
        aid = ids[0]
        route = g.route(current, aid)
        assert route is not None and g.route_is_publicly_clear(route)
        path = g.route_nodes(current, aid)
        assert path[0] == current and path[-1] == g.actions[aid]['node_id']
        assert route.length_m >= math.dist(g.nodes[current], g.nodes[path[-1]]) - 1e-9
        cost = g.nominal_action_costs(aid, current)
        assert cost['distance_m'] == pytest.approx(route.length_m)
        assert cost['movement'] == pytest.approx(route.length_m)
        assert cost['total'] == pytest.approx(route.length_m + 3.2)
        distances, predecessors = g._trees[current]
        assert predecessors[current] is None
        assert all(value is None or isinstance(value, str) for value in predecessors.values())
        assert len(distances) == len(predecessors)
        assert len(g._trees) <= g.config.route_cache_starts
        current = path[-1]
    assert not g.diagnostics()['unreachable_action_ids']


def test_quality_array_cache_agrees_with_scalar_kernel_and_does_not_store_dense_dicts(geometry):
    g = geometry
    assert not hasattr(g, '_nominal_rows')
    for tid in ('severe:P1_C1', 'inventory:P3_C2', 'inventory:RAIL_R', 'bearing:P2_B_G1'):
        task = g.tasks[tid]
        assert task['action_ids']
        aid = task['action_ids'][len(task['action_ids']) // 2]
        statuses, qualities = g._quality_arrays[aid]
        assert statuses.dtype == np.uint8 and qualities.dtype == np.float64
        assert not statuses.flags.writeable and not qualities.flags.writeable
        rows = g.quality_rows(aid)
        action = g.actions[aid]
        surface = g.geometry.surface(action['surface_id'])
        for index in sorted(set(np.linspace(0, len(rows) - 1, 7, dtype=int).tolist()) |
                            set(np.flatnonzero(statuses == 2)[:4].tolist())):
            row = rows[index]
            patch = task['patches'][row['patch_id']]
            status, quality = g._public_quality.point_quality(tuple(action['camera_position_m']), tuple(action['forward']),
                                                             surface, *patch['uv_m'], g.agent)
            assert row['geometric_status'] == status
            if quality is None:
                assert row['quality_proxy'] is None
            else:
                assert row['quality_proxy'] == pytest.approx(quality, abs=1e-12, rel=0.)
            assert row['model_scope_supported'] == (quality is not None and quality >= task['quality_min_inclusive'])
        assert {r['patch_id'] for r in rows if r['model_scope_supported']} == set(action['qualified_patch_ids'])
        rows[0]['assessment'] = 'mutated_outside'
        assert g.quality_rows(aid)[0]['assessment'] != 'mutated_outside'


def test_twenty_bearings_keep_references_and_zero_opportunity_obligations(geometry):
    g = geometry
    for cid in BEARING_IDS:
        task = g.tasks['bearing:' + cid]
        assert len(task['full_scope_patch_ids']) == 9
        assert task['reference_id'] == cid + '_PED:front'
        assert task['quality_min_inclusive'] == .6
        assert len(task['action_ids']) <= 18
        assert len(g.bearing_candidate_diagnostics[cid]['proposals']) == 18
        assert set(task['supported_patch_ids']) | set(task['unsupported_patch_ids']) == set(task['full_scope_patch_ids'])
        for aid in task['action_ids']:
            visibility = g.bearing_reference_visibility(aid)
            assert visibility['measurement_qualified']
            assert visibility['target_quality'] >= .6 and visibility['reference_quality'] >= .6
            assert g.actions[aid]['phase_costs'] == dict(request_checks=.5, preparation=.3, acquisition=4., processing=.8)
    aid = g.tasks['bearing:P2_B_G1']['action_ids'][0]
    reference = g.bearing_reference_visibility(aid)['reference_marker_world_m']
    box = AxisAlignedBox(tuple(x - .003 for x in reference), tuple(x + .003 for x in reference))
    visibility = g.bearing_reference_visibility(aid, (box,))
    assert visibility['target_qualified'] and not visibility['reference_qualified']
    assert visibility['measurement_qualified'] is False


def test_inventory_rail_endpoint_is_bounded_and_cylinder_seam_is_periodic(geometry):
    g = geometry
    rail = g.tasks['inventory:RAIL_L']
    cylinder = g.tasks['inventory:P2_C1']
    g.inventory_point_quality(rail['action_ids'][0], [rail['surface']['width_m'], .5])
    with pytest.raises(ValueError, match='u outside'):
        g.inventory_point_quality(rail['action_ids'][0], [rail['surface']['width_m'] + .001, .5])
    with pytest.raises(ValueError, match='u outside'):
        g.inventory_point_quality(cylinder['action_ids'][0], [cylinder['surface']['width_m'], .5])


def test_public_catalog_is_detached_and_has_one_source_without_grade_or_truth(geometry):
    g = geometry
    original = g.public_catalog()
    changed = deepcopy(original)
    changed['tasks']['inventory:P1_C1']['unsupported_patch_ids'].clear()
    changed['nominal_graph']['nodes'][0]['position_m'][0] += 100.
    assert g.public_catalog() == original
    assert original['nominal_graph']['one_start'] is True
    assert original['source_id'] == 'visual_0' and original['source_changes_on_task_switch'] is False
    assert original['damage_grade'] is None and original['safety_assessment'] is None
    assert Counter(r['role'] for r in original['component_roles'].values())['inspection_target'] == 28
    assert Counter(r['role'] for r in original['component_roles'].values())['measurement_reference_only'] == 20
    assert original['component_roles']['P2_TIE2']['role'] == 'context_geometry_only'
    assert original['component_roles']['P2_TIE2']['excluded_from_diagnostic_completion'] is True
    forbidden = {'global_world_seed', 'truth_id', 'instances', 'fixed_bias', 'actual_damage', 'true_count'}
    def visit(value):
        if isinstance(value, dict):
            assert not set(value) & forbidden
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
    visit(original)
