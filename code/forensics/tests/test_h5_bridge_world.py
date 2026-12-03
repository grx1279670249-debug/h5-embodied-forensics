"""Whole-bridge private-channel contracts using small analytic public fixtures."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import math

import pytest

from forensics.sim.bridge_geometry import Frame, Solid, Surface
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry
from forensics.sim.h5_bridge_surface_scope import classify_surface_point
from forensics.sim.h5_bridge_world import WholeBridgeWorld, MixedWorldConfig, public_observation_contract, RNG_NAMESPACE
from forensics.sim.h5_inventory_world_v2 import MixedWorldConfig as FrozenConfig, RNG_NAMESPACE as OLD_NAMESPACE
from forensics.evaluation.h5_inventory_evaluation_v2 import _actual_instance_eligibility


def public_fixture(*, cover=False, fully_covered=False):
    """Skip candidate construction, while retaining real analytic surface scope."""
    plane = Surface('ARBITRARY:face', 'ARBITRARY', 'plane', Frame(), 1., 1., ('crack', 'spall', 'rust'))
    cylinder = Surface('ROUND:skin', 'ROUND', 'cylinder', Frame((5., 0., 0.)), math.pi, 1., ('crack',), .5)
    bearing = Surface('MEASURE:target', 'MEASURE', 'plane', Frame((10., 0., 0.)), 1., 1., ('offset',))
    surfaces = {s.surface_id: s for s in (plane, cylinder, bearing)}
    solids = [Solid('ARBITRARY', 'ARBITRARY', 'box', Frame((.5, .5, -.5)), (1., 1., 1.)),
              Solid('ROUND', 'ROUND', 'cylinder', Frame((5., 0., .5)), (.5, .5, 1.))]
    if cover or fully_covered:
        solids.append(Solid('COVER', 'COVER', 'box', Frame((.5 if fully_covered else .25, .5, 0.)),
                            (2. if fully_covered else .5, 2., 1.)))
    g = object.__new__(WholeBridgeGeometry)
    g.geometry = SimpleNamespace(solids=tuple(solids), surface=surfaces.__getitem__)
    g.tasks = {}
    for surface in (plane, cylinder):
        tid = 'custom_inventory_' + surface.component_id
        g.tasks[tid] = dict(task_id=tid, task_kind='inventory', component_id=surface.component_id,
            surface_id=surface.surface_id, quality_min_inclusive=.75,
            qualification_basis='continuous_instance_centre', registered_support_required=False,
            patches={'left': {'uv_m': [.25, .5]}, 'right': {'uv_m': [.75, .5]}},
            supported_patch_ids=[], action_ids=[])
    g.tasks['custom_bearing'] = dict(task_id='custom_bearing', task_kind='bearing', component_id='MEASURE',
        surface_id=bearing.surface_id, reference_id='NONSYNTACTIC_REFERENCE', property_contracts={})
    g.actions = {}
    return g


def instance(u=.75, v=.5, identity='fixture'):
    return dict(truth_id=identity, category='crack', uv_m=[u, v], attributes={'length_m': .2, 'width_m': .001})


def config(**kwargs):
    return MixedWorldConfig(inventory_quality_min=.75, **kwargs)


def test_old_config_identity_values_and_new_rng_namespace():
    assert MixedWorldConfig is FrozenConfig
    assert asdict(config()) == asdict(FrozenConfig(inventory_quality_min=.75))
    assert RNG_NAMESPACE != OLD_NAMESPACE
    contract = public_observation_contract(config())
    scope = contract['inventory_truth_scope']
    assert scope['truth_domain'] == 'public_external_centres'
    assert scope['count_model_area_scaled'] is False
    assert scope['nonexternal_fixtures_allowed'] is False
    assert scope['tolerance_m'] == 1e-6
    assert contract['source_id'] == 'visual_0'
    assert 'synthetic local UV' in contract['noise_contract']['inventory_position']['shared_bias_scope']


def test_registry_owns_ids_and_reference_and_natural_centres_are_external():
    g = public_fixture(cover=True)
    world = WholeBridgeWorld(g, 2026110701, config=config(inventory_nonempty_probability=1.))
    private = world.private_snapshot()
    assert set(private['inventory']) == {'ARBITRARY', 'ROUND'}
    assert set(private['bearings']) == {'MEASURE'}
    assert private['bearings']['MEASURE']['reference_id'] == 'NONSYNTACTIC_REFERENCE'
    assert private['inventory_truth_scope'] == world.public_observation_contract()['inventory_truth_scope']
    for entry in private['inventory'].values():
        assert entry['instances']
        assert entry['generation']['catalogue_support_used'] is False
        for row in entry['instances']:
            assert classify_surface_point(g.geometry, row['surface_id'], row['uv_m'])['classification'] == 'external'
    g.tasks['custom_inventory_ARBITRARY']['supported_patch_ids'] = ['invented_support']
    unchanged = WholeBridgeWorld(g, 2026110701, config=config(inventory_nonempty_probability=1.)).private_snapshot()
    assert unchanged == private


def test_no_external_witness_or_failed_rejection_never_returns_empty_world(monkeypatch):
    with pytest.raises(ValueError, match='no empty world'):
        WholeBridgeWorld(public_fixture(fully_covered=True), 1, config=config(inventory_nonempty_probability=0.))
    original = WholeBridgeWorld._rng
    def force_covered(self, *parts):
        if parts[0] == 'inventory_truth_position' and parts[1] == 'ARBITRARY':
            return SimpleNamespace(random=lambda: .25)
        return original(self, *parts)
    monkeypatch.setattr(WholeBridgeWorld, '_rng', force_covered)
    with pytest.raises(ValueError, match='declared count is not reduced'):
        WholeBridgeWorld(public_fixture(cover=True), 1, config=config(inventory_nonempty_probability=1.))


def test_nonexternal_fixture_is_rejected_and_multisurface_component_is_explicitly_rejected():
    g = public_fixture(cover=True)
    with pytest.raises(ValueError, match='must be public external'):
        WholeBridgeWorld(g, 1, config=config(), inventory_overrides={'ARBITRARY': [instance(.25)]})
    g.tasks['another_inventory'] = deepcopy(g.tasks['custom_inventory_ARBITRARY'])
    g.tasks['another_inventory']['task_id'] = 'another_inventory'
    with pytest.raises(ValueError, match='multi-surface storage'):
        WholeBridgeWorld(g, 1, config=config())


@pytest.mark.parametrize('cid,u,expected', [('ARBITRARY', .99, 1.), ('ROUND', math.pi-.01, .02)])
def test_position_channel_clamps_planes_wraps_cylinders_and_preserves_private_audits(cid, u, expected):
    g = public_fixture()
    world = WholeBridgeWorld(g, 1, config=config(),
        inventory_overrides={c: [instance(u, .99)] if c == cid else [] for c in ('ARBITRARY', 'ROUND')},
        fixed_bias_overrides={'inventory_position': [.03, .03]})
    task = g.tasks['custom_inventory_' + cid]
    raw = world.private_snapshot()['inventory'][cid]['instances'][0]
    report, audit = world._reported_instance(raw, 'crack', 'fixture', task, 1, {},
                                             {'position': {'fixture': [0., 0.]}})
    assert report['uv_m'] == pytest.approx([expected, 1.])
    assert audit['unprojected_uv_m'] == pytest.approx([u+.03, 1.02])
    assert audit['position_fixed_bias_m'] == [.03, .03]
    assert audit['truth_id'] == 'fixture'
    assert 'truth_id' not in report and 'fixed_bias' not in report


def test_continuous_report_without_registered_support_keeps_v2_evaluator_audit():
    g = public_fixture()
    task = g.tasks['custom_inventory_ARBITRARY']
    g.actions['observe'] = dict(action_id='observe', task_id=task['task_id'], task_kind='inventory', component_id='ARBITRARY')
    g.coverage_rows = lambda *args: []
    g.inventory_point_quality = lambda *args: ('observed', .9)
    world = WholeBridgeWorld(g, 1, config=config(), inventory_overrides={'ARBITRARY': [instance()], 'ROUND': []})
    body = world.observe('observe', 'capture', slot_index=1,
        uniform_overrides={'detection': {'fixture': 0.}, 'classification': {'fixture': 0.}, 'false_positive': 0.})
    private = world.private_snapshot()
    assert len(body['detections']) == 1 and body['coverage'] == []
    audit = private['observation_audits'][0]
    assert audit['false_instance_generated'] is False
    _actual_instance_eligibility(body, audit, task, {'mixed_world': private, 'inventory': private['inventory']})
    assert world.observe('observe', 'capture', slot_index=1,
        uniform_overrides={'detection': {'fixture': 0.}, 'classification': {'fixture': 0.}, 'false_positive': 0.}) == body
    assert len(world.private_snapshot()['observation_audits']) == 1
