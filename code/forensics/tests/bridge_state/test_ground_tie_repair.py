"""Independent checks of the approved synthetic ground/tie repair.

These expected elevations are the 2026-10-14 protocol values, not quantities
recomputed from the configuration under test. They do not validate real ground
levels, reinforcement details, damage mechanisms or structural capacity.
"""
import json
import math
from dataclasses import asdict

import pytest

from forensics.sim.bridge_reference import (
    DrawingBridgeConfig, GEOMETRY_REVISION, LEGACY_GEOMETRY_REVISION,
    build_drawing_bridge, reference_parameters,
)


def z_bounds(solid):
    return (solid.frame.origin[2]-solid.size[2]/2,
            solid.frame.origin[2]+solid.size[2]/2)


@pytest.fixture(scope='module')
def repaired():
    return build_drawing_bridge(DrawingBridgeConfig(geometry_revision=GEOMETRY_REVISION))


def test_repaired_column_pile_tie_elevations(repaired):
    solids={s.solid_id:s for s in repaired.solids}
    assert repaired.config.geometry_revision==GEOMETRY_REVISION
    assert z_bounds(solids['GROUND'])==pytest.approx((-.30,0.))
    for support in ('P1','P2','P3'):
        assert z_bounds(solids[support+'_TIE1'])==pytest.approx((-.40,.80))
        assert z_bounds(solids[support+'_TIE2'])==pytest.approx((2.90,4.10))
        for column in ('C1','C2'):
            cid=f'{support}_{column}'
            assert z_bounds(solids[cid])==pytest.approx((.80,4.95))
            assert solids[cid].size==pytest.approx((.60,.60,4.15))
            assert z_bounds(solids[cid+'_PILE'])==pytest.approx((-7.20,.80))
            assert solids[cid+'_PILE'].size==pytest.approx((.70,.70,8.))
            assert solids[cid].frame.origin[:2]==solids[cid+'_PILE'].frame.origin[:2]


def test_partial_burial_is_real_occlusion_and_navigation_geometry(repaired):
    solids={s.solid_id:s for s in repaired.solids}
    lower=solids['P2_TIE1']
    assert lower.intersects((40.,0.,-.35),(40.,0.,-.35),open_ends=False)
    assert lower.intersects((40.,0.,.75),(40.,0.,.75),open_ends=False)
    assert not lower.intersects((40.,0.,.85),(40.,0.,.85),open_ends=False)
    # Away from the bridge members, only the declared ground can block these.
    assert repaired.blocked((40.,10.,.1),(40.,10.,-.4))
    assert repaired.blocked((40.,10.,.1),(40.,10.,.1),margin=.2,navigation=True)
    assert not repaired.blocked((40.,10.,.4),(40.,10.,.4),margin=.2,navigation=True)


def test_column_surface_is_full_height_with_periodic_metric_coordinates(repaired):
    surface=repaired.surface('P2_C1:shell')
    assert surface.frame.origin==pytest.approx((40.,-3.55,.80))
    assert surface.width==pytest.approx(1.2*math.pi)
    assert surface.height==pytest.approx(4.15)
    assert surface.point(0.,0.)==pytest.approx((40.60,-3.55,.80))
    assert surface.point(surface.width/4,4.15)==pytest.approx((40.,-2.95,4.95))
    assert surface.point(surface.width,2.)==pytest.approx(surface.point(0.,2.))
    assert surface.distance_uv((.01,1.),(surface.width-.01,1.))==pytest.approx(.02)
    assert surface.uv(surface.point(.8,3.))==pytest.approx((.8,3.))


def test_explicit_legacy_reproduces_october_second_elevations():
    cfg=DrawingBridgeConfig(geometry_revision=LEGACY_GEOMETRY_REVISION)
    geometry=build_drawing_bridge(cfg);solids={s.solid_id:s for s in geometry.solids}
    assert cfg.column_bottom_m==pytest.approx(.20)
    assert cfg.tie_beam_levels_m==pytest.approx((.80,2.80))
    assert z_bounds(solids['GROUND'])==pytest.approx((-.30,0.))
    assert z_bounds(solids['P2_C1'])==pytest.approx((.20,4.95))
    assert z_bounds(solids['P2_C1_PILE'])==pytest.approx((-7.80,.20))
    assert z_bounds(solids['P2_TIE1'])==pytest.approx((.20,1.40))
    assert z_bounds(solids['P2_TIE2'])==pytest.approx((2.20,3.40))
    assert geometry.surface('P2_C1:shell').height==pytest.approx(4.75)


@pytest.mark.parametrize('revision',[GEOMETRY_REVISION,LEGACY_GEOMETRY_REVISION])
def test_explicit_revision_and_resolved_fields_survive_json_roundtrip(revision):
    cfg=DrawingBridgeConfig(geometry_revision=revision)
    replayed=DrawingBridgeConfig(**json.loads(json.dumps(asdict(cfg))))
    assert replayed==cfg
    anchors=reference_parameters(cfg)['vertical_anchors']
    assert anchors['basis']=='declared_synthetic_geometry_not_surveyed_or_calibrated'
    assert anchors['interface_rule']==('lower_tie_top' if revision==GEOMETRY_REVISION
                                       else 'legacy_explicit_column_bottom')


def test_negative_absolute_elevations_preserve_geometry():
    # Translating the datum does not alter dimensions or burial relationships.
    cfg=DrawingBridgeConfig(geometry_revision=GEOMETRY_REVISION,ground_top_m=-10.,deck_top_m=-2.,
                           tie_beam_levels_m=(-9.80,-6.50))
    geometry=build_drawing_bridge(cfg);solids={s.solid_id:s for s in geometry.solids}
    assert z_bounds(solids['GROUND'])[1]==pytest.approx(-10.)
    assert z_bounds(solids['P2_C1'])==pytest.approx((-9.20,-5.05))
    assert solids['P2_C1'].size[2]==pytest.approx(4.15)
    assert geometry.surface('P2_C1:shell').point(0.,0.)==pytest.approx((40.60,-3.55,-9.20))


@pytest.mark.parametrize('overrides',[
    {'geometry_revision':'unspecified_future_revision'},
    {'column_bottom_m':.20},
    {'column_bottom_m':1.40},
    {'tie_beam_levels_m':(.20,)},
    {'tie_beam_levels_m':(3.50,.20)},
    {'tie_beam_levels_m':(.20,1.00)},
    {'tie_beam_levels_m':(.20,4.40)},
    {'ground_top_m':.80},
    {'ground_top_m':-.40},
    {'pile_length_m':.40},
    {'tie_beam_height_m':0.},
    {'ground_top_m':float('nan')},
])
def test_invalid_or_conflicting_anchor_configurations_fail(overrides):
    with pytest.raises(ValueError):
        DrawingBridgeConfig(**{'geometry_revision':GEOMETRY_REVISION,**overrides})
