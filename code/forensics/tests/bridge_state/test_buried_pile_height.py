"""Independent endpoint checks for the approved buried-pile / 7 m column.

Heights below are the user's synthetic prototype convention, not surveyed
elevations, a general pile-design rule or a structural-capacity verification.
"""
from dataclasses import asdict
import json
import math
from pathlib import Path

import pytest

from forensics.sim.bridge_reference import (
    BURIED_PILE_REVISION,GEOMETRY_REVISION,LEGACY_GEOMETRY_REVISION,
    FULL_COLUMN_GEOMETRY_REVISIONS,DrawingBridgeConfig,build_drawing_bridge,
    reference_parameters,
)


def z_bounds(solid):
    return solid.frame.origin[2]-solid.size[2]/2,solid.frame.origin[2]+solid.size[2]/2


@pytest.fixture(scope='module')
def geometry():
    return build_drawing_bridge(DrawingBridgeConfig(geometry_revision=BURIED_PILE_REVISION))


def test_clear_seven_metres_is_not_ground_to_cap_top(geometry):
    cfg=geometry.config;solids={s.solid_id:s for s in geometry.solids}
    assert cfg.geometry_revision==BURIED_PILE_REVISION
    assert cfg.pier_height_definition=='clear_column'
    assert cfg.pier_height_m==7.
    assert cfg.ground_top_m==pytest.approx(.8)
    assert cfg.column_top==pytest.approx(7.8)
    assert cfg.cap_top==pytest.approx(9.2)
    assert cfg.cap_top-cfg.ground_top_m==pytest.approx(8.4)
    assert cfg.deck_top_m==pytest.approx(10.85)
    assert cfg.deck_elevation(0.)==pytest.approx(10.95)
    for pier in ('P1','P2','P3'):
        assert z_bounds(solids[pier+'_TIE1'])==pytest.approx((-.4,.8))
        assert z_bounds(solids[pier+'_TIE2'])==pytest.approx((5.75,6.95))
        assert solids[pier+'_TIE2'].frame.origin[2]==pytest.approx(6.35)
        assert cfg.column_top-z_bounds(solids[pier+'_TIE2'])[1]==pytest.approx(.85)
        for number in (1,2):
            column=solids[f'{pier}_C{number}'];pile=solids[f'{pier}_C{number}_PILE']
            assert z_bounds(column)==pytest.approx((.8,7.8))
            assert column.size==pytest.approx((.6,.6,7.))
            assert z_bounds(pile)==pytest.approx((-7.2,.8))
            assert z_bounds(pile)[1]<=cfg.ground_top_m+1e-10
            assert pile.size[2]==8.


def test_ground_is_opaque_soil_below_every_pile(geometry):
    cfg=geometry.config;solids={s.solid_id:s for s in geometry.solids};ground=solids['GROUND']
    assert z_bounds(ground)==pytest.approx((-8.2,.8))
    assert ground.size[2]==pytest.approx(9.)
    for solid in geometry.solids:
        if not solid.solid_id.endswith('_PILE'):continue
        assert z_bounds(solid)[0]-z_bounds(ground)[0]==pytest.approx(1.)
        # Check every exported pile vertex is inside/on the actual soil solid.
        for vertex in solid.mesh()['vertices_world_m']:
            inward=(vertex[0],vertex[1],min(vertex[2],cfg.ground_top_m-1e-9))
            assert ground.intersects(inward,inward,open_ends=False)
    # This below-ground point was outside the former thin ground plate.
    underground=(40.,10.,-5.)
    assert geometry.blocked(underground,underground)
    assert geometry.blocked((40.,10.,1.2),(40.,10.,-5.))
    assert geometry.blocked((40.,10.,.9),(40.,10.,.9),margin=.2,navigation=True)
    assert not geometry.blocked((40.,10.,1.2),(40.,10.,1.2),margin=.2,navigation=True)


def test_full_column_coordinates_and_exported_anchor_meanings(geometry):
    surface=geometry.surface('P2_C1:shell')
    assert surface.frame.origin==pytest.approx((40.,-3.55,.8))
    assert surface.height==pytest.approx(7.)
    assert surface.width==pytest.approx(1.2*math.pi)
    assert surface.width*surface.height==pytest.approx(26.389378290154262)
    assert surface.point(0.,7.)==pytest.approx((40.6,-3.55,7.8))
    anchors=reference_parameters(geometry.config)['vertical_anchors']
    assert anchors['interface_rule']=='ground_equals_lower_tie_top'
    assert anchors['pier_height_definition']=='clear_column'
    assert anchors['ground_to_cap_top_m']==pytest.approx(8.4)
    assert anchors['basis']=='declared_synthetic_geometry_not_surveyed_or_calibrated'
    assert {GEOMETRY_REVISION,BURIED_PILE_REVISION}<=FULL_COLUMN_GEOMETRY_REVISIONS


@pytest.mark.parametrize('revision,relative',[
    (LEGACY_GEOMETRY_REVISION,'数值模拟/桥面调平交付/2026-10-02/model/bridge_geometry.json'),
    (GEOMETRY_REVISION,'数值模拟/模型修复交付/2026-10-14/model/bridge_geometry.json'),
])
def test_both_historical_versions_reproduce_every_archived_solid(revision,relative):
    project=Path(__file__).resolve().parents[4]
    archived=json.loads((project/relative).read_text())
    config=dict(archived['bridge_config']);config['geometry_revision']=revision
    actual=build_drawing_bridge(DrawingBridgeConfig(**config))
    old={s['solid_id']:s for s in archived['solids']}
    assert {s.solid_id for s in actual.solids}==set(old)
    for solid in actual.solids:
        record=json.loads(json.dumps(asdict(solid)))
        assert record=={key:old[solid.solid_id][key] for key in record},solid.solid_id
        assert solid.mesh()==old[solid.solid_id]['mesh'],solid.solid_id
    assert actual.config.ground_top_m==0.
    assert next(s for s in actual.solids if s.solid_id=='GROUND').size[2]==pytest.approx(.3)


@pytest.mark.parametrize('revision',[LEGACY_GEOMETRY_REVISION,GEOMETRY_REVISION,BURIED_PILE_REVISION])
def test_all_revision_configs_roundtrip_without_reinterpreting_height(revision):
    config=DrawingBridgeConfig(geometry_revision=revision)
    restored=DrawingBridgeConfig(**json.loads(json.dumps(asdict(config))))
    assert restored==config
    assert restored.pier_height_m==(7. if revision==BURIED_PILE_REVISION else None)


def test_reasonable_custom_height_derives_deck_and_tie_positions():
    cfg=DrawingBridgeConfig(geometry_revision=BURIED_PILE_REVISION,pier_height_m=6.)
    geometry=build_drawing_bridge(cfg);solids={s.solid_id:s for s in geometry.solids}
    assert z_bounds(solids['P2_C1'])==pytest.approx((.8,6.8))
    assert cfg.cap_top==pytest.approx(8.2)
    assert cfg.deck_top_m==pytest.approx(9.85)
    assert z_bounds(solids['P2_TIE2'])==pytest.approx((4.75,5.95))
    assert cfg.ground_bottom_m==pytest.approx(-8.2)


@pytest.mark.parametrize('overrides',[
    {'pier_height_definition':'ground_to_cap_top'},
    {'pier_height_definition':''},
    {'pier_height_m':0.},
    {'pier_height_m':float('nan')},
    {'pier_height_m':2.},
    {'pier_height_m':11.},
    {'column_bottom_m':1.4},
    {'column_bottom_m':0.},
    {'deck_top_m':8.},
    {'tie_beam_levels_m':(.2,3.5)},
    {'upper_tie_top_clearance_m':0.},
    {'soil_depth_margin_m':0.},
    {'soil_depth_margin_m':-1.},
    {'geometry_revision':GEOMETRY_REVISION,'pier_height_m':7.},
    {'geometry_revision':LEGACY_GEOMETRY_REVISION,'soil_depth_margin_m':1.},
])
def test_invalid_heights_and_duplicate_anchor_conflicts_fail(overrides):
    with pytest.raises(ValueError):
        DrawingBridgeConfig(**{'geometry_revision':BURIED_PILE_REVISION,**overrides})


def test_matching_serialized_anchor_values_are_accepted():
    cfg=DrawingBridgeConfig(geometry_revision=BURIED_PILE_REVISION,pier_height_definition='clear_column',pier_height_m=7.,
        ground_top_m=.8,column_bottom_m=.8,deck_top_m=10.85,tie_beam_levels_m=(.2,6.35))
    assert cfg.column_top==pytest.approx(7.8)
    assert cfg.upper_tie_top_m==pytest.approx(6.95)
