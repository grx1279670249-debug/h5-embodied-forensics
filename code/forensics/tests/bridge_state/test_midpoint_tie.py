"""The upper tie centre, not its top edge, matches the clear-column midpoint.

The assertions describe this approved synthetic prototype. Prior versions and
their world geometry stay available for replay; no engineering rating is implied.
"""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from forensics.sim.bridge_reference import (
    MIDPOINT_TIE_REVISION,BURIED_PILE_REVISION,GEOMETRY_REVISION,LEGACY_GEOMETRY_REVISION,
    BURIED_GEOMETRY_REVISIONS,FULL_COLUMN_GEOMETRY_REVISIONS,
    DrawingBridgeConfig,build_drawing_bridge,reference_parameters,
)


def z_bounds(solid):
    return solid.frame.origin[2]-solid.size[2]/2,solid.frame.origin[2]+solid.size[2]/2


@pytest.fixture(scope='module')
def current():
    return build_drawing_bridge()


def test_all_three_upper_tie_centres_are_at_seven_metre_column_midpoints(current):
    cfg=current.config;solids={s.solid_id:s for s in current.solids}
    assert cfg.geometry_revision==MIDPOINT_TIE_REVISION
    for pier in ('P1','P2','P3'):
        beam=solids[pier+'_TIE2']
        assert beam.frame.origin[2]==pytest.approx(4.3)
        assert z_bounds(beam)==pytest.approx((3.7,4.9))
        for column in ('C1','C2'):
            lo,hi=z_bounds(solids[f'{pier}_{column}'])
            assert (lo,hi)==pytest.approx((.8,7.8))
            assert beam.frame.origin[2]==pytest.approx((lo+hi)/2)
            assert z_bounds(beam)[0]-lo==pytest.approx(2.9)
            assert hi-z_bounds(beam)[1]==pytest.approx(2.9)
    assert cfg.upper_tie_top_clearance_m==pytest.approx(2.9)


def test_no_other_solid_or_surface_changes_from_previous_buried_pile_version(current):
    previous=build_drawing_bridge(DrawingBridgeConfig(geometry_revision=BURIED_PILE_REVISION))
    old={s.solid_id:s for s in previous.solids};changed=[]
    assert {s.solid_id for s in current.solids}==set(old)
    for solid in current.solids:
        before=old[solid.solid_id]
        if asdict(solid)!=asdict(before) or solid.mesh()!=before.mesh():
            changed.append(solid.solid_id)
    assert sorted(changed)==['P1_TIE2','P2_TIE2','P3_TIE2']
    assert current.surfaces==previous.surfaces
    assert current.components==previous.components
    assert current.config.ground_top_m==pytest.approx(.8)
    assert current.config.ground_bottom_m==pytest.approx(-8.2)
    assert current.config.cap_top==pytest.approx(9.2)
    assert current.config.deck_top_m==pytest.approx(10.85)
    assert current.config.deck_elevation(0.)==pytest.approx(10.95)


def test_midpoint_and_clearance_follow_custom_height():
    cfg=DrawingBridgeConfig(pier_height_m=6.)
    geometry=build_drawing_bridge(cfg);beam=next(s for s in geometry.solids if s.solid_id=='P2_TIE2')
    assert cfg.column_top==pytest.approx(6.8)
    assert beam.frame.origin[2]==pytest.approx(3.8)
    assert z_bounds(beam)==pytest.approx((3.2,4.4))
    assert cfg.upper_tie_top_clearance_m==pytest.approx(2.4)
    assert cfg.upper_tie_bottom_m-cfg.column_bottom_m==pytest.approx(2.4)


def test_export_identifies_midpoint_rule_and_derivation(current):
    params=reference_parameters(current.config);anchors=params['vertical_anchors']
    assert params['position_rule']==anchors['position_rule']=='column_midpoint'
    assert anchors['upper_tie_center_derivation']=='column_bottom_m + pier_height_m / 2'
    assert anchors['upper_tie_lower_clearance_m']==pytest.approx(2.9)
    assert anchors['upper_tie_top_clearance_m']==pytest.approx(2.9)
    assert anchors['basis']=='declared_synthetic_geometry_not_surveyed_or_calibrated'
    assert BURIED_GEOMETRY_REVISIONS=={BURIED_PILE_REVISION,MIDPOINT_TIE_REVISION}
    assert FULL_COLUMN_GEOMETRY_REVISIONS=={GEOMETRY_REVISION,BURIED_PILE_REVISION,MIDPOINT_TIE_REVISION}


@pytest.mark.parametrize('revision,relative',[
    (LEGACY_GEOMETRY_REVISION,'数值模拟/桥面调平交付/2026-10-02/model/bridge_geometry.json'),
    (GEOMETRY_REVISION,'数值模拟/模型修复交付/2026-10-14/model/bridge_geometry.json'),
    (BURIED_PILE_REVISION,'数值模拟/地面与墩高修订/2026-10-14/model/bridge_geometry.json'),
])
def test_three_prior_revisions_reproduce_archived_solids_and_meshes(revision,relative):
    project=Path(__file__).resolve().parents[4];archive=json.loads((project/relative).read_text())
    config=dict(archive['bridge_config']);config['geometry_revision']=revision
    geometry=build_drawing_bridge(DrawingBridgeConfig(**config));old={s['solid_id']:s for s in archive['solids']}
    assert {s.solid_id for s in geometry.solids}==set(old)
    for solid in geometry.solids:
        record=json.loads(json.dumps(asdict(solid)))
        assert record=={key:old[solid.solid_id][key] for key in record},solid.solid_id
        assert solid.mesh()==old[solid.solid_id]['mesh'],solid.solid_id


@pytest.mark.parametrize('revision',[LEGACY_GEOMETRY_REVISION,GEOMETRY_REVISION,BURIED_PILE_REVISION,MIDPOINT_TIE_REVISION])
def test_four_versions_roundtrip(revision):
    cfg=DrawingBridgeConfig(geometry_revision=revision)
    assert DrawingBridgeConfig(**json.loads(json.dumps(asdict(cfg))))==cfg


@pytest.mark.parametrize('overrides',[
    {'upper_tie_top_clearance_m':.85},
    {'upper_tie_top_clearance_m':3.},
    {'upper_tie_top_clearance_m':float('nan')},
    {'tie_beam_levels_m':(.2,6.35)},
    {'tie_beam_levels_m':(.2,4.9)},
    {'pier_height_m':1.2},
    {'pier_height_m':6.,'upper_tie_top_clearance_m':2.9},
    {'pier_height_m':6.,'tie_beam_levels_m':(.2,4.3)},
])
def test_conflicting_repeated_anchors_are_rejected(overrides):
    with pytest.raises(ValueError):
        DrawingBridgeConfig(**overrides)


def test_matching_explicit_midpoint_anchors_are_valid():
    cfg=DrawingBridgeConfig(upper_tie_top_clearance_m=2.9,tie_beam_levels_m=(.2,4.3))
    assert cfg.upper_tie_center_m==pytest.approx(4.3)
