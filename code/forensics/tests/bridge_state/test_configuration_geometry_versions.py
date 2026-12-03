"""Old explicit JSON and repaired defaults retain distinct geometry semantics."""
import json
from dataclasses import asdict

import pytest

from forensics.scripts.bridge_state import load_config
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_state_env import BridgeStateConfig


def test_archived_configuration_without_revision_uses_historical_geometry(tmp_path):
    path=tmp_path/'archived.json'
    path.write_text(json.dumps({'bridge':{'prototype':'four_box_reference_v1',
        'column_bottom_m':.2,'tie_beam_levels_m':[.8,2.8],'crossfall':0.}}))
    cfg=load_config(path).bridge
    assert cfg.geometry_revision=='legacy_2026_10_02'
    assert cfg.column_bottom_m==pytest.approx(.2)
    assert cfg.column_top-cfg.column_bottom_m==pytest.approx(4.75)


def test_repaired_default_roundtrips_without_changing_coordinate_meaning(tmp_path):
    before=BridgeStateConfig(bridge=DrawingBridgeConfig(geometry_revision='ground_tie_2026_10_14'))
    path=tmp_path/'repaired.json'
    path.write_text(json.dumps(asdict(before)))
    after=load_config(path)
    assert after.bridge.geometry_revision=='ground_tie_2026_10_14'
    assert after.bridge.column_bottom_m==pytest.approx(.8)
    assert asdict(after.bridge)==asdict(before.bridge)


def test_net_seven_metre_column_default_roundtrips(tmp_path):
    before=load_config(None)
    path=tmp_path/'column_seven.json'
    path.write_text(json.dumps(asdict(before)))
    after=load_config(path)
    assert after.bridge.geometry_revision=='mid_tie_column7_2026_10_14'
    assert after.bridge.pier_height_definition=='clear_column'
    assert after.bridge.column_top-after.bridge.ground_top_m==pytest.approx(7.)
    assert after.bridge.cap_top-after.bridge.ground_top_m==pytest.approx(8.4)
    assert asdict(after.bridge)==asdict(before.bridge)


def test_minimal_archived_drawing_configuration_keeps_old_defaults(tmp_path):
    path=tmp_path/'old_minimal.json'
    path.write_text(json.dumps({'bridge':{'prototype':'four_box_reference_v1','width_m':12.75}}))
    assert load_config(path).bridge.column_bottom_m==pytest.approx(.2)
