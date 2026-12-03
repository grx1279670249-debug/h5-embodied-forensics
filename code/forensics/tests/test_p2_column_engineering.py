import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from forensics.engineering.p2_column import load_p2_column_engineering
from forensics.scripts import bridge_state, buckling
from forensics.sim.bridge_reference import build_drawing_bridge


PROFILE = Path(__file__).resolve().parents[1] / 'configs/buckling/p2_column_engineering.json'


@pytest.fixture(scope='module')
def geometry():
    return build_drawing_bridge()


def test_both_p2_columns_share_the_documented_section(geometry):
    profile = load_p2_column_engineering(geometry)
    assert set(profile['component_ids']) == {'P2_C1', 'P2_C2'}
    section = profile['section']
    assert section['diameter_m'] == 1.20
    assert section['clear_height_m'] == 7.00
    assert section['nominal_axial_load_ratio'] == 0.15
    assert section['volumetric_spiral_ratio'] == 0.00567
    assert profile['derived']['axial_force_kn'] == pytest.approx(3121.4864606)
    assert profile['derived']['volumetric_spiral_ratio'] == pytest.approx(0.005669909393)


def test_percent_cannot_be_supplied_as_the_spiral_fraction(geometry, tmp_path):
    profile = json.loads(PROFILE.read_text(encoding='utf-8'))
    profile['section']['volumetric_spiral_ratio'] = 0.567
    path = tmp_path / 'percent.json'
    path.write_text(json.dumps(profile), encoding='utf-8')
    with pytest.raises(ValueError, match='volumetric_spiral_ratio'):
        load_p2_column_engineering(geometry, path)


def test_height_is_checked_for_the_second_column(geometry):
    surfaces = tuple(replace(s, height=6.5) if s.surface_id == 'P2_C2:shell' else s
                     for s in geometry.surfaces)
    with pytest.raises(ValueError, match='P2_C2'):
        load_p2_column_engineering(replace(geometry, surfaces=surfaces))


@pytest.mark.parametrize(('entry', 'environment_class'), [
    (bridge_state, 'BridgeStateEnv'),
    (buckling, 'BucklingEnv'),
])
def test_run_preset_controls_engineering_binding(entry, environment_class, geometry, tmp_path, monkeypatch):
    # Only environment construction is substituted. Both real entry points parse their
    # presets and bind the selected engineering profile to the prototype geometry.
    monkeypatch.setattr(entry, environment_class, lambda config: SimpleNamespace(_geometry=geometry))
    monkeypatch.chdir(tmp_path)
    _, default = entry.load_environment()
    assert default['section']['nominal_axial_load_ratio'] == 0.15

    presets = tmp_path / 'presets'
    presets.mkdir()
    config = presets / 'simulation.json'
    config.write_text('{}', encoding='utf-8')
    _, archived = entry.load_environment(config)
    assert archived is None

    profile = json.loads(PROFILE.read_text(encoding='utf-8'))
    profile['section']['nominal_axial_load_ratio'] = 0.12
    (presets / 'alternate.json').write_text(json.dumps(profile), encoding='utf-8')
    config.write_text(json.dumps({'p2_column_engineering': 'alternate.json'}), encoding='utf-8')
    _, alternate = entry.load_environment(config)
    assert alternate['section']['nominal_axial_load_ratio'] == 0.12
    assert alternate['derived']['axial_force_kn'] == pytest.approx(2497.1891685)
