"""Preparation interfaces against existing public geometry and input boundaries."""
import json
from pathlib import Path

import pytest

from forensics.evidence.experiment_contract import ContractError
from forensics.scripts.preparation_delivery import run


ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / 'code/forensics/configs/experiment_contract/p2_c1_preparation_v1.json'


def test_invalid_scientific_profile_is_rejected_before_output(tmp_path):
    payload = json.loads(CONTRACT.read_text())
    payload['motion']['core_random_navigation_failure_probability']['value'] = 0.01
    invalid = tmp_path / 'invalid.json'
    invalid.write_text(json.dumps(payload))
    out = tmp_path / 'out'
    with pytest.raises(ContractError):
        run(ROOT, out, invalid)
    assert not out.exists()


def test_existing_public_graphs_and_candidates_without_world_or_inference(tmp_path, monkeypatch):
    from forensics.sim.h5_reference_world import ReferenceWorld
    from forensics.inference import h5_offline

    def forbidden(*args, **kwargs):
        raise AssertionError('preparation attempted private world or inference')

    monkeypatch.setattr(ReferenceWorld, '__init__', forbidden)
    monkeypatch.setattr(h5_offline, 'infer', forbidden)
    out = tmp_path / 'delivery'
    summary = run(ROOT, out)
    assert summary['nominal_conditions'] == 42 * 144
    assert summary['nominal_supported_positions'] == 14
    assert summary['new_environment_integrated'] is False
    assert summary['world_generated'] is False
    assert summary['posterior_computed'] is False
    motion = json.loads((out / 'motion_checks.json').read_text())
    assert {row['movement_only_quote']['movement_cost_s'] for row in motion['bridge_graph_quotes']} == {80.0}
    assert {tuple(row['position_m']) for row in motion['budget_cutoffs']} == {(10.0, 0.0, 0.0)}
    descriptions = json.loads((out / 'nominal_conditions.json').read_text())
    assert all(row['counts_as_acquired_evidence'] is False for row in descriptions)
    # Match the separately archived audit's existing candidate support, rather
    # than claiming the new schema supplies new observable locations.
    old = json.loads((ROOT / '数值模拟/实验环境准备/2026-10-24_单柱机会与整桥费用核查/column_opportunities_with_node_bound.json').read_text())
    actual = {row['patch_id'] for row in descriptions if row['h5_reference_support']['reference_quality_supported']}
    assert actual == set(old['thresholds']['0.80']['supported_patch_ids'])
    before = (out / 'summary.json').read_bytes()
    with pytest.raises(FileExistsError):
        run(ROOT, out)
    assert (out / 'summary.json').read_bytes() == before
