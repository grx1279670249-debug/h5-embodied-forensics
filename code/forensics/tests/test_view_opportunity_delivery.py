"""Public opportunity delivery boundaries on the current column geometry."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from forensics.scripts.view_opportunity_delivery import CONFIG_REL, run


ROOT=Path(__file__).resolve().parents[3]


def test_model_or_private_configuration_changes_rejected_before_output(tmp_path):
    for index, (name, value) in enumerate((('q_ref',0.75),('hidden_world_access',True),
                                         ('normal_offsets_m',[0.25,1.0,1.5]))):
        config=json.loads((ROOT/CONFIG_REL).read_text());config[name]=value
        source=tmp_path/f'bad{index}.json';source.write_text(json.dumps(config))
        output=tmp_path/f'out{index}'
        with pytest.raises(ValueError):run(ROOT,output,source)
        assert not output.exists()


def test_public_geometry_full_scope_and_no_world_or_inference(tmp_path,monkeypatch):
    from forensics.sim.h5_reference_world import ReferenceWorld
    from forensics.inference import h5_offline
    def denied(*args,**kwargs):raise AssertionError('private world or inference requested')
    monkeypatch.setattr(ReferenceWorld,'__init__',denied)
    monkeypatch.setattr(h5_offline,'infer',denied)
    output=tmp_path/'accepted'
    result=run(ROOT,output)
    assert result['status']=='PASS'
    assert result['proposals']['proposal_count']==432
    assert result['baseline_coverage']['scope_patch_count']==144
    assert result['combined_coverage']['scope_patch_count']==144
    assert result['combined_coverage']['scope_area_m2']==result['baseline_coverage']['scope_area_m2']
    assert set(result['baseline_coverage']['reference_supported_patch_ids'])<=set(result['combined_coverage']['reference_supported_patch_ids'])
    assert result['world_generated'] is False and result['observations_acquired'] is False
    assert result['quality_model_changed'] is False
    opportunities=json.loads((output/'opportunities.json').read_text())
    for summary in opportunities.values():
        assert len(summary['patches'])==144
        assert all(r['latent_eligibility']=='not_assessed' for r in summary['patches'])
        assert all(r['health_conclusion']=='not_assessed' for r in summary['gaps'])
    original=json.loads((ROOT/'数值模拟/实验环境准备/2026-10-24_单柱机会与整桥费用核查/column_opportunities_with_node_bound.json').read_text())
    assert set(opportunities['baseline']['coverage']['reference_supported_patch_ids'])==set(original['thresholds']['0.80']['supported_patch_ids'])
    ET.parse(output/'机会分布.svg')
    previous=(output/'summary.json').read_bytes()
    with pytest.raises(FileExistsError):run(ROOT,output)
    assert (output/'summary.json').read_bytes()==previous
