import gzip,importlib.util,json,sys
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('tested_mixed_runner',HERE/'mixed_runner.py')
runner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=runner;spec.loader.exec_module(runner)

def test_evaluation_exception_retains_paid_execution_and_truth(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'HERE',tmp_path)
    def fail(*args,**kwargs):raise ValueError('injected evaluator failure')
    monkeypatch.setattr(runner,'score_episode',fail)
    g=runner.MixedGeometry();output=tmp_path/'failed_episode'
    episode=dict(episode_id='retention_fixture',global_seed=2026110450,budget=dict(time_budget_s=500.,max_actions=2))
    with pytest.raises(ValueError,match='injected evaluator failure'):
        runner.run_episode(g,episode,output,mode='fixed',action_sequence=['bearing:P2_B_G1'],
                           fixtures=dict(execution_uniform_overrides={1:{'acquisition':.999}}))
    receipt=json.loads((output/'failure.json').read_text())
    assert receipt['status']=='FAIL' and receipt['artifact_capture_errors']=={}
    facts=json.loads(gzip.decompress((output/'facts_partial.json.gz').read_bytes()))
    assert facts['projection']['cost_s']>0 and len(facts['executions'])==len(facts['observations'])==1
    assert (output/'private_partial.json.gz').is_file() and (output/'initial_private.json.gz').is_file()
    journal=[json.loads(x) for x in gzip.decompress((output/'execution_journal.jsonl.gz').read_bytes()).splitlines()]
    assert [r['kind'] for r in journal]==['start','request','completed_execution']
    assert journal[-1]['step']['execution']['cumulative_s']==facts['projection']['cost_s']
    assert not (output/'result.json').exists()

def test_artifact_destination_cannot_escape_package(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'HERE',tmp_path/'package')
    with pytest.raises(ValueError,match='outside package'):runner.save(tmp_path/'outside.json',{})
    assert not (tmp_path/'outside.json').exists()

def test_shared_destination_quotes_equal_every_original_action_cost():
    g=runner.MixedGeometry()
    nodes=[g.start,g.actions[runner.nearest(g,'bearing:P2_B_G1',g.start)]['node_id']]
    for node in nodes:
        expected={aid:g.nominal_action_costs(aid,node)['total'] for aid in sorted(g.actions)}
        assert runner.quote_all(g,node)==expected
        g.clear_route_cache()
