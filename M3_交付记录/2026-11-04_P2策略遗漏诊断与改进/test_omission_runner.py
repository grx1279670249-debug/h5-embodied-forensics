"""Pure orchestration and frozen-plan tests; never draw a world or posterior."""
from copy import deepcopy
import importlib.util,json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner():
    path=Path(__file__).with_name('omission_runner.py')
    spec=importlib.util.spec_from_file_location('omission_runner_tested',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.fixture
def plan(runner):return json.loads(runner.PLAN_PATH.read_text())


def test_plan_preserves_all_new_and_seen_cases_and_no_truth_based_selection(runner,plan):
    assert runner.validate_plan(plan) is plan
    assert [w['global_seed'] for w in plan['worlds'][:8]]==list(range(2026110400,2026110408))
    assert [w['global_seed'] for w in plan['worlds'][8:]]==[2026110330,2026110331]
    assert plan['contract']['new_world_selection_from_truth'] is False
    assert plan['contract']['seen_worlds_pooled_with_new'] is False
    all_specs=[]
    for shard in range(4):
        specs=runner.select_specs(plan,'shard',shard)
        assert len(specs)==10 and {e['policy_id'] for e in specs}=={runner.POLICIES[shard]}
        assert [e['role'] for e in specs].count('new_development')==8
        assert [e['role'] for e in specs].count('seen_diagnostic')==2
        all_specs.extend(specs)
    assert {e['episode_id'] for e in all_specs}=={e['episode_id'] for e in plan['episodes']}
    assert len(all_specs)==len({e['episode_id'] for e in all_specs})==40


def test_preflight_is_the_two_new_policies_on_one_seen_world_without_modifying_plan(runner,plan):
    before=deepcopy(plan);cases=runner.select_specs(plan,'preflight')
    assert [e['policy_id'] for e in cases]==['coverage_count_cost','first_pass_risk']
    assert {e['global_seed'] for e in cases}=={2026110330}
    assert {e['world_index'] for e in cases}=={8}
    assert {e['role'] for e in cases}=={'resource_preflight_seen_world'}
    cases[0]['policy_id']='changed'
    assert plan==before


@pytest.mark.parametrize('fault',('missing_case','duplicate_pair','seen_relabel','wrong_shard','fixture_seed',
    'unknown_policy','private_truth_filter','budget','unsafe_output'))
def test_unregistered_matrix_or_scientific_changes_are_rejected(runner,plan,fault):
    if fault=='missing_case':plan['episodes'].pop()
    elif fault=='duplicate_pair':plan['episodes'][1]['policy_id']='discovery_greedy';plan['episodes'][1]['shard']=0
    elif fault=='seen_relabel':plan['episodes'][32]['role']='new_development'
    elif fault=='wrong_shard':plan['episodes'][0]['shard']=1
    elif fault=='fixture_seed':plan['preflight'][0]['global_seed']=7
    elif fault=='unknown_policy':plan['policies'][0]='oracle'
    elif fault=='private_truth_filter':plan['contract']['new_world_selection_from_truth']=True
    elif fault=='budget':plan['contract']['time_budget_s']=1201.
    else:plan['episodes'][0]['output']='../overwrite'
    with pytest.raises(ValueError):runner.validate_plan(plan)


@pytest.mark.parametrize('mode,shard',[('shard',None),('shard',True),('shard',-1),('shard',4),('preflight',0),('closed',None)])
def test_execution_cannot_silently_select_another_scope(runner,plan,mode,shard):
    with pytest.raises(ValueError):runner.select_specs(plan,mode,shard)


def score(positive=False):
    overall=dict(full_scope={'area_brier':.12},truth_positive={'area_brier':.7 if positive else None},
        truth_negative={'area_brier':.02},reported_positions=4,informative_positions=3,
        true_b_positions=int(positive),supported_true_b_positions=int(positive),
        true_b_informative_positions=0,true_b_cue_positions=0)
    return dict(initial={'overall':deepcopy(overall)},terminal={'overall':overall,'components':{'P2_C1':{'scope':'kept'}}},
        cost_by_stage_s=dict(request_checks=.5,movement=6.8,preparation=.3,acquisition=2.,processing=.4))


def row(runner,spec,*,positive=False):
    values=dict(status='PASS',episode_id=spec['episode_id'],world_index=spec['world_index'],
        policy_id=spec['policy_id'],role=spec['role'],requests=1,simulated_s=10.,
        component_action_counts={'P2_C1':1},component_switches=0,
        component_any_brier={'P2_C1':.2,'P2_C2':.3},static_worlds_sha256='one-seen-world',failure_type=None)
    public={'decisions':[{'decision':{'status':'chosen','first_pass':{'phase':'first_report_risk_mask','zero_risk_count_cost_fallback':False}}}]}
    return runner._with_terminal_summary(values,score(positive),public,'no_feasible_candidate')


def test_terminal_summary_keeps_positive_undefined_and_does_not_mutate_scientific_scores(runner):
    s=score();before=deepcopy(s)
    output=runner._with_terminal_summary({},s,{'decisions':[{'decision':{'status':'terminated'}}]},'all_supported_scope_has_a_report')
    assert s==before and output['terminal_overall']['truth_positive']['area_brier'] is None
    output['terminal_components']['P2_C1']['scope']='changed copy'
    assert s==before
    assert output['selection_decisions_by_phase']=={'legacy':1}
    failed=runner._with_terminal_summary({},None,{'decisions':[]},'technical_failure')
    assert failed['terminal_overall'] is None and failed['cost_by_stage_s'] is None


def test_summary_does_not_pool_new_and_seen_and_counts_worlds_not_components(runner,plan):
    new=row(runner,plan['episodes'][0],positive=True)
    seen=row(runner,plan['episodes'][32])
    result=runner.summarize_rows([new,seen],'shard',0)
    assert set(result['strata'])=={'new_development','seen_diagnostic'}
    assert all(x['independent_worlds']==1 and x['episodes']==1 for x in result['strata'].values())
    assert result['new_and_seen_pooled'] is False and result['formal_effectiveness_claim'] is False
    assert result['cross_shard_world_pairing_assessed'] is False
    assert result['cross_shard_pairing_required_in_final_audit'] is True
    assert result['actual_simulated_s']==pytest.approx(20.)
    assert result['strata']['seen_diagnostic']['per_episode_metrics'][0]['truth_positive_area_brier'] is None
    new['status']='FAIL'
    with pytest.raises(ValueError):runner.summarize_rows([new,seen],'shard',0)


def test_paired_preflight_is_one_world_not_two_independent_samples(runner,plan):
    result=runner.summarize_rows([row(runner,e) for e in plan['preflight']],'preflight',None)
    group=result['strata']['resource_preflight_seen_world']
    assert group['episodes']==2 and group['independent_worlds']==1
    assert group['position_counts_are_not_independent_sample_counts'] is True


def test_source_hash_scope_includes_frozen_inputs_and_excludes_private_credentials_and_caches(runner,tmp_path,monkeypatch):
    root=tmp_path/'project';here=root/'delivery';old=root/'old';base=old/'prepared'
    for name,value in [('code/forensics/model.py','code'),('code/forensics/fixtures/reference.json','{}'),
                       ('code/forensics/.venv/ignored.py','do not read'),('.local/api.json','never selected'),
                       ('delivery/runner.py','driver'),('delivery/experiment_plan.json','plan'),
                       ('delivery/old_protection.json','hashes'),('delivery/public_coverage.json','public-only'),
                       ('old/validate_delivery.py','helpers'),('old/prepared/manifest.json','manifest'),
                       ('old/prepared/manifest.sha256','sha'),('old/prepared/catalog.json','catalog'),
                       ('old/prepared/geometry.json','geometry')]:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(value)
    monkeypatch.setattr(runner,'ROOT',root);monkeypatch.setattr(runner,'HERE',here)
    monkeypatch.setattr(runner,'OLD',old);monkeypatch.setattr(runner,'BASE_PREPARED',base)
    monkeypatch.setattr(runner,'PLAN_PATH',here/'experiment_plan.json')
    monkeypatch.setattr(runner,'PROTECTION_PATH',here/'old_protection.json')
    first=runner.source_hashes(['delivery/public_coverage.json'])
    assert 'code/forensics/model.py' in first and 'code/forensics/fixtures/reference.json' in first
    assert 'old/validate_delivery.py' in first and 'delivery/public_coverage.json' in first
    assert not any('.local' in p or '.venv' in p for p in first)
    (here/'public_coverage.json').write_text('updated')
    second=runner.source_hashes(['delivery/public_coverage.json'])
    assert [k for k in first if first[k]!=second[k]]==['delivery/public_coverage.json']


def test_frozen_source_mutation_or_missing_file_cannot_pass(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    path=tmp_path/'frozen.json';path.write_text('{}')
    expected={'frozen.json':runner.file_hash(path)}
    runner.assert_hashes(expected,'test')
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='changed'):runner.assert_hashes(expected,'test')
    path.unlink()
    with pytest.raises(ValueError,match='missing'):runner.assert_hashes(expected,'test')


def test_public_coverage_input_must_not_contain_generated_observations(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path);monkeypatch.setattr(runner,'HERE',tmp_path)
    record={'contract':{'worlds_drawn':0,'reports_generated':0,'posteriors_computed':0,
        'no_hidden_truth_or_old_missed_target_input':True,'budget_s':1200.},
        'scope':{'full_positions':288,'supported_positions':264,'unsupported_positions':24}}
    path=tmp_path/'public_coverage_v1.json';path.write_text(json.dumps(record))
    result=runner._coverage_sources([])
    assert len(result)==1 and result[0]['path']==path.name
    record['contract']['reports_generated']=1;path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='public-only'):runner._coverage_sources([path])


def test_existing_output_is_never_reused_or_erased(runner,tmp_path):
    output=tmp_path/'existing';output.mkdir();sentinel=output/'paid.txt';sentinel.write_text('keep')
    with pytest.raises(ValueError,match='fresh execution'):runner.run(tmp_path/'unused',output,'preflight')
    assert sentinel.read_text()=='keep'


def test_pre_execution_integrity_failure_gets_a_fresh_failure_record(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shared.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    def reject(_):raise ValueError('frozen source differs')
    monkeypatch.setattr(runner,'load_execution_inputs',reject)
    output=tmp_path/'failed'
    assert runner.run(tmp_path/'prepared',output,'preflight')==1
    record=json.loads((output/'completion.json').read_text())
    assert record['status']=='FAIL' and record['attempted']==0 and record['no_automatic_retry'] is True
    assert 'frozen source differs' in record['message']


def test_a_failed_case_stops_shard_without_skipping_or_retrying(runner,plan,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shared.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    manifest={'extra_source_paths':[],'source_hashes':{'one':'fixed'}}
    monkeypatch.setattr(runner,'load_execution_inputs',lambda p:(manifest,plan,SimpleNamespace(clear_route_cache=lambda:None),{}))
    attempted=[]
    def fail(spec,seed,g,catalog,directory):
        attempted.append((spec['episode_id'],seed));out=row(runner,spec);out['status']='FAIL';out['failure_type']='SyntheticFailure';return out
    monkeypatch.setattr(runner,'run_episode',fail)
    output=tmp_path/'failed_shard'
    assert runner.run(tmp_path/'prepared',output,'shard',2)==1
    assert attempted==[(plan['episodes'][2]['episode_id'],plan['worlds'][0]['global_seed'])]
    completion=json.loads((output/'completion.json').read_text())
    assert completion['attempted']==1 and completion['expected']==10 and completion['completed']==0
    assert completion['no_automatic_retry'] is True
    assert len(json.loads((output/'completed_rows.json').read_text()))==1


def test_preflight_executes_only_registered_cases_and_checks_same_world_binding(runner,plan,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shared.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    manifest={'extra_source_paths':[],'source_hashes':{'one':'fixed'}}
    monkeypatch.setattr(runner,'load_execution_inputs',lambda p:(manifest,plan,SimpleNamespace(clear_route_cache=lambda:None),{}))
    monkeypatch.setattr(runner,'source_hashes',lambda p:{'one':'fixed'})
    calls=[]
    def completed(spec,seed,g,catalog,directory):calls.append((spec['episode_id'],seed));return row(runner,spec)
    monkeypatch.setattr(runner,'run_episode',completed)
    output=tmp_path/'preflight'
    assert runner.run(tmp_path/'prepared',output,'preflight')==0
    assert calls==[('preflight_00',2026110330),('preflight_01',2026110330)]
    summary=json.loads((output/'summary.json').read_text())
    assert summary['episodes']==2 and summary['scope']=='selected_preflight_only'
    def unpaired(spec,seed,g,catalog,directory):
        result=row(runner,spec);result['static_worlds_sha256']=spec['episode_id'];return result
    monkeypatch.setattr(runner,'run_episode',unpaired)
    output=tmp_path/'unpaired'
    assert runner.run(tmp_path/'prepared',output,'preflight')==1
    assert 'not paired' in json.loads((output/'completion.json').read_text())['message']
