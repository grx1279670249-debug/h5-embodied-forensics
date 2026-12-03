"""Pure registration, evidence-view and archive-boundary checks.

No world construction, inference or remote work is performed by these tests.
Actual long-rollout integration is separately bounded by the parent launcher.
"""
from copy import deepcopy
import gzip
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner():
    path=Path(__file__).with_name('time_trial_runner.py')
    spec=importlib.util.spec_from_file_location('time_runner_under_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_plan_is_four_unfiltered_worlds_times_eight_frozen_arms(runner):
    worlds,episodes=runner.episode_plan()
    assert [w['seed'] for w in worlds]==list(range(2026110300,2026110304))
    assert len(episodes)==32 and len({e['episode_id'] for e in episodes})==32
    for world in worlds:
        rows=[e for e in episodes if e['world_index']==world['world_index']]
        assert {e['arm_id'] for e in rows}==set(runner.ARMS)
        for e in rows:
            assert all(e[k]==v for k,v in runner.ARMS[e['arm_id']].items())
    smoke=[e for e in episodes if e['world_index']==0 and e['arm_id'] in runner.SMOKE_ARMS]
    assert [e['arm_id'] for e in smoke]==list(runner.SMOKE_ARMS)
    assert runner.ARMS['hybrid_sn']['selection_prior_variant']==runner.ARMS['hybrid_ss']['selection_prior_variant']
    assert runner.ARMS['hybrid_nn']['selection_prior_variant']==runner.ARMS['hybrid_ns']['selection_prior_variant']


def source_record():
    report=dict(id='actual-capture:1',patch_id='position',source_group='visual_0',
                repeat_group='visual_0:position',quality='.9',qualification=True,outcome='buckling_cue')
    snapshot=dict(status='ready',current=True,posterior={'status':'ok'},
                  projection=dict(status='ready',payload={'prior':{'risk':'selection'},'reports':[report]}))
    return dict(provenance_snapshot=snapshot,execution={'action_id':'actual-action'})


@pytest.mark.parametrize('subset',[None,['area_ss'],['discovery_ss'],['hybrid_sn','hybrid_ss']])
def test_predeclared_smoke_subsets_never_reduce_main_plan(runner,subset):
    _,episodes=runner.episode_plan()
    selected=runner.select_episode_specs(episodes,'smoke',subset)
    assert [x['arm_id'] for x in selected]==list(runner.SMOKE_ARMS if subset is None else subset)
    assert all(x['world_index']==0 for x in selected)
    assert len(runner.select_episode_specs(episodes,'main'))==32
    if subset is not None:
        with pytest.raises(ValueError):runner.select_episode_specs(episodes,'main',subset)


@pytest.mark.parametrize('subset',[[],['hq_ss'],['area_ss','area_ss'],['hybrid_ss','hybrid_sn']])
def test_smoke_rejects_unregistered_duplicate_or_reordered_subset(runner,subset):
    _,episodes=runner.episode_plan()
    with pytest.raises(ValueError):runner.select_episode_specs(episodes,'smoke',subset)


def test_belief_views_bind_frozen_priors_and_preserve_exact_executed_reports(runner):
    raw=source_record();before=deepcopy(raw)
    class Reporting:
        def project(self,source):
            result=deepcopy(source);result['projection']['payload']['prior']={'risk':'reporting'}
            return result
    view=runner.attach_belief_views(raw,Reporting(),{'prior':{'risk':'selection'}},{'prior':{'risk':'reporting'}})
    assert view['selection_provenance_snapshot'] is raw['provenance_snapshot']
    assert view['provenance_snapshot']['projection']['payload']['reports']==raw['provenance_snapshot']['projection']['payload']['reports']
    assert raw==before
    assert view['execution']==raw['execution']


@pytest.mark.parametrize('bad',['prior','future_report','source_group'])
def test_reporting_view_cannot_change_prior_binding_or_acquired_evidence(runner,bad):
    class BadReporting:
        def project(self,source):
            result=deepcopy(source);payload=result['projection']['payload'];payload['prior']={'risk':'reporting'}
            if bad=='prior':payload['prior']={'risk':'wrong'}
            elif bad=='future_report':payload['reports'].append(dict(payload['reports'][0],id='future'))
            else:payload['reports'][0]['source_group']='invented'
            return result
    with pytest.raises(ValueError):
        runner.attach_belief_views(source_record(),BadReporting(),{'prior':{'risk':'selection'}},{'prior':{'risk':'reporting'}})


def test_failed_reporting_retains_execution_with_no_stale_reporting_posterior(runner):
    raw=source_record();fact=runner.physical_record_before_reporting(raw)
    assert fact['execution']==raw['execution']
    assert fact['selection_provenance_snapshot'] is raw['provenance_snapshot']
    assert fact['provenance_snapshot'] is None
    assert raw['provenance_snapshot'] is not None


def test_streamed_gzip_matches_canonical_bytes_and_is_reproducible(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    runner.set_output_root(tmp_path)
    item={'text':'观测'*40,'p':0.00342,'empty':None,'flags':[True,False]}
    value={'records':[item for _ in range(10000)],'escaped':'line\nquote"slash\\'}
    logical=runner.canonical(value)
    first=runner.save_gzip(tmp_path/'first.json.gz',value)
    second=runner.save_gzip(tmp_path/'second.json.gz',value)
    physical=(tmp_path/'first.json.gz').read_bytes()
    assert gzip.decompress(physical)==logical
    assert first==second
    assert first['logical_sha256']==hashlib.sha256(logical).hexdigest()
    assert first['file_sha256']==hashlib.sha256(physical).hexdigest()
    assert first['logical_bytes']==len(logical)
    assert runner._OUTPUT_BYTES==len(physical)*2


def test_gzip_limit_is_enforced_before_each_physical_write(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    monkeypatch.setattr(runner,'MAX_OUTPUT_BYTES',16)
    runner.set_output_root(tmp_path)
    with pytest.raises(ValueError,match='cumulative artifact'):
        runner.save_gzip(tmp_path/'partial.json.gz',{'long':'value'*100})
    assert (tmp_path/'partial.json.gz').stat().st_size<=16
    assert runner._OUTPUT_BYTES==(tmp_path/'partial.json.gz').stat().st_size


def test_atomic_replacement_accounts_for_temporary_peak_and_keeps_old_file(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    monkeypatch.setattr(runner,'MAX_OUTPUT_BYTES',10)
    runner.set_output_root(tmp_path);runner.write_bytes(tmp_path/'record',b'12345678')
    with pytest.raises(ValueError,match='cumulative artifact'):
        runner.write_bytes(tmp_path/'record',b'abc',exclusive=False)
    assert (tmp_path/'record').read_bytes()==b'12345678'
    assert not (tmp_path/'record.tmp').exists()
