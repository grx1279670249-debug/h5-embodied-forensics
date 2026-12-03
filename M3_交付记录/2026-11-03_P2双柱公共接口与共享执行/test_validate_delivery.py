"""Pure validation-runner contracts; no world, posterior or network run."""
from copy import deepcopy
import gzip,hashlib,importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner():
    p=Path(__file__).with_name('validate_delivery.py')
    spec=importlib.util.spec_from_file_location('p2_delivery_tested',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_two_unfiltered_worlds_and_two_policies_are_registered(runner):
    worlds,episodes=runner.episode_plan()
    assert [w['global_seed'] for w in worlds]==[2026110330,2026110331]
    assert len(episodes)==4 and len({e['episode_id'] for e in episodes})==4
    assert runner.FIXED_SEED not in {w['global_seed'] for w in worlds}
    for world in worlds:
        rows=[e for e in episodes if e['world_index']==world['world_index']]
        assert {e['policy_id'] for e in rows}==set(runner.CLOSED_POLICIES)
        assert all(e['role']=='unfiltered_closed_development' for e in rows)


def test_fixed_action_design_uses_only_public_initial_cost_and_preserves_cross_costs(runner):
    class PublicGeometry:
        start='start'
        def __init__(self):
            self.positions={'start':0.};self.actions={};self.components={}
            for cid,first in [('P2_C1',1.),('P2_C2',4.)]:
                ids=[]
                for suffix,x in [('a',first),('b',first+1.)]:
                    aid=cid+'::'+suffix;self.positions[aid]=x
                    self.actions[aid]={'node_id':aid};ids.append(aid)
                self.components[cid]={'action_ids':ids}
        def quality_rows(self,aid):return [{'model_scope_supported':True}]
        def nominal_action_costs(self,aid,node):
            distance=abs(self.positions[aid]-self.positions[node])
            return {'movement':distance,'total':distance+3.2}
        def clear_route_cache(self):pass
    g=PublicGeometry();design=runner.fixed_design(g)
    assert design['actions']==['P2_C1::a','P2_C2::a','P2_C1::a','P2_C2::a']
    assert [q['quote']['movement'] for q in design['quotes']]==[1.,3.,3.,3.]
    assert design['nominal_total_cost_s']==pytest.approx(22.8)
    assert not design['counts_as_performance_sample'] and design['observation_noise_retained']
    with pytest.raises(TypeError):runner.fixed_design(g,truth={'b':True})


def toy_snapshot():
    posterior={'status':'ok','global':{'any_event':.5,'branch_structural':.5,'source_degraded':0.,
        'branch_source':{'S_normal':.5,'S_degraded':0.,'F_normal':.5,'F_degraded':0.}},
        'patches':{f'P2_C1:p{i:03d}':{'event':.01,'eligible':1.,'mimic':0.} for i in range(144)}}
    components={}
    for cid in ('P2_C1','P2_C2'):
        mapped=deepcopy(posterior);mapped['patches']={cid+k[len('P2_C1'):]:v for k,v in mapped['patches'].items()}
        components[cid]={'current':True,'status':'ready','canonical_posterior':deepcopy(posterior),
            'posterior':mapped,'reports':[],'prior_sha256':'frozen',
            'numerical_validation':{'input_sha256':cid,'refined':deepcopy(posterior),
                'comparison':{'status':'PASS','probability_leaf_count':439,'threshold':1e-9,'max_probability_absolute_difference':0.}}}
    return {'current':True,'status':'ready','components':components,'execution_gate':None,
            'task_status':{'bridge_event_probability':None,'component_probability_aggregation':'not_computed','full_task_complete':False}}


def test_numeric_check_covers_both_439_views_and_does_not_create_bridge_probability(runner):
    s=toy_snapshot();result=runner.check_snapshot(s)
    assert set(result)=={'P2_C1','P2_C2'}
    assert all(x['probability_leaf_count']==439 and x['max_difference']==0 for x in result.values())


@pytest.mark.parametrize('fault',['stale','refined','mapped_scope','other_column','bridge_claim'])
def test_numerical_or_cross_component_corruption_blocks_delivery(runner,fault):
    before=toy_snapshot();after=deepcopy(before)
    if fault=='stale':after['components']['P2_C1']['current']=False
    elif fault=='refined':after['components']['P2_C1']['numerical_validation']['refined']['global']['any_event']=.6
    elif fault=='mapped_scope':after['components']['P2_C2']['posterior']['patches']['P2_C2:p000']['event']=.02
    elif fault=='other_column':after['components']['P2_C2']['reports']=[{'id':'invented'}]
    else:after['task_status']['bridge_event_probability']=.75
    with pytest.raises(ValueError):runner.check_snapshot(after,before,'P2_C1')


def test_stream_archive_matches_canonical_json_and_keeps_both_hashes(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    runner.set_output_root(tmp_path)
    value={'observations':[{'component':'P2_C2','message':'已执行报告','probability':.013} for _ in range(10000)]}
    canonical=runner.canonical(value)
    first=runner.save_gzip(tmp_path/'first.json.gz',value);second=runner.save_gzip(tmp_path/'second.json.gz',value)
    raw=(tmp_path/'first.json.gz').read_bytes()
    assert gzip.decompress(raw)==canonical
    assert first==second
    assert first['file_sha256']==hashlib.sha256(raw).hexdigest()
    assert first['logical_sha256']==hashlib.sha256(canonical).hexdigest()
    assert runner._OUTPUT_BYTES==len(raw)*2


def test_output_limit_blocks_before_partial_archive_grows_past_cap(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    monkeypatch.setattr(runner,'MAX_OUTPUT_BYTES',16)
    runner.set_output_root(tmp_path)
    with pytest.raises(ValueError,match='cumulative output'):runner.save_gzip(tmp_path/'partial.json.gz',{'text':'x'*100})
    assert (tmp_path/'partial.json.gz').stat().st_size<=16


def test_append_only_recovery_tape_is_counted_and_never_rewrites_old_event(runner,tmp_path,monkeypatch):
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*1024**3))
    runner.set_output_root(tmp_path);p=tmp_path/'progress.jsonl'
    runner.append_execution_trace(p,{'execution':'first'})
    first=p.read_bytes();runner.append_execution_trace(p,{'execution':'second'})
    assert p.read_bytes().startswith(first) and len(p.read_bytes().splitlines())==2
    assert runner._OUTPUT_BYTES==p.stat().st_size


def test_explicit_history_transfer_preserves_return_and_releases_duplicate(runner):
    event={'execution':{'id':'actual'},'snapshot':{'report':'received'}}
    owned=[deepcopy(event)]
    class Env:
        def take_public_history(self):return owned
    assert runner.accept_history_transfer(Env(),event) is event
    assert owned==[] and event['snapshot']['report']=='received'


@pytest.mark.parametrize('returned',[[],[{'execution':'wrong'}],[{},{}]])
def test_history_transfer_does_not_silently_drop_or_accept_changed_records(runner,returned):
    class Env:
        def take_public_history(self):return returned
    with pytest.raises(ValueError):runner.accept_history_transfer(Env(),{'execution':'actual'})


def test_archive_failure_is_explicit_and_partial_file_gets_no_complete_hash(runner,tmp_path,monkeypatch):
    def writer(path,value):
        if path.name=='broken.json.gz':
            path.write_bytes(b'partial')
            raise MemoryError('synthetic archive allocation failure')
        return {'file_sha256':'complete-physical','logical_sha256':'complete-logical'}
    monkeypatch.setattr(runner,'save_gzip',writer)
    errors=[]
    hashes=runner.archive_artifacts(tmp_path,{'ok.json.gz':{},'broken.json.gz':{},'after.json.gz':{}},errors)
    assert set(hashes)=={'ok.json.gz','after.json.gz'}
    assert errors==[{'path':'broken.json.gz','error_type':'MemoryError',
        'message':'synthetic archive allocation failure','exists':True,'partial_bytes':7,
        'complete':False,'logical_sha256':None,'file_sha256':None}]
