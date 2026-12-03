"""Read-only accepted evidence and synthetic metadata tests; no new worlds."""
from copy import deepcopy
import hashlib,json,sys
from pathlib import Path
import pytest

PKG=Path(__file__).resolve().parents[1];ROOT=PKG.parents[1]
sys.path.insert(0,str(PKG/'scripts'))
import baseline_evidence_reader as reader
import summarize_scheduler_comparison as summary
import finalize_prior_report as finalizer


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');return path


@pytest.fixture(scope='module')
def baseline():
    p=json.loads((PKG/'proposal.json').read_text());ref=p['baseline_reuse']['index']
    return reader.load_baseline_evidence(PKG/ref['path'],expected_index_sha256=ref['sha256'])


@pytest.fixture
def inputs(tmp_path,baseline):
    proposal=json.loads((PKG/'proposal.json').read_text());paths=[]
    for i,r in enumerate(proposal['runs']):
        key=tuple(r[k] for k in ('private_condition','seed','arm'));old=baseline['entries'][key]
        d=deepcopy(old['analysis']);d.update(schema_version=summary.SCHEMA,scheduler_mode='rail_block4',
            episode_id=f'ep_test_new_{i:02}',proposal_sha256='synthetic-proposal-only',
            baseline_episode_id=old['entry']['episode_id'],baseline_evidence_sha256=baseline['index_sha256'])
        paths.append(write(tmp_path/'synthetic_analysis_metadata'/f'{i:02}.json',d))
    return paths,proposal


def test_signed_baseline_raw_private_and_public_bindings(baseline):
    assert baseline['receipt']['records_verified']==36
    assert baseline['receipt']['raw_initial_private_hashes_reconstructed']
    assert baseline['receipt']['raw_public_task_hashes_reconstructed']
    assert baseline['receipt']['source_files_verified']==170
    assert all(row['analysis']['schema_version']==reader.OLD_ANALYSIS_SCHEMA for row in baseline['entries'].values())


def test_missing_or_wrong_baseline_index_refused():
    with pytest.raises(ValueError,match='index SHA'):
        reader.load_baseline_evidence(PKG/'baseline_evidence/index.json',expected_index_sha256='0'*64)


def test_comparison_count_and_original_baseline_preserved(inputs,baseline):
    paths,p=inputs;r=summary.summarize(paths,p,'synthetic-proposal-only',baseline_bundle=baseline)
    assert r['comparison_records']==72 and r['new_main_episodes']==r['accepted_baseline_episodes']==36
    assert r['independent_worlds']==r['previously_seen_development_worlds']==12 and r['new_independent_worlds']==0
    for key,row in baseline['entries'].items():
        c,s,a=key
        assert r['per_world_checkpoints'][str(s)]['baseline'][a]['checkpoints']==row['analysis']['checkpoints']
        assert r['per_world_checkpoints'][str(s)]['baseline'][a]['original_schema']==reader.OLD_ANALYSIS_SCHEMA


def test_new_old_and_prior_scheduler_differences(inputs,baseline,monkeypatch):
    paths,p=inputs;effects={'N-S':1.,'P-S':5.,'M-S':2.}
    for path in paths:
        d=json.loads(path.read_text())
        for cp in d['checkpoints']:cp['synthetic_scalar_only']=effects[d['arm']]
        write(path,d)
    monkeypatch.setattr(summary,'scalar_metrics',lambda c:dict(scalar=c.get('synthetic_scalar_only',0.)))
    r=summary.summarize(paths,p,'synthetic-proposal-only',baseline_bundle=baseline)
    for condition in summary.WORLD_SEEDS:
        for arm,checkpoints in r['scheduler_contrasts'][condition].items():
            assert len(checkpoints)==4
            for cp in checkpoints.values():
                assert cp['descriptive_difference']['scalar']['mean']==effects[arm]
                assert len(cp['worlds'])==4
        expected={'P-S minus N-S':4.,'P-S minus M-S':3.,'M-S minus N-S':1.}
        for contrast,cps in r['descriptive_prior_scheduler_interactions'][condition].items():
            for cp in cps.values():assert cp['descriptive_difference']['scalar']['mean']==expected[contrast]


@pytest.mark.parametrize('fault',['missing','wrong_mode','wrong_baseline_id','wrong_static','wrong_prior','duplicate'])
def test_summary_rejects_unpaired_or_incomplete_data(inputs,baseline,fault):
    paths,p=inputs
    if fault=='missing':paths=paths[:-1]
    elif fault=='duplicate':paths=paths+[paths[0]]
    else:
        d=json.loads(paths[0].read_text())
        if fault=='wrong_mode':d['scheduler_mode']='baseline'
        elif fault=='wrong_baseline_id':d['baseline_episode_id']='another_old_episode'
        elif fault=='wrong_static':d['paired_truth_sha256']='another_world'
        elif fault=='wrong_prior':d['priority_sha256']='another_map'
        write(paths[0],d)
    with pytest.raises(ValueError):summary.summarize(paths,p,'synthetic-proposal-only',baseline_bundle=baseline)


def test_null_discovery_not_zero_and_report_development_scope(inputs,baseline):
    paths,p=inputs;r=summary.summarize(paths,p,'synthetic-proposal-only',baseline_bundle=baseline)
    new={'primary':{'first_discovery':{'first_any_source_detection_cost_s':None,'first_any_correct_classification_cost_s':None},'groups':{'all':{'truth':1}}}}
    old=deepcopy(new);old['primary']['first_discovery']['first_any_source_detection_cost_s']=4.
    d=summary.discover_pair(new,old)['first_any_source_detection_cost_s']
    assert d['baseline_only'] and d['paired_difference_only_if_both'] is None
    x=json.loads((ROOT/'M3_交付记录/2026-11-12_柱表观先验与有界调度/bearing_x_functional_v2/summary.json').read_text())
    text=finalizer.render_report(r,{'charged_cpu_s':10000.},{'fake':{'policy':{'decisions_replayed':1},'numerical':{'all_prefix_views':1}}},x)
    assert '72条轨迹' in text and '12个已见开发世界' in text and '复读状态PENDING' in text
    assert '不是每侧4请求硬上限' in text and '不重跑旧36条主轨迹' in text


@pytest.fixture
def gate_fixture(tmp_path,baseline,monkeypatch):
    w=tmp_path/'synthetic_workflow_only';w.mkdir();proposal=json.loads((PKG/'proposal.json').read_text())
    pp=write(tmp_path/'proposal.json',proposal);ph=finalizer.sha(pp)
    monkeypatch.setattr(finalizer,'load_baseline_evidence',lambda *a,**kw:baseline)
    readiness={'status':'PASS'}
    for name,label in [('summary','x_result'),('review','x_review'),('signoff','x_signoff')]:
        source=ROOT/proposal['x_reuse'][name]['path'];target=w/'readiness'/(label+'.json');target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
        readiness[label]=dict(path=str(target),sha256=finalizer.sha(target))
    index=PKG/proposal['baseline_reuse']['index']['path'];readiness['baseline_evidence']=dict(path=str(index),sha256=finalizer.sha(index))
    p=write(w/'readiness/baseline_protection.json',dict(status='PASS',checked_files=170,changed=[]))
    readiness['baseline_protection']=dict(path=str(p),sha256=finalizer.sha(p));write(w/'readiness_evidence.json',readiness)
    write(w/'source_protection_after.json',dict(status='PASS',checked_files=355,changed=[],missing=[]))
    gate=write(w/'main_gate.json',dict(status='PASS',main_authorized=True,proposal_sha256=ph,forecast_total_cpu_s=100000.))
    registered=[];jobs=[]
    for i,r in enumerate(proposal['runs']):
        key=tuple(r[k] for k in ('private_condition','seed','arm'));old=baseline['entries'][key];eid=f'ep_synthetic_new_{i:02}'
        registered.append(dict(r,index=i,episode_id=eid));ep=w/'episodes'/eid
        write(ep/'result.json',dict(status='PASS',episode_id=eid,actions=1,scheduler_mode='rail_block4'))
        write(ep/'declared_plan.json',dict(r,execution_role='main',proposal_sha256=ph,config=dict(time_budget_s=6332,max_actions=2263),
            scheduler_mode='rail_block4',baseline_episode_id=old['entry']['episode_id'],baseline_evidence_sha256=baseline['index_sha256']))
        hashes={}
        for name in ('prior_freeze.json','world_generation_receipt.json','baseline_pairing_receipt.json'):
            content={'synthetic_metadata_fixture_only':True}
            if name=='baseline_pairing_receipt.json':content.update(status='PASS',before_first_action=True,
                baseline_episode_id=old['entry']['episode_id'],baseline_evidence_sha256=baseline['index_sha256'],
                static_private_sha256=old['static_private_sha256'],public_task_sha256=old['public_task_sha256'])
            p=write(ep/name,content);hashes[name]=finalizer.sha(p)
        audit=dict(status='PASS',episode_id=eid,missing_required_checks=[],worlds_generated=0,observations_generated=0,new_numerical_integrations=0)
        for dotted in finalizer.FULL_FLAGS:
            k,v=dotted.split('.',1);audit.setdefault(k,{})[v]=True
        for k in ('contract','physical_execution','priority','policy','truth','generation','generation_order','preparation_equivalence','scheduler','baseline','numerical','review','scoring','runtime_sources','replay_sources'):audit.setdefault(k,{})['status']='PASS'
        audit['contract'].update(r,execution_role='main',bearing_yz_obligations=40)
        audit['scheduler']['mode']='rail_block4';audit['baseline']['baseline_episode_id']=old['entry']['episode_id']
        audit['baseline']['pairing_receipt_sha256']=hashes['baseline_pairing_receipt.json']
        audit['truth']['static_private_object_sha256']=old['static_private_sha256'];audit['policy']['decisions_replayed']=1
        audit['numerical'].update(all_prefix_views=1,probability_pairs=439)
        audit['runtime_sources'].update(complete_manifest_files_checked=1,complete_manifest_sha256='f'*64,current_worktree_substituted_for_execution_root=False)
        write(w/'audits'/(eid+'.json'),audit)
        write(w/'analysis'/(eid+'.json'),dict(schema_version=summary.SCHEMA,status='PASS',episode_id=eid,execution_role='main',
            private_condition=r['private_condition'],world_seed=r['seed'],arm=r['arm'],action_count=1,scheduler_mode='rail_block4',
            proposal_sha256=ph,frozen_budget_s=6332,max_requests=2263,input_sha256=hashes,paired_truth_sha256=old['paired_truth_sha256'],
            baseline_episode_id=old['entry']['episode_id'],baseline_evidence_sha256=baseline['index_sha256'],baseline_static_private_sha256=old['static_private_sha256'],
            priority_sha256=old['analysis']['priority_sha256'],location_controls=old['analysis']['location_controls'],checkpoints=[{'fraction':f} for f in summary.FRACTIONS]))
        jobs.extend(dict(kind=k,index=i,episode=eid,status='PASS',exit_code=0) for k in ('main','audit','analysis'))
    write(w/'registered_matrix.json',dict(status='REGISTERED_BEFORE_MAIN_WORLD_GENERATION',episodes=36,worlds=12,
        proposal_sha256=ph,gate_sha256=finalizer.sha(gate),runs=registered))
    write(w/'ledger.json',dict(status='PASS',cap_cpu_s=432000,postprocessing_reserve_s=7200,finalizer_cpu_limit_s=600,
        charged_cpu_s=10000.,running=0,queued=0,unlaunched=[],source_mismatches=[],entries=jobs))
    return w,pp


def test_gate_requires_108_new_jobs_and_accepted_baseline(gate_fixture):
    w,p=gate_fixture;r=finalizer.inspect_gate(w,p)[0]
    assert r['status']=='PASS',r['errors']
    assert r['successful_required_jobs']==108 and r['comparison_records']==72 and r['new_independent_worlds']==0


@pytest.mark.parametrize('fault',['missing_new_job','wrong_old_episode','changed_static','missing_scheduler_check','missing_baseline_check','new_main_is_baseline','pairing_after_action'])
def test_gate_rejects_missing_or_unbound_comparison(gate_fixture,fault):
    w,p=gate_fixture
    if fault=='missing_new_job':
        q=w/'ledger.json';d=json.loads(q.read_text());d['entries'].pop();write(q,d)
    elif fault=='new_main_is_baseline':
        q=w/'episodes/ep_synthetic_new_00/declared_plan.json';d=json.loads(q.read_text());d['scheduler_mode']='baseline';write(q,d)
    elif fault=='pairing_after_action':
        q=w/'episodes/ep_synthetic_new_00/baseline_pairing_receipt.json';d=json.loads(q.read_text());d['before_first_action']=False;write(q,d)
        qsha=finalizer.sha(q)
        for folder in ('analysis','audits'):
            q=w/folder/'ep_synthetic_new_00.json';d=json.loads(q.read_text())
            if folder=='analysis':d['input_sha256']['baseline_pairing_receipt.json']=qsha
            else:d['baseline']['pairing_receipt_sha256']=qsha
            write(q,d)
    else:
        q=w/'audits/ep_synthetic_new_00.json';d=json.loads(q.read_text())
        if fault=='wrong_old_episode':d['baseline']['baseline_episode_id']='different_old_run'
        elif fault=='changed_static':d['truth']['static_private_object_sha256']='different_world'
        elif fault=='missing_scheduler_check':d['scheduler'].pop('complete_scheduler_metadata_binding_checked')
        else:d['baseline']['same_numeric_environment']=False
        write(q,d)
    assert finalizer.inspect_gate(w,p)[0]['status']=='FAIL'
