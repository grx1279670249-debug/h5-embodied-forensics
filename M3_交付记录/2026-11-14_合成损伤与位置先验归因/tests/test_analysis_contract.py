"""Synthetic metadata contract tests; no world, sensor or inference runs."""
from copy import deepcopy
import hashlib,json,sys
from pathlib import Path
import pytest

PKG=Path(__file__).resolve().parents[1];ROOT=PKG.parents[1]
sys.path.insert(0,str(PKG/'scripts'))
import summarize_prior_matrix as summary
import finalize_prior_report as finalizer


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    return path


def runs():
    return [dict(private_condition=c,seed=s,arm=a) for c,seeds in summary.WORLD_SEEDS.items() for s in seeds for a in summary.ARMS]


def h(value):return hashlib.sha256(str(value).encode()).hexdigest()


@pytest.fixture
def analysis_inputs(tmp_path):
    old=ROOT/'M3_交付记录/2026-11-12_柱表观先验与有界调度/结果验收_2026-11-13/recovered/workflow_v1/analysis'
    template=json.loads(sorted(old.glob('*.json'))[0].read_text())
    proposal={'runs':runs()};paths=[]
    for i,r in enumerate(proposal['runs']):
        d=deepcopy(template);d.update(schema_version=summary.SCHEMA,status='PASS',execution_role='main',
            private_condition=r['private_condition'],world_seed=r['seed'],arm=r['arm'],episode_id=f'ep_contract_fixture_{i:02}',
            proposal_sha256='test-proposal',priority_sha256='test-common-priority',paired_truth_sha256=h(r['seed']),
            location_controls=dict(variant_sha256s={a:h(a) for a in ('N','P','M')},test_fixture_only=True))
        paths.append(write(tmp_path/'synthetic_metadata_only'/f'{i:02}.json',d))
    return paths,proposal


def test_complete_pairing_and_all_original_fields(analysis_inputs):
    paths,proposal=analysis_inputs;r=summary.summarize(paths,proposal,'test-proposal')
    assert r['main_episodes']==36 and r['independent_worlds']==12 and r['independent_worlds_per_condition']==4
    assert len(r['paired_world_bindings'])==len(r['per_world_checkpoints'])==12
    assert 'descriptive_interaction' not in r
    for condition,contrasts in r['paired_contrasts'].items():
        assert set(contrasts)=={'P-S minus N-S','P-S minus M-S','M-S minus N-S'}
        for cps in contrasts.values():
            assert set(cps)=={'.25','.5','.75','1.0'} or set(cps)=={'0.25','0.5','0.75','1.0'}
            assert all(len(cp['worlds'])==4 for cp in cps.values())
    for p in paths:
        d=json.loads(p.read_text())
        assert r['per_world_checkpoints'][str(d['world_seed'])][d['arm']]['checkpoints']==d['checkpoints']


def test_missing_analysis_refused(analysis_inputs):
    paths,p=analysis_inputs
    with pytest.raises(ValueError,match='incomplete'):summary.summarize(paths[:-1],p,'test-proposal')


def test_wrong_paired_truth_refused(analysis_inputs):
    paths,p=analysis_inputs;d=json.loads(paths[0].read_text());d['paired_truth_sha256']='another-world';write(paths[0],d)
    with pytest.raises(ValueError,match='latent truth'):summary.summarize(paths,p,'test-proposal')


def test_old_feedback_arm_refused(analysis_inputs):
    paths,p=analysis_inputs;p['runs'][0]['arm']='P-F'
    with pytest.raises(ValueError,match='exact 36'):summary.summarize(paths,p,'test-proposal')


def test_nulls_are_not_zero_and_n_is_descriptive():
    s=summary.stats([None,None,3.,5.]);assert s==dict(n=2,undefined=2,mean=4.,min=3.,max=5.)
    assert summary.stats([None,None])['mean'] is None


def test_three_contrast_signs_and_four_checkpoint_pairs(analysis_inputs,monkeypatch):
    paths,p=analysis_inputs;values={'N-S':2.,'P-S':7.,'M-S':4.}
    for path in paths:
        d=json.loads(path.read_text())
        for c in d['checkpoints']:c['unit_test_scalar']=values[d['arm']]
        write(path,d)
    monkeypatch.setattr(summary,'scalar_metrics',lambda c:dict(test_scalar=c['unit_test_scalar']))
    r=summary.summarize(paths,p,'test-proposal')
    expected={'P-S minus N-S':5.,'P-S minus M-S':3.,'M-S minus N-S':2.}
    for groups in r['paired_contrasts'].values():
        for contrast,cps in groups.items():
            for cp in cps.values():
                assert cp['descriptive_difference']['test_scalar']['mean']==expected[contrast]
                assert all(w['differences']['test_scalar']==expected[contrast] for w in cp['worlds'])


def test_report_is_pending_and_no_old_feedback_contribution(analysis_inputs):
    paths,p=analysis_inputs;r=summary.summarize(paths,p,'test-proposal')
    x=json.loads((ROOT/'M3_交付记录/2026-11-12_柱表观先验与有界调度/bearing_x_functional_v2/summary.json').read_text())
    report=finalizer.render_report(r,{'charged_cpu_s':10000.},{'fixture':{'policy':{'decisions_replayed':1},'numerical':{'all_prefix_views':1}}},x)
    assert '复读状态PENDING' in report and '36主回合' in report and '条件内n=4' in report
    assert '等面积' in report and '不是刚性几何错位' in report and '本包未重新运行x' in report
    assert 'M不是reversed生成条件中连续位置密度的精确匹配' in report
    assert '不能把N/P/M理解为三种生成条件各自的oracle' in report
    assert 'P-F' not in report and 'N-F' not in report and '交互项' not in report


@pytest.fixture
def gate_fixture(tmp_path):
    w=tmp_path/'synthetic_gate_only';w.mkdir()
    old=ROOT/'M3_交付记录/2026-11-12_柱表观先验与有界调度'
    refs={
        'summary':old/'bearing_x_functional_v2/summary.json',
        'review':old/'结果验收_2026-11-13/x_review.json',
        'signoff':old/'结果验收_2026-11-13/review_signoff.json'}
    proposal=dict(runs=runs(),x_reuse={k:dict(path=str(p.relative_to(ROOT)),sha256=finalizer.sha(p)) for k,p in refs.items()})
    pp=write(tmp_path/'proposal.json',proposal);psha=finalizer.sha(pp)
    readiness={'status':'PASS'}
    for k,label in [('summary','x_result'),('review','x_review'),('signoff','x_signoff')]:
        p=w/'readiness'/(label+'.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(refs[k].read_bytes())
        readiness[label]=dict(path=str(p.relative_to(w)),sha256=finalizer.sha(p))
    p=write(w/'readiness/baseline.json',dict(status='PASS',historical_counts={'历史源码输入保护.json':382,'上一包主批保护.json':42},failures=[],source_files={}))
    readiness['baseline_protection']=dict(path=str(p.relative_to(w)),sha256=finalizer.sha(p))
    write(w/'readiness_evidence.json',readiness)
    write(w/'source_protection_after.json',dict(status='PASS',checked_files=355,changed=[],missing=[]))
    gate=write(w/'main_gate.json',dict(status='PASS',main_authorized=True,proposal_sha256=psha,forecast_total_cpu_s=100000.))
    registered=[];entries=[]
    for i,r in enumerate(proposal['runs']):
        eid=f'ep_gate_fixture_{i:02}';registered.append(dict(r,index=i,episode_id=eid));e=w/'episodes'/eid
        write(e/'result.json',dict(status='PASS',episode_id=eid,actions=1))
        write(e/'declared_plan.json',dict(r,execution_role='main',proposal_sha256=psha,config=dict(time_budget_s=6332,max_actions=2263)))
        files={}
        for name in ('prior_freeze.json','world_generation_receipt.json'):
            p=write(e/name,dict(test_only_metadata=True));files[name]=finalizer.sha(p)
        a=dict(status='PASS',episode_id=eid,missing_required_checks=[],worlds_generated=0,observations_generated=0,new_numerical_integrations=0)
        for dotted in finalizer.FULL_FLAGS:
            section,key=dotted.split('.',1);a.setdefault(section,{})[key]=True
        for section in ('contract','physical_execution','priority','policy','truth','generation','generation_order','preparation_equivalence','numerical','review','scoring','runtime_sources','replay_sources'):
            a.setdefault(section,{})['status']='PASS'
        a['contract'].update(r,execution_role='main',bearing_yz_obligations=40)
        a['policy']['decisions_replayed']=1;a['numerical'].update(probability_pairs=439,all_prefix_views=1)
        a['truth']['static_private_object_sha256']=h(r['seed'])
        a['runtime_sources'].update(complete_manifest_files_checked=1,complete_manifest_sha256=h('manifest'),current_worktree_substituted_for_execution_root=False)
        write(w/'audits'/(eid+'.json'),a)
        write(w/'analysis'/(eid+'.json'),dict(schema_version=summary.SCHEMA,status='PASS',episode_id=eid,execution_role='main',
            world_seed=r['seed'],private_condition=r['private_condition'],arm=r['arm'],action_count=1,proposal_sha256=psha,
            frozen_budget_s=6332,max_requests=2263,input_sha256=files,checkpoints=[{'fraction':f} for f in summary.FRACTIONS]))
        entries.extend(dict(kind=k,index=i,episode=eid,status='PASS',exit_code=0) for k in ('main','audit','analysis'))
    write(w/'registered_matrix.json',dict(status='REGISTERED_BEFORE_MAIN_WORLD_GENERATION',episodes=36,worlds=12,
        proposal_sha256=psha,gate_sha256=finalizer.sha(gate),runs=registered))
    write(w/'ledger.json',dict(status='PASS',cap_cpu_s=288000,postprocessing_reserve_s=7200,finalizer_cpu_limit_s=600,
        charged_cpu_s=10000.,running=0,queued=0,unlaunched=[],source_mismatches=[],entries=entries))
    return w,pp


def test_complete_gate_f01_f02_and_reused_x(gate_fixture):
    w,p=gate_fixture;r=finalizer.inspect_gate(w,p)[0]
    assert r['status']=='PASS',r['errors']
    assert r['successful_required_jobs']==108 and len(r['main_world_static_sha256'])==12
    assert r['x_reuse']['new_x_runs']==0 and r['x_reuse']['original_automatic_workflow_verdict']=='FAIL'


@pytest.mark.parametrize('fault',['missing_job','failed_job','missing_audit','missing_m_check','missing_location_metadata_binding','missing_generation_order','failed_preparation_equivalence','wrong_truth','x_main_scope','missing_x_review','x_sha_mismatch','bad_history_denominator'])
def test_gate_fails_closed(gate_fixture,fault):
    w,p=gate_fixture
    if fault in ('missing_job','failed_job'):
        f=w/'ledger.json';d=json.loads(f.read_text())
        if fault=='missing_job':d['entries'].pop()
        else:d['entries'][0]['status']='FAIL';d['entries'][0]['exit_code']=1
        write(f,d)
    elif fault=='missing_audit':(w/'audits/ep_gate_fixture_00.json').unlink()
    elif fault in ('missing_m_check','missing_location_metadata_binding','missing_generation_order','failed_preparation_equivalence','wrong_truth','x_main_scope'):
        f=w/'audits/ep_gate_fixture_00.json';d=json.loads(f.read_text())
        if fault=='missing_m_check':d['priority']['area_group_permutation_conserved']=False
        elif fault=='missing_location_metadata_binding':d['policy'].pop('complete_location_metadata_binding_checked')
        elif fault=='missing_generation_order':d.pop('generation_order')
        elif fault=='failed_preparation_equivalence':d['preparation_equivalence']['status']='FAIL'
        elif fault=='wrong_truth':d['truth']['static_private_object_sha256']='unpaired'
        else:d['contract']['bearing_yz_obligations']=60
        write(f,d)
    else:
        f=w/'readiness_evidence.json';d=json.loads(f.read_text())
        if fault=='missing_x_review':d.pop('x_review')
        elif fault=='x_sha_mismatch':d['x_review']['sha256']='0'*64
        else:
            target=w/d['baseline_protection']['path'];write(target,dict(status='PASS',historical_counts={},failures=[]))
            d['baseline_protection']['sha256']=finalizer.sha(target)
        write(f,d)
    assert finalizer.inspect_gate(w,p)[0]['status']=='FAIL'


def test_nonzero_but_preexisting_numeric_tolerance_is_accepted():
    old=ROOT/'M3_交付记录/2026-11-12_柱表观先验与有界调度';x=json.loads((old/'bearing_x_functional_v2/summary.json').read_text())
    r=old/'结果验收_2026-11-13/x_review.json';review=json.loads(r.read_text());signoff=json.loads((r.parent/'review_signoff.json').read_text());errors=[]
    assert 0<x['fixed_x_max_absolute_error']<1e-12
    finalizer.check_reused_x(x,review,signoff,finalizer.sha(r),lambda ok,msg:errors.append(msg) if not ok else None)
    assert not errors
    x['fixed_x_max_absolute_error']=1e-12
    finalizer.check_reused_x(x,review,signoff,finalizer.sha(r),lambda ok,msg:errors.append(msg) if not ok else None)
    assert errors
