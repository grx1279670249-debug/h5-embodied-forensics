"""Deterministic report and full raw-history index; independent review is separate."""
import argparse,collections,json,math,time
from pathlib import Path
from contracts import PACKAGE,load,save,file_sha,need,verify_pairing,protection_count

def check_readiness(package):
    package=Path(package);protection=load(package/'preparation_evidence/baseline_protection.json')
    count=protection_count(protection);fixed=load(package/'preparation_evidence/fixed_checks.json')
    need(fixed['status']=='PASS' and fixed['protection_count']==count and fixed['actual_protection_receipt_checked'],'readiness producer/consumer mismatch')
    return dict(status='PASS',checked_protection_files=count,actual_readiness_contract=True,
        inputs={n:file_sha(package/'preparation_evidence'/n) for n in ('baseline_protection.json','fixed_checks.json')},
        matrix_assessed=False)

def metrics(analysis):
    end=next(c for c in analysis['checkpoints'] if c['fraction']==1.)
    p=end['primary']['groups']['all'];coverage=end['ordinary_coverage']['total'];cost=end['costs']['by_stage_s']
    return dict(truth=p['truth'],matched=p['matched'],source_detected=p['source_detected'],correctly_classified=p['correctly_classified'],
        recall=p['match_recall'],unmatched_candidates=end['primary']['unmatched_candidates'],
        required_attributes=p['required_attributes'],compared_attributes=p['compared_attributes'],
        actual_column_search_area_m2=coverage['actual_search_unique_external_area_m2'],
        column_search_coverage=coverage['ordinary_search_coverage_fraction'],
        nominal_requested_search_area_m2=math.fsum(end['nominal_requested_search_area_m2'].values()),
        repeated_search_area_m2=coverage['actual_search_repeat_area_m2'],movement_s=cost.get('movement',0.),
        total_cost_s=math.fsum(cost.values()),acquisition_failures=end['costs']['failures'].get('acquisition_failure',0))

def finalize(workflow,output):
    t=time.process_time();w=Path(workflow);out=Path(output);out.mkdir(exist_ok=False)
    ledger=load(w/'ledger.json');need(ledger['status']=='PASS','cannot finalize failed/incomplete matrix')
    rows=load(w/'registered_matrix.json')['runs'];need(len(rows)==48,'48 rows required')
    need(len(ledger['entries'])==144 and all(e['status']=='PASS' for e in ledger['entries']),'main/audit/analysis incomplete')
    need(collections.Counter(e['kind'] for e in ledger['entries'])==dict(main=48,audit=48,analysis=48),'job kinds differ')
    check_readiness(PACKAGE);protection_count(load(w/'source_protection_after.json'))
    audits=[load(w/'main/audits'/(r['episode_id']+'.json')) for r in rows]
    pairing=verify_pairing(audits,12,48);save(out/'pairing.json',pairing)
    records=[];by_world=collections.defaultdict(dict);histories=[]
    for row in rows:
        eid=row['episode_id'];analysis_path=w/'main/analysis'/(eid+'.json');analysis=load(analysis_path)
        result=load(w/'main/episodes'/eid/'result.json');m=metrics(analysis)
        record=dict(row,metrics=m,termination=result['termination'],
                    secondary_score=next(c['score'] for c in analysis['checkpoints'] if c['fraction']==1.),
                    analysis_sha256=file_sha(analysis_path))
        records.append(record);by_world[str(row['seed'])][row['policy']+'_'+str(row['budget_s'])]=record
        histories.append(dict(episode_id=eid,study_role='development',policy=row['policy'],budget_s=row['budget_s'],
            public_history_directory=str(Path('main/episodes')/eid),public_start='start.json.gz',public_steps='steps/*.delta.json.gz',
            reconstruction='frozen 2026-11-08 step_delta.py / streaming_eval.py',
            private_evaluation_files=['initial_private.json.gz','private.json.gz'],private_files_are_not_policy_inputs=True,
            audit_path='main/audits/'+eid+'.json',audit_sha256=file_sha(w/'main/audits'/(eid+'.json')),
            analysis_path='main/analysis/'+eid+'.json',analysis_sha256=file_sha(analysis_path),
            source_binding_sha256=file_sha(w/'main/episodes'/eid/'source_binding.json')))
    comparisons={};numeric=[k for k,v in records[0]['metrics'].items() if k!='recall']
    for seed,cells in by_world.items():
        def delta(a,b):return {k:cells[a]['metrics'][k]-cells[b]['metrics'][k] for k in numeric}
        comparisons[seed]=dict(B_minus_A_at_6332=delta('B_6332','A_6332'),B_minus_A_at_12663=delta('B_12663','A_12663'),
            A_budget_response=delta('A_12663','A_6332'),B_budget_response=delta('B_12663','B_6332'))
        comparisons[seed]['budget_response_difference']={k:comparisons[seed]['B_budget_response'][k]-comparisons[seed]['A_budget_response'][k] for k in numeric}
    save(out/'per_world_results.json',dict(records=records,comparisons=comparisons,independent_worlds=12,formal_significance_assessed=False))
    save(out/'H5_fixed_history_index.json',dict(status='INDEXED_NOT_MODEL_SELECTED',histories=histories,all_48_runs_retained=True,selection_by_future_method_performance=False,new_H5_experiments_started=False))
    lines=['# 质量与预算可辨识性诊断：自动结果报告','',
        '自动执行与核查范围：12个新开发世界、两策略、两档独立预算，共48回合及48审计、48分析。独立科学审阅待完成。',
        'A为N-S加rail_block4；B为公开C-pier固定路线。差异是完整策略效应，不是单条调度规则的因果效应。',
        '无工程等级或停止安全声明；无正式显著性或实桥泛化声明。零目标回合保留，其召回率未定义。','',
        '| 位置条件 | 策略 | 预算秒 | 世界数 | 正确匹配/全部主目标 | 平均柱搜索覆盖 | 平均移动秒 | 平均总消耗秒 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for condition in ('aligned','uniform','reversed'):
        for policy in ('A','B'):
            for budget in (6332,12663):
                group=[r['metrics'] for r in records if r['private_condition']==condition and r['policy']==policy and r['budget_s']==budget]
                need(len(group)==4,'condition cell incomplete');mean=lambda k:math.fsum(m[k] for m in group)/4
                lines.append(f"| {condition} | {policy} | {budget} | 4 | {sum(m['matched'] for m in group)}/{sum(m['truth'] for m in group)} | {mean('column_search_coverage'):.3%} | {mean('movement_s'):.3f} | {mean('total_cost_s'):.3f} |")
    lines+=['','逐世界策略差、预算差及响应差见per_world_results.json。各回合完整分轨指标、质量曝光、失败、复查、名义/实际覆盖及全部时间检查点见main/analysis。',
        '全桥34任务义务始终保留，但不表示每条轨迹完成全部任务。所有连续真例保留分母；有限登记网格覆盖不代表连续表面完备。',
        '公开质量诊断见冻结输入diagnosis/public_quality.json：0.70/0.75/0.80仅改变固定候选的资格统计，主观察门槛仍为0.75。',
        '后续H5只能从已执行的公开历史构造输入，私有状态仅用于独立评价。本包不自动启动H5算法、停止校准、RL或H6训练。']
    (out/'结果报告.md').write_text('\n'.join(lines)+'\n')
    files={}
    for folder in (w/'main',w/'probes'):
        for f in sorted(folder.rglob('*')):
            if f.is_file():files[str(f.relative_to(w))]=dict(bytes=f.stat().st_size,sha256=file_sha(f))
    save(out/'immutable_run_manifest.json',dict(files=files,file_count=len(files),total_bytes=sum(v['bytes'] for v in files.values()),
        scope='all immutable probe/main episode, audit, analysis and job-log artifacts; mutable controller ledger excluded'))
    save(out/'finalization_receipt.json',dict(technical_verdict='PASS',main=48,audit=48,analysis=48,worlds=12,
        independent_scientific_review='PENDING',matrix_pairing=pairing,raw_manifest_sha256=file_sha(out/'immutable_run_manifest.json'),
        cpu_s=time.process_time()-t,postprocessing_budget_is_reserved_not_double_charged=True))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workflow');ap.add_argument('--output',required=True)
    ap.add_argument('--readiness-only',action='store_true');ap.add_argument('--package-root');a=ap.parse_args()
    if a.readiness_only:save(a.output,check_readiness(Path(a.package_root)))
    else:need(a.workflow,'workflow required');finalize(a.workflow,a.output)
if __name__=='__main__':main()
