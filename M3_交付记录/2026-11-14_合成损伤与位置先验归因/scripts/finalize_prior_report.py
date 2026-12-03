#!/usr/bin/env python3
"""Fail-closed closeout of 36-run static location attribution; reuse accepted x evidence."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
import traceback

HERE=Path(__file__).resolve()
sys.path.insert(0,str(HERE.parent))
from summarize_prior_matrix import summarize,ARMS,WORLD_SEEDS,SCHEMA
CAP=288000


def load(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def at(d,path):
    for k in path.split('.'):
        if not isinstance(d,dict) or k not in d:return None
        d=d[k]
    return d
def fmt(v,n=4):return '未定义' if v is None else f'{v:.{n}f}'
def pct(v):return '未定义' if v is None else f'{v*100:.2f}%'
def avg(v):return v['mean']
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def protection_denominator(record,label,need):
    """Accept the original named historical counters without inventing a field."""
    count=record.get('checked_files')
    if type(count) is int and count>0:
        return dict(format='checked_files',checked_files=count)
    historical=record.get('historical_counts')
    valid=(isinstance(historical,dict) and bool(historical)
           and all(type(n) is int and n>0 for n in historical.values()))
    need(valid,label+' missing positive checked-file or historical-count denominator')
    if not valid:return None
    return dict(format='historical_counts',historical_counts=historical,
                historical_check_count=sum(historical.values()),named_source_count=len(record.get('source_files',{})),
                counts_are_not_claimed_disjoint_unique_files=True)


def check_reused_x(x,review,signoff,review_sha,need):
    """Existing functional tolerance and acceptance evidence; never rerun x."""
    error=x.get('fixed_x_max_absolute_error')
    need(type(error) in (int,float) and math.isfinite(error) and 0<=error<1e-12,
         'inherited ideal x is outside its pre-existing 1e-12 numerical tolerance')
    need(review.get('verdict')=='PASS','inherited x independent review is not PASS')
    numerical=review.get('numerical',{})
    need(numerical.get('preexisting_frozen_functional_tolerance_m')==1e-12
         and numerical.get('maximum_absolute_error_m')==error,'inherited x numerical evidence differs')
    for key in ('all_ideal_physical_bias_and_residual_zero','all_float_operations_recomputed_exactly',
                'all_decimal_rounding_decompositions_exact'):
        need(numerical.get(key) is True,'inherited x review lacks '+key)
    rows=numerical.get('fixed_rows',[])
    need(isinstance(rows,list) and len(rows)==20,'inherited x lacks twenty original measurement checks')
    if len(rows)==20:
        need(max(abs(r['error_m']) for r in rows)==error,'inherited x maximum does not match source rows')
    need(signoff.get('technical_delivery_verdict')=='PASS'
         and signoff.get('remaining_mandatory_delivery_blockers')==[],'prior independent technical sign-off is missing or blocked')
    need(signoff.get('original_automatic_workflow_modified') is False,'prior failed automatic workflow was overwritten')
    need(any(Path(e.get('path','')).name=='x_review.json' and e.get('sha256')==review_sha
             for e in signoff.get('evidence',[])),'prior sign-off does not bind this x review SHA')


FULL_FLAGS=('contract.main_scope_34_tasks','contract.public_condition_seed_isolation','contract.severe_reporting_prior_and_likelihood_preserved',
    'priority.independent_weight_arithmetic','priority.public_geometry_classification_checked',
    'priority.area_group_permutation_conserved','priority.misaligned_nonidentity','priority.legacy_NP_weights_identical','priority.all_priors_frozen_before_reset',
    'policy.exact_production_selector_replay','policy.independent_mask_and_quota_arithmetic','policy.private_condition_seed_fields_absent',
    'policy.complete_location_metadata_binding_checked',
    'truth.initial_final_latents_equal','truth.initial_volatile_lists_empty_at_all_depths',
    'numerical.archived_main_refined_agreement','numerical.actual_report_prior_likelihood_binding',
    'scoring.all_archived_checkpoints_replayed','scoring.frozen_production_evaluator_replay',
    'review.frozen_evaluator_replayed','runtime_sources.before_world_source_identity_verified')


def inspect_gate(workflow,proposal_path):
    w=Path(workflow);proposal=load(proposal_path);ledger=load(w/'ledger.json');errors=[];inputs=[]
    def need(ok,msg):
        if not ok:errors.append(msg)
    def recorded(path):
        d=load(path);inputs.append(dict(path=str(path),sha256=sha(path)));return d
    def checked_receipt(d,label):
        need(d.get('status')=='PASS',label+' is not PASS')
        for key in ('changed','changed_files','missing','missing_files','source_changes','mismatches','failures','errors'):
            if key in d:need(not d[key],label+' records '+key)
    def reference(ref,label):
        need(isinstance(ref,dict) and isinstance(ref.get('path'),str) and isinstance(ref.get('sha256'),str),label+' reference must contain path and SHA')
        if not isinstance(ref,dict) or 'path' not in ref:return {}
        p=Path(ref['path']);p=p if p.is_absolute() else w/p
        need(p.is_file(),label+' referenced evidence missing')
        if not p.is_file():return {}
        need(sha(p)==ref.get('sha256'),label+' evidence SHA differs')
        return recorded(p)
    need(len(proposal.get('runs',[]))==36,'proposal is not the 36-run matrix')
    exact={(c,s,a) for c,seeds in WORLD_SEEDS.items() for s in seeds for a in ARMS}
    need({(r.get('private_condition'),r.get('seed'),r.get('arm')) for r in proposal.get('runs',[])}==exact,'proposal differs from exact 12-world three-arm registration')
    need(ledger.get('status')=='PASS','workflow ledger not final PASS')
    need(ledger.get('cap_cpu_s')==CAP,'workflow does not preserve new 80 CPU hour cap')
    need(ledger.get('postprocessing_reserve_s')==7200 and ledger.get('finalizer_cpu_limit_s')==600,
         'postprocessing/finalizer reservation differs from declared execution workflow')
    charged=ledger.get('charged_cpu_s')
    need(type(charged) in (int,float) and math.isfinite(charged) and 0<=charged<=CAP,'workflow charged CPU missing or above cap')
    need(not ledger.get('running',0) and not ledger.get('queued',0) and not ledger.get('unlaunched',[]),'workflow still running or unlaunched')
    need(not ledger.get('source_mismatches',[]),'workflow source mismatch recorded')
    entries=ledger.get('entries',[]);success=defaultdict(list);failed=[]
    for e in entries:
        need(e.get('kind') in ('main','audit','analysis'),'unknown required job kind')
        need(type(e.get('index')) is int and 0<=e.get('index',-1)<36,'invalid job matrix index')
        if e.get('status')=='PASS' and e.get('exit_code')==0:success[(e['kind'],e['index'])].append(e)
        else:failed.append(e)
    expected={(kind,i) for kind in ('main','audit','analysis') for i in range(36)}
    need(set(success)==expected and all(len(v)==1 for v in success.values()),'36 main + 36 audit + 36 analysis unique successful receipts are required')
    if failed:
        proof=ledger.get('technical_retries',[])
        need(len(failed)<=2 and len(proof)==len(failed),'failed attempts require <=2 explicit technical retry records')
        for e in failed:
            matched=[r for r in proof if r.get('kind')==e.get('kind') and r.get('index')==e.get('index')]
            need(len(matched)==1 and matched[0].get('same_scientific_configuration') is True
                 and matched[0].get('failure_artifacts_retained') is True and matched[0].get('failure_cpu_retained') is True,
                 'technical retry provenance/config/cost proof missing')
    readiness=recorded(w/'readiness_evidence.json');checked_receipt(readiness,'readiness')
    x=reference(readiness.get('x_result'),'x_result');checked_receipt(x,'x functional result')
    need(x.get('fixed_current_properties')==60 and x.get('ideal_x_only') is True,'20-bearing ideal x/y/z function did not provide 60 properties')
    need(at(x,'yz_compatibility.status')=='PASS' and at(x,'yz_compatibility.measurements_identical') is True
         and at(x,'yz_compatibility.all_twenty_yz_latents_identical') is True,'legacy y/z compatibility not established')
    need(x.get('main_seeds_used')==[] and x.get('main_trials_started')==0,'x function used main seeds/trials')
    need(type(x.get('fixed_requests')) is int and x['fixed_requests']<=40 and type(x.get('boundary_fixtures')) is int and x['boundary_fixtures']<=12,'x function scope exceeded')
    x_review=reference(readiness.get('x_review'),'x_review')
    x_signoff=reference(readiness.get('x_signoff'),'x_signoff')
    reuse=proposal.get('x_reuse',{})
    for name,key in [('summary','x_result'),('review','x_review'),('signoff','x_signoff')]:
        spec=reuse.get(name,{});ref=readiness.get(key,{})
        need(isinstance(spec,dict) and isinstance(spec.get('path'),str) and isinstance(spec.get('sha256'),str)
             and len(spec.get('sha256',''))==64 and ref.get('sha256')==spec.get('sha256'),
             'reused x '+name+' is not bound to the new proposal')
    check_reused_x(x,x_review,x_signoff,readiness.get('x_review',{}).get('sha256'),need)
    x_reuse=dict(status='PASS',new_x_runs=0,summary_sha256=at(readiness,'x_result.sha256'),
        review_sha256=at(readiness,'x_review.sha256'),signoff_sha256=at(readiness,'x_signoff.sha256'),
        original_automatic_workflow_verdict=x_signoff.get('original_automatic_workflow_verdict'),
        prior_independent_functional_signoff=True,original_failure_preserved=True)
    before=reference(readiness.get('baseline_protection'),'baseline_protection');checked_receipt(before,'baseline protection')
    after=recorded(w/'source_protection_after.json');checked_receipt(after,'post-workflow source protection')
    for d,label in [(before,'baseline protection'),(after,'post-workflow source protection')]:
        protection_denominator(d,label,need)
    main_gate=recorded(w/'main_gate.json');checked_receipt(main_gate,'pre-main resource gate')
    need(main_gate.get('main_authorized') is True,'main launch not authorized by probe gate')
    need(main_gate.get('proposal_sha256')==sha(proposal_path),'probe gate proposal differs')
    forecast=main_gate.get('forecast_total_cpu_s')
    need(type(forecast) in (int,float) and math.isfinite(forecast) and forecast<=CAP,'full run+audit resource forecast missing or above cap')
    registration=recorded(w/'registered_matrix.json')
    need(registration.get('status')=='REGISTERED_BEFORE_MAIN_WORLD_GENERATION'
         and registration.get('episodes')==36 and registration.get('worlds')==12,'registered main matrix envelope differs')
    need(registration.get('proposal_sha256')==sha(proposal_path)
         and registration.get('gate_sha256')==sha(w/'main_gate.json'),'registered matrix lacks proposal/gate hash binding')
    registered_rows=registration.get('runs',[])
    need(len(registered_rows)==36,'registered main matrix missing combinations')
    indexed={r.get('index'):r for r in registered_rows}
    need(set(indexed)==set(range(36)) and len(indexed)==len(registered_rows),'registered main indices duplicated/missing')
    main={};audits={};analyses={};names=set();bindings=defaultdict(set)
    for i,registered in enumerate(proposal.get('runs',[])):
        if any(len(success.get((kind,i),[]))!=1 for kind in ('main','audit','analysis')):continue
        jobs=[success[(kind,i)][0] for kind in ('main','audit','analysis')];ids={e.get('episode') for e in jobs}
        need(len(ids)==1 and all(isinstance(x,str) and x.startswith('ep_') and Path(x).name==x for x in ids),f'index {i}: neutral episode identity differs across jobs')
        if len(ids)!=1:continue
        eid=next(iter(ids));names.add(eid)
        declared=indexed.get(i,{})
        need(declared.get('episode_id')==eid and {k:declared.get(k) for k in ('private_condition','seed','arm')}==registered,
             eid+' neutral ID/combination differs from preregistered matrix')
        try:
            m=recorded(w/'episodes'/eid/'result.json');plan=recorded(w/'episodes'/eid/'declared_plan.json')
            a=recorded(w/'audits'/(eid+'.json'));b=recorded(w/'analysis'/(eid+'.json'))
            main[eid]=m;audits[eid]=a;analyses[eid]=b
            need(all(d.get('status')=='PASS' and d.get('episode_id')==eid for d in (m,a,b)),eid+' artifact not PASS or wrong episode')
            triple={k:plan.get(k) for k in ('private_condition','seed','arm')}
            need(triple==registered and plan.get('execution_role')=='main',eid+' main declaration differs from registered index')
            need(plan.get('proposal_sha256')==sha(proposal_path),eid+' declared proposal hash differs')
            need(plan.get('config')==dict(time_budget_s=6332,max_actions=2263),eid+' main execution limits differ')
            need(all(a.get('contract',{}).get(k)==registered[k] for k in ('private_condition','seed','arm')),eid+' audit identifies another condition/seed/arm')
            need(at(a,'contract.execution_role')=='main' and at(a,'contract.bearing_yz_obligations')==40,eid+' x/preparation leaked into main scope')
            need(a.get('missing_required_checks')==[],eid+' incomplete or unspecified full-audit scope')
            need(b.get('schema_version')==SCHEMA and b.get('execution_role')=='main'
                 and b.get('arm')==registered['arm'] and b.get('private_condition')==registered['private_condition']
                 and b.get('world_seed')==registered['seed'],eid+' analysis identity/schema differs')
            need(b.get('proposal_sha256')==sha(proposal_path) and b.get('frozen_budget_s')==6332
                 and b.get('max_requests')==2263,eid+' analysis proposal/budget differs')
            need([c.get('fraction') for c in b.get('checkpoints',[])]==[.25,.5,.75,1.],eid+' missing ordered budget analysis')
            for filename in ('prior_freeze.json','world_generation_receipt.json'):
                path=w/'episodes'/eid/filename
                need(path.is_file() and b.get('input_sha256',{}).get(filename)==sha(path),eid+' analysis lacks '+filename+' hash')
            for field in FULL_FLAGS:need(at(a,field) is True,eid+' missing full audit flag '+field)
            for field in ('contract','physical_execution','priority','policy','truth','generation','generation_order','preparation_equivalence','numerical','review','scoring','runtime_sources','replay_sources'):
                need(at(a,field+'.status')=='PASS',eid+' audit component did not PASS: '+field)
            need(at(a,'runtime_sources.complete_manifest_files_checked') and at(a,'runtime_sources.complete_manifest_sha256'),eid+' complete original execution source binding missing')
            need(at(a,'runtime_sources.current_worktree_substituted_for_execution_root') is False,eid+' audit substituted current source tree')
            need(all(a.get(k)==0 for k in ('worlds_generated','observations_generated','new_numerical_integrations')),eid+' audit generated new science')
            need(at(a,'policy.decisions_replayed')==m.get('actions')==b.get('action_count'),eid+' action counts differ')
            need(at(a,'numerical.probability_pairs')==439*at(a,'numerical.all_prefix_views'),eid+' archived 439 probability accounting differs')
            bindings[registered['seed']].add(at(a,'truth.static_private_object_sha256'))
        except Exception as exc:errors.append(f'{eid}: {exc}')
    need(len(names)==36 and len(bindings)==12 and all(len(s)==1 and None not in s for s in bindings.values()),'paired main world count or static truth binding differs')
    for directory in ('audits','analysis'):
        need({p.stem for p in (w/directory).glob('*.json')}==names,directory+' has missing or extra episode receipts')
    return dict(status='PASS' if not errors else 'FAIL',errors=errors,successful_required_jobs=len(success),retained_failed_attempts=len(failed),
        artifact_bindings=inputs,ledger_sha256=sha(w/'ledger.json'),proposal_sha256=sha(proposal_path),
        full_audit_flags=list(FULL_FLAGS),main_world_static_sha256={str(k):sorted(v) for k,v in bindings.items()},
        x_reuse=x_reuse,scope='36-run static location attribution + full archived audits + inherited accepted x evidence'),ledger,main,audits,analyses,x


def render_report(summary,ledger,audits,x):
    labels={'aligned':'合成位置条件：带内/外3:1','uniform':'合成位置条件：带内/外1:1','reversed':'合成位置条件：带内/外1:3'}
    action_count=sum(a['policy']['decisions_replayed'] for a in audits.values());views=sum(a['numerical']['all_prefix_views'] for a in audits.values())
    lines=['# 合成损伤与位置先验归因：三组静态对照结果简报',
        '**技术核查PASS；本文为自动生成，复读状态PENDING，待主agent核对。它不是M3签收、M4校准或M5正式效果结论。**',
        f"36主回合、36完整审计和36分析均通过。共有12个独立世界，每个私有条件4个世界；三臂和四预算检查点均是配对派生。累计回放{action_count}个实际动作，核对{views}个归档数值视图及{439*views}组主/加严概率。",
        f"执行方设置的本包独立保守资源账为{ledger['charged_cpu_s']:.3f}/{CAP} CPU秒（{ledger['charged_cpu_s']/3600:.3f}/80 CPU小时），已含7200秒后处理预留，未使用预留不代表已实际消耗。上一包计算账独立保留。收尾进程真实CPU另列在收据中，使用既有预留，不再次加到charged_cpu_s；控制器另核对自身与报告等后处理合计不超过预留。",
        '主目标仅六柱crack/spall。柱底1m和柱顶0.5m并集、带内/外3:1均为声明的合成设置；PWRI提供检查位置依据，并未提供这些数值概率。护栏和rust没有新增工程热点。',
        'N/P为中性/工程位置权重，M为在每柱精确等面积组内置换P权重的对照，不是刚性几何错位。N-S/P-S/M-S全部采用同一已冻结名义计划覆盖和几何去重；固定S用于控制单变量并继承原N-S/P-S基础比较，不是按本批效果选覆盖模式。区域最多8个接受请求、失败计数、轮转指针持久化及其他执行条件在三组间相同。',
        'M不是reversed生成条件中连续位置密度的精确匹配，只是与P同强度的等面积置换参照；不能把N/P/M理解为三种生成条件各自的oracle或已知最优策略。']
    controls=summary.get('location_controls',{}).get('per_task',{})
    if controls:
        rows=[]
        for tid,d in sorted(controls.items()):
            mass=d['mass_in_original_hotspot']
            rows.append([tid,fmt(mass['N']),fmt(mass['P']),fmt(mass['M']),d['changed_weight_points'],
                         fmt(d['high_weight_overlap_area_m2']),fmt(d['high_weight_jaccard_area'])])
        lines.extend(['## 公开位置权重的实际置换',
            table(['任务','N原重点带权重和','P原重点带权重和','M原重点带权重和','权重变化点数','P/M高权重交叠面积/m²','面积Jaccard'],rows),
            '这些量只描述生成世界前冻结的公开权重表。M在每柱精确等面积组内置换P的权重，保持组内权重多重集及总和；不能称为固定距离平移，也不保证周向对称。实体、坐标、候选和观察器未因M而移动。非热点区域保留正权重，nonexternal仍为未诊断义务。'])
    for condition,arms in summary['groups'].items():
        lines+=['## '+labels.get(condition,condition),'以下计数是本条件四个世界的合计；比例、费用及Brier世界均值另标。不同条件真例数量可能不同，不能只用合计发现数比较先验适用性。']
        rows=[]
        for arm,g in arms.items():
            c=g['checkpoints']['1.0'];p=c['primary']['all']['pooled_counts'];cand=c['primary_candidates']
            rows.append([arm,p['truth'],p['source_detected'],p['correctly_classified'],p['matched'],p['omitted'],cand['unmatched'],
                         f"{p['compared_attributes']}/{p['required_attributes']}",pct(c['primary']['all']['world_rates']['match_recall']['mean'])])
        lines.append(table(['臂','真例','来源检出','正确分类','终态匹配','遗漏','未匹配候选','属性可用/义务','匹配召回世界均值'],rows))
        rows=[]
        for arm,g in arms.items():
            c=g['checkpoints']['1.0'];cov=c['ordinary_unweighted_search_coverage'];f=c['first_discovery']
            rows.append([arm,pct(avg(cov['ordinary_search_coverage_fraction'])),fmt(avg(cov['actual_search_repeat_area_m2']),2),
                f"{f['worlds_with_any_correct_classification']}/{f['worlds_with_primary_truth']}",
                fmt(f['successful_world_first_correct_classification_cost_s']['mean'],1),f['not_correctly_classified'],
                fmt(avg(c['elapsed_s']),1),pct(avg(c['costs']['movement_fraction']))])
        lines.append(table(['臂','普通external覆盖均值','重复搜索面积均值/m²','有正确发现世界/有真例世界','成功者首次正确发现均值/s','未正确分类实例','实际模拟秒均值','移动占比均值'],rows))
        lines.append('首次成本均值只针对已发现者，必须与未发现数量一起读取；未发现时间保留null，未作为零或实际发生在预算末端的事件。这里没有计算精确首次匹配时间。重复覆盖是面积重访，不自动等同于无效证据。')
        rows=[]
        for contrast,cps in summary['paired_contrasts'][condition].items():
            d=cps['1.0']['descriptive_difference']
            rows.append([contrast,fmt(avg(d['primary_source_detection_rate'])*100 if avg(d['primary_source_detection_rate']) is not None else None,2),
                fmt(avg(d['primary_match_recall'])*100 if avg(d['primary_match_recall']) is not None else None,2),
                fmt(avg(d['primary_unmatched_candidates']),2),fmt(avg(d['outside_omitted']),2)])
        lines.append(table(['同世界左臂减右臂','来源检出率差/百分点','匹配召回差/百分点','未匹配候选差','带外遗漏差'],rows))
        lines.append('每项只有四个世界的描述性配对差，没有p值、正式显著性或总体优胜判断；零真例分母未定义。正负差需要按指标方向分别解释。P−N、P−M、M−N的逐世界差值和全部四个检查点见summary.json；本包没有S/F交互实验。')
        rows=[]
        for arm,g in arms.items():
            c=g['checkpoints']['1.0'];o=c['other_tracks'];r=o['column_rust'];rail=o['rails'];b=o['bearing']
            rows.append([arm,fmt(avg(o['severe']['positive_area_brier'])),fmt(avg(o['severe']['column_event_brier'])),
                         f"{r['matched']}/{r['truth']}",f"{rail.get('matched',0)}/{rail.get('truth',0)}",
                         f"{b['current_estimated_properties']}/{b['required_property_count']}"])
        lines.append(table(['臂','severe损伤区Brier均值↓','柱事件Brier均值↓','柱rust匹配/真例','护栏匹配/真例','支座当前值/义务'],rows))
    lines+=['## 四个预算检查点与完整机会链',
        '每回合按25/50/75/100%预算提取不超过截止费用的最后完整动作前缀，不插值；提前终止后沿用终态。这些点不是独立重复样本。完整检查点结果保存在summary.json，逐实例目录机会和首次发现成本在analysis中。',
        '完整目录机会按真实连续实例中心及当前质量门槛核对，不用最近登记点代替，也不新增footprint完整覆盖假设。实际来源检出/正确分类与终态类别约束空间匹配分别保存；偶然空间匹配不能冒充真实来源支持。',
        '普通覆盖不使用prior权重，分母是公开external登记面积；完整柱面及nonexternal未诊断面积另列。先验加权覆盖没有被用作主要成功指标。',
        '## 支座x独立功能支线',
        f"复用11月12日已验收的支座功能支线：固定{ x['fixed_requests'] }次请求、{x['fixed_current_properties']}项当前属性，另有{x['boundary_fixtures']}个边界夹具。x理想夹具最大绝对误差为{x['fixed_x_max_absolute_error']}m，旧y/z量测与潜变量兼容检查通过。",
        '本包未重新运行x；其原摘要、独立x_review及旧签收SHA均受新proposal/readiness绑定。原自动流程FAIL与后续独立功能签收PASS分别保留，不把旧自动流程改写为PASS。该历史结果只验证名义差扣除、方向、三维能力与参照门禁、来源/失败/重复/冲突及分母接口。x固定偏差和残差为零的理想夹具不提供真实传感器精度或工程容差结论。36主回合仍只有旧y/z每回合40项义务，未把x混入先验比较。',
        '## 技术证据与结论边界',
        '- 主回合的完整源码清单在世界生成前冻结，实际运行目录、导入路径及审计重放源码已与该清单核对；不是用当前工作树代替原始执行树。基线与执行后源码保护均PASS。',
        '- 公开策略和全部评分检查点采用冻结生产实现重放，不称为独立重写算法；搜索掩码与8请求配额另有独立算术核对。',
        '- 439项主/加严概率与实际报告、先验和似然归档逐视图核对；本次没有重新积分。',
        '- 匹配/中性/反向真值为受控合成条件，只说明在所声明条件下的行为，不证明真实震后病害服从3:1。条件内n=4仍是开发试验，不能提供普适优胜或风险保证，负结果和零分母保留。',
        '- 工程等级、确认/停止风险、H5正式贡献、H6与M3整体验收均为NOT_ASSESSED。没有自动勾选里程碑或启动下一包。',
        '- 原链双端回收完整性以单独传输与SHA收据为准，本报告不将服务器有文件等同于本地完整镜像。',
        '## 待复读事项',
        '主agent需复读每条件的四世界配对结果、首次发现未定义项、带外遗漏及其他任务代价；解释差值时同时考虑统计分母与方向。自动报告不预设P-S胜出，也不因出现负结果改变实验参数。']
    return '\n\n'.join(lines)+'\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workflow',type=Path,required=True);ap.add_argument('--proposal',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);cpu=time.process_time()
    receipt=dict(schema_version='h5.column_location_attribution_closeout.v1',technical_verdict='FAIL',report_review_status='PENDING',
        generated_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(HERE),new_worlds=0,new_posteriors=0,
        new_package_cap_cpu_s=CAP,old_package_ledger_separate=True)
    try:
        gate,ledger,mains,audits,analyses,x=inspect_gate(args.workflow,args.proposal);save(args.output/'gate_check.json',gate)
        if gate['status']!='PASS':
            (args.output/'未完成报告.md').write_text('# 本包尚未完成\n\n**FAIL：必需主回合、完整审计、分析、x功能或源码/资源门禁未全部满足。未发布技术PASS或方法效果结论。**\n\n'+'\n'.join('- '+e for e in gate['errors'])+'\n',encoding='utf8')
            receipt['errors']=gate['errors']
        else:
            summary=summarize(sorted((args.workflow/'analysis').glob('*.json')),load(args.proposal),sha(args.proposal))
            report=render_report(summary,ledger,audits,x)
            usage=resource.getrusage(resource.RUSAGE_SELF)
            if usage.ru_utime+usage.ru_stime>600:raise ValueError('finalizer exceeds its 600 CPU second sublimit')
            save(args.output/'summary.json',summary)
            (args.output/'正式结果简报.md').write_text(report,encoding='utf8')
            receipt.update(technical_verdict='PASS',main_runs=36,full_audits=36,analyses=36,independent_worlds=12,worlds_per_condition=4,
                           inherited_x_evidence='PASS',new_x_runs=0,baseline_and_post_source_protection='PASS',ledger_charged_cpu_s=ledger['charged_cpu_s'])
    except Exception:
        receipt['traceback']=traceback.format_exc()
        (args.output/'未完成报告.md').write_text('# 本包尚未完成\n\n**FAIL：自动收尾未完成，不发布PASS。**\n\n```text\n'+receipt['traceback']+'\n```\n',encoding='utf8')
    usage=resource.getrusage(resource.RUSAGE_SELF)
    receipt['finalizer_cpu_s']=usage.ru_utime+usage.ru_stime
    if 'ledger' in locals():
        receipt['ledger_charged_cpu_s']=ledger.get('charged_cpu_s')
        receipt['postprocessing_reserve_s']=ledger.get('postprocessing_reserve_s')
        receipt['resource_accounting']='actual finalizer CPU is within the already charged postprocessing reserve; do not add it again'
        receipt['controller_postprocessing_total_check']='PENDING_CONTROLLER_FINAL_RECEIPT'
        if ledger.get('charged_cpu_s',CAP+1)>CAP or receipt['finalizer_cpu_s']>600:
            receipt['technical_verdict']='FAIL'
            if (args.output/'正式结果简报.md').exists():(args.output/'正式结果简报.md').rename(args.output/'结果简报_资源门禁未通过.md')
            (args.output/'未完成报告.md').write_text('# 本包尚未完成\n\nFAIL：总账或收尾CPU超出执行方设置的上限。\n',encoding='utf8')
    receipt['artifacts']={p.name:sha(p) for p in args.output.iterdir() if p.is_file()}
    save(args.output/'finalization_receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('technical_verdict','report_review_status','finalizer_cpu_s')}))
    return 0 if receipt['technical_verdict']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
