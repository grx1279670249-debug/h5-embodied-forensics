#!/usr/bin/env python3
"""Fail-closed closeout of 36 new scheduler runs paired with 36 accepted baselines."""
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
from summarize_scheduler_comparison import summarize,ARMS,WORLD_SEEDS,SCHEMA
from baseline_evidence_reader import load_baseline_evidence
CAP=432000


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
    'review.frozen_evaluator_replayed','runtime_sources.before_world_source_identity_verified',
    'scheduler.rail_block_rule_independently_checked','scheduler.station_same_input_rule_preserved',
    'scheduler.accepted_request_failures_counted','scheduler.per_task_scoring_review_rules_preserved',
    'scheduler.complete_scheduler_metadata_binding_checked',
    'baseline.signed_baseline_bound','baseline.same_static_world','baseline.same_public_task',
    'baseline.same_world_geometry_observer_config','baseline.same_numeric_environment',
    'baseline.same_prior_controls','baseline.shared_production_sources_preserved','baseline.pre_action_pairing_receipt_bound')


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
    need(ledger.get('cap_cpu_s')==CAP,'workflow does not preserve operator-set 120 CPU hour cap')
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
    baseline_ref=proposal.get('baseline_reuse',{}).get('index',{})
    need(isinstance(baseline_ref.get('path'),str) and isinstance(baseline_ref.get('sha256'),str),'baseline index needs proposal path/SHA')
    baseline_path=HERE.parents[1]/baseline_ref['path']
    baseline=load_baseline_evidence(baseline_path,expected_index_sha256=baseline_ref['sha256'])
    readiness_baseline=reference(readiness.get('baseline_evidence'),'baseline_evidence')
    need(readiness.get('baseline_evidence',{}).get('sha256')==baseline_ref['sha256']
         and readiness_baseline==baseline['index'],'readiness baseline index differs from proposal-bound accepted index')
    need(proposal.get('new_scheduler',{}).get('mode')=='rail_block4','new main scheduler must be rail_block4')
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
            key=tuple(registered[k] for k in ('private_condition','seed','arm'));old=baseline['entries'][key]
            need(plan.get('scheduler_mode')==m.get('scheduler_mode')==b.get('scheduler_mode')=='rail_block4',eid+' new execution/analysis scheduler differs')
            need(plan.get('baseline_episode_id')==old['entry']['episode_id'] and plan.get('baseline_evidence_sha256')==baseline['index_sha256'],eid+' declared baseline identity/index differs')
            need(at(a,'scheduler.mode')=='rail_block4' and at(a,'baseline.baseline_episode_id')==old['entry']['episode_id'],eid+' scheduler/baseline audit identifies another comparison')
            need(at(a,'truth.static_private_object_sha256')==old['static_private_sha256'],eid+' actual static world changed from accepted baseline')
            need(b.get('paired_truth_sha256')==old['paired_truth_sha256']==old['analysis']['paired_truth_sha256'],eid+' analysis pairs a different actual world')
            need(b.get('baseline_episode_id')==old['entry']['episode_id'] and b.get('baseline_evidence_sha256')==baseline['index_sha256']
                 and b.get('baseline_static_private_sha256')==old['static_private_sha256'],eid+' analysis baseline receipt identity differs')
            need(b.get('priority_sha256')==old['analysis']['priority_sha256'] and b.get('location_controls')==old['analysis']['location_controls'],eid+' comparison changed the location prior')
            pair_path=w/'episodes'/eid/'baseline_pairing_receipt.json';pair=recorded(pair_path)
            need(pair.get('status')=='PASS' and pair.get('before_first_action') is True
                 and pair.get('baseline_episode_id')==old['entry']['episode_id']
                 and pair.get('baseline_evidence_sha256')==baseline['index_sha256']
                 and pair.get('static_private_sha256')==old['static_private_sha256']
                 and pair.get('public_task_sha256')==old['public_task_sha256'],eid+' raw pre-action baseline pairing differs')
            need(at(a,'baseline.pairing_receipt_sha256')==sha(pair_path),eid+' audit does not bind the actual baseline pairing receipt')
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
            for filename in ('prior_freeze.json','world_generation_receipt.json','baseline_pairing_receipt.json'):
                path=w/'episodes'/eid/filename
                need(path.is_file() and b.get('input_sha256',{}).get(filename)==sha(path),eid+' analysis lacks '+filename+' hash')
            for field in FULL_FLAGS:need(at(a,field) is True,eid+' missing full audit flag '+field)
            for field in ('contract','physical_execution','priority','policy','truth','generation','generation_order','preparation_equivalence','scheduler','baseline','numerical','review','scoring','runtime_sources','replay_sources'):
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
        x_reuse=x_reuse,baseline_reuse=baseline['receipt'],comparison_records=72,reused_worlds=12,new_independent_worlds=0,
        scope='36 new rail_block4 trajectories + immutable 36 baseline records + full new audits'),ledger,main,audits,analyses,x,baseline


def render_report(summary,ledger,audits,x):
    actions=sum(a['policy']['decisions_replayed'] for a in audits.values());views=sum(a['numerical']['all_prefix_views'] for a in audits.values())
    lines=['# 区域内批处理与移动开销：同世界调度比较',
        '**技术核查PASS；自动报告复读状态PENDING，待主agent复读。不是M3签收、M4校准或M5正式效果证明。**',
        f"本包新增36个rail_block4回合、36项完整审计和36项分析，共108项新增作业；只读复用此前已签收36个baseline。比较共72条轨迹，但只有12个已见开发世界、每条件4个，并没有新增独立世界样本。新轨迹共{actions}动作、{views}归档数值视图及{439*views}组主/加严概率核查。",
        f"执行方设置本包上限{CAP} CPU秒（120 CPU小时），当前保守计账{ledger['charged_cpu_s']:.3f}秒；7200秒后处理预留已包含。旧baseline CPU账独立保留，没有因复用结果再次作为新实验计费。",
        '唯一计划干预是rail_span内的左右护栏批处理：rail_block4以连续4个已接受请求作为换侧优先触发，失败照常计入；另一侧不可执行时可继续当前侧并保留真实连续计数，它不是每侧4请求硬上限。全区域8请求硬配额、站点规则、同任务评分/复核、费用、观测器、世界和N/P/M先验保持共同合同。站点“同输入规则不变”不等于新旧实际站点轨迹必须一致。',
        '调度方案依据公共路径/费用诊断制定；本比较复用已见世界，因此是描述性开发比较，不构成未见布局/新测试集泛化。',
        'N/P/M仍为中性、工程位置权重及同强度等面积置换。M不是reversed连续生成密度的精确匹配，也不是对应条件oracle。三组全部使用既有S名义计划覆盖。']
    for condition,modes in summary['groups'].items():
        lines.append('## 合成条件 '+condition)
        rows=[]
        for mode,arms in modes.items():
            for arm,g in arms.items():
                c=g['checkpoints']['1.0'];v=c['primary']['all']['pooled_counts']
                rows.append([mode,arm,v['truth'],v['source_detected'],v['correctly_classified'],v['matched'],v['omitted'],c['primary_candidates']['unmatched'],
                    pct(avg(c['costs']['movement_fraction'])),fmt(avg(c['costs']['by_stage_s'].get('movement',{'mean':None})),1)])
        lines.append(table(['调度','先验','真例','来源检出','正确分类','匹配','遗漏','未匹配候选','移动占比世界均值','移动模拟秒均值'],rows))
        rows=[]
        for arm,cps in summary['scheduler_contrasts'][condition].items():
            d=cps['1.0']['descriptive_difference']
            rows.append([arm,fmt(avg(d['primary_source_detection_rate'])*100 if avg(d['primary_source_detection_rate']) is not None else None,2),
                fmt(avg(d['primary_match_recall'])*100 if avg(d['primary_match_recall']) is not None else None,2),
                fmt(avg(d['cost_stage_movement_s']),1),fmt(avg(d['cross_task_movement_s']),1),
                fmt(avg(d['outside_omitted']),2),fmt(avg(d['bearing_current']),2)])
        lines.append(table(['同world同prior：新−旧','来源检出率差/百分点','匹配召回差/百分点','移动秒差','跨任务移动秒差','重点带外遗漏差','支座当前属性差'],rows))
        rows=[]
        for contrast,cps in summary['descriptive_prior_scheduler_interactions'][condition].items():
            d=cps['1.0']['descriptive_difference']
            rows.append([contrast,fmt(avg(d['primary_source_detection_rate'])*100 if avg(d['primary_source_detection_rate']) is not None else None,2),
                fmt(avg(d['primary_match_recall'])*100 if avg(d['primary_match_recall']) is not None else None,2),fmt(avg(d['cost_stage_movement_s']),1)])
        lines.append(table(['prior差的新−旧（描述性差之差）','来源检出率/百分点','匹配召回/百分点','移动模拟秒'],rows))
        lines.append('差之差＝新调度下的prior差−旧调度下同prior差；不能把调度收益直接归因于位置先验，也不进行正式显著性或普适交互结论。每项只有4个世界。')
        rows=[]
        for mode,arms in modes.items():
            for arm,g in arms.items():
                c=g['checkpoints']['1.0'];f=c['first_discovery'];o=c['other_tracks'];rail=o['rails'];rust=o['column_rust'];bearing=o['bearing']
                rows.append([mode,arm,fmt(f['successful_world_first_correct_classification_cost_s']['mean'],1),f['not_correctly_classified'],
                    fmt(avg(o['severe']['positive_area_brier'])),f"{rust['matched']}/{rust['truth']}",
                    f"{rail.get('matched',0)}/{rail.get('truth',0)}",f"{bearing['current_estimated_properties']}/{bearing['required_property_count']}"])
        lines.append(table(['调度','先验','成功者首次正确发现均值/s','未正确分类实例','severe损伤区Brier','rust匹配/真例','护栏匹配/真例','支座当前值/义务'],rows))
    lines.extend(['## 检查点、未发现与证据范围',
        '25/50/75/100%检查点仍为预算截止前最后完整动作前缀，不插值、不作为独立样本。所有原始指标、机会链、遗漏、普通覆盖、属性与其他轨代价，连同新旧每world每prior四个检查点，均保存在summary.json。',
        '未发现时间保持null。新旧首次成本差只在两侧均发现时计算，并保留新独有/旧独有/两侧均未发现标志；首次成本差之差只在四侧均发现时计算。成功者均值不能替代未发现分母。',
        'baseline分析保持旧schema和原字节；索引、签收、原remote manifest、源码、注册矩阵及各原件SHA均核对。从初始私有原件重新构造静态世界和分析配对SHA，从start原件核public task，不能只凭相同seed认为配对成立。',
        '新baseline审计还要求真实静态世界、public task、世界/几何/观察配置、数值环境和prior与旧组一致；不重跑旧36条主轨迹。',
        '## 沿用x与技术边界',
        f"只读沿用此前已验收x功能证据（{x['fixed_current_properties']}属性、原最大数值差{x['fixed_x_max_absolute_error']}m），不新增x回合。新旧主比较仍是20支座y/z共40项义务。",
        '归档439项主/加严概率与输入绑定被核查，不称为重新积分。真实传感器精度、工程等级、停止风险、H5正式贡献和M3整体验收仍未评估。',
        '主agent需复读公共移动成本分解、新旧同world差、prior×scheduler差之差、未发现项、重点带外遗漏和其他轨代价。负结果不删除，报告不预设rail_block4或P优胜。'])
    return '\n\n'.join(lines)+'\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workflow',type=Path,required=True);ap.add_argument('--proposal',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);cpu=time.process_time()
    receipt=dict(schema_version='h5.rail_batch_closeout.v1',technical_verdict='FAIL',report_review_status='PENDING',
        generated_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(HERE),new_worlds=0,new_posteriors=0,
        new_package_cap_cpu_s=CAP,old_package_ledger_separate=True)
    try:
        gate,ledger,mains,audits,analyses,x,baseline=inspect_gate(args.workflow,args.proposal);save(args.output/'gate_check.json',gate)
        if gate['status']!='PASS':
            (args.output/'未完成报告.md').write_text('# 本包尚未完成\n\n**FAIL：必需主回合、完整审计、分析、x功能或源码/资源门禁未全部满足。未发布技术PASS或方法效果结论。**\n\n'+'\n'.join('- '+e for e in gate['errors'])+'\n',encoding='utf8')
            receipt['errors']=gate['errors']
        else:
            summary=summarize(sorted((args.workflow/'analysis').glob('*.json')),load(args.proposal),sha(args.proposal),baseline_bundle=baseline)
            report=render_report(summary,ledger,audits,x)
            usage=resource.getrusage(resource.RUSAGE_SELF)
            if usage.ru_utime+usage.ru_stime>600:raise ValueError('finalizer exceeds its 600 CPU second sublimit')
            save(args.output/'summary.json',summary)
            (args.output/'正式结果简报.md').write_text(report,encoding='utf8')
            receipt.update(technical_verdict='PASS',main_runs=36,full_audits=36,analyses=36,independent_worlds=12,previously_seen_development_worlds=12,new_independent_worlds=0,comparison_records=72,accepted_baseline_runs=36,worlds_per_condition=4,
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
