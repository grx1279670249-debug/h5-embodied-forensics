"""Execute the approved, paired two-action synthetic condition prototype.

All scenarios and directed controls are frozen before any world is sampled.
Private truth is used only by the separate descriptive scoring stage.
"""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import math

from forensics.evidence.h5_condition_provenance import ConditionLedger
from forensics.inference.h5_condition import infer, CENTRE_CONDITION_MODEL
from forensics.inference.h5_condition_reference import infer_reference
from forensics.sim.h5_condition_env import ConditionSequentialEnv, ConditionSequentialConfig
from forensics.sim.h5_condition_world import ConditionWorld
from .h5_condition_math_checks import run_math_checks
from .h5_offline_delivery import (COMPARISONS, DEFAULT_FIXTURES, _call, _compare,
                                 _environment, _json_bytes, _sha256, _write_json)
from .h5_sequential_delivery import _stage_checks, _private_paths, SOURCE_SHA256, TARGETS

V, Q = 'visual_action_0004', 'condition_action_0004'
SEEDS = tuple(range(21000,21020))


def _success():
    return {i:{'route':.999,'acquisition':.999} for i in (1,2)}


def _plans():
    natural=[]
    for i,seed in enumerate(SEEDS):
        for arm,actions in [('VV',[V,V]),('VQ',[V,Q])]:
            natural.append({'id':f'pair_{i:04d}_{arm}', 'pair':f'pair_{i:04d}',
                            'arm':arm, 'seed':seed, 'actions':actions, 'config':{},
                            'reset':{}, 'kind':'natural_development',
                            'condition_model':copy.deepcopy(CENTRE_CONDITION_MODEL)})
    fixtures=[]

    def add(purpose,actions,reset=None,config=None,model=None,**extra):
        i=len(fixtures)
        fixtures.append({'id':f'fixture_{i:04d}', 'seed':31000+i, 'purpose':purpose,
                         'kind':'directed_contract_fixture','actions':actions,
                         'config':config or {}, 'reset':reset or {},
                         'condition_model':copy.deepcopy(model or CENTRE_CONDITION_MODEL), **extra})

    def controls(e=True,m=False,c=False,b=False,q='supports_condition'):
        row=CENTRE_CONDITION_MODEL['base_table']['degraded' if c else 'normal']['eligible' if e else 'ineligible']
        probs=[Decimal(v) for v in row]
        index=['supports_condition','opposes_condition','unresolved'].index(q)
        middle=float(sum(probs[:index],Decimal(0))+probs[index]/2)
        return {'execution_uniform_overrides':_success(),
                'cell_overrides':{p:{'b':b,'e':e,'m':m} for p in TARGETS},
                'source_degraded_override':c,
                'observation_uniform_overrides':{1:{p:{'eligibility_rejection':.5,
                    'ordinary_admission':.025,'background_classification':.05,
                    'ineligible_mimic_trigger':.25,'eligible_mimic_trigger':.4,
                    'base_classification':.5} for p in TARGETS}},
                'condition_uniform_overrides':{2:{p:{'mimic_trigger':.75,'classification':middle} for p in TARGETS}}}

    for e,q in [(True,'supports_condition'),(True,'opposes_condition'),(True,'unresolved'),
                (False,'opposes_condition'),(False,'supports_condition')]:
        add(f'condition_e{int(e)}_{q}',[V,Q],controls(e=e,q=q),expected_q=q)
    for b in (False,True):
        reset=controls(e=False,m=True,b=b)
        reset['condition_uniform_overrides']={2:{p:{'mimic_trigger':.25} for p in TARGETS}}
        add('shared_mimic_pair_'+str(int(b)),[V,Q],reset,expected_q='supports_condition',
            identical_public_pair='mimic_truth_pair')
    fixtures[-1]['seed']=fixtures[-2]['seed']
    add('source_degraded_two_targets',[V,Q],controls(c=True,q='unresolved'),expected_q='unresolved')
    fail=_success();fail[1]['route']=0
    add('visual_failed_q_only',[V,Q],{'execution_uniform_overrides':fail})
    add('zero_condition_targets',['condition_action_0001'],{'execution_uniform_overrides':_success()})
    fail=_success();fail[1]['route']=0
    add('condition_route_abort',[Q],{'execution_uniform_overrides':fail})
    fail=_success();fail[1]['acquisition']=0
    add('condition_capture_failure',[Q],{'execution_uniform_overrides':fail})
    add('condition_processing_budget',[V,Q],{'execution_uniform_overrides':_success()},
        {'time_budget_s':15.775},expected_end='budget_exhausted')
    add('condition_processing_exception',[V,Q],{'execution_uniform_overrides':_success()},
        expected_end='execution_error',inject_condition_error=True)
    null=copy.deepcopy(CENTRE_CONDITION_MODEL);null['mimic_trigger']='0'
    for source in null['base_table'].values():
        for key in source:source[key]=['0.80','0.10','0.10']
    add('uninformative_condition',[V,Q],{'execution_uniform_overrides':_success()},model=null)
    for h in ('0','1'):
        model=copy.deepcopy(CENTRE_CONDITION_MODEL);model['mimic_trigger']=h
        add('mimic_endpoint_'+h,[V,Q],controls(e=False,m=True),model=model)
    return {'natural':natural,'fixtures':fixtures}


def _condition_private_paths(value,prefix=''):
    extra={'source_degraded','condition_observations','condition_uniform_overrides',
           'pair_seed','private_sampling_key','sampling_key'}
    found=[]
    if isinstance(value,dict):
        for key,item in value.items():
            path=prefix+'/'+str(key)
            allowed_probability = (key == 'source_degraded' and prefix.endswith('/posterior/global')
                                   and type(item) in (int,float) and math.isfinite(item) and 0 <= item <= 1)
            if key in extra and not allowed_probability:found.append(path)
            found.extend(_condition_private_paths(item,path))
    elif isinstance(value,list):
        for i,item in enumerate(value):found.extend(_condition_private_paths(item,prefix+'/'+str(i)))
    return found


def _numeric(snapshot,destination,label):
    if snapshot['status']!='ready':
        answer={'label':label,'status':'blocked_as_recorded','passed':snapshot['posterior'] is None,
                'projection_status':snapshot['projection']['status'],
                'issues':snapshot['projection']['issues'],'route_calls':0}
    else:
        payload=snapshot['projection']['payload']
        ids={p['id'] for p in payload['visual']['scope']['patches']}
        routes={'main':_call(infer,payload),'refined':_call(infer,payload,refined=True),
                'decimal60':_call(infer_reference,payload,precision=60),
                'decimal80':_call(infer_reference,payload,precision=80)}
        comparisons=[{'comparison':name,**_compare(routes[a]['result'],routes[b]['result'],threshold,ids)}
                     for name,a,b,threshold in COMPARISONS]
        online=_compare(snapshot['posterior'],routes['main']['result'],'0',ids)
        answer={'label':label,'status':'checked','passed':online['passed'] and all(x['passed'] for x in comparisons),
                'visual_reports':len(payload['visual']['reports']),'condition_reports':len(payload['condition_reports']),
                'payload_sha256':hashlib.sha256(_json_bytes(payload)).hexdigest(),
                'online_vs_fresh_main':online,'comparisons':comparisons,'routes':routes,'route_calls':4}
    _write_json(destination/(label+'.json'),answer)
    return {k:v for k,v in answer.items() if k!='routes'}


def _replay(base,model,episode):
    ledger=ConditionLedger(copy.deepcopy(base),condition_model=model)
    ids={p['id'] for p in base['scope']['patches']}
    initial=ledger.infer_snapshot(); expected=episode['start']['provenance_snapshot']
    checks=[{'name':'initial_snapshot','passed': initial['projection']==expected['projection']
             and _compare(initial['posterior'],expected['posterior'],'0',ids)['passed']}]
    ends={r['delivery_range']['last']:r['provenance_snapshot'] for r in episode['records']}
    for row in episode['deliveries']:
        receipt=ledger.receive(row['message_id'],row['record'])
        checks.append({'name':'receipt','sequence':row['sequence'],'passed':receipt['status']==row['status']})
        if row['sequence'] in ends:
            expected=ends[row['sequence']]; actual=ledger.infer_snapshot()
            same=all(actual['projection'][key]==expected['projection'][key] for key in ('payload','counts','issues'))
            same &= actual['status']==expected['status']
            same &= (_compare(actual['posterior'],expected['posterior'],'0',ids)['passed']
                     if expected['status']=='ready' else actual['posterior'] is expected['posterior'] is None)
            checks.append({'name':'action_snapshot','sequence':row['sequence'],'passed':bool(same)})
    return {'passed':all(c['passed'] for c in checks),'checks':checks,'final_projection':ledger.project()}


def run_episode(plan,base,output):
    output=Path(output)
    env=ConditionSequentialEnv(copy.deepcopy(base),condition_model=plan['condition_model'],
                               config=ConditionSequentialConfig(**plan['config']))
    start=env.reset(plan['seed'],episode_id=plan['id'],**copy.deepcopy(plan['reset']))
    start['execution_script']=list(plan['actions']);start['task']['main_script']=list(plan['actions'])
    start['script_basis']='predeclared_runner_protocol_not_posterior_feedback'
    if plan.get('inject_condition_error'):
        original=env._world.observe_condition
        def faulty(acq,pid,quality,**kw):
            if pid==TARGETS[1]:raise RuntimeError('private condition failure fixture')
            return original(acq,pid,quality,**kw)
        env._world.observe_condition=faulty
    _write_json(output/'public/start.json',start)
    _write_json(output/'private/plan.json',plan)
    numeric=[_numeric(start['provenance_snapshot'],output/'checks/numerical','prefix_0000')]
    records=[]; checks=[]
    for i,action in enumerate(plan['actions'],1):
        row=env.step({'action_id':action});records.append(row)
        checks.extend({'step':i,**c} for c in _stage_checks(row))
        _write_json(output/'public/actions'/f'{i:04d}.json',row)
        numeric.append(_numeric(row['provenance_snapshot'],output/'checks/numerical',f'prefix_{i:04d}'))
        if row['ended']:break
    end=env.finish()
    episode={'start':start,'records':records,'end':end,'deliveries':env.deliveries(),
             'private':env.private_snapshot()}
    _write_json(output/'public/end.json',end)
    _write_json(output/'public/provenance_deliveries.json',episode['deliveries'])
    _write_json(output/'public/provenance_audit.json',env.ledger.audit())
    _write_json(output/'public/snapshots.json',env.ledger.snapshots())
    _write_json(output/'private/truth_and_sampler_audit.json',episode['private'])
    replay=_replay(base,plan['condition_model'],episode)
    _write_json(output/'checks/replay.json',replay)
    public={k:v for k,v in episode.items() if k!='private'}
    forbidden=_private_paths(public)+_condition_private_paths(public)
    checks.append({'name':'no_private_fields_in_public','passed':not forbidden,'paths':forbidden})
    checks.append({'name':'planned_script_and_termination','passed':
        [r['execution']['action_id'] for r in records]==plan['actions']
        and end['end_reason']==plan.get('expected_end','sequence_exhausted')
        and end['completion_claim'] is None and not end['full_task_complete']})
    executions=[d['record'] for d in episode['deliveries'] if d['record']['kind']=='execution']
    cost=sum((Decimal(r['cost_s']) for r in executions),Decimal(0))
    checks.append({'name':'one_final_cost_per_action','passed':len(executions)==len(records)
                  ==len({r['id'] for r in executions}) and abs(cost-Decimal(str(end['simulated_s'])))<Decimal('1e-9')})
    if plan.get('expected_q'):
        actual=[r['condition_outcome'] for row in records for r in row['reports'] if 'condition_outcome' in r]
        checks.append({'name':'predeclared_condition_outcome','passed':actual==[plan['expected_q']]*2})
    purpose=plan.get('purpose')
    last=records[-1]
    if purpose=='condition_processing_budget':
        checks.append({'name':'captured_pending_no_q','passed':last['acquisition']['status']=='captured'
                      and not last['reports'] and last['provenance_snapshot']['status']=='pending'
                      and abs(end['simulated_s']-15.375)<1e-9})
    if purpose=='zero_condition_targets':
        checks.append({'name':'zero_targets_paid_not_measured','passed':len(last['quality_rows'])==144
                      and last['reports']==last['target_ids']==[] and last['execution']['cost_s']['processing']==.8})
    if purpose=='condition_route_abort':
        checks.append({'name':'route_failure_has_no_capture','passed':last['acquisition'] is None and end['simulated_s']==.5})
    if purpose=='condition_capture_failure':
        checks.append({'name':'capture_failure_has_no_measurement','passed':last['acquisition']['status']=='failed'
                      and last['reports']==[] and last['execution']['cost_s']['processing']==0})
    if purpose=='condition_processing_exception':
        checks.append({'name':'partial_q_never_published','passed':last['reports']==[]
                      and last['provenance_snapshot']['posterior'] is None
                      and last['execution']['cost_s']['processing']==.8})
    if purpose=='visual_failed_q_only':
        payload=last['provenance_snapshot']['projection']['payload']
        checks.append({'name':'second_slot_not_replaced_with_v','passed':not payload['visual']['reports']
                      and len(payload['condition_reports'])==2})
    if purpose=='uninformative_condition':
        ids={p['id'] for p in base['scope']['patches']}
        before,after=(r['provenance_snapshot']['posterior'] for r in records)
        # The evidence is allowed its known constant shift; only beliefs match.
        fake=copy.deepcopy(after);fake['log_evidence']=before['log_evidence']
        checks.append({'name':'uninformative_q_beliefs_unchanged','passed':_compare(before,fake,'1e-8',ids)['passed']})
    summary={'id':plan['id'],'pair':plan.get('pair'),'arm':plan.get('arm'),'kind':plan['kind'],
             'purpose':purpose,'passed':all(c['passed'] for c in checks) and replay['passed'] and all(n['passed'] for n in numeric),
             'actions':len(records),'attempted_captures':sum(r['acquisition'] is not None for r in records),
             'successful_captures':sum(r['execution']['acquisition_success'] for r in records),
             'visual_reports':sum('qualification' in report for r in records for report in r['reports']),
             'condition_reports':sum('condition_outcome' in report for r in records for report in r['reports']),
             'cost_decimal_s':str(cost),'end_reason':end['end_reason'],'posterior_status':end['provenance_snapshot']['status'],
             'checks':checks,'numeric_prefixes':numeric,'replay_passed':replay['passed']}
    _write_json(output/'checks/summary.json',summary)
    return summary,episode


def _pair_checks(episodes):
    checks=[]
    def reports(row):return [{k:v for k,v in r.items() if k not in {'id','processing_id'}} for r in row['reports']]
    for i in range(20):
        a,b=(episodes.get(f'pair_{i:04d}_{arm}') for arm in ('VV','VQ'))
        if a is None or b is None:
            checks.append({'pair':f'pair_{i:04d}','passed':False,
                           'missing_arms':[arm for arm,ep in [('VV',a),('VQ',b)] if ep is None]})
            continue
        av,bv=a['records'][0],b['records'][0]
        same=(reports(av)==reports(bv) and av['quality_rows']==bv['quality_rows']
              and av['execution']['cost_s']==bv['execution']['cost_s']
              and av['provenance_snapshot']['posterior']==bv['provenance_snapshot']['posterior'])
        wa,wb=a['private']['world'],b['private']['world']
        world_same=all(wa[k]==wb[k] for k in ('branch','lambda','source_degraded','cells'))
        checks.append({'pair':f'pair_{i:04d}','first_v_identical':same,'world_identical':world_same,
                       'public_ids_distinct':av['execution']['id']!=bv['execution']['id'],
                       'passed':same and world_same and av['execution']['id']!=bv['execution']['id']})
    return {'passed':all(c['passed'] for c in checks),'checks':checks}


def _scores(episodes):
    # This function alone reads private truth for descriptive evaluation.
    rows=[];missing=[];missing_details=[]
    def score(episode):
        if episode is None:return None
        snapshot=episode['end']['provenance_snapshot']
        if snapshot['status']!='ready' or snapshot['posterior'] is None:return None
        posterior=snapshot['posterior'];cells=episode['private']['world']['cells']
        values={}
        for state,field in [('b','event'),('e','eligible')]:
            values[state+'_target_brier']=sum((float(posterior['patches'][p][field])-int(cells[p][state]))**2
                                              for p in TARGETS)/len(TARGETS)
        values['any_b_brier']=(float(posterior['global']['any_event'])-int(any(c['b'] for c in cells.values())))**2
        values['cost_s']=episode['end']['simulated_s']
        return values
    for i in range(20):
        key=f'pair_{i:04d}'; ea,eb=(episodes.get(key+'_'+arm) for arm in ('VV','VQ'))
        a,b=score(ea),score(eb)
        if a is None or b is None:
            missing.append(key)
            missing_details.append({'pair':key,'arms':{arm:('episode_missing' if ep is None else
                ep['end']['provenance_snapshot']['status']) for arm,ep in [('VV',ea),('VQ',eb)]}})
            continue
        rows.append({'pair':key,'VV':a,'VQ':b,'difference_VQ_minus_VV':{k:b[k]-a[k] for k in a}})
    summary={}
    if len(rows)==20:
        for key in rows[0]['difference_VQ_minus_VV']:
            vals=[r['difference_VQ_minus_VV'][key] for r in rows]
            summary[key]={'mean_difference':statistics.mean(vals),'monte_carlo_se':statistics.stdev(vals)/math.sqrt(20)}
    return {'kind':'private_truth_descriptive_development_evaluation','unit':'paired_scenario',
            'complete_pairs':len(rows),'missing_pairs':missing,'missing_details':missing_details,
            'pairs':rows,'summary':summary,
            'not_effectiveness_or_calibration_evidence':True}


def _truth_pair_checks(a,b):
    simple=lambda ep:[{k:v for k,v in r.items() if k not in {'id','processing_id'}}
                      for x in ep['records'] for r in x['reports']]
    wa,wb=a['private']['world'],b['private']['world']
    cells_a,cells_b=copy.deepcopy(wa['cells']),copy.deepcopy(wb['cells'])
    distinct=all(cells_a[p]['b'] is False and cells_b[p]['b'] is True for p in TARGETS)
    for p in TARGETS:
        cells_a[p].pop('b');cells_b[p].pop('b')
    same_context=cells_a==cells_b and all(wa[k]==wb[k] for k in ('branch','lambda','source_degraded'))
    answer={'public_reports_same':simple(a)==simple(b),
            'posterior_same':a['end']['provenance_snapshot']['posterior']==b['end']['provenance_snapshot']['posterior'],
            'private_target_b_is_distinct':distinct,'other_private_world_state_same':same_context}
    answer['passed']=all(answer.values())
    return answer


def deliver(output):
    from .h5_condition_contract_checks import run_contract_checks
    output=Path(output)
    if output.exists():raise FileExistsError('delivery output must be new')
    source=DEFAULT_FIXTURES/'public/case_0001.json'
    if _sha256(source)!=SOURCE_SHA256:raise RuntimeError('frozen base fixture changed')
    base=json.loads(source.read_text());base['reports']=[]
    plans=_plans()
    output.mkdir(parents=True)
    _write_json(output/'private/plans.json',plans)
    _write_json(output/'public_protocol.json',{'schema_version':'h5.condition_comparison.v1',
        'base':base,'condition_model':CENTRE_CONDITION_MODEL,'scripts':[[V,V],[V,Q]],
        'paired_scenarios':20,'not_feedback_or_stop_calibration':True})
    environment=_environment()
    environment.update(no_simulator_or_action_execution=False,
        execution_kind='state_level_reference_acquisition',real_hardware_execution=False,
        runner_sha256=_sha256(Path(__file__)))
    modules=[inspect.getmodule(obj) for obj in (ConditionSequentialEnv,ConditionWorld,ConditionLedger,infer,infer_reference,run_math_checks,run_contract_checks)]
    sources={str(Path(m.__file__).relative_to(Path(__file__).resolve().parents[3])):_sha256(Path(m.__file__)) for m in modules}
    sources[str(Path(__file__).resolve().relative_to(Path(__file__).resolve().parents[3]))]=_sha256(Path(__file__))
    environment['source_sha256']=sources
    _write_json(output/'environment.json',environment)
    failures=[];summaries=[];episodes={}
    for plan in plans['natural']+plans['fixtures']:
        try:
            directory=output/('natural' if plan['kind']=='natural_development' else 'fixtures')/plan['id']
            summary,episode=run_episode(plan,base,directory)
            summaries.append(summary);episodes[plan['id']]=episode
        except Exception as exc:
            failure={'id':plan['id'],'exception':type(exc).__name__,'message':str(exc)}
            failures.append(failure);_write_json(output/'failures'/f'{plan["id"]}.json',failure)
    try:math_checks=run_math_checks(copy.deepcopy(base))
    except Exception as exc:math_checks={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
    _write_json(output/'checks/mathematics.json',math_checks)
    try:contracts=run_contract_checks(copy.deepcopy(base),copy.deepcopy(CENTRE_CONDITION_MODEL),episodes['fixture_0000'])
    except Exception as exc:contracts={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
    _write_json(output/'checks/provenance_variants.json',contracts)
    try:pairs=_pair_checks(episodes)
    except Exception as exc:
        pairs={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
    try:scores=_scores(episodes)
    except Exception as exc:
        scores={'complete_pairs':0,'missing_reason':str(exc),'summary':{}}
    _write_json(output/'checks/pairing.json',pairs)
    _write_json(output/'private_evaluation/descriptive_scores.json',scores)
    # Two predeclared true/false fixtures have identical public reports; only
    # their private B differs. They must give exactly the same posterior.
    fixture_pair={'passed':False}
    try:
        fixture_pair=_truth_pair_checks(episodes['fixture_0005'],episodes['fixture_0006'])
    except Exception as exc:fixture_pair['error']=str(exc)
    _write_json(output/'checks/hidden_truth_pair.json',fixture_pair)
    natural=[s for s in summaries if s['kind']=='natural_development']
    fixed=[s for s in summaries if s['kind']=='directed_contract_fixture']
    numeric=[n for s in summaries for n in s['numeric_prefixes']]
    maxima={}
    for name,*_ in COMPARISONS:
        comparisons=[c for n in numeric if n['status']=='checked' for c in n['comparisons']
                     if c['comparison']==name and 'error' not in c]
        maxima[name]={key:str(max(Decimal(c[key]) for c in comparisons)) if comparisons else None for key in
                      ('max_probability_absolute_difference','log_evidence_absolute_difference')}
    counts=lambda rows:{key:sum(s[key] for s in rows) for key in
                        ('actions','attempted_captures','successful_captures','visual_reports','condition_reports')}
    passed=(not failures and len(natural)==40 and len(fixed)==len(plans['fixtures'])==17
            and all(s['passed'] for s in summaries) and math_checks['passed'] and contracts['passed']
            and pairs['passed'] and fixture_pair['passed'] and scores['complete_pairs']==20)
    answer={'schema_version':'h5.condition_delivery.v1','status':'passed' if passed else 'failed',
            'natural_run_counts':{'episodes':len(natural),**counts(natural)},
            'fixture_run_counts':{'episodes':len(fixed),**counts(fixed)},
            'episode_summaries':summaries,'failures':failures,'mathematics_passed':math_checks['passed'],
            'provenance_variants_passed':contracts['passed'],'pairing_passed':pairs['passed'],
            'hidden_truth_pair_passed':fixture_pair['passed'],'descriptive_scores':scores['summary'],
            'numerical_prefixes':len(numeric),'available_prefixes':sum(n['status']=='checked' for n in numeric),
            'fresh_numerical_route_calls':sum(n['route_calls'] for n in numeric),'numerical_maxima':maxima,
            'no_completion_claims':True,'not_effectiveness_or_stop_calibration':True}
    _write_json(output/'summary.json',answer)
    return answer


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();result=deliver(args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='episode_summaries'},ensure_ascii=False,indent=2))
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':raise SystemExit(main())
