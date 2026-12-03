"""Approved finite, two-target V/Q diagnostic; no actions or worlds sampled.

Every public mathematical input is frozen before inference. Hidden-state
weights are used by the separate evaluator only, never supplied to inference.
"""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal, localcontext
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from forensics.inference.h5_condition import infer
from forensics.inference.h5_condition_reference import infer_reference
from forensics.inference.h5_controlled_design import (
    TARGETS, PROFILES, build_histories, profile_payload, build_measure, build_likelihoods,
)
from forensics.inference.h5_controlled_oracle import infer_finite
from .h5_controlled_risk import calculate_risks
from .h5_offline_delivery import (
    DEFAULT_FIXTURES, COMPARISONS, _call, _compare, _decimal, _environment,
    _json_bytes, _sha256, _write_json,
)

BASE_SHA256='4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297'


def load_base():
    path=DEFAULT_FIXTURES/'public/case_0001.json'
    if _sha256(path)!=BASE_SHA256:raise ValueError('frozen base fixture changed')
    result=json.loads(path.read_text());result['reports']=[]
    return result


def target_view(result):
    if result.get('status')!='ok':raise ValueError('cannot score failed posterior')
    return {'targets':{p:{k:str(_decimal(result['patches'][p][k]))
                          for k in ('event','eligible','mimic')} for p in TARGETS},
            'source_degraded':str(_decimal(result['global']['source_degraded'])),
            'log_evidence':str(_decimal(result['log_evidence']))}


def finite_comparison(result,finite,threshold):
    answer={'passed':False,'threshold':threshold}
    try:
        if result.get('status')!='ok' or finite.get('status')!='ok':
            raise ValueError('both full and finite routes must be valid')
        with localcontext() as ctx:
            ctx.prec=110
            differences={p+'/'+key:abs(_decimal(result['patches'][p][key])-Decimal(finite['targets'][p][key]))
                         for p in TARGETS for key in ('event','eligible','mimic')}
            differences['source_degraded']=abs(_decimal(result['global']['source_degraded'])-Decimal(finite['source_degraded']))
            largest=max(differences.values())
            log_error=abs(_decimal(result['log_evidence'])-Decimal(finite['log_evidence']))
            answer.update(max_probability_error=str(largest),log_evidence_error=str(log_error),
                          passed=largest<=Decimal(threshold) and log_error<=Decimal(threshold))
    except Exception as exc:answer['error']=f'{type(exc).__name__}: {exc}'
    return answer


def _numerical_input(payload,profile,hid,output):
    routes={'main':_call(infer,payload),'refined':_call(infer,payload,refined=True),
            'decimal60':_call(infer_reference,payload,precision=60),
            'decimal80':_call(infer_reference,payload,precision=80)}
    finite=_call(infer_finite,payload,precision=80)
    ids={p['id'] for p in payload['visual']['scope']['patches']}
    checks=[{'kind':name,**_compare(routes[a]['result'],routes[b]['result'],threshold,ids)}
            for name,a,b,threshold in COMPARISONS]
    checks.extend({'kind':name+'_vs_finite80',**finite_comparison(routes[name]['result'],finite['result'],threshold)}
                  for name,threshold in [('decimal80','1e-30'),('main','1e-8'),('refined','1e-8')])
    exclusions=[]
    for name,route in routes.items():
        result=route['result']
        valid=result.get('status')=='ok'
        if valid and profile=='IM':
            valid=all(_decimal(row['mimic'])==0 for row in result['patches'].values())
        if valid and profile=='IC':
            valid=(_decimal(result['global']['source_degraded'])==0
                   and all(_decimal(result['global']['branch_source'][key])==0 for key in ('S_degraded','F_degraded')))
        exclusions.append({'route':name,'passed':bool(valid)})
    record={'profile':profile,'history_id':hid,'input_sha256':hashlib.sha256(_json_bytes(payload)).hexdigest(),
            'route_calls':4,'finite_oracle_calls':1,'checks':checks,'exclusion_checks':exclusions,
            'routes':routes,'finite80':finite,
            'passed':all(c['passed'] for c in checks) and all(c['passed'] for c in exclusions)}
    _write_json(output,record)
    views={name:target_view(route['result']) for name,route in routes.items() if route['result'].get('status')=='ok'}
    return {k:v for k,v in record.items() if k not in {'routes','finite80'}},views


def _measure_checks(measures,likelihoods,histories):
    checks=[]
    with localcontext() as ctx:
        ctx.prec=100
        a,b=measures['60']['states'],measures['80']['states']
        wa={s['id']:Decimal(s['weight']) for s in a};wb={s['id']:Decimal(s['weight']) for s in b}
        checks.append({'name':'complete_true_measure','passed':len(a)==len(b)==len(wa)==len(wb)==128
                       and set(wa)==set(wb) and all(v>0 for v in wb.values())})
        for precision,w in [('60',wa),('80',wb)]:
            error=abs(sum(w.values())-1)
            checks.append({'name':'true_weight_normalization_'+precision,'error':str(error),'passed':error<=Decimal('1e-30')})
        error=max(abs(wa[k]-wb[k]) for k in wb)
        checks.append({'name':'true_weights_60_80','error':str(error),'passed':error<=Decimal('1e-30')})
        ferror=abs(sum(float(s['weight']) for s in b)-1)
        checks.append({'name':'float_true_weights','error':ferror,'passed':ferror<=1e-12})
        matrix_error=Decimal(0)
        for h in histories:
            hid=h['id']
            for sid in wb:
                v60=Decimal(likelihoods['60'][hid][sid]);v80=Decimal(likelihoods['80'][hid][sid])
                matrix_error=max(matrix_error,abs(v60-v80))
                if not 0<v80<=1:raise ValueError('centre history lost positive probability support')
        checks.append({'name':'likelihoods_60_80','error':str(matrix_error),'passed':matrix_error<=Decimal('1e-30')})
        maxima={'60':Decimal(0),'80':Decimal(0)};float_max=0.
        for scheme in ('empty','V','VV','VQ'):
            members=[h['id'] for h in histories if h['scheme']==scheme]
            for sid in wb:
                for precision in ('60','80'):
                    error=abs(sum(Decimal(likelihoods[precision][hid][sid]) for hid in members)-1)
                    maxima[precision]=max(maxima[precision],error)
                float_max=max(float_max,abs(sum(float(likelihoods['80'][hid][sid]) for hid in members)-1))
        for precision,error in maxima.items():
            checks.append({'name':'history_normalization_'+precision,'error':str(error),'passed':error<=Decimal('1e-30')})
        checks.append({'name':'float_history_normalization','error':float_max,'passed':float_max<=1e-12})
        # Direct probability equality in the E=0 blind branch, without using
        # a posterior or pretending to know that branch at deployment.
        index={tuple(s[k] for k in ('b1','e1','m1','b2','e2','m2','c')):s['id'] for s in b}
        blind_pairs=[]
        for bits,sid in index.items():
            if bits[0]==0 and bits[1]==0:
                other=index[(1,)+bits[1:]]
                error=max(abs(Decimal(likelihoods['80'][h['id']][sid])-Decimal(likelihoods['80'][h['id']][other])) for h in histories)
                blind_pairs.append({'left':sid,'right':other,'error':str(error),'passed':error==0})
        checks.append({'name':'fixed_other_state_blind_branch','pairs':len(blind_pairs),
                       'passed':len(blind_pairs)==32 and all(p['passed'] for p in blind_pairs)})
    return {'passed':all(c['passed'] for c in checks),'checks':checks,'blind_pairs':blind_pairs}


def _float_risk_checks(states,histories,likelihoods,views,decimal_risks):
    ids=[s['id'] for s in states];weights=np.array([float(s['weight']) for s in states])
    hids=[h['id'] for h in histories];lookup={key:i for i,key in enumerate(hids)}
    L=np.array([[float(likelihoods[hid][sid]) for sid in ids] for hid in hids])
    evidence=L@weights
    if any(not np.all(np.isfinite(x)) or not np.all(x>0) for x in (weights,L,evidence)):
        raise ArithmeticError('float conversion lost true positive support')
    results={};predictions={};checks=[]
    for profile in PROFILES:
        results[profile]={};predictions[profile]={}
        for X,key in [('B','event'),('E','eligible')]:
            predictions[profile][X]=np.array([[float(views[profile][hid]['targets'][p][key]) for p in TARGETS] for hid in hids])
        for scheme in ('empty','V','VV','VQ'):
            ix=np.array([i for i,h in enumerate(histories) if h['scheme']==scheme])
            results[profile][scheme]={}
            for X,keys in [('B',('b1','b2')),('E',('e1','e2'))]:
                truth=np.array([[s[k] for k in keys] for s in states])
                p=predictions[profile][X][ix]
                loss=np.mean((p[:,None,:]-truth[None,:,:])**2,axis=2)
                risk=float(np.sum(L[ix]*loss,axis=0)@weights)
                results[profile][scheme][X]=risk
                expected=float(decimal_risks['profiles'][profile]['total_risks'][scheme][X]['mean'])
                checks.append({'name':'float_vs_decimal_risk','profile':profile,'scheme':scheme,'variable':X,
                               'error':abs(risk-expected),'passed':abs(risk-expected)<=3e-8})
    for scheme in ('empty','V','VV','VQ'):
        ix=np.array([i for i,h in enumerate(histories) if h['scheme']==scheme])
        for X in ('B','E'):
            centre=predictions['I0'][X][ix]
            variance=float(evidence[ix]@np.mean(centre*(1-centre),axis=1))
            error=abs(results['I0'][scheme][X]-variance)
            checks.append({'name':'float_centre_variance','scheme':scheme,'variable':X,'error':error,'passed':error<=3e-8})
            for profile in ('IM','IC'):
                squared=float(evidence[ix]@np.mean((predictions[profile][X][ix]-centre)**2,axis=1))
                error=abs(results[profile][scheme][X]-results['I0'][scheme][X]-squared)
                checks.append({'name':'float_excess_risk','profile':profile,'scheme':scheme,'variable':X,
                               'error':error,'passed':error<=3e-8})
    for scheme in ('V','VV','VQ'):
        ix=np.array([i for i,h in enumerate(histories) if h['scheme']==scheme])
        before='empty' if scheme=='V' else 'V'
        parents=[lookup[next(h['id'] for h in histories if h['scheme']=='empty')]
                 if scheme=='V' else lookup[histories[i]['first_id']] for i in ix]
        for X in ('B','E'):
            change=predictions['I0'][X][ix]-predictions['I0'][X][parents]
            gain=float(evidence[ix]@np.mean(change**2,axis=1))
            error=abs(results['I0'][before][X]-results['I0'][scheme][X]-gain)
            checks.append({'name':'float_information_gain','scheme':scheme,'variable':X,'error':error,'passed':error<=3e-8})
    return {'passed':all(c['passed'] for c in checks),'total_risks':results,'checks':checks,
            'maximum_error':max(c['error'] for c in checks),
            'minimum_true_weight':float(weights.min()),'minimum_true_likelihood':float(L.min()),
            'minimum_true_evidence':float(evidence.min())}


def _bind_generation_evidence(risks,histories,output):
    checks=[]
    with localcontext() as ctx:
        ctx.prec=100
        for h in histories:
            try:
                probability=Decimal(risks['true_history_evidence'][h['id']])
                if probability<=0:raise ValueError('true history evidence must be positive')
                log_probability=probability.ln()
                saved=json.loads((output/'posteriors/I0'/(h['id']+'.json')).read_text())
                paths=[('full_decimal80',saved['routes']['decimal80']['result'],'1e-30'),
                       ('finite_decimal80',saved['finite80']['result'],'1e-30'),
                       ('main',saved['routes']['main']['result'],'1e-8')]
                for route,result,threshold in paths:
                    if result.get('status')!='ok':raise ValueError('nonvalid evidence route')
                    error=abs(_decimal(result['log_evidence'])-log_probability)
                    checks.append({'history_id':h['id'],'route':route,'error':str(error),
                                   'threshold':threshold,'passed':error<=Decimal(threshold)})
            except Exception as exc:
                checks.append({'history_id':h['id'],'passed':False,'error_detail':str(exc)})
    return {'passed':len(checks)==1251 and all(c['passed'] for c in checks),'checks':checks}


def _risk_precision_compare(left,right):
    errors=[]
    # Score leaves only; precision metadata, residuals and thresholds differ.
    def visit(a,b,path):
        if isinstance(a,dict):
            if set(a)!=set(b):raise ValueError('risk result keys differ')
            for key in a:visit(a[key],b[key],path+'/'+key)
        elif isinstance(a,list):
            if len(a)!=len(b):raise ValueError('risk result lengths differ')
            for i,(x,y) in enumerate(zip(a,b)):visit(x,y,path+'/'+str(i))
        elif isinstance(a,str):
            try:error=abs(Decimal(a)-Decimal(b))
            except Exception:
                if a!=b:raise ValueError('risk labels differ')
                return
            if not error.is_finite():raise ValueError('nonfinite risk difference')
            errors.append((path,error))
        elif a!=b:raise ValueError('risk structural field differs')
    with localcontext() as ctx:
        ctx.prec=110
        visit(left['profiles'],right['profiles'],'profiles')
        visit(left['comparisons'],right['comparisons'],'comparisons')
    worst=max(errors,key=lambda x:x[1]) if errors else ('',Decimal('Infinity'))
    return {'passed':worst[1]<=Decimal('1e-30'),'numeric_leaves':len(errors),
            'maximum_error':str(worst[1]),'worst_path':worst[0],'threshold':'1e-30'}


def deliver(output):
    output=Path(output)
    if output.exists():raise FileExistsError('output must be a new directory')
    base=load_base();histories=build_histories(copy.deepcopy(base))
    if len(histories)!=417:raise ValueError('complete frozen history set required')
    output.mkdir(parents=True)
    template_rows=[]
    for h in histories:
        template_rows.append({k:v for k,v in h.items() if k!='payload'})
        for profile in PROFILES:
            payload=profile_payload(h['payload'],profile)
            _write_json(output/'inputs'/profile/(h['id']+'.json'),payload)
    _write_json(output/'histories_manifest.json',template_rows)
    _write_json(output/'protocol.json',{'kind':'enumerated_model_history','action_executed':False,
        'new_worlds_generated':0,'targets':list(TARGETS),'state_count':128,'history_count':417,
        'profiles':list(PROFILES),'input_count':1251,'numerical_route_calls':5004,
        'analysis_condition':'two_successful_complete_reference_quality_captures',
        'whole_column_scoring_enabled':False,'true_evaluation_measure':'I0_for_all_profiles',
        'no_monte_carlo_standard_errors':True,'frozen_base_sha256':BASE_SHA256})
    env=_environment();env.update(runner_sha256=_sha256(Path(__file__)),action_executed=False,
        new_worlds_generated=0,execution_kind='finite_conditional_model_diagnostic')
    root=Path(__file__).resolve().parents[3]
    objects=(infer,infer_reference,infer_finite,build_histories,calculate_risks)
    paths={Path(inspect.getmodule(obj).__file__).resolve() for obj in objects}
    paths.add(Path(__file__).resolve())
    env['source_sha256']={str(p.relative_to(root)):_sha256(p) for p in sorted(paths)}
    _write_json(output/'environment.json',env)
    measures={};likelihoods={}
    for precision in (60,80):
        key=str(precision);measures[key]=build_measure(base,precision=precision,profile='I0')
        likelihoods[key]=build_likelihoods(histories,measures[key]['states'],precision=precision)
        _write_json(output/'evaluation'/('true_measure_'+key+'.json'),measures[key])
        _write_json(output/'evaluation'/('true_likelihoods_'+key+'.json'),likelihoods[key])
    measure_checks=_measure_checks(measures,likelihoods,histories)
    _write_json(output/'checks/measures.json',measure_checks)
    views={name:{profile:{} for profile in PROFILES} for name in ('main','refined','decimal60','decimal80')}
    numerical=[];failures=[]
    for profile in PROFILES:
        for h in histories:
            hid=h['id'];payload=json.loads((output/'inputs'/profile/(hid+'.json')).read_text())
            try:
                check,selected=_numerical_input(payload,profile,hid,output/'posteriors'/profile/(hid+'.json'))
                numerical.append(check)
                for name,view in selected.items():views[name][profile][hid]=view
            except Exception as exc:
                failure={'profile':profile,'history_id':hid,'error':f'{type(exc).__name__}: {exc}'}
                failures.append(failure);_write_json(output/'failures'/profile/(hid+'.json'),failure)
        print(json.dumps({'completed_profile':profile,'processed_inputs':len(numerical),'failures':len(failures)}),flush=True)
    _write_json(output/'checks/numerical.json',numerical)
    risks={};risk_compare={'passed':False};float_check={'passed':False};evidence_check={'passed':False}
    for precision in (60,80):
        key=str(precision)
        try:
            risks[key]=calculate_risks(measures[key]['states'],histories,likelihoods[key],views['decimal'+key],
                                       target_ids=TARGETS,precision=precision,tolerance='1e-30')
            _write_json(output/'evaluation'/('risks_decimal'+key+'.json'),risks[key])
        except Exception as exc:
            risks[key]={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
            _write_json(output/'evaluation'/('risks_decimal'+key+'.json'),risks[key])
    if all(risks[key].get('passed') for key in ('60','80')):
        try:
            risk_compare=_risk_precision_compare(risks['60'],risks['80'])
            main_float=_float_risk_checks(measures['80']['states'],histories,likelihoods['80'],views['main'],risks['80'])
            refined_float=_float_risk_checks(measures['80']['states'],histories,likelihoods['80'],views['refined'],risks['80'])
            float_check={'passed':main_float['passed'] and refined_float['passed'],
                         'main':main_float,'refined':refined_float}
            evidence_check=_bind_generation_evidence(risks['80'],histories,output)
        except Exception as exc:
            failures.append({'kind':'risk_cross_check','error':f'{type(exc).__name__}: {exc}'})
    _write_json(output/'checks/risk_precision.json',risk_compare)
    _write_json(output/'checks/float_risks.json',float_check)
    _write_json(output/'checks/true_evidence_binding.json',evidence_check)
    empty_id=next(h['id'] for h in histories if h['scheme']=='empty')
    empty_checks=[]
    for route in views:
        try:
            reference=views[route]['I0'][empty_id]['targets']
            error=max(abs(Decimal(views[route][profile][empty_id]['targets'][p][key])-Decimal(reference[p][key]))
                      for profile in PROFILES for p in TARGETS for key in ('event','eligible'))
            threshold='1e-8' if route in ('main','refined') else '1e-30'
            empty_checks.append({'route':route,'maximum_error':str(error),'threshold':threshold,
                                 'passed':error<=Decimal(threshold)})
        except Exception as exc:empty_checks.append({'route':route,'passed':False,'error':str(exc)})
    _write_json(output/'checks/empty_history_prior.json',empty_checks)
    cardinality={'profiles':len(PROFILES)==3,'histories':len(histories)==417,'states':len(measures['80']['states'])==128,
                 'inputs':len(list((output/'inputs').glob('*/*.json')))==1251,'numerical_results':len(numerical)==1251,
                 'route_calls':sum(n['route_calls'] for n in numerical)==5004,
                 'finite_oracle_calls':sum(n['finite_oracle_calls'] for n in numerical)==1251}
    passed=(all(cardinality.values()) and not failures and measure_checks['passed'] and all(n['passed'] for n in numerical)
            and all(risks[key].get('passed',False) for key in ('60','80')) and risk_compare['passed']
            and float_check['passed'] and evidence_check['passed'] and all(c['passed'] for c in empty_checks))
    totals={p:risks['80'].get('profiles',{}).get(p,{}).get('total_risks',{}) for p in PROFILES}
    summary={'schema_version':'h5.controlled_delivery.v1','status':'passed' if passed else 'failed',
        'action_executed':False,'new_worlds_generated':0,'cardinality':cardinality,
        'numerical_inputs':len(numerical),'four_route_calls':sum(n['route_calls'] for n in numerical),
        'finite_oracle_calls':sum(n['finite_oracle_calls'] for n in numerical),
        'measure_checks_passed':measure_checks['passed'],'numerical_passed':all(n['passed'] for n in numerical),
        'risk60_passed':risks['60'].get('passed',False),'risk80_passed':risks['80'].get('passed',False),
        'risk_precision':risk_compare,'float_risk_checks_passed':float_check['passed'],
        'true_evidence_binding_passed':evidence_check['passed'],
        'empty_history_prior_checks_passed':all(c['passed'] for c in empty_checks),
        'total_risks':totals,'comparisons':{k:{x:y for x,y in v.items() if x!='state_differences'}
            for k,v in risks['80'].get('comparisons',{}).items()},
        'failures':failures,'interpretation':'conditional_model_diagnostic_not_real_world_effectiveness'}
    _write_json(output/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();result=deliver(args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in {'total_risks','comparisons'}},ensure_ascii=False,indent=2))
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':raise SystemExit(main())
