"""Checks independent of the experimental scoring/reference implementation.

Pure-Decimal tests run locally. Production comparison tests additionally need
the project's frozen NumPy/SciPy environment; they are not silently skipped.
"""
from copy import deepcopy
from decimal import Decimal as D, localcontext
from itertools import product
import json
from pathlib import Path

import pytest

from forensics.inference.h5_prior_mismatch_reference import reference, true_evaluation
from forensics.scripts.h5_prior_mismatch import (
    TARGET, METHODS, CONDITIONS, KAPPAS, binary_risk, cell_score,
    evaluation_groups, mismatch_prior, set_history,
)


@pytest.fixture(scope="module")
def base():
    p=Path(__file__).resolve().parents[1]/"fixtures/h5_offline_v1/public/case_0001.json"
    value=json.loads(p.read_text());value['reports']=[]
    return value


def ready(base,history=(),condition=CONDITIONS[0]):
    return set_history(base,condition,history)


def exact_prior(data):
    with localcontext() as ctx:
        ctx.prec=75
        areas={p['id']:D(p['area_m2']) for p in data['scope']['patches']}
        a=areas[TARGET]/sum(areas.values())
        pi=D(data['prior']['mixture_weight'])
        s=D(data['prior']['structural_probabilities'][TARGET])
        none_s=D(1)
        for p in data['prior']['structural_probabilities'].values():none_s*=1-D(p)
        return pi*s+(1-pi)*a/(1+a),1-(pi*none_s+(1-pi)/2),pi


@pytest.mark.parametrize('kappa',KAPPAS)
def test_hazard_transform_and_unchanged_fields(base,kappa):
    original=deepcopy(base);changed=mismatch_prior(base,kappa)
    assert base==original
    if kappa=='1':assert changed==base
    assert changed['model']==base['model'] and changed['scope']==base['scope']
    for field in ['mixture_weight','gamma_shape','gamma_rate']:
        assert changed['prior'][field]==base['prior'][field]
    with localcontext() as ctx:
        ctx.prec=65
        for pid,s0 in base['prior']['structural_probabilities'].items():
            before=-(1-D(s0)).ln()
            after=-(1-D(changed['prior']['structural_probabilities'][pid])).ln()
            assert abs(after/before-D(kappa))<D('1e-55')


@pytest.mark.parametrize('pi',['0','0.5','1'])
def test_empty_history_analytic_full_scope_prior(base,pi):
    data=ready(base);data['prior']['mixture_weight']=pi
    target,whole,weight=exact_prior(data)
    result=reference(data,method='shared')
    assert result['status']=='ok',result
    assert abs(D(result['patches'][TARGET]['event'])-target)<D('1e-55')
    assert abs(D(result['global']['any_event'])-whole)<D('1e-55')
    assert abs(D(result['global']['branch_structural'])-weight)<D('1e-55')


@pytest.mark.parametrize('condition',CONDITIONS)
def test_all_histories_and_conditional_total_probability(base,condition):
    with localcontext() as ctx:
        ctx.prec=65
        initial=evaluation_groups(true_evaluation(ready(base,condition=condition)))
        for k in (1,2,3):
            totals={g:{'mass':D(0),'target':D(0),'whole':D(0)} for g in initial}
            for history in product(range(4),repeat=k):
                value=evaluation_groups(true_evaluation(ready(base,history,condition)))
                for g,row in value.items():
                    totals[g]['mass']+=row['history_probability']
                    totals[g]['target']+=row['history_probability']*row['target_event']
                    totals[g]['whole']+=row['history_probability']*row['any_event']
                unconditional=value['unconditional']
                for groups in [('target_B0','target_B1'),('branch_S','branch_F')]:
                    recovered=sum(initial[g]['prior_condition_probability']*value[g]['history_probability'] for g in groups)
                    assert abs(recovered-unconditional['history_probability'])<D('1e-55')
                assert value['target_B1']['target_event']==value['target_B1']['any_event']==1
                assert value['target_B0']['target_event']==0
                assert value['target_B0']['any_event']>0  # unseen positions still matter
            for g,row in totals.items():
                assert abs(row['mass']-1)<D('1e-55')
                assert abs(row['target']-initial[g]['target_event'])<D('1e-55')
                assert abs(row['whole']-initial[g]['any_event'])<D('1e-55')


def test_b_condition_weights_are_not_unconditional(base):
    with localcontext() as ctx:
        ctx.prec=65
        p=ready(base,(1,));r=true_evaluation(p)
        p0=exact_prior(p)[0]
        h=D(r['unconditional']['history_probability'])
        b=D(r['unconditional']['target_event'])
        hp=D(r['by_target']['B1']['history_probability'])
        hn=D(r['by_target']['B0']['history_probability'])
        assert abs(h*b/p0-hp)<D('1e-55')
        assert abs(h*(1-b)/(1-p0)-hn)<D('1e-55')
        assert hp>h>hn


def test_rw_current_prefix_and_no_persistent_latent_output(base):
    one=reference(ready(base,(1,)),method='source_mean')
    three=reference(ready(base,(1,1,1)),method='source_mean')
    assert one['status']==three['status']=='ok'
    assert abs(D(one['patches'][TARGET]['event'])-D(three['patches'][TARGET]['event']))<D('1e-55')
    assert three['evidence'] is None and three['log_evidence'] is None
    assert three['patches'][TARGET]['eligible'] is None
    independent=reference(ready(base,(1,1,1)),method='independent')
    assert D(independent['patches'][TARGET]['event'])>D(three['patches'][TARGET]['event'])


def test_structural_only_changes_only_branch_selection(base):
    data=ready(base,(1,3));before=deepcopy(data)
    only=reference(data,method='structural_only')
    assert data==before and only['status']=='ok'
    changed=deepcopy(data);changed['prior']['mixture_weight']='1'
    shared=reference(changed,method='shared')
    assert only['global']==shared['global'] and only['patches']==shared['patches']
    assert D(only['global']['branch_structural'])==1
    assert only['patches'][TARGET]['eligible'] is not None
    assert only['patches'][TARGET]['mimic'] is not None
    assert only['global']['source_degraded'] is not None


def test_conditioned_baseline_risk_uses_actual_truth_probability(base):
    # A wrong prior q=.8 does NOT have Bayes risk .8*.2 when true r=.1.
    assert binary_risk(D('.8'),D('.1'))==D('.58')
    true_empty=true_evaluation(ready(base))
    fake={m:{'main':{'status':'ok','global':{'any_event':.8,'branch_structural':.5},
                      'patches':{TARGET:{'event':.8}}}} for m in METHODS}
    histories=[{'true_reference':true_evaluation(ready(base,h)), 'predictions':fake}
               for h in product(range(4),repeat=1)]
    result=cell_score(histories,fake,true_empty)
    row=result['groups']['target_B1']['structural_only']['target_event']
    assert D(row['own_initial_risk'])==D('.04')
    assert abs(D(row['loss'])-D('.04'))<D('1e-50')
    assert abs(D(row['observation_gain']))<D('1e-50')
    row=result['groups']['target_B0']['shared']['target_event']
    assert D(row['own_initial_risk'])==D('.64')
    assert abs(D(row['loss'])-D('.64'))<D('1e-50')
    r=D(true_empty['unconditional']['target_event'])
    row=result['groups']['unconditional']['shared']['target_event']
    assert abs(D(row['own_initial_risk'])-(r*D('.04')+(1-r)*D('.64')))<D('1e-25')
    # All conditions recover the same overall population risk by true weights.
    for split in [('target_B0','target_B1'),('branch_S','branch_F')]:
        recovered=sum(D(result['condition_prior_probabilities'][g])*D(result['groups'][g]['shared']['target_event']['loss']) for g in split)
        assert abs(recovered-D(row['loss']))<D('1e-25')


def test_evaluator_input_remains_fixed_and_immutable(base):
    truth=ready(base,(1,0));before=deepcopy(truth)
    reference_before=true_evaluation(truth)
    for kappa in KAPPAS:
        tested=mismatch_prior(truth,kappa)
        reference(tested,method='shared')
    assert truth==before
    assert true_evaluation(truth)==reference_before
    bad=deepcopy(truth);bad['private_B']=True
    assert reference(bad)['status']=='input_error'
    bad=deepcopy(truth);bad['reports'][0]['patch_id']='P2_C1:shell:r00:s0_0'
    assert reference(bad)['status']=='out_of_scope'


def test_prefix_keeps_past_reports_and_rejects_duplicate_identity(base):
    short=ready(base,(1,0));long=ready(base,(1,0,3))
    assert long['reports'][:2]==short['reports']
    bad=deepcopy(short);bad['reports'][1]['id']=bad['reports'][0]['id']
    assert reference(bad)['status']=='input_error'


def test_diagnostic_comparison_catches_wrong_latent_posterior(base):
    from forensics.scripts.h5_prior_mismatch import compare
    original=reference(ready(base,(1,)),method='shared')
    changed=deepcopy(original);changed['global']['source_degraded']='0.9'
    assert not compare(original,changed)['passed']


@pytest.mark.parametrize('method',METHODS)
@pytest.mark.parametrize('kappa',KAPPAS)
@pytest.mark.parametrize('condition',CONDITIONS)
def test_production_matches_independent_reference(base,method,kappa,condition):
    # Numerical test; no skip if the designated numerical environment is absent.
    from forensics.inference.h5_model_a import infer as shared
    from forensics.inference.h5_fixed_history_baselines import infer as baseline
    data=ready(mismatch_prior(base,kappa),(1,3,0),condition)
    if method=='structural_only':data['prior']['mixture_weight']='1'
    before=deepcopy(data)
    ref=reference(data,method=method)
    assert ref['status']=='ok',ref
    for refined in (False,True):
        actual=shared(data,refined=refined) if method in ('shared','structural_only') else baseline(data,method=method,refined=refined)
        assert actual['status']=='ok',actual
        assert abs(D(str(actual['patches'][TARGET]['event']))-D(ref['patches'][TARGET]['event']))<=D('1e-9')
        for key in ['any_event','branch_structural']:
            assert abs(D(str(actual['global'][key]))-D(ref['global'][key]))<=D('1e-9')
        if method in ('shared','structural_only'):
            for key in ['eligible','mimic']:
                assert abs(D(str(actual['patches'][TARGET][key]))-D(ref['patches'][TARGET][key]))<=D('1e-9')
            assert abs(D(str(actual['global']['source_degraded']))-D(ref['global']['source_degraded']))<=D('1e-9')
    assert data==before
