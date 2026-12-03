"""Independent finite-state checks for the declared fixed-history baselines."""
from copy import deepcopy
from decimal import Decimal as D, localcontext
from itertools import product, combinations
import math

import pytest

from forensics.inference.h5_fixed_history_baselines import infer
from forensics.inference.h5_model_a import infer as shared_infer


def payload():
    return dict(schema_version="h5.model_a.v1",
        scope=dict(component_id="P2_C1",patches=[dict(id="a",area_m2="1"),dict(id="b",area_m2="2")]),
        prior=dict(structural_probabilities={"a":"0.15","b":"0.35"},
                   mixture_weight="0.5",gamma_shape="1",gamma_rate="1"),
        model=dict(exposure_probability="0.55",column_mimic_probability="0.10",
            source_degraded_probability="0.10",false_admission="0.05",false_rejection="0.10",
            joint_mimic_trigger="0.50",eligible_mimic_trigger="0.80",
            visual_table={"normal":{"absent":["0.02","0.05","0.93"],"present":["0.90","0.05","0.05"]},
                          "degraded":{"absent":["0.10","0.15","0.75"],"present":["0.60","0.15","0.25"]}},
            background=["0.10","0.80","0.10"]),
        reports=[],observation_model=dict(schema_version="h5.observation_a.v1",illumination="1",
                                         noise_distribution=["0.50","0.05","0.40","0.05"]))


def report(identity,patch="a",outcome="buckling_cue",quality="0.80"):
    return dict(id=identity,patch_id=patch,source_group="visual_0",repeat_group="visual_0:"+patch,
                modality="visual",quality=quality,qualification=outcome!="indeterminate",outcome=outcome)


def finite_oracle(data,method):
    """Independent Decimal enumeration; integrate B prior via Gamma Laplace law.

    No baseline likelihood or numerical integrator is called. For at most two
    cells the alternating prior expansion is benign at 80 Decimal digits.
    """
    with localcontext() as ctx:
        ctx.prec=80
        ids=[p["id"] for p in data['scope']['patches']]
        areas=[D(p['area_m2']) for p in data['scope']['patches']]
        area=[x/sum(areas) for x in areas]
        model=data['model'];prior=data['prior'];pi=D(prior['mixture_weight'])
        s=[D(prior['structural_probabilities'][p]) for p in ids]
        pe,pc=D(model['exposure_probability']),D(model['source_degraded_probability'])
        mus=[1-(1-D(model['column_mimic_probability']))**x for x in area]
        cats=('indeterminate','buckling_cue','suspected','local_no_detection')
        likelihood=[[D(1),D(1)] for _ in ids]
        if method!='prior':
            for i,pid in enumerate(ids):
                rows=[r for r in data['reports'] if r['patch_id']==pid]
                for b in (0,1):
                    for r in rows:
                        q=D(r['quality']);rho=min(D(1),(q-D('.30'))/D('.50'))*D(data['observation_model']['illumination'])
                        cat=cats.index(r['outcome']);one=D(0)
                        for e,m,c in product((0,1),repeat=3):
                            mass=(pe if e else 1-pe)*(mus[i] if m else 1-mus[i])*(pc if c else 1-pc)
                            if e:
                                reject=D(model['false_rejection'])
                                if cat==0:
                                    kernel=reject
                                else:
                                    trigger=D(model['eligible_mimic_trigger'])*m
                                    table=model['visual_table']['degraded' if c else 'normal']['present' if b else 'absent']
                                    kernel=(1-reject)*(trigger*int(cat==1)+(1-trigger)*D(table[cat-1]))
                            else:
                                trigger=D(model['joint_mimic_trigger'])*m
                                admission=D(model['false_admission'])
                                kernel=(1-trigger)*(1-admission) if cat==0 else trigger*int(cat==1)+(1-trigger)*admission*D(model['background'][cat-1])
                            one+=mass*(rho*kernel+(1-rho)*D(data['observation_model']['noise_distribution'][cat]))
                        likelihood[i][b]*=one
                    if method=='source_mean' and rows:
                        likelihood[i][b]=likelihood[i][b]**(D(1)/len(rows))
        masses=[]
        for bits in product((0,1),repeat=len(ids)):
            structural=math.prod(s[i] if b else 1-s[i] for i,b in enumerate(bits))
            absent=sum((area[i] for i,b in enumerate(bits) if not b),D(0))
            positive=[i for i,b in enumerate(bits) if b]
            fallback=D(0)
            for n in range(len(positive)+1):
                for subset in combinations(positive,n):
                    fallback+=D((-1)**n)/(1+absent+sum((area[i] for i in subset),D(0)))
            mass=(pi*structural+(1-pi)*fallback)*math.prod(likelihood[i][b] for i,b in enumerate(bits))
            masses.append((bits,mass))
        total=sum(mass for _,mass in masses)
        return {'patches':{p:float(sum(m for b,m in masses if b[i])/total) for i,p in enumerate(ids)},
                'any_event':float(sum(m for b,m in masses if any(b))/total)}


def compare(actual,expected,atol=1e-10):
    assert actual['status']=='ok',actual
    assert actual['global']['any_event']==pytest.approx(expected['any_event'],abs=atol)
    for pid,p in expected['patches'].items():
        assert actual['patches'][pid]['event']==pytest.approx(p,abs=atol)


@pytest.mark.parametrize('method',['prior','independent','source_mean'])
def test_empty_history_recovers_same_full_prior(method):
    data=payload()
    compare(infer(data,method=method),finite_oracle(data,'prior'))
    # Whole-column existence must not be manufactured by multiplying marginals.
    result=infer(data,method=method)
    independent_or=1-math.prod(1-r['event'] for r in result['patches'].values())
    assert abs(result['global']['any_event']-independent_or)>1e-3


@pytest.mark.parametrize('method',['independent','source_mean'])
@pytest.mark.parametrize('outcome',['indeterminate','buckling_cue','suspected','local_no_detection'])
def test_single_report_matches_full_shared_bayes(method,outcome):
    data=payload();data['reports']=[report('r1',outcome=outcome,quality='.61')]
    expected=shared_infer(data,refined=True)
    assert expected['status']=='ok'
    compare(infer(data,method=method),dict(any_event=expected['global']['any_event'],
            patches={p:r['event'] for p,r in expected['patches'].items()}))


@pytest.mark.parametrize('method',['prior','independent','source_mean'])
def test_independent_decimal_enum_with_conflicts_and_multiple_cells(method):
    data=payload();data['reports']=[report('1'),report('2',outcome='local_no_detection',quality='.45'),
        report('3','b',outcome='suspected',quality='.95'),report('4','b',outcome='indeterminate')]
    compare(infer(data,method=method),finite_oracle(data,method))


def test_mean_weights_recomputed_from_current_prefix_not_harmonic_updates():
    data=payload();data['reports']=[report('1')]
    first=infer(data,method='source_mean')
    data['reports'].append(report('2'))
    repeated=infer(data,method='source_mean')
    compare(repeated,dict(any_event=first['global']['any_event'],
            patches={p:r['event'] for p,r in first['patches'].items()}))
    independent=infer(data,method='independent')
    assert abs(independent['patches']['a']['event']-repeated['patches']['a']['event'])>1e-3


def test_one_report_per_source_cell_group_matches_independent():
    data=payload();data['reports']=[report('1'),report('2','b',outcome='local_no_detection')]
    left=infer(data,method='independent');right=infer(data,method='source_mean')
    compare(right,dict(any_event=left['global']['any_event'],
                      patches={p:r['event'] for p,r in left['patches'].items()}))


@pytest.mark.parametrize('method',['independent','source_mean'])
def test_permutation_and_refinement(method):
    data=payload();data['reports']=[report('1'),report('2',outcome='suspected'),report('3','b')]
    before=deepcopy(data);main=infer(data,method=method)
    assert data==before
    data['reports'].reverse();refined=infer(data,method=method,refined=True)
    compare(refined,dict(any_event=main['global']['any_event'],
                        patches={p:r['event'] for p,r in main['patches'].items()}),atol=1e-9)


def test_pure_noise_leaves_prior():
    data=payload();data['observation_model']['illumination']='0'
    data['reports']=[report('1'),report('2','b',outcome='local_no_detection')]
    for method in ['independent','source_mean']:
        compare(infer(data,method=method),finite_oracle(data,'prior'))


def test_no_private_fields_new_schema_or_duplicate_report_ids():
    data=payload();data['reports']=[report('1')]
    for modification in ('private','new_schema','duplicate'):
        bad=deepcopy(data)
        if modification=='private':bad['true_b']=True
        elif modification=='new_schema':bad['schema_version']='p2_c1.event_mapping.private.v1'
        else:bad['reports'].append(deepcopy(bad['reports'][0]))
        assert infer(bad,method='independent')['status']!='ok'


def test_latent_diagnostics_not_invented():
    data=payload();data['reports']=[report('1')]
    result=infer(data,method='source_mean')
    assert result['status']=='ok'
    for row in result['patches'].values():
        assert 'eligible' not in row and 'mimic' not in row
    assert 'source_degraded' not in result['global']
