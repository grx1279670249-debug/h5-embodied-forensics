"""Staged mixture observer checks using independent interval-mass integration."""
import copy
from collections import defaultdict
from decimal import Decimal, localcontext
import itertools
import json
from pathlib import Path

import pytest

from forensics.inference.h5_model_a_contract import adapt_payload, NOISE_DISTRIBUTIONS
from forensics.inference.h5_reference import _parse, _joint_report
from forensics.sim.h5_model_a_world import ModelAWorld
from forensics.sim.h5_reference_world import JOINT_OUTCOMES, ReferenceWorld


FIXTURE = Path(__file__).resolve().parents[1]/'fixtures/h5_offline_v1/public/case_0001.json'
PATCH = 'P2_C1:shell:r00:s1_1'


def base(g='0.60', noise='center'):
    old = json.loads(FIXTURE.read_text())
    old['reports'] = []
    # Complete two-position mathematical partition; the environment separately
    # rejects anything except the complete actual 144-position task geometry.
    rows = [r for r in old['scope']['patches'] if r['id'] == PATCH][:1]
    rows += [r for r in old['scope']['patches'] if r['id'] != PATCH][:1]
    old['scope']['patches'] = rows
    old['prior']['structural_probabilities'] = {r['id']:old['prior']['structural_probabilities'][r['id']]
                                              for r in rows}
    return adapt_payload(old, illumination=g, noise=noise)


def reference_cells(model, e, m, b, c):
    """Disjoint uniform intervals, with probabilities derived externally."""
    def classes(row):
        left = 0.
        for value in row:
            p = float(value)
            yield left+p/2, p
            left += p
    u,v,k,h = (float(model[key]) for key in ('false_admission','false_rejection',
                                           'joint_mimic_trigger','eligible_mimic_trigger'))
    if e:
        yield v, {'eligibility_rejection':v/2}
        admitted = {'eligibility_rejection':(1+v)/2}
        if m:
            yield (1-v)*h, {**admitted,'eligible_mimic_trigger':h/2}
        for draw,p in classes(model['visual_table']['degraded' if c else 'normal']['present' if b else 'absent']):
            yield (1-v)*(1-h if m else 1)*p, {
                **admitted,'eligible_mimic_trigger':(1+h)/2,'base_classification':draw}
    else:
        if m:
            yield k, {'ineligible_mimic_trigger':k/2}
        common = {'ineligible_mimic_trigger':(1+k)/2}
        yield (1-k if m else 1)*(1-u), {**common,'ordinary_admission':(1+u)/2}
        for draw,p in classes(model['background']):
            yield (1-k if m else 1)*u*p, {**common,'ordinary_admission':u/2,
                                        'background_classification':draw}


@pytest.mark.parametrize('bits',list(itertools.product((False,True),repeat=4)))
@pytest.mark.parametrize('noise',tuple(NOISE_DISTRIBUTIONS))
def test_sampler_mass_equals_independent_decimal_joint_mixture(bits,noise):
    b,e,m,c = bits
    payload = base(noise=noise)
    world = ModelAWorld(payload,322,cell_overrides={PATCH:dict(b=b,e=e,m=m)},
                        source_degraded_override=c)
    rho = .3  # q=.55 => f=.5, g=.6
    masses = defaultdict(float)
    for index,(weight,control) in enumerate(reference_cells(payload['model'],e,m,b,c)):
        result = world.observe(f'reference-{index}',PATCH,'.55',
                               uniform_overrides={'mixture':.1,**control})
        masses[result['qualification'],result['outcome']] += rho*weight
    left=0.
    for index,value in enumerate(payload['observation_model']['noise_distribution']):
        p=float(value)
        result=world.observe(f'noise-{index}',PATCH,'.55',
                             uniform_overrides={'mixture':.8,'noise':left+p/2})
        masses[result['qualification'],result['outcome']] += (1-rho)*p
        left+=p
    old=copy.deepcopy(payload); old.pop('observation_model');old['schema_version']='h5.offline.v1'
    with localcontext() as context:
        context.prec=80
        reference_model=_parse(old)[4]
        for index,(r,y) in enumerate(JOINT_OUTCOMES):
            p=_joint_report(r,y,int(b),int(e),int(m),'degraded' if c else 'normal',reference_model)
            expected=Decimal('.3')*p+Decimal('.7')*Decimal(payload['observation_model']['noise_distribution'][index])
            assert masses[r,y]==pytest.approx(float(expected),abs=1e-15)


def test_report_cache_and_slot_pairing_across_public_aliases():
    first,second=ModelAWorld(base(),99),ModelAWorld(base(),99)
    report=first.observe('public-one',PATCH,'.55',slot_index=1)
    assert second.observe('different-public-alias',PATCH,'.55',slot_index=1)==report
    snap=first.snapshot()
    assert first.observe('public-one',PATCH,'0.550',slot_index=1)==report
    assert first.snapshot()==snap
    for args in ({'quality':'.56','slot_index':1}, {'quality':'.55','slot_index':2},
                 {'quality':'.55','slot_index':1,'uniform_overrides':{'noise':.2}}):
        with pytest.raises(ValueError):
            first.observe('public-one',PATCH,**args)
    with pytest.raises(ValueError):
        first.observe('another-capture',PATCH,'.55',slot_index=1)
    report['outcome']='mutated'
    assert first.observe('public-one',PATCH,'.55',slot_index=1)['outcome']!='mutated'


@pytest.mark.parametrize('quality',['0','0.30','-1','1.1','NaN'])
def test_no_report_for_precondition_failure_or_invalid_quality(quality):
    world=ModelAWorld(base(),1)
    before=world.snapshot()
    with pytest.raises(ValueError):
        world.observe('a',PATCH,quality)
    assert world.snapshot()==before


def test_static_world_is_shared_across_illumination_and_noise_derivatives():
    snapshots=[ModelAWorld(base(g,noise),982).snapshot()
               for g in ('1','.60','.20') for noise in NOISE_DISTRIBUTIONS]
    for snapshot in snapshots[1:]:
        for key in ('branch','lambda','cells','source_degraded','world_draw_audit'):
            assert snapshot[key]==snapshots[0][key]


def test_executable_zero_illumination_rejected():
    with pytest.raises(ValueError):
        ModelAWorld(base('0'),4)


def test_reference_endpoint_uses_original_staged_observer_without_quality_double_count():
    payload=base('1')
    world=ModelAWorld(payload,4)
    old=copy.deepcopy(payload);old.pop('observation_model');old['schema_version']='h5.offline.v1'
    original=ReferenceWorld(old,4)
    controls={'mixture':.999,'eligibility_rejection':.7,'eligible_mimic_trigger':.9,
              'base_classification':.3,'ordinary_admission':.03,
              'ineligible_mimic_trigger':.9,'background_classification':.3}
    actual=world.observe('capture',PATCH,'.9',uniform_overrides=controls)
    expected=original.observe('capture',PATCH,'.8',uniform_overrides={k:v for k,v in controls.items() if k!='mixture'})
    assert actual==expected
    assert set(actual)=={'qualification','outcome'}
    assert world.snapshot()['observation_audits'][0]['rho']=='1'
