"""Prior-control invariants independent of simulation and posterior inference."""
from collections import Counter
from copy import deepcopy
from decimal import Decimal as D, ROUND_DOWN, localcontext
import json
from pathlib import Path

import pytest

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.inference.h5_model_a_contract import validate_payload
from forensics.inference.h5_spatial_prior_controls import build_variant, build_controls, VARIANTS


@pytest.fixture(scope='module')
def full():
    path = Path(__file__).resolve().parents[1]/'fixtures/h5_offline_v1/public/case_0001.json'
    payload = json.loads(path.read_text())
    payload['schema_version'] = 'h5.model_a.v1'
    payload['reports'] = []
    payload['observation_model'] = dict(schema_version='h5.observation_a.v1',
        illumination='1', noise_distribution=['0.50','0.05','0.40','0.05'])
    return payload


@pytest.fixture
def small(full):
    payload = deepcopy(full)
    payload['scope']['patches'] = [dict(id=p, area_m2=a) for p,a in
                                 [('a','1'),('b','1.0'),('c','2'),('d','2.00'),('e','3')]]
    payload['prior']['structural_probabilities'] = dict(a='.01',b='.09',c='.03',d='.17',e='.20')
    return payload


def direct_product_stats(payload):
    # Use direct no-event multiplication, not the implementation's hazard sum.
    with localcontext() as context:
        context.prec = 180
        values = [D(v) for _,v in sorted(payload['prior']['structural_probabilities'].items())]
        none = D(1)
        for p in values:
            none *= 1-p
        return 1-none, sum(values)


@pytest.mark.parametrize('variant', VARIANTS)
def test_full_scope_invariant_only_structural_probability_values_can_change(full, variant):
    before = deepcopy(full)
    payload, audit = build_variant(full, variant)
    assert full == before
    validate_payload(payload)
    restored = deepcopy(payload)
    restored['prior']['structural_probabilities'] = deepcopy(full['prior']['structural_probabilities'])
    assert restored == full
    assert audit['patch_count'] == 144
    assert audit['invariants']['fallback_and_mixture_unchanged']
    a,_ = direct_product_stats(full)
    b,_ = direct_product_stats(payload)
    assert abs(a-b) < D('1e-100')
    # Source and generated objects are never aliases.
    payload['model']['exposure_probability'] = '.1'
    assert full == before


def test_center_preserves_decimal_text_and_values(full):
    payload, audit = build_variant(full,'center')
    assert payload == full and payload is not full
    assert payload['prior']['structural_probabilities'] == full['prior']['structural_probabilities']
    assert audit['source_payload_sha256'] == audit['agent_payload_sha256']
    assert audit['changed_probability_positions'] == 0


def test_neutral_area_scaling_and_total_risk_are_separate_from_expected_count(small):
    payload,audit = build_variant(small,'area_neutral')
    p = {k:D(v) for k,v in payload['prior']['structural_probabilities'].items()}
    with localcontext() as context:
        context.prec = 180
        assert p['a'] == p['b']
        assert p['c'] == p['d']
        # Integer-area survival power identity checks equal hazard density
        # without calling log/exp or any implementation helper.
        assert abs((1-p['c'])-(1-p['a'])**2) < D('1e-100')
        assert abs((1-p['e'])-(1-p['a'])**3) < D('1e-100')
        old_risk,old_count = direct_product_stats(small)
        new_risk,new_count = direct_product_stats(payload)
        assert abs(new_risk-old_risk) < D('1e-100')
        assert abs(new_count-old_count) > D('1e-6')
        assert abs(D(audit['numeric_contract']['structural_expected_count_difference'])-(new_count-old_count)) < D('1e-100')
        pi=D(small['prior']['mixture_weight'])
        assert abs(D(audit['numeric_contract']['mixed_expected_count_difference'])-pi*(new_count-old_count)) < D('1e-100')
    assert 'not necessarily same expected count' in audit['interpretation']


def test_global_reversal_preserves_multiset_but_discloses_area_expectation_change(small):
    payload,audit=build_variant(small,'risk_reversed')
    assert payload['prior']['structural_probabilities'] == dict(a='.20',b='.09',c='.17',d='.03',e='.01')
    assert direct_product_stats(payload) == direct_product_stats(small)
    assert Counter(small['prior']['structural_probabilities'].values()) == Counter(
        payload['prior']['structural_probabilities'].values())
    area={row['id']:D(row['area_m2']) for row in small['scope']['patches']}
    for assignment in audit['assignments']:
        target,donor=assignment['target_patch_id'],assignment['donor_patch_id']
        assert D(assignment['target_area_m2'])==area[target]
        assert D(assignment['donor_area_m2'])==area[donor]
        assert assignment['same_area']==(area[target]==area[donor])
        assert payload['prior']['structural_probabilities'][target]==small['prior']['structural_probabilities'][donor]
    assert audit['cross_area_assignment_count']==2
    assert audit['reversal_assignment_scope']=='all_positions'
    assert audit['has_probability_assignment_contrast_to_source'] is True
    assert audit['numeric_contract']['structural_expected_count_difference']=='0'
    with localcontext() as context:
        context.prec=180
        before=sum(area[p]*D(v) for p,v in small['prior']['structural_probabilities'].items())
        after=sum(area[p]*D(v) for p,v in payload['prior']['structural_probabilities'].items())
        assert before != after
        num=audit['numeric_contract']
        assert abs(D(num['structural_expected_positive_area_m2_difference'])-(after-before))<D('1e-100')
        assert abs(D(num['structural_area_weighted_mean_probability_difference'])-(after-before)/sum(area.values()))<D('1e-100')
        pi=D(small['prior']['mixture_weight'])
        assert abs(D(num['mixed_expected_positive_area_m2_difference'])-pi*(after-before))<D('1e-100')


def test_frozen_144_patch_reversal_creates_an_actual_spatial_contrast(full):
    payload,audit=build_variant(full,'risk_reversed')
    assert audit['schema_version']=='h5.spatial_prior_controls.v2'
    assert audit['changed_probability_positions']>0
    assert audit['has_probability_assignment_contrast_to_source'] is True
    assert audit['cross_area_assignment_count']>0
    assert Counter(payload['prior']['structural_probabilities'].values()) == Counter(
        full['prior']['structural_probabilities'].values())
    old_risk,old_count=direct_product_stats(full)
    new_risk,new_count=direct_product_stats(payload)
    assert abs(new_risk-old_risk)<D('1e-100')
    assert new_count==old_count
    assert D(audit['numeric_contract']['structural_expected_positive_area_m2_difference'])!=0


def test_ties_deterministic_and_reversal_does_not_manufacture_difference(small):
    for p in small['prior']['structural_probabilities']:
        small['prior']['structural_probabilities'][p] = '.1'
    payload,audit=build_variant(small,'risk_reversed')
    assert payload == small and audit['changed_probability_positions']==0
    assert audit['has_probability_assignment_contrast_to_source'] is False
    assert audit['spatial_contrast_status']=='no_probability_assignment_change'
    assert build_variant(small,'risk_reversed')==(payload,audit)


def test_probability_map_order_does_not_change_outputs_or_audit(small):
    reordered=deepcopy(small)
    reordered['prior']['structural_probabilities']=dict(reversed(list(reordered['prior']['structural_probabilities'].items())))
    for variant in VARIANTS:
        assert build_variant(reordered,variant)==build_variant(small,variant)


def test_decimal_caller_context_cannot_change_controls(small):
    expected=build_controls(small)
    with localcontext() as context:
        context.prec=7
        context.rounding=ROUND_DOWN
        actual=build_controls(small)
    assert actual==expected
    assert set(actual['variants'])==set(VARIANTS)
    assert json.loads(json.dumps(actual))==actual


@pytest.mark.parametrize('variant',VARIANTS)
def test_zero_risk_is_defined_without_fabricating_probability(small,variant):
    small['prior']['structural_probabilities']={p:'0' for p in small['prior']['structural_probabilities']}
    payload,audit=build_variant(small,variant)
    assert all(D(v)==0 for v in payload['prior']['structural_probabilities'].values())
    assert audit['after']['structural_column_any_probability']=='0'
    assert D(audit['after']['fallback_column_any_probability'])==D('.5')


@pytest.mark.parametrize('invalid',['unknown_variant','nonempty_reports','private_extra','p_one','tiny_erased'])
def test_invalid_or_unrepresentable_preparations_fail_explicitly(full,invalid):
    payload=deepcopy(full)
    variant='area_neutral'
    if invalid=='unknown_variant':variant='unregistered'
    elif invalid=='nonempty_reports':
        pid=payload['scope']['patches'][0]['id']
        payload['reports']=[dict(id='r1',patch_id=pid,source_group='visual_0',repeat_group='visual_0:'+pid,
            modality='visual',quality='.8',qualification=True,outcome='local_no_detection')]
    elif invalid=='private_extra':payload['private_world']={'b':True}
    elif invalid=='p_one':payload['prior']['structural_probabilities'][next(iter(payload['prior']['structural_probabilities']))]='1'
    else:payload['prior']['structural_probabilities']={p:'1e-200' for p in payload['prior']['structural_probabilities']}
    with pytest.raises((InputError,OutOfScope)):
        build_variant(payload,variant)


def test_observation_and_fallback_configuration_changes_are_not_overwritten(full):
    payload=deepcopy(full)
    payload['observation_model']['illumination']='0.20'
    payload['observation_model']['noise_distribution']=['0.25']*4
    payload['prior']['mixture_weight']='0.3'
    payload['model']['exposure_probability']='0.6'
    for variant in VARIANTS:
        modified,_=build_variant(payload,variant)
        assert modified['observation_model']==payload['observation_model']
        assert modified['model']==payload['model']
        assert modified['prior']['mixture_weight']=='0.3'
