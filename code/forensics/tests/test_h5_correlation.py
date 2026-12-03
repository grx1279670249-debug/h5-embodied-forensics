"""Properties and failure boundaries of the approved offline correlation pilot.

The posterior oracles below combine *unnormalized* independent-baseline
evidence and query numerators using short-history polynomial identities.
They do not call either correlated likelihood implementation.
"""

import copy
import hashlib
import itertools
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from forensics.inference.h5_correlation import (
    infer_correlated,
    local_log_likelihood,
)
from forensics.inference.h5_correlation_reference import (
    infer_correlated_reference,
    local_likelihood_reference,
)
from forensics.inference.h5_offline import infer


OUTCOMES = ('indeterminate', 'buckling_cue', 'suspected', 'local_no_detection')
FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures' / 'h5_offline_v1'
RS = ('0', '0.2', '0.5', '0.8')


def _payload(reports=(), n=2):
    areas, structural = (['1'], ['0.5']) if n == 1 else (
        ['0.25', '0.75'], ['0.2', '0.375'])
    return {
        'schema_version': 'h5.offline.v1',
        'scope': {'component_id': 'P2_C1', 'patches': [
            {'id': f'p{i}', 'area_m2': area} for i, area in enumerate(areas)
        ]},
        'prior': {
            'structural_probabilities': {f'p{i}': p for i, p in enumerate(structural)},
            'mixture_weight': '0.5', 'gamma_shape': '1', 'gamma_rate': '1',
        },
        'model': {
            'exposure_probability': '0.55', 'column_mimic_probability': '0.10',
            'source_degraded_probability': '0.10', 'false_admission': '0.05',
            'false_rejection': '0.10', 'joint_mimic_trigger': '0.50',
            'eligible_mimic_trigger': '0.80', 'background': ['0.10', '0.80', '0.10'],
            'visual_table': {
                'normal': {'absent': ['0.02', '0.05', '0.93'],
                           'present': ['0.90', '0.05', '0.05']},
                'degraded': {'absent': ['0.10', '0.15', '0.75'],
                             'present': ['0.60', '0.15', '0.25']},
            },
        },
        'reports': [
            {'id': f'r{j}', 'patch_id': f'p{i}', 'source_group': 'visual_0',
             'repeat_group': f'visual_0:p{i}', 'modality': 'visual',
             'quality': '0.80', 'qualification': category != 0,
             'outcome': OUTCOMES[category]}
            for j, (i, category) in enumerate(reports)
        ],
    }


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode()


def _grouping(payload, view='same_condition', raw=None):
    canonical = _canonical(payload)
    return {
        'schema_version': 'h5.correlation.grouping.v1',
        'origin': 'offline_assumed_reports',
        'public_input_sha256': hashlib.sha256(canonical if raw is None else raw).hexdigest(),
        'public_payload_sha256': hashlib.sha256(canonical).hexdigest(),
        'view': view,
        'reference_condition': 'offline_reference_q80',
        'report_groups': {
            report['id']: (f"one:{report['id']}" if view == 'singleton'
                           else f"condition:{report['source_group']}:{report['patch_id']}")
            for report in payload['reports']
        },
    }


def _numbers(result, include_evidence=True):
    assert result['status'] == 'ok', result
    numbers = {'log_evidence': result['log_evidence']} if include_evidence else {}

    def walk(value, prefix):
        for key, item in value.items():
            if isinstance(item, dict):
                walk(item, f'{prefix}.{key}')
            else:
                numbers[f'{prefix}.{key}'] = item

    walk(result['global'], 'global')
    walk(result['patches'], 'patches')
    return numbers


def _assert_same(actual, expected, *, evidence=True, tolerance=1e-9):
    a, b = _numbers(actual, evidence), _numbers(expected, evidence)
    assert a.keys() == b.keys()
    for key in a:
        assert float(a[key]) == pytest.approx(float(b[key]), abs=tolerance, rel=0), key


def _assert_unnormalized_combination(actual, baselines, coefficients):
    """Independent posterior oracle; probabilities must not be averaged."""
    for baseline in baselines:
        assert baseline['status'] == 'ok', baseline
    weights = [
        coefficient * math.exp(result['log_evidence'])
        for coefficient, result in zip(coefficients, baselines)
    ]
    evidence = math.fsum(weights)
    assert actual['status'] == 'ok', actual
    assert actual['log_evidence'] == pytest.approx(math.log(evidence), abs=1e-9, rel=0)
    expected = [_numbers(result, False) for result in baselines]
    for key, actual_value in _numbers(actual, False).items():
        numerator = math.fsum(weight * values[key]
                              for weight, values in zip(weights, expected))
        assert float(actual_value) == pytest.approx(numerator / evidence, abs=1e-9, rel=0), key


@pytest.mark.parametrize('r', RS)
def test_empty_and_singleton_groups_reproduce_shared_state_baseline(r):
    for reports in ((), ((0, 1),), ((0, 1), (0, 1), (1, 3))):
        payload = _payload(reports)
        grouping = _grouping(payload, 'singleton')
        baseline = infer(payload)
        _assert_same(infer_correlated(payload, grouping, r=r), baseline)
        _assert_same(infer_correlated_reference(payload, grouping, r=r), baseline)
    # Singleton means separate new group effects, not fresh B/E/M/C each time.
    repeated = _payload(((0, 1),) * 3, n=1)
    result = infer_correlated(repeated, _grouping(repeated, 'singleton'), r=r)
    assert result['patches']['p0']['event'] == pytest.approx(
        0.9149413740457828, abs=1e-10)


def test_zero_correlation_reproduces_full_baseline_for_every_frozen_prefix():
    raw = (FIXTURES / 'public' / 'case_0007.json').read_bytes()
    payload = json.loads(raw)
    grouping = _grouping(payload, raw=raw)
    for end in range(len(payload['reports']) + 1):
        prefix = copy.deepcopy(payload)
        prefix['reports'] = prefix['reports'][:end]
        expected = infer(prefix)
        _assert_same(infer_correlated(payload, grouping, r='0', prefix_length=end), expected)
        _assert_same(infer_correlated_reference(
            payload, grouping, r='0', prefix_length=end), expected)


@pytest.mark.parametrize('r', ('0.2', '0.5', '0.8'))
def test_mixed_pair_preserves_all_posteriors_and_shifts_log_evidence(r):
    payload = _payload(((0, 0), (0, 2)))
    baseline = infer(payload)
    for result in (
        infer_correlated(payload, _grouping(payload), r=r),
        infer_correlated_reference(payload, _grouping(payload), r=r),
    ):
        _assert_same(result, baseline, evidence=False)
        assert float(result['log_evidence']) - baseline['log_evidence'] == pytest.approx(
            math.log1p(-float(r)), abs=1e-9, rel=0)


@pytest.mark.parametrize('r_text', ('0.2', '0.5', '0.8'))
def test_triple_identical_reports_match_evidence_weighted_polynomial_identity(r_text):
    r = float(r_text)
    payload = _payload(((0, 1),) * 3)
    coefficients = (2*r*r/(1+r), 3*r*(1-r)/(1+r), (1-r)**2/(1+r))
    baselines = [infer(_payload(((0, 1),) * count)) for count in (1, 2, 3)]
    actual = infer_correlated(payload, _grouping(payload), r=r_text)
    _assert_unnormalized_combination(actual, baselines, coefficients)
    _assert_same(infer_correlated_reference(payload, _grouping(payload), r=r_text), actual)
    assert set(actual['patches']) == {'p0', 'p1'}
    assert actual['patches']['p1']['eligible'] == pytest.approx(0.55)
    # Shared Gamma and source states remain joint, even with an unobserved patch.
    independent_any = 1-math.prod(1-p['event'] for p in actual['patches'].values())
    assert abs(actual['global']['any_event']-independent_any) > 1e-4


def test_local_group_effects_do_not_split_the_original_cross_location_source_state():
    payload = _payload(((0, 1), (0, 1), (1, 3)))
    actual = infer_correlated(payload, _grouping(payload), r='0.5')
    once = infer(_payload(((0, 1), (1, 3))))
    twice = infer(payload)
    _assert_unnormalized_combination(actual, [once, twice], [0.5, 0.5])
    _assert_same(infer_correlated_reference(payload, _grouping(payload), r='0.5'), actual)
    joint = actual['global']['branch_source']['S_degraded']
    independent = (actual['global']['branch_structural']
                   * actual['global']['source_degraded'])
    assert abs(joint-independent) > 1e-5


def test_group_labels_and_within_group_order_cannot_change_the_posterior():
    payload = _payload(((0, 1), (0, 2), (0, 1)))
    grouping = _grouping(payload)
    saved_payload, saved_grouping = copy.deepcopy(payload), copy.deepcopy(grouping)
    expected = infer_correlated(payload, grouping, r='0.5')
    renamed = copy.deepcopy(grouping)
    renamed['report_groups'] = {rid: 'arbitrary-renamed-group'
                                for rid in grouping['report_groups']}
    _assert_same(infer_correlated(payload, renamed, r='0.5'), expected)
    permuted = copy.deepcopy(payload)
    permuted['reports'] = [permuted['reports'][i] for i in (1, 2, 0)]
    _assert_same(infer_correlated(permuted, _grouping(permuted), r='0.5'), expected)
    assert payload == saved_payload
    assert grouping == saved_grouping


def test_private_counterexample_pair_has_equal_public_result_without_reading_private_files():
    results = []
    for name in ('case_0007', 'case_0009'):
        raw = (FIXTURES / 'public' / f'{name}.json').read_bytes()
        payload = json.loads(raw)
        results.append(infer_correlated(payload, _grouping(payload, raw=raw), r='0.8'))
    _assert_same(results[0], results[1], tolerance=0)


@pytest.mark.parametrize('mutation', (
    'missing_report', 'extra_report', 'canonical_hash', 'raw_hash_format',
    'unknown_field', 'wrong_schema', 'wrong_view', 'empty_group', 'blank_group',
))
def test_sidecar_errors_fail_closed_even_for_zero_correlation_and_empty_prefix(mutation):
    payload = _payload(((0, 1), (0, 2)))
    grouping = _grouping(payload)
    if mutation == 'missing_report':
        del grouping['report_groups']['r1']
    elif mutation == 'extra_report':
        grouping['report_groups']['future_unseen_report'] = 'g'
    elif mutation == 'canonical_hash':
        grouping['public_payload_sha256'] = '0' * 64
    elif mutation == 'raw_hash_format':
        grouping['public_input_sha256'] = 'not-a-digest'
    elif mutation == 'unknown_field':
        grouping['private_truth'] = {'M': True}
    elif mutation == 'wrong_schema':
        grouping['schema_version'] = 'h5.correlation.grouping.v999'
    elif mutation == 'wrong_view':
        grouping['view'] = 'outcome_selected'
    elif mutation == 'empty_group':
        grouping['report_groups']['r1'] = ''
    elif mutation == 'blank_group':
        grouping['report_groups']['r1'] = '   '
    for method in (infer_correlated, infer_correlated_reference):
        result = method(payload, grouping, r='0', prefix_length=0)
        assert result['status'] == 'input_error', result
        assert result['log_evidence'] is None


@pytest.mark.parametrize('origin', ('sensor', 'simulated_capture', 'unknown', ''))
def test_offline_analysis_does_not_accept_capture_provenance_claims(origin):
    payload = _payload(((0, 1),))
    grouping = _grouping(payload)
    grouping['origin'] = origin
    for method in (infer_correlated, infer_correlated_reference):
        result = method(payload, grouping, r='0.5')
        assert result['status'] != 'ok', result
        assert result['log_evidence'] is None


@pytest.mark.parametrize('mode', ('cross_patch', 'split_same_condition', 'merged_singletons'))
def test_result_dependent_or_incompatible_group_partitions_are_rejected(mode):
    reports = ((0, 1), (1, 1)) if mode == 'cross_patch' else ((0, 1), (0, 2))
    payload = _payload(reports)
    grouping = _grouping(payload, 'singleton' if mode == 'merged_singletons'
                         else 'same_condition')
    if mode == 'split_same_condition':
        grouping['report_groups']['r1'] = 'chosen_from_report_result'
    else:
        grouping['report_groups'] = {'r0': 'merged', 'r1': 'merged'}
    for method in (infer_correlated, infer_correlated_reference):
        result = method(payload, grouping, r='0.5')
        assert result['status'] != 'ok', result
        assert result['log_evidence'] is None


@pytest.mark.parametrize('prefix_length', (-1, 4, True, '1', 1.5))
def test_prefix_must_be_an_integer_within_the_bound_original_history(prefix_length):
    payload = _payload(((0, 1),) * 3)
    for method in (infer_correlated, infer_correlated_reference):
        result = method(payload, _grouping(payload), r='0.5', prefix_length=prefix_length)
        assert result['status'] == 'input_error', result


def test_full_history_is_bound_and_validated_before_prefix_truncation():
    payload = _payload(((0, 1),) * 3)
    grouping = _grouping(payload)
    changed = copy.deepcopy(payload)
    changed['reports'][-1]['outcome'] = 'suspected'
    truncated = copy.deepcopy(payload)
    truncated['reports'] = truncated['reports'][:1]
    long_payload = _payload(((0, 1),) * 4)
    for method in (infer_correlated, infer_correlated_reference):
        # Neither tampering outside the requested prefix nor rebinding the
        # whole-history sidecar to a shortened payload can evade validation.
        for invalid in (changed, truncated):
            assert method(invalid, grouping, r='0.5', prefix_length=1)['status'] == 'input_error'
        result = method(long_payload, _grouping(long_payload), r='0.5', prefix_length=1)
        assert result['status'] == 'out_of_scope', result
        assert result['log_evidence'] is None


def test_group_length_limit_does_not_become_an_unstated_total_history_limit():
    payload = _payload(((0, 1),) * 4)
    grouping = _grouping(payload, 'singleton')
    baseline = infer(payload)
    _assert_same(infer_correlated(payload, grouping, r='0.8'), baseline)
    _assert_same(infer_correlated_reference(payload, grouping, r='0.8'), baseline)


@pytest.mark.parametrize('quality', ('0.79', '0.30', '0.81'))
def test_reference_condition_does_not_extrapolate_to_other_quality_values(quality):
    payload = _payload(((0, 1),))
    payload['reports'][0]['quality'] = quality
    for method in (infer_correlated, infer_correlated_reference):
        result = method(payload, _grouping(payload), r='0.5')
        assert result['status'] == 'out_of_scope', result
        assert result['log_evidence'] is None


@pytest.mark.parametrize('r', ('0.1', '1', '-0.2', 'NaN', 0.5, True))
def test_unapproved_or_invalid_correlation_values_are_not_silently_coerced(r):
    payload = _payload(((0, 1),))
    expected = 'out_of_scope' if r == '0.1' else 'input_error'
    for method in (infer_correlated, infer_correlated_reference):
        result = method(payload, _grouping(payload), r=r)
        assert result['status'] == expected, result
        assert result['log_evidence'] is None


def test_no_epsilon_or_later_report_can_restore_mathematical_zero_support():
    payload = _payload(((0, 0), (0, 1), (0, 1)), n=1)
    payload['model'].update(false_admission='0', false_rejection='0',
                            joint_mimic_trigger='0')
    for method in (infer_correlated, infer_correlated_reference):
        grouping = _grouping(payload)
        first = method(payload, grouping, r='0.5', prefix_length=1)
        assert first['status'] == 'ok'
        assert float(first['patches']['p0']['eligible']) == 0
        for length in (2, 3):
            result = method(payload, grouping, r='0.5', prefix_length=length)
            assert result['status'] == 'model_unsupported', result
            assert result['log_evidence'] is None
    probabilities = ('0.1', '0', '0.3', '0.6')
    for r in RS:
        assert local_log_likelihood(probabilities, (1, 1), r) == -math.inf
        assert local_likelihood_reference(probabilities, (1, 1), r) == Decimal(0)
        assert local_log_likelihood(probabilities, (), r) == 0
        assert local_likelihood_reference(probabilities, (), r) == Decimal(1)


def test_positive_float_underflow_is_distinct_from_impossible_observation():
    payload = _payload(((0, 1),), n=1)
    payload['model'].update(exposure_probability='0', column_mimic_probability='0',
                            false_admission='1e-323')
    grouping = _grouping(payload)
    reference = infer_correlated_reference(payload, grouping, r='0.8')
    assert reference['status'] == 'ok', reference
    assert float(reference['log_evidence']) < -745
    result = infer_correlated(payload, grouping, r='0.8')
    assert result['status'] in ('ok', 'numerical_failure'), result
    if result['status'] == 'ok':
        _assert_same(result, reference)
    else:
        assert result['log_evidence'] is None


@pytest.mark.parametrize('r', RS)
def test_ordered_local_kernel_normalizes_and_is_exchangeable(r):
    probabilities = ('0.1', '0.2', '0.3', '0.4')
    # Pair enumeration independently catches an accidental multinomial
    # arrangement factor. The delivery runner covers all 85 short sequences.
    pairs = list(itertools.product(range(4), repeat=2))
    assert math.fsum(math.exp(local_log_likelihood(probabilities, seq, r))
                     for seq in pairs) == pytest.approx(1, abs=1e-12, rel=0)
    with localcontext() as context:
        context.prec = 80
        total = sum((local_likelihood_reference(probabilities, seq, r)
                     for seq in pairs), Decimal(0))
        assert abs(total-1) < Decimal('1e-75')
    for seq in ((0, 1, 0), (1, 0, 0), (0, 0, 1)):
        value = math.exp(local_log_likelihood(probabilities, seq, r))
        reference = local_likelihood_reference(probabilities, seq, r)
        assert value == pytest.approx(float(reference), abs=1e-15, rel=0)
        assert value == pytest.approx(
            math.exp(local_log_likelihood(probabilities, (0, 0, 1), r)),
            abs=1e-15, rel=0)


@pytest.mark.parametrize('probabilities,categories', (
    (('0.1', '0.2', '0.3', '0.5'), (1,)),
    (('0.1', '-0.1', '0.3', '0.7'), (1,)),
    (('NaN', '0.2', '0.3', '0.5'), (1,)),
    ((True, 0, 0, 0), (0,)),
    (('0.1', '0.2', '0.3', '0.4'), (True,)),
    (('0.1', '0.2', '0.3', '0.4'), (4,)),
))
def test_local_helper_rejects_invalid_simplex_and_categories(probabilities, categories):
    with pytest.raises(ValueError):
        local_log_likelihood(probabilities, categories, '0.5')
    with pytest.raises(ValueError):
        local_likelihood_reference(probabilities, categories, '0.5')


def test_decimal_reference_precision_is_checked_before_float_conversion():
    payload = _payload(((0, 1), (0, 1), (1, 3)))
    grouping = _grouping(payload)
    low = infer_correlated_reference(payload, grouping, r='0.8', precision=60)
    high = infer_correlated_reference(payload, grouping, r='0.8', precision=80)
    low_numbers, high_numbers = _numbers(low), _numbers(high)
    with localcontext() as context:
        context.prec = 90
        for key in low_numbers:
            assert isinstance(low_numbers[key], str)
            assert isinstance(high_numbers[key], str)
            assert abs(Decimal(low_numbers[key])-Decimal(high_numbers[key])) <= Decimal('1e-30'), key
