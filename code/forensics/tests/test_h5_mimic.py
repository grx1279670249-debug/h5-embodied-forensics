"""Independent identities and input boundaries for the approved M-prior pilot.

The tests build sidecars directly from archived public geometry.  The tiny
oracle enumerates complete B/E/M/C/Z states and integrates the Gamma branch
analytically; it does not use either new inference implementation's kernels.
"""

import copy
import hashlib
import itertools
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from forensics.inference import h5_mimic
from forensics.inference import h5_offline
from forensics.inference.h5_mimic_reference import (
    calculate_reference_with_mimic_probabilities,
    infer_mimic_reference,
)
from forensics.inference.h5_offline import infer


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures' / 'h5_offline_v1'
GEOMETRY = ROOT / '方案重审交付/2026-10-19_H5数值路线确认/公开几何输入核查.json'
GEOMETRY_SHA = '7d313da868a2d3572c85ca09b366365cbd2cc7da317af57019a3d79b0f472ee1'
PROFILES = ('area', 'priority_tilt', 'inverse_priority_tilt')
RATES = ('0.01', '0.10', '0.30')
METHODS = (h5_mimic.infer_mimic, infer_mimic_reference)
LOWER_METHODS = (
    h5_mimic.calculate_with_mimic_probabilities,
    calculate_reference_with_mimic_probabilities,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode()


def _public(name='case_0007'):
    raw = (FIXTURES / 'public' / f'{name}.json').read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _geometry():
    raw = GEOMETRY.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == GEOMETRY_SHA
    source = json.loads(raw, parse_float=Decimal)
    return sorted((
        {'id': row['id'], 'area_m2': str(row['area_m2']),
         'priority_overlap': str(row['priority_overlap'])}
        for row in source['patches']
    ), key=lambda row: row['id'])


def _weights(geometry, profile):
    with localcontext() as context:
        context.prec = 80
        unnormalized = {}
        for row in geometry:
            area = Decimal(row['area_m2'])
            factor = 1 + Decimal(row['priority_overlap'])
            unnormalized[row['id']] = (
                area if profile == 'area' else
                area * factor if profile == 'priority_tilt' else area / factor)
        total = sum(unnormalized.values(), Decimal(0))
        return {key: str(value / total) for key, value in unnormalized.items()}


def _scenario(payload, rate='0.10', profile='area', raw_sha=None):
    geometry = _geometry()
    canonical_sha = hashlib.sha256(_canonical(payload)).hexdigest()
    return {
        'schema_version': 'h5.mimic.scenario.v1',
        'origin': 'offline_assumed_reports',
        'public_input_sha256': raw_sha or canonical_sha,
        'public_payload_sha256': canonical_sha,
        'geometry_sha256': GEOMETRY_SHA,
        'geometry_payload_sha256': hashlib.sha256(_canonical(geometry)).hexdigest(),
        'geometry': geometry,
        'column_mimic_probability': rate,
        'profile': profile,
        'weights': _weights(geometry, profile),
        'extra_residual_correlation': '0',
    }


def _mus(scenario):
    with localcontext() as context:
        context.prec = 80
        log_absent = (1 - Decimal(scenario['column_mimic_probability'])).ln()
        return {key: str(1 - (log_absent * Decimal(weight)).exp())
                for key, weight in scenario['weights'].items()}


def _numbers(result, exclude_mimic=False):
    assert result['status'] == 'ok', result
    values = {'log_evidence': result['log_evidence']}

    def walk(value, prefix):
        for key, item in value.items():
            if isinstance(item, dict):
                walk(item, f'{prefix}.{key}')
            elif not (exclude_mimic and key == 'mimic'):
                values[f'{prefix}.{key}'] = item

    walk(result['global'], 'global')
    walk(result['patches'], 'patches')
    return values


def _assert_same(actual, expected, *, exclude_mimic=False, tolerance=1e-9):
    a, b = _numbers(actual, exclude_mimic), _numbers(expected, exclude_mimic)
    assert a.keys() == b.keys()
    for key in a:
        assert float(a[key]) == pytest.approx(float(b[key]), abs=tolerance, rel=0), key


def _report(identifier, position='p0', category=1):
    outcomes = ('indeterminate', 'buckling_cue', 'suspected', 'local_no_detection')
    return {
        'id': identifier, 'patch_id': position, 'source_group': 'visual_0',
        'repeat_group': f'visual_0:{position}', 'modality': 'visual',
        'quality': '0.80', 'qualification': category != 0,
        'outcome': outcomes[category],
    }


def _tiny_payload(categories=()):
    payload, _ = _public()
    payload['scope']['patches'] = [
        {'id': 'p0', 'area_m2': '0.25'}, {'id': 'p1', 'area_m2': '0.75'}]
    payload['prior']['structural_probabilities'] = {'p0': '0.2', 'p1': '0.375'}
    payload['reports'] = [_report(f'r{index}', position, category)
                          for index, (position, category) in enumerate(categories)]
    return payload


def _enumerated_oracle(categories, mu):
    """Finite states with exact Gamma(1,1) Laplace weights for two positions."""
    areas, structural = (0.25, 0.75), (0.2, 0.375)
    tables = (
        ((0.02, 0.05, 0.93), (0.90, 0.05, 0.05)),
        ((0.10, 0.15, 0.75), (0.60, 0.15, 0.25)),
    )
    totals = {'evidence': 0.0, 'any_event': 0.0}
    totals.update({f'{z}_{c}': 0.0 for z in ('S', 'F') for c in ('normal', 'degraded')})
    totals.update({f'{key}{index}': 0.0 for key in ('B', 'E', 'M') for index in (0, 1)})
    for z, c, *states in itertools.product((0, 1), repeat=8):
        bs, es, ms = states[:2], states[2:4], states[4:6]
        if z == 0:
            pb = math.prod(s if b else 1-s for s, b in zip(structural, bs))
        else:
            absent = sum(a for a, b in zip(areas, bs) if not b)
            present = [a for a, b in zip(areas, bs) if b]
            pb = sum((-1)**sum(selected) /
                     (1 + absent + sum(a for a, take in zip(present, selected) if take))
                     for selected in itertools.product((0, 1), repeat=len(present)))
        weight = 0.5 * (0.1 if c else 0.9) * pb
        weight *= math.prod(0.55 if e else 0.45 for e in es)
        weight *= math.prod(p if m else 1-p for p, m in zip(mu, ms))
        for position, category in categories:
            i = int(position[1:])
            if es[i]:
                if category == 0:
                    likelihood = 0.10
                else:
                    classification = tables[c][bs[i]][category-1]
                    if ms[i]:
                        classification = 0.8*(category == 1) + 0.2*classification
                    likelihood = 0.9*classification
            else:
                trigger = 0.5 if ms[i] else 0.0
                likelihood = ((1-trigger)*0.95 if category == 0 else
                              trigger*(category == 1) +
                              (1-trigger)*0.05*(0.1, 0.8, 0.1)[category-1])
            weight *= likelihood
        totals['evidence'] += weight
        totals['any_event'] += weight*any(bs)
        totals[f"{('S', 'F')[z]}_{('normal', 'degraded')[c]}"] += weight
        for index in (0, 1):
            for key, state in (('B', bs), ('E', es), ('M', ms)):
                totals[f'{key}{index}'] += weight*state[index]
    evidence = totals.pop('evidence')
    posterior = {key: value/evidence for key, value in totals.items()}
    joint = {key: posterior[key] for key in ('S_normal', 'S_degraded', 'F_normal', 'F_degraded')}
    return {
        'status': 'ok', 'log_evidence': math.log(evidence),
        'global': {
            'any_event': posterior['any_event'], 'branch_source': joint,
            'branch_structural': joint['S_normal']+joint['S_degraded'],
            'source_degraded': joint['S_degraded']+joint['F_degraded'],
        },
        'patches': {f'p{i}': {
            'event': posterior[f'B{i}'], 'eligible': posterior[f'E{i}'],
            'mimic': posterior[f'M{i}'],
        } for i in (0, 1)},
    }


@pytest.mark.parametrize('categories', (
    (), (('p0', 1),), (('p0', 1),)*3,
    (('p0', 0), ('p0', 2)), (('p0', 1), ('p1', 3)),
))
def test_new_m_prior_matches_independent_complete_scene_enumeration(categories):
    payload = _tiny_payload(categories)
    mu = {'p0': '0.07', 'p1': '0.13'}
    expected = _enumerated_oracle(categories, (0.07, 0.13))
    saved = copy.deepcopy(payload)
    for method in LOWER_METHODS:
        _assert_same(method(payload, mu), expected)
    assert payload == saved


@pytest.mark.parametrize('name', ('case_0007', 'case_0011', 'case_0015'))
def test_center_configuration_reproduces_old_baseline_at_every_prefix(name):
    payload, raw_sha = _public(name)
    scenario = _scenario(payload, raw_sha=raw_sha)
    for end in range(len(payload['reports'])+1):
        prefix = copy.deepcopy(payload)
        prefix['reports'] = prefix['reports'][:end]
        expected = infer(prefix)
        # The center's primary entry explicitly delegates to the old path.
        actual = h5_mimic.infer_mimic(payload, scenario, prefix_length=end)
        _assert_same(actual, expected, tolerance=0)
        _assert_same(infer_mimic_reference(payload, scenario, prefix_length=end), expected)


@pytest.mark.parametrize('rate,profile', tuple(itertools.product(RATES, PROFILES)))
def test_empty_history_changes_only_mimic_prior_and_preserves_full_scope(rate, profile):
    payload, raw_sha = _public()
    scenario = _scenario(payload, rate, profile, raw_sha)
    saved_payload, saved_scenario = copy.deepcopy(payload), copy.deepcopy(scenario)
    empty = copy.deepcopy(payload)
    empty['reports'] = []
    expected = infer(empty)
    mus = _mus(scenario)
    for method in METHODS:
        actual = method(payload, scenario, prefix_length=0)
        _assert_same(actual, expected, exclude_mimic=True)
        assert len(actual['patches']) == 144
        for key, probability in mus.items():
            assert float(actual['patches'][key]['mimic']) == pytest.approx(
                float(probability), abs=1e-12, rel=0)
        absent = math.prod(1-float(row['mimic']) for row in actual['patches'].values())
        assert 1-absent == pytest.approx(float(rate), abs=1e-12, rel=0)
    assert payload == saved_payload
    assert scenario == saved_scenario


@pytest.mark.parametrize('profile', PROFILES)
def test_d_history_leaves_b_and_z_at_their_prior_under_each_spatial_shape(profile):
    payload, raw_sha = _public('case_0011')
    scenario = _scenario(payload, '0.30', profile, raw_sha)
    for method in METHODS:
        empty = method(payload, scenario, prefix_length=0)
        final = method(payload, scenario)
        assert final['status'] == empty['status'] == 'ok'
        for key in ('any_event', 'branch_structural'):
            assert float(final['global'][key]) == pytest.approx(
                float(empty['global'][key]), abs=1e-9, rel=0)
        for key in final['patches']:
            assert float(final['patches'][key]['event']) == pytest.approx(
                float(empty['patches'][key]['event']), abs=1e-9, rel=0)
        observed = payload['reports'][0]['patch_id']
        assert abs(float(final['patches'][observed]['eligible'])-0.55) > 0.1


def test_all_public_identical_pairs_return_identical_results_without_private_input():
    pairs = (
        ('case_0001', 'case_0002'), ('case_0003', 'case_0004'),
        ('case_0005', 'case_0006'), ('case_0007', 'case_0009'),
        ('case_0008', 'case_0010'), ('case_0011', 'case_0012'),
    )
    for first, second in pairs:
        results = []
        for name in (first, second):
            payload, raw_sha = _public(name)
            results.append(h5_mimic.infer_mimic(
                payload, _scenario(payload, '0.30', 'inverse_priority_tilt', raw_sha)))
        _assert_same(*results, tolerance=0)


def test_all_nine_scenarios_use_the_same_conditional_joint_report_likelihood(monkeypatch):
    """Inspect the kernels actually used, against an independent 16-state table."""
    original = h5_offline._history_logs
    inspected = []

    def checked_history(payload, model):
        histories = original(payload, model)
        report = payload['reports'][0]
        assert len(payload['reports']) == 1
        category = ('indeterminate', 'buckling_cue', 'suspected',
                    'local_no_detection').index(report['outcome'])
        table = histories[report['patch_id']]
        visual = (
            ((0.02, 0.05, 0.93), (0.90, 0.05, 0.05)),
            ((0.10, 0.15, 0.75), (0.60, 0.15, 0.25)),
        )
        for c, b, e, m in itertools.product((0, 1), repeat=4):
            if e:
                expected = (0.1 if category == 0 else
                            0.9*(0.8*m*(category == 1) +
                                 (1-0.8*m)*visual[c][b][category-1]))
            else:
                expected = ((1-0.5*m)*0.95 if category == 0 else
                            0.5*m*(category == 1) +
                            (1-0.5*m)*0.05*(0.1, 0.8, 0.1)[category-1])
            assert math.exp(table[c, b, e, m]) == pytest.approx(
                expected, abs=1e-14, rel=0)
        inspected.append(category)
        return histories

    monkeypatch.setattr(h5_offline, '_history_logs', checked_history)
    monkeypatch.setattr(h5_mimic, '_history_logs', checked_history)
    # All four joint categories are already present in the frozen fixtures.
    for name in ('case_0001', 'case_0003', 'case_0005', 'case_0008'):
        payload, raw_sha = _public(name)
        for rate, profile in itertools.product(RATES, PROFILES):
            result = h5_mimic.infer_mimic(
                payload, _scenario(payload, rate, profile, raw_sha))
            assert result['status'] == 'ok', result
    assert len(inspected) == 36
    assert all(inspected.count(category) == 9 for category in range(4))


def test_unobserved_weight_redistribution_cannot_change_evidence_or_b_e_c_z():
    payload, raw_sha = _public('case_0015')
    scenario = _scenario(payload, '0.30', 'priority_tilt', raw_sha)
    altered = copy.deepcopy(scenario)
    observed = {row['patch_id'] for row in payload['reports']}
    unobserved = [key for key in scenario['weights'] if key not in observed]
    a, b = unobserved[0], unobserved[-1]
    with localcontext() as context:
        context.prec = 80
        wa, wb = Decimal(scenario['weights'][a]), Decimal(scenario['weights'][b])
        altered['weights'][a], altered['weights'][b] = str(wa/2), str(wb+wa/2)
    # This is an authorized algebraic probe, not a tenth spatial scenario.
    original_mu, altered_mu = _mus(scenario), _mus(altered)
    assert all(original_mu[key] == altered_mu[key] for key in observed)
    for method in LOWER_METHODS:
        original = method(payload, original_mu)
        changed = method(payload, altered_mu)
        _assert_same(changed, original, exclude_mimic=True)
        for key in unobserved:
            assert float(changed['patches'][key]['mimic']) == pytest.approx(
                float(altered_mu[key]), abs=1e-12, rel=0)
        assert float(changed['patches'][a]['mimic']) != float(original['patches'][a]['mimic'])
    # Arbitrary weights must never pass through the named production scenario.
    for method in METHODS:
        assert method(payload, altered)['status'] == 'input_error'


@pytest.mark.parametrize('mutation', (
    'missing_weight', 'extra_weight', 'wrong_weight', 'zero_weight', 'nan_weight',
    'numeric_weight', 'wrong_geometry_file_hash', 'wrong_geometry_payload_hash',
    'canonical_payload_hash', 'raw_hash_format', 'extra_private_field',
    'private_geometry_field', 'duplicate_geometry_id', 'noncanonical_geometry_order',
    'wrong_schema',
))
def test_invalid_sidecars_fail_closed_even_at_the_center_and_empty_prefix(mutation):
    payload, raw_sha = _public()
    scenario = _scenario(payload, raw_sha=raw_sha)
    first = next(iter(scenario['weights']))
    if mutation == 'missing_weight':
        del scenario['weights'][first]
    elif mutation == 'extra_weight':
        scenario['weights']['not_in_scope'] = '0.01'
    elif mutation == 'wrong_weight':
        scenario['weights'][first] = '0.001'
    elif mutation == 'zero_weight':
        scenario['weights'][first] = '0'
    elif mutation == 'nan_weight':
        scenario['weights'][first] = 'NaN'
    elif mutation == 'numeric_weight':
        scenario['weights'][first] = 0.001
    elif mutation == 'wrong_geometry_file_hash':
        scenario['geometry_sha256'] = '0'*64
    elif mutation == 'wrong_geometry_payload_hash':
        scenario['geometry_payload_sha256'] = '0'*64
    elif mutation == 'canonical_payload_hash':
        scenario['public_payload_sha256'] = '0'*64
    elif mutation == 'raw_hash_format':
        scenario['public_input_sha256'] = 'not-a-digest'
    elif mutation == 'extra_private_field':
        scenario['private_truth'] = {'M': True}
    elif mutation == 'private_geometry_field':
        scenario['geometry'][0]['actual_mimic'] = True
    elif mutation == 'duplicate_geometry_id':
        scenario['geometry'][1]['id'] = scenario['geometry'][0]['id']
    elif mutation == 'noncanonical_geometry_order':
        scenario['geometry'].reverse()
    else:
        scenario['schema_version'] = 'h5.mimic.scenario.v999'
    for method in METHODS:
        result = method(payload, scenario, prefix_length=0)
        assert result['status'] == 'input_error', result
        assert result['log_evidence'] is None


def test_rehashed_forged_geometry_cannot_impersonate_the_archived_public_covariates():
    payload, raw_sha = _public()
    scenario = _scenario(payload, '0.30', 'priority_tilt', raw_sha)
    scenario['geometry'][0]['priority_overlap'] = '0.5'
    scenario['geometry_payload_sha256'] = hashlib.sha256(
        _canonical(scenario['geometry'])).hexdigest()
    scenario['weights'] = _weights(scenario['geometry'], scenario['profile'])
    for method in METHODS:
        result = method(payload, scenario)
        assert result['status'] == 'input_error', result


@pytest.mark.parametrize('field,value', (
    ('origin', 'simulated_capture'), ('origin', 'sensor'),
    ('column_mimic_probability', '0.20'), ('column_mimic_probability', 0.10),
    ('column_mimic_probability', 'NaN'), ('profile', 'positive_report_selected'),
    ('extra_residual_correlation', '0.2'),
))
def test_unapproved_scenarios_and_capture_claims_are_rejected(field, value):
    payload, raw_sha = _public()
    scenario = _scenario(payload, raw_sha=raw_sha)
    scenario[field] = value
    for method in METHODS:
        result = method(payload, scenario)
        assert result['status'] in ('input_error', 'out_of_scope'), result
        assert result['log_evidence'] is None


@pytest.mark.parametrize('prefix', (-1, 4, True, '1', 1.5))
def test_prefix_is_an_integer_inside_the_bound_full_history(prefix):
    payload, raw_sha = _public()
    for method in METHODS:
        result = method(payload, _scenario(payload, raw_sha=raw_sha), prefix_length=prefix)
        assert result['status'] == 'input_error', result


def test_full_history_validation_cannot_be_bypassed_with_an_early_prefix():
    payload, raw_sha = _public()
    scenario = _scenario(payload, raw_sha=raw_sha)
    tampered = copy.deepcopy(payload)
    tampered['reports'][-1]['outcome'] = 'suspected'
    invalid = copy.deepcopy(payload)
    invalid['reports'][-1]['private_truth'] = {'M': True}
    too_long = copy.deepcopy(payload)
    fourth = copy.deepcopy(too_long['reports'][-1])
    fourth['id'] = 'fourth_report'
    too_long['reports'].append(fourth)
    for method in METHODS:
        assert method(tampered, scenario, prefix_length=1)['status'] == 'input_error'
        assert method(invalid, _scenario(invalid), prefix_length=1)['status'] == 'input_error'
        result = method(too_long, _scenario(too_long), prefix_length=1)
        assert result['status'] == 'out_of_scope', result


@pytest.mark.parametrize('mutation', ('quality', 'base_m_rate', 'gamma_shape', 'third_position'))
def test_pilot_scope_is_not_silently_extrapolated(mutation):
    payload, _ = _public()
    if mutation == 'quality':
        payload['reports'][-1]['quality'] = '0.81'
    elif mutation == 'base_m_rate':
        payload['model']['column_mimic_probability'] = '0.30'
    elif mutation == 'gamma_shape':
        payload['prior']['gamma_shape'] = '2'
    else:
        keys = list(payload['prior']['structural_probabilities'])
        for report, key in zip(payload['reports'], keys[:3]):
            report['patch_id'] = key
            report['repeat_group'] = f'visual_0:{key}'
    for method in METHODS:
        result = method(payload, _scenario(payload), prefix_length=0)
        assert result['status'] == 'out_of_scope', result


def test_area_cannot_be_repurposed_as_mimic_weight_even_after_rebinding_payload():
    payload, _ = _public()
    payload['scope']['patches'][0]['area_m2'] = '0.25'
    for method in METHODS:
        result = method(payload, _scenario(payload))
        assert result['status'] == 'input_error', result


def test_zero_support_does_not_become_finite_by_changing_positive_mimic_prior():
    payload = _tiny_payload((('p0', 0), ('p0', 1), ('p0', 1)))
    payload['model'].update(false_admission='0', false_rejection='0',
                            joint_mimic_trigger='0')
    for method in LOWER_METHODS:
        for end in (2, 3):
            prefix = copy.deepcopy(payload)
            prefix['reports'] = prefix['reports'][:end]
            result = method(prefix, {'p0': '0.07', 'p1': '0.13'})
            assert result['status'] == 'model_unsupported', result
            assert result['log_evidence'] is None


def test_strictly_positive_prior_underflow_is_numerical_failure_not_zero_support():
    payload = _tiny_payload((('p0', 1),))
    payload['model'].update(exposure_probability='0', false_admission='0')
    mu = {'p0': '1e-400', 'p1': '0.13'}
    reference = calculate_reference_with_mimic_probabilities(payload, mu)
    assert reference['status'] == 'ok', reference
    assert float(reference['log_evidence']) < -745
    result = h5_mimic.calculate_with_mimic_probabilities(payload, mu)
    assert result['status'] == 'numerical_failure', result
    assert result['log_evidence'] is None


@pytest.mark.parametrize('bad_mu', (
    {'p0': '0.1'}, {'p0': '0.1', 'p1': '0.2', 'private': '0.3'},
    {'p0': '0', 'p1': '0.2'}, {'p0': '1', 'p1': '0.2'},
    {'p0': 'NaN', 'p1': '0.2'}, {'p0': 0.1, 'p1': '0.2'},
))
def test_low_level_probe_requires_complete_finite_positive_decimal_probabilities(bad_mu):
    for method in LOWER_METHODS:
        result = method(_tiny_payload(), bad_mu)
        assert result['status'] == 'input_error', result
        assert result['log_evidence'] is None


def test_decimal_precision_agreement_is_compared_before_float_conversion():
    payload, raw_sha = _public('case_0015')
    scenario = _scenario(payload, '0.01', 'inverse_priority_tilt', raw_sha)
    low = infer_mimic_reference(payload, scenario, precision=60)
    high = infer_mimic_reference(payload, scenario, precision=80)
    low_values, high_values = _numbers(low), _numbers(high)
    with localcontext() as context:
        context.prec = 90
        for key, value in low_values.items():
            assert isinstance(value, str)
            assert isinstance(high_values[key], str)
            assert abs(Decimal(value)-Decimal(high_values[key])) <= Decimal('1e-30'), key
    _assert_same(h5_mimic.infer_mimic(payload, scenario, refined=True), high)
