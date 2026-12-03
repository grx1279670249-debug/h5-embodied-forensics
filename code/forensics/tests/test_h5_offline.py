"""Independent checks of the H5 offline model and its public input boundary.

The tiny oracle enumerates complete scene states, including every B assignment.
It deliberately does not use the updater's local likelihoods or integration code.
"""

import copy
import itertools
import math
from decimal import Decimal

import pytest

from forensics.inference import h5_offline
from forensics.inference.h5_reference import infer_reference


OUTCOMES = ('buckling_cue', 'suspected', 'local_no_detection')


def _payload(n=2, reports=()):
    """Small complete scopes, with both prior branches' any-event rate 1/2."""
    areas, structural = (['1'], ['0.5']) if n == 1 else (['0.25', '0.75'], ['0.2', '0.375'])
    return {
        'schema_version': 'h5.offline.v1',
        'scope': {'component_id': 'P2_C1', 'patches': [
            {'id': f'p{i}', 'area_m2': a} for i, a in enumerate(areas)
        ]},
        'prior': {
            'structural_probabilities': {f'p{i}': s for i, s in enumerate(structural)},
            'mixture_weight': '0.5', 'gamma_shape': '1', 'gamma_rate': '1',
        },
        'model': {
            'exposure_probability': '0.55', 'column_mimic_probability': '0.10',
            'source_degraded_probability': '0.10', 'false_admission': '0.05',
            'false_rejection': '0.10', 'joint_mimic_trigger': '0.50',
            'eligible_mimic_trigger': '0.80', 'background': ['0.10', '0.80', '0.10'],
            'visual_table': {
                'normal': {'absent': ['0.02', '0.05', '0.93'], 'present': ['0.90', '0.05', '0.05']},
                'degraded': {'absent': ['0.10', '0.15', '0.75'], 'present': ['0.60', '0.15', '0.25']},
            },
        },
        'reports': [_report(j, i, r, y) for j, (i, r, y) in enumerate(reports, 1)],
    }


def _report(j, i=0, r=True, y=0):
    return {'id': f'r{j:04d}', 'patch_id': f'p{i}', 'source_group': 'visual_0',
            'repeat_group': f'visual_0:p{i}', 'modality': 'visual', 'quality': '0.80',
            'qualification': bool(r), 'outcome': OUTCOMES[y] if r else 'indeterminate'}


def _tiny_oracle(areas, structural, reports):
    """Exact finite-state sum; integrate the Gamma(1,1) B prior analytically.

    ``reports`` contains (position index, R, category index); the category is
    ignored for R=0. Only the one/two-position test scenes use this helper.
    """
    n = len(areas)
    assert n in (1, 2)
    t0 = (
        ((0.02, 0.05, 0.93), (0.90, 0.05, 0.05)),
        ((0.10, 0.15, 0.75), (0.60, 0.15, 0.25)),
    )
    background = (0.10, 0.80, 0.10)
    mimic = [1.0 - 0.9**a for a in areas]
    acc = dict(evidence=0.0, any_b=0.0, b=[0.0] * n, e=[0.0] * n,
               m=[0.0] * n, zc=[[0.0, 0.0], [0.0, 0.0]])
    for z, c in itertools.product((0, 1), repeat=2):
        for bs in itertools.product((0, 1), repeat=n):
            if z == 0:
                pb = math.prod(s if b else 1.0-s for s, b in zip(structural, bs))
            else:
                absent = sum(a for a, b in zip(areas, bs) if not b)
                present = [a for a, b in zip(areas, bs) if b]
                # Integrate exp(-absent*Lambda) times the product of
                # (1-exp(-area*Lambda)) against an Exp(1) density.
                pb = sum((-1.0)**sum(subset) /
                         (1.0 + absent + sum(a for a, take in zip(present, subset) if take))
                         for subset in itertools.product((0, 1), repeat=len(present)))
            for es in itertools.product((0, 1), repeat=n):
                for ms in itertools.product((0, 1), repeat=n):
                    weight = 0.5 * (0.1 if c else 0.9) * pb
                    weight *= math.prod(0.55 if e else 0.45 for e in es)
                    weight *= math.prod(p if m else 1.0-p for p, m in zip(mimic, ms))
                    for i, r, y in reports:
                        if es[i]:
                            if r:
                                classification = t0[c][bs[i]][y]
                                if ms[i]:
                                    classification = 0.8 * (y == 0) + 0.2 * classification
                                likelihood = 0.9 * classification
                            else:
                                likelihood = 0.1
                        else:
                            s = 0.5 if ms[i] else 0.0
                            likelihood = (s * (y == 0) + (1.0-s) * 0.05 * background[y]
                                          if r else (1.0-s) * 0.95)
                        weight *= likelihood
                    acc['evidence'] += weight
                    acc['any_b'] += weight * any(bs)
                    acc['zc'][z][c] += weight
                    for i in range(n):
                        acc['b'][i] += weight * bs[i]
                        acc['e'][i] += weight * es[i]
                        acc['m'][i] += weight * ms[i]
    normalizer = acc.pop('evidence')
    return {
        'log_evidence': math.log(normalizer),
        'any_b': acc['any_b'] / normalizer,
        'b': [p / normalizer for p in acc['b']],
        'e': [p / normalizer for p in acc['e']],
        'm': [p / normalizer for p in acc['m']],
        'zc': [[p / normalizer for p in row] for row in acc['zc']],
    }


def _assert_matches_oracle(result, expected):
    assert result['status'] == 'ok', result
    assert float(result['log_evidence']) == pytest.approx(expected['log_evidence'], abs=1e-9)
    assert float(result['global']['any_event']) == pytest.approx(expected['any_b'], abs=1e-9)
    expected_joint = {f'{z}_{c}': expected['zc'][zi][ci]
                      for zi, z in enumerate(('S', 'F'))
                      for ci, c in enumerate(('normal', 'degraded'))}
    joint = {k: float(v) for k, v in result['global']['branch_source'].items()}
    assert joint == pytest.approx(expected_joint, abs=1e-9)
    assert sum(joint.values()) == pytest.approx(1.0, abs=1e-12)
    assert float(result['global']['branch_structural']) == pytest.approx(
        joint['S_normal'] + joint['S_degraded'], abs=1e-12)
    assert float(result['global']['source_degraded']) == pytest.approx(
        joint['S_degraded'] + joint['F_degraded'], abs=1e-12)
    assert set(result['patches']) == {f'p{i}' for i in range(len(expected['b']))}
    for i in range(len(expected['b'])):
        for actual, key in (('event', 'b'), ('eligible', 'e'), ('mimic', 'm')):
            assert float(result['patches'][f'p{i}'][actual]) == pytest.approx(expected[key][i], abs=1e-9)


def test_joint_report_table_is_normalized_and_uses_selected_mimic_weight():
    model = _payload()['model']
    probability = h5_offline.joint_report_probability
    for b, e, m, c in itertools.product((0, 1), repeat=4):
        common = dict(b=b, e=e, m=m, c=c)
        accepted = [probability(model, **common, qualification=True, outcome=y) for y in OUTCOMES]
        rejected = probability(model, **common, qualification=False, outcome='indeterminate')
        assert sum(accepted) + rejected == pytest.approx(1.0, abs=1e-14)
        assert all(0.0 <= p <= 1.0 for p in accepted + [rejected])
        if not e and m:
            assert sum(accepted) == pytest.approx(0.525)
            assert accepted[0] == pytest.approx(0.5025)
            assert accepted[0] / sum(accepted) == pytest.approx(0.9571428571428571)
        elif not e:
            assert accepted == pytest.approx([0.005, 0.04, 0.005])
    # The original h applies to E=1's conditional classification, not E=0.
    direct = probability(model, b=0, e=1, m=1, c=0, qualification=True, outcome=OUTCOMES[0])
    assert direct / 0.9 == pytest.approx(0.804)


@pytest.mark.parametrize('n', [1, 2])
def test_empty_history_keeps_complete_prior_and_half_column_event(n):
    payload = _payload(n)
    areas = [float(p['area_m2']) for p in payload['scope']['patches']]
    structural = [float(v) for v in payload['prior']['structural_probabilities'].values()]
    expected = _tiny_oracle(areas, structural, ())
    result = h5_offline.infer(payload)
    _assert_matches_oracle(result, expected)
    assert result['global']['any_event'] == pytest.approx(0.5, abs=1e-12)
    assert result['log_evidence'] == pytest.approx(0.0, abs=1e-12)
    assert result['global']['branch_source'] == pytest.approx(
        {'S_normal': 0.45, 'S_degraded': 0.05, 'F_normal': 0.45, 'F_degraded': 0.05})


@pytest.mark.parametrize('n,reports', [
    (1, ((0, True, 0),)),
    (1, ((0, False, 0), (0, True, 1))),
    (1, ((0, True, 0),) * 3),
    (2, ((0, True, 0), (1, True, 2))),
    (2, ((0, True, 0), (1, False, 0), (0, True, 1), (1, True, 2))),
])
def test_tiny_complete_scene_enumeration_agrees_with_both_independent_paths(n, reports):
    payload = _payload(n, reports)
    saved = copy.deepcopy(payload)
    areas = [float(p['area_m2']) for p in payload['scope']['patches']]
    structural = [float(v) for v in payload['prior']['structural_probabilities'].values()]
    expected = _tiny_oracle(areas, structural, reports)
    _assert_matches_oracle(h5_offline.infer(payload), expected)
    _assert_matches_oracle(h5_offline.infer(payload, refined=True), expected)
    _assert_matches_oracle(infer_reference(payload, precision=80), expected)
    assert payload == saved


def test_same_position_repeats_keep_static_states_instead_of_remarginalizing_each_visit():
    result = h5_offline.infer(_payload(1, ((0, True, 0),) * 3))
    assert result['status'] == 'ok', result
    # Complete-state enumeration gives 0.91494. Redrawing E and M per visit
    # while retaining shared C gives 0.99514 and substantially overconfirms B.
    assert result['patches']['p0']['event'] == pytest.approx(0.9149413740457828, abs=1e-10)
    assert abs(result['patches']['p0']['event'] - 0.9951374800337126) > 0.07


def test_unobserved_position_stays_in_scope_and_shared_intensity_updates_its_risk():
    reports = ((0, True, 0),) * 3
    payload = _payload(2, reports)
    result = h5_offline.infer(payload)
    _assert_matches_oracle(result, _tiny_oracle([0.25, 0.75], [0.2, 0.375], reports))
    prior = h5_offline.infer(_payload(2))
    assert result['patches']['p1']['event'] > prior['patches']['p1']['event']
    assert result['patches']['p1']['eligible'] == pytest.approx(0.55)
    assert result['patches']['p1']['mimic'] == pytest.approx(1.0 - 0.9**0.75)
    assert result['global']['any_event'] > result['patches']['p0']['event']
    independent_any = 1.0 - math.prod(1.0 - p['event'] for p in result['patches'].values())
    assert abs(result['global']['any_event'] - independent_any) > 1e-4


def test_branch_and_source_are_updated_jointly_not_forced_independent():
    result = h5_offline.infer(_payload(2, ((0, True, 0), (1, True, 2))))
    assert result['status'] == 'ok', result
    global_result = result['global']
    independent = global_result['branch_structural'] * global_result['source_degraded']
    assert abs(global_result['branch_source']['S_degraded'] - independent) > 1e-5


def test_incremental_updater_keeps_every_prefix_and_agrees_with_batch():
    reports = ((0, False, 0), (0, True, 1), (1, True, 0), (0, True, 2))
    payload = _payload(2, reports)
    updater = h5_offline.OfflineUpdater(_payload(2))
    for end in range(len(reports) + 1):
        if end:
            updater.append(payload['reports'][end - 1])
        expected = _tiny_oracle([0.25, 0.75], [0.2, 0.375], reports[:end])
        _assert_matches_oracle(updater.result(), expected)


@pytest.mark.parametrize('location', ['payload', 'scope', 'patch', 'prior', 'model', 'report'])
def test_unknown_private_fields_are_rejected_at_every_public_layer(location):
    payload = _payload(1, ((0, True, 0),))
    targets = {'payload': payload, 'scope': payload['scope'], 'patch': payload['scope']['patches'][0],
               'prior': payload['prior'], 'model': payload['model'], 'report': payload['reports'][0]}
    targets[location]['private_truth'] = {'B': True, 'E': False, 'M': True}
    assert h5_offline.infer(payload)['status'] == 'input_error'


@pytest.mark.parametrize('field,value,status', [
    ('source_group', 'visual_1', 'out_of_scope'),
    ('modality', 'ultrasound', 'out_of_scope'),
    ('quality', '0.79', 'out_of_scope'),
    ('quality', '0.30', 'out_of_scope'),
    ('quality', '1.01', 'input_error'),
    ('quality', 'NaN', 'input_error'),
    ('repeat_group', 'visual_0:p1', 'input_error'),
    ('patch_id', 'undeclared_patch', 'input_error'),
    ('qualification', 1, 'input_error'),
    ('outcome', 'indeterminate', 'input_error'),
])
def test_report_scope_and_type_failures_are_not_reinterpreted_as_observations(field, value, status):
    payload = _payload(1, ((0, True, 0),))
    payload['reports'][0][field] = value
    result = h5_offline.infer(payload)
    assert result['status'] == status, result
    assert result['log_evidence'] is None


def test_rejection_cannot_be_submitted_as_no_detection_and_duplicate_ids_are_rejected():
    payload = _payload(1, ((0, False, 0),))
    payload['reports'][0]['outcome'] = 'local_no_detection'
    assert h5_offline.infer(payload)['status'] == 'input_error'
    payload = _payload(1, ((0, True, 0), (0, True, 0)))
    payload['reports'][1]['id'] = payload['reports'][0]['id']
    assert h5_offline.infer(payload)['status'] == 'input_error'


def test_original_decimal_input_and_complete_structural_scope_are_required():
    payload = _payload(2)
    payload['prior']['gamma_rate'] = 1.0
    assert h5_offline.infer(payload)['status'] == 'input_error'
    payload = _payload(2)
    del payload['prior']['structural_probabilities']['p1']
    assert h5_offline.infer(payload)['status'] == 'input_error'
    payload = _payload(2)
    payload['prior']['gamma_shape'] = '2'
    assert h5_offline.infer(payload)['status'] == 'out_of_scope'


def test_zero_support_is_distinct_from_rejection_and_cannot_recover_by_appending():
    payload = _payload(1)
    payload['model'].update(false_admission='0', false_rejection='0', joint_mimic_trigger='0')
    updater = h5_offline.OfflineUpdater(payload)
    updater.append(_report(1, r=False))
    first = updater.result()
    assert first['status'] == 'ok', first
    assert first['patches']['p0']['eligible'] == pytest.approx(0.0)
    assert first['patches']['p0']['event'] == pytest.approx(0.5)
    updater.append(_report(2))
    unsupported = updater.result()
    assert unsupported['status'] == 'model_unsupported', unsupported
    assert unsupported['log_evidence'] is None
    updater.append(_report(3))
    assert updater.result()['status'] == 'model_unsupported'
    payload['reports'] = [_report(1, r=False), _report(2)]
    assert infer_reference(payload)['status'] == 'model_unsupported'


def test_log_scaling_preserves_positive_support_far_below_float_evidence_range():
    # Suspected has identical conditional probabilities for B=0 and B=1,
    # so these reports cannot change B here, even while learning E/M/C.
    payload = _payload(1, ((0, True, 1),) * 1000)
    result = h5_offline.infer(payload)
    assert result['status'] == 'ok', result
    assert math.isfinite(result['log_evidence']) and result['log_evidence'] < -745.0
    assert result['patches']['p0']['event'] == pytest.approx(0.5, abs=1e-10)
    assert result['global']['any_event'] == pytest.approx(0.5, abs=1e-10)


def test_single_report_multiplication_underflow_is_not_mathematical_zero_support():
    payload = _payload(1, ((0, True, 0),))
    # u is a representable positive float, but u*F_positive is below the
    # float range. This is an arithmetic probe, not a new trial parameter.
    payload['model'].update(exposure_probability='0', column_mimic_probability='0',
                            false_admission='1e-323')
    reference = infer_reference(payload)
    assert reference['status'] == 'ok', reference
    result = h5_offline.infer(payload)
    assert result['status'] in ('ok', 'numerical_failure'), result
    if result['status'] == 'ok':
        assert result['log_evidence'] == pytest.approx(float(reference['log_evidence']), abs=1e-9)
    else:
        assert result['log_evidence'] is None


def test_malformed_history_reports_input_error_without_crashing_error_reporting():
    payload = _payload(1)
    payload['reports'] = None
    result = h5_offline.infer(payload)
    assert result['status'] == 'input_error', result
    assert result['log_evidence'] is None


def test_positive_area_mimic_prior_underflow_is_a_numerical_failure():
    payload = _payload(2, ((0, True, 0),))
    payload['scope']['patches'][0]['area_m2'] = '1e-200'
    payload['scope']['patches'][1]['area_m2'] = '1'
    payload['model'].update(exposure_probability='0', column_mimic_probability='1e-200',
                            false_admission='0')
    # For strictly positive area and column mimic probability, the local
    # prior 1-(1-r_M)^a is strictly positive, even if its float value is zero.
    result = h5_offline.infer(payload)
    assert result['status'] == 'numerical_failure', result
    assert result['log_evidence'] is None


def test_zero_weight_gamma_branch_never_calls_quadrature(monkeypatch):
    def forbidden_quad(*args, **kwargs):
        raise AssertionError('a branch with zero prior weight must not be integrated')

    monkeypatch.setattr(h5_offline, 'quad', forbidden_quad)
    payload = _payload(2, ((0, True, 0), (0, True, 1)))
    payload['prior']['mixture_weight'] = '1'
    result = h5_offline.infer(payload)
    reference = infer_reference(payload)
    assert result['status'] == reference['status'] == 'ok'
    assert result['global']['branch_structural'] == pytest.approx(1.0)
    assert result['global']['branch_source']['F_normal'] == 0.0
    assert result['global']['branch_source']['F_degraded'] == 0.0
    assert result['diagnostics']['integration_calls'] == []
    assert result['patches']['p1']['event'] == pytest.approx(0.375)
    assert result['global']['any_event'] == pytest.approx(float(reference['global']['any_event']), abs=1e-10)
    assert result['log_evidence'] == pytest.approx(float(reference['log_evidence']), abs=1e-10)


@pytest.mark.parametrize('failure', ['nonconvergence', 'nonfinite', 'positive_support_zero_integral'])
def test_quad_failure_is_not_misreported_as_mathematical_zero_support(monkeypatch, failure):
    def failed_quad(*args, **kwargs):
        if failure == 'nonconvergence':
            return 0.5, 0.1, {'neval': 201, 'last': 200}, 'Maximum subdivisions reached in test probe'
        if failure == 'nonfinite':
            return float('nan'), float('nan'), {'neval': 1, 'last': 1}
        return 0.0, 0.0, {'neval': 1, 'last': 1}

    monkeypatch.setattr(h5_offline, 'quad', failed_quad)
    payload = _payload(1, ((0, True, 0),))
    payload['prior']['mixture_weight'] = '0'
    result = h5_offline.infer(payload)
    assert result['status'] == 'numerical_failure', result
    assert result['log_evidence'] is None


def test_decimal_reference_precision_check_stays_in_decimal_domain():
    payload = _payload(2, ((0, True, 0), (0, True, 0), (1, True, 2)))
    low, high = infer_reference(payload, precision=60), infer_reference(payload, precision=80)
    assert low['status'] == high['status'] == 'ok'
    pairs = [(low['log_evidence'], high['log_evidence'])]
    for key in ('any_event', 'branch_structural', 'source_degraded'):
        pairs.append((low['global'][key], high['global'][key]))
    pairs.extend((low['global']['branch_source'][k], v)
                 for k, v in high['global']['branch_source'].items())
    pairs.extend((low['patches'][p][k], v) for p, values in high['patches'].items()
                 for k, v in values.items())
    assert all(isinstance(a, str) and isinstance(b, str) for a, b in pairs)
    assert max(abs(Decimal(a) - Decimal(b)) for a, b in pairs) <= Decimal('1e-30')
