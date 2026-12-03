"""Independent finite toy probabilities check risk semantics, not inference."""
import copy
from decimal import Decimal, localcontext
import itertools

import pytest

from forensics.scripts.h5_controlled_risk import BITS, calculate_risks


TARGETS = ('p1', 'p2')
D = Decimal


@pytest.fixture(scope='module')
def design():
    """Four noisy binary V signals; Q observes only the two E bits.

    All 128 true states have weight 1/128. A V bit is correct with 3/4.
    A Q target is correct/wrong/unresolved with .6/.2/.2. The finite Bayesian
    posteriors (.1,.25,.5,.75,.9) are analytic, independently of project code.
    IM/IC are constant .6/.4 predictors to expose self-weighting mistakes.
    """
    with localcontext() as context:
        context.prec = 90
        states = [{'id': f's{index:03d}', **dict(zip(BITS, bits)), 'weight': str(D(1) / 128)}
                  for index, bits in enumerate(itertools.product((0, 1), repeat=7))]
        visual = list(itertools.product((0, 1), repeat=4))
        condition = list(itertools.product((0, 1, 2), repeat=2))
        histories = [{'id': 'empty', 'scheme': 'empty', 'first_id': None, 'payload': {}}]
        for index in range(16):
            histories.append({'id': f'v{index}', 'scheme': 'V', 'first_id': f'v{index}',
                              'payload': {'visual': {'reports': [{'patch_id': pid} for pid in TARGETS]}}})
        for first in range(16):
            for second in range(16):
                histories.append({'id': f'vv{first}_{second}', 'scheme': 'VV', 'first_id': f'v{first}', 'payload': {}})
            for second in range(9):
                histories.append({'id': f'vq{first}_{second}', 'scheme': 'VQ', 'first_id': f'v{first}', 'payload': {}})

        def visual_probability(report, state):
            probability = D(1)
            for seen, bit in zip(report, ('b1', 'e1', 'b2', 'e2')):
                probability *= D('.75') if seen == state[bit] else D('.25')
            return probability

        def q_probability(report, state):
            probability = D(1)
            for seen, bit in zip(report, ('e1', 'e2')):
                probability *= D('.2') if seen == 2 or seen != state[bit] else D('.6')
            return probability

        def posterior(first_bit, second_bit=None):
            if second_bit is None or second_bit == 2:
                return '.75' if first_bit else '.25'
            if first_bit != second_bit:
                return '.5'
            return '.9' if first_bit else '.1'

        likelihoods = {}
        posteriors = {model: {} for model in ('I0', 'IM', 'IC')}
        for history in histories:
            hid, scheme = history['id'], history['scheme']
            first = second = None
            if scheme == 'V':
                first = visual[int(hid[1:])]
            elif scheme in ('VV', 'VQ'):
                first_index, second_index = map(int, hid[2:].split('_'))
                first = visual[first_index]
                second = (visual if scheme == 'VV' else condition)[second_index]
            likelihoods[hid] = {}
            for state in states:
                probability = D(1) if scheme == 'empty' else visual_probability(first, state)
                if scheme == 'VV':
                    probability *= visual_probability(second, state)
                elif scheme == 'VQ':
                    probability *= q_probability(second, state)
                likelihoods[hid][state['id']] = str(probability)
            targets = {}
            for index, pid in enumerate(TARGETS):
                if scheme == 'empty':
                    b = e = '.5'
                else:
                    b = posterior(first[2 * index], second[2 * index] if scheme == 'VV' else None)
                    e = posterior(first[2 * index + 1], second[2 * index + 1] if scheme == 'VV' else
                                  second[index] if scheme == 'VQ' else None)
                targets[pid] = {'event': b, 'eligible': e, 'mimic': '.5'}
            posteriors['I0'][hid] = {'targets': targets}
            for model, p in (('IM', '.6'), ('IC', '.4')):
                posteriors[model][hid] = {'targets': {pid: {'event': p, 'eligible': p, 'mimic': '.5'}
                                                     for pid in TARGETS}}
        return states, histories, likelihoods, posteriors


@pytest.fixture(scope='module')
def risks(design):
    return calculate_risks(*design, target_ids=TARGETS)


def test_full_conditional_and_total_risks_have_analytic_values(risks):
    assert risks['passed'], [row for row in risks['checks'] if not row['passed']]
    totals = risks['profiles']['I0']['total_risks']
    expected = {'empty': ('.25', '.25'), 'V': ('.1875', '.1875'),
                'VV': ('.15', '.15'), 'VQ': ('.1875', '.1575')}
    for scheme, (b, e) in expected.items():
        assert D(totals[scheme]['B']['mean']) == D(b)
        assert D(totals[scheme]['E']['mean']) == D(e)
    for model in ('IM', 'IC'):
        for scheme in expected:
            for variable in ('B', 'E'):
                assert D(risks['profiles'][model]['total_risks'][scheme][variable]['mean']) == D('.26')
    assert all(len(model['state_risks']) == 128 for model in risks['profiles'].values())
    assert not risks['action_executed']
    assert 'monte_carlo_se' not in risks


def test_acquisition_and_omission_comparisons_have_separate_meanings(risks):
    acquisition = risks['comparisons']['I0_acquisition_VQ_minus_VV']
    assert D(acquisition['total_difference']['B']['mean']) == D('.0375')
    assert D(acquisition['total_difference']['E']['mean']) == D('.0075')
    assert len(acquisition['state_differences']) == 128
    for model in ('IM', 'IC'):
        omission = risks['comparisons']['omission_minus_I0'][model]
        assert D(omission['total_difference']['VQ']['E']['mean']) == D('.1025')
        assert len(omission['state_differences']) == 128


def test_conditioned_summary_retains_true_mass_and_state_membership(risks):
    rows = risks['profiles']['I0']['first_target_state_summary']
    assert len(rows) == 16
    assert sum((D(row['true_weight']) for row in rows), D(0)) == 1
    assert {len(row['state_ids']) for row in rows} == {8}
    assert len({sid for row in rows for sid in row['state_ids']}) == 128
    for model in risks['profiles'].values():
        for scheme, variables in model['truth_decomposition'].items():
            for variable, targets in variables.items():
                for pid, parts in targets.items():
                    assert D(parts['0']['true_weight']) == D(parts['1']['true_weight']) == D('.5')
                    summed = sum((D(part['weighted_contribution']) for part in parts.values()), D(0))
                    assert summed == D(model['total_risks'][scheme][variable]['targets'][pid])


def test_wrong_predictor_cannot_use_its_own_posterior_variance_as_true_risk(risks):
    # The wrong .6 predictor has own variance .24, but true-G loss is .26.
    for scheme in ('empty', 'V', 'VV', 'VQ'):
        assert D(risks['profiles']['IM']['total_risks'][scheme]['B']['mean']) != D('.6') * D('.4')
    assert all(row['profile'] == 'I0' for row in risks['checks']
               if row['name'] == 'I0_risk_equals_true_posterior_variance')


def test_per_model_weight_metadata_is_never_used_for_scoring(design, risks):
    states, histories, likelihoods, posteriors = design
    altered = copy.deepcopy(posteriors)
    # An erroneous self-scoring path would prefer these prior weights and
    # return .24 for the .6 predictor. They are not the scoring distribution.
    for entry in altered['IM'].values():
        entry['state_weights'] = {'fictional_self_distribution': '1'}
        entry['true_b_probability'] = '.6'
        entry['evidence_probability'] = '0'
    result = calculate_risks(states, histories, likelihoods, altered, target_ids=TARGETS)
    assert result == risks


def test_mislabeled_I0_posteriors_fail_matched_risk_identity(design):
    states, histories, likelihoods, posteriors = design
    altered = copy.deepcopy(posteriors)
    altered['I0'] = copy.deepcopy(altered['IM'])
    result = calculate_risks(states, histories, likelihoods, altered, target_ids=TARGETS)
    assert not result['passed']
    assert any(not row['passed'] and row['name'] == 'I0_risk_equals_true_posterior_variance'
               for row in result['checks'])


def test_float_posteriors_use_explicit_relaxed_numeric_tolerance(design):
    states, histories, likelihoods, posteriors = design
    altered = copy.deepcopy(posteriors)
    for results in altered.values():
        for result in results.values():
            for values in result['targets'].values():
                for query in values:
                    values[query] = str(float(values[query]))
    result = calculate_risks(states, histories, likelihoods, altered,
                             target_ids=TARGETS, tolerance='3e-8')
    assert result['passed']
    assert D(result['tolerance']) == D('3e-8')


@pytest.mark.parametrize('which', ['states', 'histories', 'likelihoods', 'posteriors', 'targets'])
def test_incomplete_inputs_fail_instead_of_skipping_or_renormalizing(design, which):
    states, histories, likelihoods, posteriors = copy.deepcopy(design)
    if which == 'states':
        states.pop()
    elif which == 'histories':
        histories.pop()
    elif which == 'likelihoods':
        likelihoods['empty'].pop(next(iter(likelihoods['empty'])))
    elif which == 'posteriors':
        posteriors['IC'].pop('empty')
    else:
        posteriors['IM']['empty']['targets'].pop('p2')
    with pytest.raises(ValueError):
        calculate_risks(states, histories, likelihoods, posteriors, target_ids=TARGETS)


@pytest.mark.parametrize('invalid', ['NaN', 'Infinity', '-.01', '1.01'])
def test_invalid_posterior_probability_is_never_clipped(design, invalid):
    states, histories, likelihoods, posteriors = copy.deepcopy(design)
    posteriors['IM']['empty']['targets']['p1']['event'] = invalid
    with pytest.raises(ValueError):
        calculate_risks(states, histories, likelihoods, posteriors, target_ids=TARGETS)


def test_corrupt_first_prefix_mapping_is_rejected(design):
    states, histories, likelihoods, posteriors = copy.deepcopy(design)
    next(h for h in histories if h['id'] == 'vv0_0')['first_id'] = 'v1'
    with pytest.raises(ValueError, match='all VV/VQ extensions'):
        calculate_risks(states, histories, likelihoods, posteriors, target_ids=TARGETS)


def test_wrong_history_probability_cannot_be_renormalized_silently(design):
    states, histories, likelihoods, posteriors = copy.deepcopy(design)
    likelihoods['empty']['s000'] = '.5'
    with pytest.raises(ValueError, match='not normalized'):
        calculate_risks(states, histories, likelihoods, posteriors, target_ids=TARGETS)


def test_true_state_weights_are_not_replaced_by_equal_weights(design):
    states, histories, likelihoods, posteriors = copy.deepcopy(design)
    states[0]['weight'] = '0'
    with pytest.raises(ValueError, match='positive value required'):
        calculate_risks(states, histories, likelihoods, posteriors, target_ids=TARGETS)


def test_sixty_digit_and_eighty_digit_aggregation_agree_on_exact_toy(design, risks):
    result = calculate_risks(*design, target_ids=TARGETS, precision=60)
    assert result['passed']
    assert result['profiles'] == risks['profiles']
    assert result['comparisons'] == risks['comparisons']


def test_nonuniform_correlated_truth_weights_control_totals_and_conditioned_summary(design):
    states, histories, likelihoods, posteriors = copy.deepcopy(design)
    with localcontext() as context:
        context.prec = 90
        joint_b = {(0, 0): D('.45'), (0, 1): D('.30'),
                   (1, 0): D('.10'), (1, 1): D('.15')}
        for state in states:
            # The remaining E/M/C bits retain their 1/32 joint weight.
            state['weight'] = str(joint_b[state['b1'], state['b2']] / 32)
        for history in histories:
            size = {'empty': 1, 'V': 16, 'VV': 256, 'VQ': 144}[history['scheme']]
            likelihoods[history['id']] = {state['id']: str(D(1) / size) for state in states}
            for pid, probability in (('p1', '.25'), ('p2', '.45')):
                posteriors['I0'][history['id']]['targets'][pid].update(event=probability, eligible='.5')
    result = calculate_risks(states, histories, likelihoods, posteriors, target_ids=TARGETS)
    assert result['passed']
    for scheme in ('empty', 'V', 'VV', 'VQ'):
        assert abs(D(result['profiles']['IM']['total_risks'][scheme]['B']['mean']) - D('.29')) < D('1e-30')
    rows = result['profiles']['IM']['first_target_state_summary']
    for row in rows:
        expected_mass = D('.09375') if row['b1'] == 0 else D('.03125')
        expected_b2_risk = D('.28') if row['b1'] == 0 else D('.24')
        assert D(row['true_weight']) == expected_mass
        assert abs(D(row['risks']['VQ']['B']['targets']['p2']) - expected_b2_risk) < D('1e-30')

