"""Frozen design, marginal-state measure and generating-kernel checks."""
import copy
import itertools
import json
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from forensics.inference import h5_controlled_design as design
from forensics.inference.h5_condition import validate_payload as validate_joint
from forensics.inference.h5_contract import InputError, OutOfScope


def _base():
    p = Path(__file__).resolve().parents[1] / 'fixtures/h5_offline_v1/public/case_0001.json'
    result = json.loads(p.read_text())
    result['reports'] = []
    return result


@pytest.fixture(scope='module')
def histories():
    return design.build_histories(_base())


@pytest.fixture(scope='module')
def measure():
    return design.build_measure(_base())


@pytest.fixture(scope='module')
def matrix(histories, measure):
    return design.build_likelihoods(histories, measure['states'])


def _state(**updates):
    state = {'id': 'manual_state', 'weight': 'not_used_by_a_conditional_likelihood',
             'b1': 0, 'e1': 0, 'm1': 0, 'b2': 0, 'e2': 0, 'm2': 0, 'c': 0}
    state.update(updates)
    return state


def _marginal(states, predicate):
    return sum((Decimal(s['weight']) for s in states if predicate(s)), Decimal(0))


def test_exact_history_counts_order_and_public_only_contract(histories):
    assert len(histories) == 417
    assert Counter(h['scheme'] for h in histories) == {'empty': 1, 'V': 16, 'VV': 256, 'VQ': 144}
    assert [h['scheme'] for h in histories] == ['empty'] + ['V'] * 16 + ['VV'] * 256 + ['VQ'] * 144
    assert len({h['id'] for h in histories}) == 417
    assert len({json.dumps(h['payload'], sort_keys=True) for h in histories}) == 417
    for history in histories:
        assert history['origin'] == 'enumerated_model_history'
        assert history['action_executed'] is False
        validate_joint(history['payload'])
        assert set(history['payload']) == {'schema_version', 'visual', 'condition_model', 'condition_reports'}
        assert len(history['payload']['visual']['scope']['patches']) == 144
        for report in history['payload']['visual']['reports'] + history['payload']['condition_reports']:
            i = design.TARGETS.index(report['patch_id'])
            assert report['quality'] == design.QUALITIES[i]
            assert report['source_group'] == 'visual_0'
            assert report['repeat_group'] == 'visual_0:' + design.TARGETS[i]
            assert set(report).isdisjoint({'b1', 'e1', 'm1', 'c', 'weight', 'capture_id', 'acquisition_id'})


def test_prefixes_and_reused_report_identity_have_identical_content(histories):
    by_id = {h['id']: h for h in histories}
    seen_reports = {}
    for history in histories:
        if history['scheme'] == 'empty':
            assert history['first_id'] is None
        else:
            prefix = by_id[history['first_id']]
            assert prefix['scheme'] == 'V' and prefix['first_id'] == prefix['id']
            assert history['payload']['visual']['reports'][:2] == prefix['payload']['visual']['reports']
        for report in history['payload']['visual']['reports'] + history['payload']['condition_reports']:
            if report['id'] in seen_reports:
                assert report == seen_reports[report['id']]
            else:
                seen_reports[report['id']] = copy.deepcopy(report)
    for prefix in (h for h in histories if h['scheme'] == 'V'):
        assert sum(h['scheme'] == 'VV' and h['first_id'] == prefix['id'] for h in histories) == 16
        assert sum(h['scheme'] == 'VQ' and h['first_id'] == prefix['id'] for h in histories) == 9


def test_builders_and_profile_copies_cannot_mutate_inputs_or_other_histories():
    base = _base(); before = copy.deepcopy(base)
    rows = design.build_histories(base)
    assert base == before
    rows[1]['payload']['visual']['prior']['structural_probabilities'][design.TARGETS[0]] = '0'
    assert rows[2]['payload']['visual']['prior'] == before['prior']
    central = rows[2]['payload']; central_before = copy.deepcopy(central)
    changed = design.profile_payload(central, 'IM')
    changed['condition_reports'].append({'private': 'must not mutate central'})
    assert central == central_before and base == before


@pytest.mark.parametrize('profile,field', (('I0', None), ('IM', 'column_mimic_probability'),
                                         ('IC', 'source_degraded_probability')))
def test_profiles_change_exactly_one_declared_prior_scalar(histories, profile, field):
    for history in histories:
        original = history['payload']
        actual = design.profile_payload(original, profile)
        expected = copy.deepcopy(original)
        if field is not None:
            expected['visual']['model'][field] = '0'
        assert actual == expected
        validate_joint(actual)


def test_profile_changes_cannot_be_stacked(histories):
    im = design.profile_payload(histories[-1]['payload'], 'IM')
    with pytest.raises(OutOfScope):
        design.profile_payload(im, 'IC')
    with pytest.raises(InputError):
        design.profile_payload(histories[-1]['payload'], 'unknown')


@pytest.mark.parametrize('precision', (60, 80))
@pytest.mark.parametrize('profile,positive', (('I0', 128), ('IM', 32), ('IC', 64)))
def test_joint_measure_has_all_states_and_correct_declared_marginals(precision, profile, positive):
    result = design.build_measure(_base(), precision=precision, profile=profile)
    states = result['states']
    assert len(states) == 128 and len({s['id'] for s in states}) == 128
    assert all(check['passed'] for check in result['checks'])
    assert sum(Decimal(s['weight']) > 0 for s in states) == positive
    assert [tuple(s[k] for k in ('b1','e1','m1','b2','e2','m2','c')) for s in states] == list(itertools.product((0,1), repeat=7))
    with localcontext() as context:
        context.prec = 100
        assert abs(sum((Decimal(s['weight']) for s in states), Decimal(0)) - 1) < Decimal('1e-30')
        for i, pid in enumerate(design.TARGETS, 1):
            assert abs(_marginal(states, lambda s: s[f'e{i}']) - Decimal('.55')) < Decimal('1e-30')
            assert abs(_marginal(states, lambda s: s[f'b{i}']) - Decimal(result['diagnostics']['b_marginals'][pid])) < Decimal('1e-30')
            assert abs(_marginal(states, lambda s: s[f'm{i}']) - Decimal(result['diagnostics']['mimic_probabilities'][pid])) < Decimal('1e-30')
        assert abs(_marginal(states, lambda s: s['c']) - (Decimal(0) if profile == 'IC' else Decimal('.1'))) < Decimal('1e-30')
    if profile == 'IM':
        assert all(Decimal(s['weight']) == 0 for s in states if s['m1'] or s['m2'])
    if profile == 'IC':
        assert all(Decimal(s['weight']) == 0 for s in states if s['c'])
    assert result['diagnostics']['risk_weight_role'] == ('true_generating_measure' if profile == 'I0' else 'posterior_check_only')


def test_b_pair_uses_complete_scope_and_retains_gamma_dependence(measure):
    d = measure['diagnostics']; base = _base()
    with localcontext() as context:
        context.prec = 100
        total = sum(Decimal(p['area_m2']) for p in base['scope']['patches'])
        areas = {p['id']: Decimal(p['area_m2']) for p in base['scope']['patches']}
        a1, a2 = (areas[p] / total for p in design.TARGETS)
        assert abs(Decimal(d['target_area_shares'][design.TARGETS[0]]) - a1) < Decimal('1e-30')
        assert a1 + a2 < Decimal('.1')
        beta = Decimal(1)
        positive11 = a1*a2*(2*beta+a1+a2)/((beta+a1)*(beta+a2)*(beta+a1+a2))
        assert abs(Decimal(d['fallback_b_joint']['11'])-positive11) < Decimal('1e-30')
        joint = {k: Decimal(v) for k,v in d['b_joint'].items()}
        p1, p2 = (Decimal(d['b_marginals'][pid]) for pid in design.TARGETS)
        assert joint['11'] > p1 * p2
        assert abs(joint['11'] - _marginal(measure['states'], lambda s: s['b1'] and s['b2'])) < Decimal('1e-30')


def test_state_measures_at_60_and_80_digits_agree_without_removing_tiny_weights():
    for profile in design.PROFILES:
        low = design.build_measure(_base(), precision=60, profile=profile)
        high = design.build_measure(_base(), precision=80, profile=profile)
        with localcontext() as context:
            context.prec = 100
            for a,b in zip(low['states'],high['states']):
                assert a['id'] == b['id']
                assert abs(Decimal(a['weight'])-Decimal(b['weight'])) < Decimal('1e-30')
                if profile == 'I0':
                    assert Decimal(a['weight']) > 0 and Decimal(b['weight']) > 0


def test_conditional_likelihood_uses_fixed_joint_reports_and_no_prior(histories):
    by_id = {h['id']:h for h in histories}
    state = _state(b1=1,e1=0,m1=1,b2=0,e2=0,m2=1,c=1)
    # Each V is the approved E=0/M=1 positive probability .5025;
    # each Q has E=0/M=1/C=degraded support probability .60.
    q = by_id['math_VQ_045']['payload']
    vv = by_id['math_VV_085']['payload']
    assert design.history_likelihood(q,state) == Decimal('.5025')**2 * Decimal('.60')**2
    assert design.history_likelihood(vv,state) == Decimal('.5025')**4
    assert design.history_likelihood(by_id['math_empty']['payload'],state) == 1
    for profile in design.PROFILES:
        alternative = design.profile_payload(q,profile)
        assert design.history_likelihood(alternative,state) == design.history_likelihood(q,state)
    changed = dict(state, weight='0', id='different_label')
    assert design.history_likelihood(q,changed) == design.history_likelihood(q,state)


def test_one_fixed_source_is_used_for_both_positions(histories):
    # First V is local no-detection at both targets; Q opposes E at both.
    history = next(h for h in histories if h['id']=='math_VQ_139')
    normal = _state(e1=1,e2=1,c=0)
    degraded = dict(normal,c=1)
    assert design.history_likelihood(history['payload'],normal) == Decimal('.837')**2 * Decimal('.1')**2
    assert design.history_likelihood(history['payload'],degraded) == Decimal('.675')**2 * Decimal('.2')**2


def test_bulk_matches_scalar_path_and_preserves_every_supported_history(histories, measure, matrix):
    assert len(matrix) == 417 and sum(map(len,matrix.values())) == 417*128
    selected_histories = [histories[i] for i in (0,1,16,17,100,272,273,416)]
    selected_states = [measure['states'][i] for i in (0,1,31,64,127)]
    for history in selected_histories:
        for state in selected_states:
            assert Decimal(matrix[history['id']][state['id']]) == design.history_likelihood(history['payload'],state)
    assert all(Decimal(p)>0 for row in matrix.values() for p in row.values())


def test_each_report_space_and_each_prefix_extension_normalizes_exactly(histories, measure, matrix):
    by_scheme = {scheme:[h for h in histories if h['scheme']==scheme] for scheme in ('empty','V','VV','VQ')}
    with localcontext() as context:
        context.prec = 100
        for state in measure['states']:
            sid=state['id']
            for scheme,rows in by_scheme.items():
                assert sum(Decimal(matrix[h['id']][sid]) for h in rows) == 1
            for prefix in by_scheme['V']:
                for scheme in ('VV','VQ'):
                    children=[h for h in by_scheme[scheme] if h['first_id']==prefix['id']]
                    assert sum(Decimal(matrix[h['id']][sid]) for h in children) == Decimal(matrix[prefix['id']][sid])


def test_eligibility_zero_blindspot_is_a_likelihood_property_not_a_prior_claim(histories, measure, matrix):
    lookup={tuple(s[k] for k in ('b1','e1','m1','b2','e2','m2','c')):s['id'] for s in measure['states']}
    for bits,sid in lookup.items():
        if bits[0] or bits[1]:continue
        other=(1,)+bits[1:]
        other_id=lookup[other]
        assert all(row[sid]==row[other_id] for row in matrix.values())


def test_bulk_60_and_80_report_probabilities_agree_exactly(histories, measure, matrix):
    low=design.build_likelihoods(histories,measure['states'],precision=60)
    assert low==matrix


@pytest.mark.parametrize('mutation', ('remove_patch','area','prior','model','nonempty','extra'))
def test_frozen_base_changes_are_rejected(mutation):
    payload=_base()
    if mutation=='remove_patch':payload['scope']['patches'].pop()
    elif mutation=='area':payload['scope']['patches'][0]['area_m2']='1'
    elif mutation=='prior':payload['prior']['structural_probabilities'][design.TARGETS[0]]='0.1'
    elif mutation=='model':payload['model']['exposure_probability']='0.5'
    elif mutation=='nonempty':payload['reports']=[{}]
    else:payload['private_world']={}
    for method in (design.build_histories,design.build_measure):
        with pytest.raises((InputError,OutOfScope)):
            method(payload)


@pytest.mark.parametrize('mutation', ('quality','target','Qmodel','Voutcome','cross_id','truth'))
def test_likelihood_rejects_altered_reference_conditions(histories,mutation):
    payload=copy.deepcopy(histories[-1]['payload']);state=_state()
    if mutation=='quality':payload['condition_reports'][0]['quality']='0.81'
    elif mutation=='target':payload['condition_reports'].reverse()
    elif mutation=='Qmodel':payload['condition_model']['mimic_trigger']='0'
    elif mutation=='Voutcome':payload['visual']['reports'][0]['qualification']=False
    elif mutation=='cross_id':payload['condition_reports'][0]['id']=payload['visual']['reports'][0]['id']
    else:payload['condition_reports'][0]['true_e']=0
    with pytest.raises((InputError,OutOfScope)):
        design.history_likelihood(payload,state)


@pytest.mark.parametrize('change', ('missing_history','history_order','report_category','history_identity','missing_state','duplicate_state'))
def test_bulk_validates_the_complete_frozen_design(histories,measure,change):
    hs=copy.deepcopy(histories);states=copy.deepcopy(measure['states'])
    if change=='missing_history':hs.pop()
    elif change=='history_order':hs[1],hs[2]=hs[2],hs[1]
    elif change=='report_category':hs[-1]['payload']['condition_reports'][0]['outcome']='supports_condition'
    elif change=='history_identity':hs[0]['origin']='captured_evidence'
    elif change=='missing_state':states.pop()
    else:states[-1]=copy.deepcopy(states[0])
    with pytest.raises((InputError,OutOfScope)):
        design.build_likelihoods(hs,states)


@pytest.mark.parametrize('precision',(True,60.0,0,30,100))
def test_unapproved_precision_is_not_silently_coerced(precision):
    with pytest.raises((InputError,OutOfScope)):
        design.build_measure(_base(),precision=precision)


def test_frozen_source_file_is_checked_before_loading_a_design(tmp_path,monkeypatch):
    changed=tmp_path/'changed_public_fixture.json'
    changed.write_text('{}')
    design._frozen_base.cache_clear()
    try:
        with monkeypatch.context() as context:
            context.setattr(design,'_BASE_FIXTURE',changed)
            with pytest.raises(InputError,match='SHA256'):
                design.build_histories(_base())
    finally:
        design._frozen_base.cache_clear()
