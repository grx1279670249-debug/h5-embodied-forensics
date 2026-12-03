"""Independent arithmetic and leakage/receipt boundaries of the quality baseline."""
from copy import deepcopy
from decimal import Decimal

import pytest

from forensics.policies.h5_feedback_policy import (
    build_catalog, pose_group_id, PolicyInputError, PolicyNumericalError,
)
from forensics.policies.h5_quality_policy import (
    CompiledQualityCatalog, COUNTS_VERSION, high_quality_counts_from_snapshot,
)


@pytest.fixture
def toy():
    patches = {'x': {'area_fraction': .6}, 'y': {'area_fraction': .4}}
    actions = []
    for aid, point, support in [
        ('a', [1., 0., 1.], [{'patch_id': 'x', 'quality': .8}, {'patch_id': 'y', 'quality': .79}]),
        ('b', [2., 0., 1.], [{'patch_id': 'y', 'quality': .9}]),
        ('c', [3., 0., 1.], [{'patch_id': 'x', 'quality': .79}, {'patch_id': 'y', 'quality': .79}]),
    ]:
        direction = [-1., 0., 0.]
        actions.append(dict(action_id=aid, node_id='node_'+aid, camera_position_m=point,
            forward=direction, pose_group_id=pose_group_id(point, direction), support=support))
    catalog = build_catalog(patches, actions, ['a', 'b', 'a', 'c', 'b', 'c', 'a', 'b'])
    context = dict(schema_version='h5.feedback.context.v1', initial_belief={'x': .01, 'y': .02},
        current_belief={'x': .4, 'y': .01}, illumination=1., remaining_budget_s=600.,
        remaining_requests=8, requests_used=0, current_node='start', current_position_m=[0., 0., 1.],
        report_counts={}, pose_attempts={}, action_costs={'a': 4., 'b': 3.2, 'c': 3.2}, snapshot_ready=True)
    counts = dict(schema_version=COUNTS_VERSION, quality_threshold=.8, counts={'x': 0, 'y': 0})
    return catalog, context, counts


def advance(context, catalog, *, report_counts, count=1):
    result = deepcopy(context)
    result['requests_used'] = count
    result['remaining_requests'] = 8-count
    result['pose_attempts'] = {catalog['actions'][0]['pose_group_id']: count}
    result['report_counts'] = dict(report_counts)
    return result


def snapshot(records):
    reports, selected = [], []
    for i, (capture, pid, q, qualified, outcome) in enumerate(records):
        report = dict(id='report_'+str(i), patch_id=pid, source_group='visual_0', modality='visual',
                      quality=q, qualification=qualified, outcome=outcome)
        reports.append(report)
        selected.append(dict(report=deepcopy(report), unit=[[capture], 'scope', pid, 'buckling_presence']))
    return dict(current=True, status='ready', posterior={'status': 'ok'},
                projection=dict(status='ready', payload={'reports': reports}, selected=selected))


def test_scores_match_independent_decimal_formula_and_quality_gate(toy):
    catalog, context, counts = toy
    result = CompiledQualityCatalog(catalog).choose(context, counts)
    scores = {r['action_id']: r['score'] for r in result['decision_rows']}
    assert scores['a'] == pytest.approx(float(Decimal('.6')/Decimal('4')), abs=1e-16)
    assert scores['b'] == pytest.approx(float(Decimal('.4')/Decimal('3.2')), abs=1e-16)
    assert scores['c'] == 0.
    assert result['action_id'] == 'a' and result['belief_used'] == 'none'
    assert result['engineering_completion_claim'] is False


def test_actual_high_quality_report_discounts_only_its_patch(toy):
    catalog, context, counts = toy
    context = advance(context, catalog, report_counts={'x': 1})
    counts['counts']['x'] = 1
    result = CompiledQualityCatalog(catalog).choose(context, counts)
    assert result['action_id'] == 'b'
    rows = {r['action_id']: r for r in result['decision_rows']}
    assert rows['a']['score'] == pytest.approx(float(Decimal('.6')/2/4), abs=1e-16)


def test_positive_area_underflow_is_not_silently_ranked_as_zero(toy):
    catalog, context, counts = toy
    tiny = {'x': {'area_fraction': 5e-324}, 'y': {'area_fraction': 1.}}
    catalog = build_catalog(tiny, catalog['actions'], catalog['fixed8'])
    context = advance(context, catalog, report_counts={'x': 1})
    counts['counts']['x'] = 1
    with pytest.raises(PolicyNumericalError):
        CompiledQualityCatalog(catalog).choose(context, counts)


def test_low_quality_and_failed_capture_do_not_discount_high_quality(toy):
    catalog, context, counts = toy
    selector = CompiledQualityCatalog(catalog)
    low = advance(context, catalog, report_counts={'x': 1})
    failed = advance(context, catalog, report_counts={})
    for current in (low, failed):
        result = selector.choose(current, counts)
        assert result['action_id'] == 'a'
        assert result['selected_score'] == pytest.approx(.15)


def test_beliefs_and_global_illumination_do_not_change_geometric_ranking(toy):
    catalog, context, counts = toy
    selector = CompiledQualityCatalog(catalog)
    before = selector.choose(context, counts)
    context['initial_belief'] = {'x': .999, 'y': .001}
    context['current_belief'] = {'x': 0., 'y': 1.}
    context['illumination'] = .2
    after = selector.choose(context, counts)
    assert before['action_id'] == after['action_id']
    assert before['decision_rows'] == after['decision_rows']


def test_no_alias_and_repeatability(toy):
    catalog, context, counts = toy
    original = deepcopy((catalog, context, counts))
    selector = CompiledQualityCatalog(catalog)
    before = selector.choose(context, counts)
    assert (catalog, context, counts) == original
    catalog['actions'][0]['support'].clear()
    before['decision_rows'].clear()
    assert selector.choose(context, counts)['action_id'] == 'a'
    assert selector.choose(context, counts) == selector.choose(context, counts)


@pytest.mark.parametrize('field', ['seed', 'true_b', 'future_reports'])
def test_private_extra_context_fields_fail_closed(toy, field):
    catalog, context, counts = toy
    context[field] = 1
    with pytest.raises(PolicyInputError):
        CompiledQualityCatalog(catalog).choose(context, counts)


@pytest.mark.parametrize('change', ['unknown', 'missing', 'negative', 'fraction', 'above_total',
                                    'above_used', 'threshold', 'schema', 'extra'])
def test_invalid_separate_quality_counts_are_rejected(toy, change):
    catalog, context, counts = toy
    if change == 'unknown': counts['counts']['z'] = 0
    elif change == 'missing': del counts['counts']['y']
    elif change == 'negative': counts['counts']['x'] = -1
    elif change == 'fraction': counts['counts']['x'] = .5
    elif change == 'above_total':
        context = advance(context, catalog, report_counts={})
        counts['counts']['x'] = 1
    elif change == 'above_used': counts['counts']['x'] = 1
    elif change == 'threshold': counts['quality_threshold'] = .79
    elif change == 'schema': counts['schema_version'] = 'other'
    else: counts['seed'] = 1
    with pytest.raises(PolicyInputError):
        CompiledQualityCatalog(catalog).choose(context, counts)


@pytest.mark.parametrize('gate', ['pending', 'no_node', 'budget', 'no_path', 'request_cap'])
def test_common_execution_gates(toy, gate):
    catalog, context, counts = toy
    if gate == 'pending':
        context['snapshot_ready'] = False
        context['current_belief'] = None
    elif gate == 'no_node': context['current_node'] = None
    elif gate == 'budget': context['remaining_budget_s'] = 0.
    elif gate == 'no_path': context['action_costs'] = dict.fromkeys(context['action_costs'])
    else: context = advance(context, catalog, report_counts={}, count=8)
    result = CompiledQualityCatalog(catalog).choose(context, counts)
    assert result['action_id'] is None and result['status'] in ('blocked', 'terminated')
    assert result['engineering_completion_claim'] is False


def test_failed_requests_still_exhaust_pose_cap(toy):
    catalog, context, counts = toy
    context = advance(context, catalog, report_counts={}, count=3)
    result = CompiledQualityCatalog(catalog).choose(context, counts)
    assert result['action_id'] == 'b'
    assert 'geometry_request_cap' in result['decision_rows'][0]['reasons']


def test_all_zero_quality_score_uses_cheapest_lexical_fallback(toy):
    catalog, context, counts = toy
    actions = deepcopy(catalog['actions'])
    for action in actions:
        for r in action['support']: r['quality'] = .5
    catalog = build_catalog(catalog['patches'], actions, catalog['fixed8'])
    result = CompiledQualityCatalog(catalog).choose(context, counts)
    assert result['action_id'] == 'b' and result['selected_score'] == 0.
    assert result['tie_break']['fallback'] is True
    assert result['engineering_completion_claim'] is False


def test_snapshot_count_threshold_is_actual_quality_not_qualification_or_outcome():
    s = snapshot([('c1', 'x', '.799999999999999999', True, 'buckling_cue'),
                  ('c2', 'x', '.80', False, 'indeterminate'),
                  ('c3', 'x', '.90', True, 'local_no_detection'),
                  ('c1', 'y', '.81', True, 'suspected')])
    result = high_quality_counts_from_snapshot(s, ['x', 'y'])
    assert result['counts'] == {'x': 2, 'y': 1}
    assert result == high_quality_counts_from_snapshot(deepcopy(s), ['x', 'y'])


def test_duplicate_capture_root_does_not_become_new_evidence():
    s = snapshot([('capture', 'x', '.80', True, 'buckling_cue'),
                  ('capture', 'x', '.90', True, 'buckling_cue')])
    with pytest.raises(PolicyInputError): high_quality_counts_from_snapshot(s, ['x'])


@pytest.mark.parametrize('change', ['stale', 'pending', 'nan', 'unknown_patch', 'wrong_source',
                                    'wrong_outcome', 'selection_mismatch'])
def test_invalid_or_stale_public_projection_fails_closed(change):
    s = snapshot([('c1', 'x', '.80', True, 'buckling_cue')])
    if change == 'stale': s['current'] = False
    elif change == 'pending': s['execution_gate'] = {'pending': True}
    else:
        report = s['projection']['payload']['reports'][0]
        if change == 'nan': report['quality'] = 'NaN'
        elif change == 'unknown_patch': report['patch_id'] = 'z'
        elif change == 'wrong_source': report['source_group'] = 'visual_1'
        elif change == 'wrong_outcome': report['outcome'] = 'indeterminate'
        elif change == 'selection_mismatch': report['quality'] = '.9'
        if change != 'selection_mismatch':
            s['projection']['selected'][0]['report'] = deepcopy(report)
            s['projection']['selected'][0]['unit'][2] = report['patch_id']
    with pytest.raises(PolicyInputError): high_quality_counts_from_snapshot(s, ['x'])
