"""Independent arithmetic and public-boundary checks for 32-request selection.

No test here creates a world or computes a posterior. The long request fixture
supplies synthetic public counts to exercise request/pose/budget accounting.
"""
from copy import deepcopy
from decimal import Decimal
import json

import pytest

from forensics.policies.h5_feedback_policy import PolicyInputError, PolicyNumericalError, pose_group_id
from forensics.policies.h5_reliable_policy import (
    CATALOG_VERSION, CONTEXT_VERSION, MAX_REQUESTS, POLICIES,
    CompiledReliableCatalog, build_catalog, build_public_catalog, public_context, select_action,
)


@pytest.fixture
def toy():
    patches = {'x': {'area_fraction': .6}, 'y': {'area_fraction': .4}}
    actions = []
    for i, aid in enumerate('abcdefghijklmn'):
        support = [] if aid == 'c' else [{'patch_id': 'y' if aid == 'b' else 'x', 'quality': .8}]
        position, forward = [float(i+1), 0., 1.], [-1., 0., 0.]
        actions.append(dict(action_id=aid, node_id='node_'+aid, camera_position_m=position, forward=forward,
            pose_group_id=pose_group_id(position, forward), support=support))
    catalog = build_catalog(patches, actions)
    context = dict(schema_version=CONTEXT_VERSION, initial_belief={'x': .01, 'y': .02},
        current_belief={'x': .4, 'y': .01}, illumination=1., remaining_budget_s=600.,
        remaining_requests=32, requests_used=0, current_node='start', current_position_m=[0., 0., 1.],
        report_counts={'x': 0, 'y': 0}, high_quality_report_counts={'x': 0, 'y': 0},
        pose_attempts={}, action_costs={a['action_id']: 100. for a in actions}, snapshot_ready=True)
    context['action_costs'].update(a=4., b=3.2, c=3.2)
    return catalog, context


def progressed(context, catalog, used):
    result = deepcopy(context)
    result['requests_used'], result['remaining_requests'] = used, MAX_REQUESTS-used
    left = used
    for action in catalog['actions']:
        if not left:
            break
        count = min(left, 3)
        result['pose_attempts'][action['pose_group_id']] = count
        left -= count
    return result


@pytest.mark.parametrize('policy,expected', zip(POLICIES, ['a', 'b', 'a']))
def test_objectives_match_independent_decimal_arithmetic(toy, policy, expected):
    catalog, context = toy
    result = select_action(catalog, context, policy)
    rows = {r['action_id']: r for r in result['decision_rows']}
    if policy == POLICIES[0]:
        wanted = Decimal('.6')/4
    else:
        p = Decimal('.01') if policy == POLICIES[1] else Decimal('.4')
        wanted = Decimal('.6')*p*(1-p)/4
    assert rows['a']['score'] == pytest.approx(float(wanted), abs=1e-16)
    assert result['action_id'] == expected
    assert not rows['c']['eligible'] and rows['c']['score'] is None
    assert result['request_cap'] == 32 and result['engineering_completion_claim'] is False


@pytest.mark.parametrize('used', [8, 9, 16, 31])
@pytest.mark.parametrize('policy', POLICIES)
def test_requests_beyond_legacy_eight_remain_usable(toy, used, policy):
    catalog, context = toy
    context = progressed(context, catalog, used)
    result = select_action(catalog, context, policy)
    assert result['status'] == 'chosen'
    assert context['pose_attempts'].get(result['pose_group_id'], 0) < 3


@pytest.mark.parametrize('policy', POLICIES)
def test_full_32_request_public_loop_and_terminal_cap(toy, policy):
    catalog, context = toy
    context['action_costs'] = dict.fromkeys(context['action_costs'], 4.)
    selector = CompiledReliableCatalog(catalog)
    for used in range(32):
        result = selector.choose(context, policy)
        assert result['status'] == 'chosen'
        group = result['pose_group_id']
        context['pose_attempts'][group] = context['pose_attempts'].get(group, 0)+1
        assert context['pose_attempts'][group] <= 3
        aid = next(a for a in catalog['actions'] if a['action_id'] == result['action_id'])
        for row in aid['support']:
            pid = row['patch_id']
            context['report_counts'][pid] += 1
            context['high_quality_report_counts'][pid] += 1
        context['requests_used'] = used+1
        context['remaining_requests'] = 31-used
        context['remaining_budget_s'] -= 4.
    final = selector.choose(context, policy)
    assert final['status'] == 'terminated' and final['termination_reason'] == 'request_cap_reached'
    assert final['action_id'] is None and sum(context['pose_attempts'].values()) == 32


def test_received_reports_and_failed_requests_have_distinct_effects(toy):
    catalog, context = toy
    context = progressed(context, catalog, 1)
    failed = select_action(catalog, context, POLICIES[0])
    context['report_counts']['x'] = context['high_quality_report_counts']['x'] = 1
    received = select_action(catalog, context, POLICIES[0])
    assert failed['action_id'] == 'a' and received['action_id'] == 'b'
    context = progressed(context, catalog, 3)
    result = select_action(catalog, context, POLICIES[0])
    assert 'geometry_request_cap' in result['decision_rows'][0]['reasons']


def test_high_quality_policy_does_not_use_beliefs_or_outcomes(toy):
    catalog, context = toy
    before = select_action(catalog, context, POLICIES[0])
    context['initial_belief'] = {'x': .999, 'y': .001}
    context['current_belief'] = {'x': 0., 'y': 1.}
    after = select_action(catalog, context, POLICIES[0])
    assert before['action_id'] == after['action_id']
    assert before['decision_rows'] == after['decision_rows']


@pytest.mark.parametrize('field', ['seed', 'true_b', 'future_reports', 'world_configuration'])
def test_private_context_fields_rejected(toy, field):
    catalog, context = toy
    context[field] = 1
    with pytest.raises(PolicyInputError):
        select_action(catalog, context, POLICIES[0])


@pytest.mark.parametrize('kind', ['old_schema', 'bad_sum', 'used_33', 'light', 'low_count_mismatch',
                                  'report_above_used', 'pose_above_cap', 'unaccounted_request'])
def test_invalid_budget_and_count_contracts_fail_closed(toy, kind):
    catalog, context = toy
    if kind == 'old_schema': context['schema_version'] = 'h5.feedback.context.v1'
    elif kind == 'bad_sum': context['remaining_requests'] = 8
    elif kind == 'used_33': context.update(requests_used=33, remaining_requests=-1)
    elif kind == 'light': context['illumination'] = .2
    elif kind == 'low_count_mismatch':
        context = progressed(context, catalog, 1)
        context['report_counts']['x'] = 1
    elif kind == 'report_above_used':
        context['report_counts']['x'] = context['high_quality_report_counts']['x'] = 1
    elif kind == 'pose_above_cap':
        context = progressed(context, catalog, 4)
        context['pose_attempts'] = {catalog['actions'][0]['pose_group_id']: 4}
    else: context.update(requests_used=1, remaining_requests=31)
    with pytest.raises(PolicyInputError):
        select_action(catalog, context, POLICIES[0])


@pytest.mark.parametrize('gate', ['pending', 'no_node', 'budget', 'no_path'])
def test_execution_gates_do_not_claim_completion(toy, gate):
    catalog, context = toy
    if gate == 'pending': context.update(snapshot_ready=False, current_belief=None)
    elif gate == 'no_node': context['current_node'] = None
    elif gate == 'budget': context['remaining_budget_s'] = 3.1
    else: context['action_costs'] = dict.fromkeys(context['action_costs'])
    result = select_action(catalog, context, POLICIES[2])
    assert result['action_id'] is None and result['status'] in ('blocked', 'terminated')
    assert result['engineering_completion_claim'] is False


def test_nominal_budget_includes_complete_action_cost(toy):
    catalog, context = toy
    context['remaining_budget_s'] = 3.2
    result = select_action(catalog, context, POLICIES[0])
    assert result['action_id'] == 'b'
    context['remaining_budget_s'] = 3.2-2e-9
    assert select_action(catalog, context, POLICIES[0])['action_id'] is None


def test_low_quality_support_cannot_silently_receive_score(toy):
    catalog, _ = toy
    catalog['actions'][0]['support'][0]['quality'] = .79
    with pytest.raises(PolicyInputError):
        build_catalog(catalog['patches'], catalog['actions'])


def test_legacy_geometry_is_rejected_before_candidate_enumeration():
    class LegacyGeometry:
        def public_task_geometry(self):
            return {'schema_version': 'h5.model_a_geometry.v1'}
    with pytest.raises(PolicyInputError):
        build_public_catalog(LegacyGeometry())


def test_selector_copies_catalog_and_does_not_mutate_context(toy):
    catalog, context = toy
    selector = CompiledReliableCatalog(catalog)
    before = deepcopy(context)
    selected = selector.choose(context, POLICIES[0])
    catalog['actions'][0]['support'].clear()
    selected['decision_rows'].clear()
    assert context == before
    assert selector.choose(context, POLICIES[0])['action_id'] == 'a'


def test_positive_terms_cannot_underflow_to_zero(toy):
    catalog, context = toy
    catalog = build_catalog({'x': {'area_fraction': 5e-324}, 'y': {'area_fraction': 1.}}, catalog['actions'])
    with pytest.raises(PolicyNumericalError):
        select_action(catalog, context, POLICIES[1])


def make_snapshot(count, quality='.8'):
    reports, selected = [], []
    for i in range(count):
        report = dict(id='report_'+str(i), patch_id='x', source_group='visual_0', modality='visual',
                      quality=quality, qualification=False, outcome='indeterminate')
        reports.append(report)
        selected.append(dict(report=deepcopy(report), unit=[['capture_'+str(i)], 'scope', 'x', 'buckling_presence']))
    return dict(current=True, status='ready', posterior={'status': 'ok', 'patches': {'x': {'event': .01}, 'y': {'event': .02}}},
                projection=dict(status='ready', payload={'reports': reports}, selected=selected))


class CostGeometry:
    def nominal_action_costs(self, aid, node):
        return {'total': 4.}


def test_public_context_counts_nine_actual_capture_roots_and_rejections(toy):
    catalog, initial = toy
    advanced = progressed(initial, catalog, 9)
    snapshot = make_snapshot(9)
    context = public_context(initial['initial_belief'], snapshot, geometry=CostGeometry(), catalog=catalog,
        current_node='start', current_position_m=[0., 0., 1.], elapsed_s=36., requests_used=9,
        pose_attempts=advanced['pose_attempts'])
    assert context['remaining_requests'] == 23
    assert context['report_counts'] == context['high_quality_report_counts'] == {'x': 9, 'y': 0}
    assert context['remaining_budget_s'] == 564.
    assert select_action(catalog, context, POLICIES[0])['status'] == 'chosen'
    snapshot['posterior']['patches']['x']['event'] = .9
    assert context['current_belief']['x'] == .01


@pytest.mark.parametrize('fault', ['duplicate_capture', 'low_quality'])
def test_context_projection_refuses_duplicate_or_low_quality_evidence(toy, fault):
    catalog, context = toy
    snapshot = make_snapshot(2, '.79' if fault == 'low_quality' else '.8')
    if fault == 'duplicate_capture': snapshot['projection']['selected'][1]['unit'][0] = ['capture_0']
    advanced = progressed(context, catalog, 2)
    with pytest.raises(PolicyInputError):
        public_context(context['initial_belief'], snapshot, geometry=CostGeometry(), catalog=catalog,
            current_node='start', current_position_m=[0., 0., 1.], elapsed_s=8., requests_used=2,
            pose_attempts=advanced['pose_attempts'])


def test_old_eight_request_contract_is_untouched():
    from forensics.policies import h5_feedback_policy as old
    assert old.MAX_REQUESTS == 8 and old.CONTEXT_VERSION == 'h5.feedback.context.v1'
    assert MAX_REQUESTS == 32 and CATALOG_VERSION != old.CATALOG_VERSION


@pytest.mark.parametrize('policy', POLICIES)
def test_reused_compilation_preserves_context_and_decision_bytes(toy, policy):
    catalog, initial = toy
    advanced = progressed(initial, catalog, 9)
    kwargs = dict(geometry=CostGeometry(), catalog=catalog, current_node='start',
                  current_position_m=[0., 0., 1.], elapsed_s=36., requests_used=9,
                  pose_attempts=advanced['pose_attempts'])
    selector = CompiledReliableCatalog(catalog)
    old_context = public_context(initial['initial_belief'], make_snapshot(9), **kwargs)
    reused_context = public_context(initial['initial_belief'], make_snapshot(9),
                                    compiled_catalog=selector, **kwargs)
    def canonical_bytes(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode()
    assert canonical_bytes(old_context) == canonical_bytes(reused_context)
    assert canonical_bytes(CompiledReliableCatalog(catalog).choose(old_context, policy)) == canonical_bytes(
        selector.choose(reused_context, policy))


@pytest.mark.parametrize('change', ['support', 'area', 'pose', 'new_hash', 'foreign_selector'])
def test_reused_compilation_rejects_catalog_mutation_or_foreign_binding(toy, change):
    catalog, initial = toy
    selector = CompiledReliableCatalog(catalog)
    if change == 'support': catalog['actions'][0]['support'].clear()
    elif change == 'area': catalog['patches']['x']['area_fraction'] = .5
    elif change == 'pose': catalog['actions'][0]['camera_position_m'][0] = 99.
    elif change == 'new_hash': catalog['catalog_sha256'] = '0'*64
    else:
        catalog = build_catalog({'x': {'area_fraction': .5}, 'y': {'area_fraction': .5}}, catalog['actions'])
    with pytest.raises(PolicyInputError):
        public_context(initial['initial_belief'], make_snapshot(0), geometry=CostGeometry(), catalog=catalog,
            current_node='start', current_position_m=[0., 0., 1.], elapsed_s=0., requests_used=0,
            pose_attempts={}, compiled_catalog=selector)
