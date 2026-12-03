"""Literal evaluator fixtures: no simulator, inference engine or random worlds."""
from copy import deepcopy
import math

import pytest

from forensics.evaluation.h5_reliable_evaluation import (
    EvaluationError, POLICIES, PRIORS, compact_score, score_episode, summarize,
)


PIDS = tuple(f'p{i:03d}' for i in range(144))
SUPPORTED = PIDS[:132]


def _posterior(p=.01, positive_p=None, any_p=.5):
    values = {pid: dict(event=p, eligible=1., mimic=0.) for pid in PIDS}
    if positive_p is not None:
        values[PIDS[0]]['event'] = positive_p
    return dict(status='ok', patches=values, **{'global': dict(any_event=any_p)})


def _snapshot(reports=(), positive_p=None):
    return dict(status='ready', current=True, execution_gate=None,
        projection=dict(status='ready', payload=dict(reports=deepcopy(list(reports)))),
        posterior=_posterior(positive_p=positive_p, any_p=.8 if positive_p is not None else .5))


def _report(outcome='buckling_cue', *, pid=PIDS[0], rid='r0', quality=.8):
    return dict(id=rid, patch_id=pid, source_group='visual_0', quality=quality,
        qualification=outcome != 'indeterminate', outcome=outcome)


def episode(*, requests=1, damage=True, unsupported_damage=True,
            outcome='buckling_cue', report_at=1, world_index=0, cost=3.2):
    eid = f'episode_{world_index:04d}'
    base = dict(reports=[], scope=dict(patches=[dict(id=pid, area_m2='3' if i == 0 else '1')
                                              for i, pid in enumerate(PIDS)]))
    start = dict(episode_id=eid, base_payload=base, provenance_snapshot=_snapshot())
    actions = []
    for i in range(1, requests+1):
        reports = [_report(outcome)] if report_at is not None and i >= report_at else []
        positive_p = .8 if reports else None
        actions.append(dict(execution=dict(episode_id=eid, step_index=i, action_id=f'a{i}',
            cost_s=dict(request_checks=0., movement=0., preparation=0., acquisition=cost, processing=0.),
            elapsed_s=cost, cumulative_s=i*cost,
            nominal_camera_pose=dict(position_m=[float(i), 0., 1.], forward=[-1., 0., 0.]),
            acquisition_success=True, processing_completed=True, failure_reason=None),
            provenance_snapshot=_snapshot(reports, positive_p)))
    end = dict(episode_id=eid, actions=requests, simulated_s=requests*cost,
        provenance_snapshot=deepcopy(actions[-1]['provenance_snapshot'] if actions else start['provenance_snapshot']),
        completion_claim=None, full_task_complete=False, driver_end_reason='request_cap_reached')
    public = dict(episode_id=eid, policy_id=POLICIES[0], agent_prior_variant=PRIORS[0], illumination='1',
        run_status='PASS', start=start, actions=actions, end=end)
    cells = {pid: dict(b=(damage and i == 0) or (unsupported_damage and i == 143), e=True, m=False)
             for i, pid in enumerate(PIDS)}
    private = dict(meta=dict(episode_id=eid, policy_id=POLICIES[0], prior_variant=PRIORS[0], world_index=world_index),
        environment=dict(world=dict(cells=cells, branch='S' if world_index == 0 else 'F',
                                    source_degraded=False, **{'lambda': None if world_index == 0 else .5})))
    return public, private


def test_area_brier_decomposition_and_complete_scope_denominators():
    public, private = episode()
    score = score_episode(public, private, SUPPORTED)
    full = score['terminal']['score']['local']['full_scope']
    assert full['area_brier'] == pytest.approx((3*(.8-1)**2 + (.01-1)**2 + 142*.01**2)/146)
    weighted_conditional = (4*full['truth_positive']['area_brier'] + 142*full['truth_negative']['area_brier'])/146
    assert full['area_brier'] == pytest.approx(weighted_conditional)
    metrics = score['terminal']['metrics']
    assert metrics['true_b_informative_fraction'] == .5
    assert metrics['supported_true_b_informative_fraction'] == 1.
    assert score['truth_support']['true_b_positions'] == 2
    assert score['truth_support']['unsupported_positions'] == 12
    assert score['first_true_b_informative']['time_s'] == 3.2
    assert score['terminal_minus_initial']['full_scope.area_brier'] == pytest.approx(
        full['area_brier'] - score['initial']['metrics']['full_scope.area_brier'])


@pytest.mark.parametrize('outcome,qualified,informative', [
    ('indeterminate', 0, 0), ('suspected', 1, 0), ('buckling_cue', 1, 1), ('local_no_detection', 1, 1)])
def test_report_qualification_information_and_correctness_are_distinct(outcome, qualified, informative):
    score = score_episode(*episode(outcome=outcome), SUPPORTED)
    metrics = score['terminal']['metrics']
    assert metrics['reported_positions'] == 1
    assert metrics['qualified_positions'] == qualified
    assert metrics['informative_positions'] == informative
    assert score['first_true_b_informative']['event_observed'] is bool(informative)
    if outcome == 'local_no_detection':
        assert score['first_true_b_cue_time_s'] is None
        assert score['first_true_b_informative']['time_s'] == 3.2  # wrong but likelihood-distinguishing


def test_zero_positive_denominator_and_no_event_cost_stay_undefined():
    public, private = episode(damage=False, unsupported_damage=False)
    score = score_episode(public, private, SUPPORTED)
    assert score['terminal']['metrics']['truth_positive.area_brier'] is None
    assert score['terminal']['metrics']['true_b_informative_fraction'] is None
    assert score['first_true_b_informative']['time_s'] is None
    assert score['first_true_b_informative']['no_event_reason'] == 'no_true_damage_in_world'


def test_censored_cost_retained_instead_of_counting_failure_as_zero_cost():
    score = score_episode(*episode(requests=2, report_at=None), SUPPORTED)
    assert score['first_true_b_informative'] == dict(applicable=True, event_observed=False,
        time_s=None, prefix=None, censor_time_s=6.4, no_event_reason='not_obtained_before_episode_end')
    assert score['total_cost_s'] == 6.4
    assert not score['requested_prefixes'][-1]['attained']
    assert score['requested_prefixes'][-1]['metrics'] is None


def test_full_32_request_tape_and_last_report_use_actual_prefix():
    score = score_episode(*episode(requests=32, report_at=32), SUPPORTED)
    assert len(score['checkpoints']) == 33
    assert [p['actual_prefix'] for p in score['requested_prefixes']] == [0, 8, 16, 32]
    assert score['requested_prefixes'][2]['metrics']['informative_positions'] == 0
    assert score['first_true_b_informative']['prefix'] == 32
    assert score['first_true_b_informative']['time_s'] == pytest.approx(102.4)


def test_no_path_is_not_counted_as_a_sampling_acquisition_failure():
    public, private = episode(requests=2, report_at=None)
    for action, reason in zip(public['actions'], ('no_path', 'acquisition_failure')):
        action['execution'].update(acquisition_success=False, processing_completed=False,
                                   failure_reason=reason)
    score = score_episode(public, private, SUPPORTED)
    assert score['acquisition_failures'] == 1
    assert score['unsuccessful_acquisition_requests'] == 2
    assert score['action_failure_counts'] == {'acquisition_failure': 1, 'no_path': 1}


@pytest.mark.parametrize('mutation,match', [
    ('failed', 'failed/incomplete'), ('stale', 'blocked/stale'), ('unsupported', 'unsupported'),
    ('low_quality', 'q >= .8'), ('rewrite', 'removed or rewritten'), ('unpaid', 'stage sum'),
    ('end_extra', 'unrecorded'), ('capture_failed', 'successful acquisition'), ('pose_alias', 'geometry request cap')])
def test_invalid_execution_cannot_improve_score(mutation, match):
    public, private = episode(requests=4 if mutation == 'pose_alias' else 2)
    if mutation == 'failed':
        public['run_status'] = 'FAIL'
    elif mutation == 'stale':
        public['actions'][0]['provenance_snapshot']['current'] = False
    elif mutation in ('unsupported', 'low_quality'):
        for item in [*public['actions'], public['end']]:
            report = item['provenance_snapshot']['projection']['payload']['reports'][0]
            if mutation == 'unsupported':
                report['patch_id'] = PIDS[-1]
            else:
                report['quality'] = .79
    elif mutation == 'rewrite':
        public['actions'][1]['provenance_snapshot']['projection']['payload']['reports'][0]['outcome'] = 'suspected'
    elif mutation == 'unpaid':
        public['actions'][0]['execution']['cost_s']['movement'] = 1.
    elif mutation == 'end_extra':
        public['end']['simulated_s'] += 1.
    elif mutation == 'capture_failed':
        public['actions'][0]['execution']['acquisition_success'] = False
    elif mutation == 'pose_alias':
        for action in public['actions']:
            action['execution']['nominal_camera_pose']['position_m'] = [1., 0., 1.]
    with pytest.raises(EvaluationError, match=match):
        score_episode(public, private, SUPPORTED)


def all_scores():
    rows = []
    for w in range(2):
        for prior in PRIORS:
            for policy in POLICIES:
                public, private = episode(world_index=w, damage=w == 0, unsupported_damage=False,
                    outcome='suspected' if policy == POLICIES[0] else 'buckling_cue',
                    cost=6.4 if policy == POLICIES[2] else 3.2)
                eid = f'w{w}_{prior}_{policy}'
                public.update(episode_id=eid, policy_id=policy, agent_prior_variant=prior)
                public['start']['episode_id'] = public['end']['episode_id'] = eid
                public['actions'][0]['execution']['episode_id'] = eid
                private['meta'].update(episode_id=eid, policy_id=policy, prior_variant=prior)
                rows.append(score_episode(public, private, SUPPORTED))
    return rows


def test_paired_summary_uses_worlds_and_retains_censoring_and_zero_denominators():
    rows = all_scores()
    summary = summarize(rows, expected_worlds=2, bootstrap_replicates=20)
    assert summary['independent_worlds'] == 2 and summary['episodes'] == 18
    assert len(summary['groups']) == 9
    hq = summary['groups'][0]
    assert hq['metrics']['terminal']['truth_positive.area_brier']['defined_worlds'] == 1
    assert hq['metrics']['terminal']['truth_positive.area_brier']['undefined_worlds'] == 1
    assert hq['first_true_b_informative']['applicable_worlds'] == 1
    assert hq['first_true_b_informative']['censored_worlds'] == 1
    assert hq['first_true_b_informative']['conditional_event_cost_mean_s'] is None
    assert summary['paired_comparisons'][0]['metrics']['total_cost_s']['ci95_world_bootstrap'] == [3.2, 3.2]
    assert summarize([compact_score(s) for s in rows], expected_worlds=2, bootstrap_replicates=20) == summary


def test_cost_curve_never_uses_future_report_or_makes_up_prefix():
    summary = summarize(all_scores(), expected_worlds=2, bootstrap_replicates=10)
    curve = summary['cost_curves'][0]['points']
    point = next(p for p in curve if p['cost_axis_s'] == 3.2)
    feedback = point['policies'][POLICIES[2]]
    assert feedback['source_prefix'] == 0
    assert feedback['metrics']['true_b_informative_fraction'] == 0
    assert summary['groups'][0]['prefixes'][1]['metrics'] is None
    assert summary['groups'][0]['prefixes'][1]['ended_before_prefix_worlds'] == 2


@pytest.mark.parametrize('mutation,match', [('missing', 'missing'), ('duplicate', 'duplicate'),
    ('different_truth', 'different private worlds'), ('failed', 'failed or foreign')])
def test_summary_refuses_missing_duplicate_failed_or_unpaired_worlds(mutation, match):
    rows = all_scores()
    if mutation == 'missing':
        rows.pop()
    elif mutation == 'duplicate':
        rows.append(deepcopy(rows[-1]))
    elif mutation == 'different_truth':
        rows[-1]['static_world_sha256'] = 'changed'
    elif mutation == 'failed':
        rows[-1]['status'] = 'FAIL'
    with pytest.raises(EvaluationError, match=match):
        summarize(rows, expected_worlds=2, bootstrap_replicates=10)
