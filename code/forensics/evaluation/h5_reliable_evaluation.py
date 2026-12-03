"""Independent read-only scoring for the reliable-core 3 x 3 decision trial.

This module imports no simulator, inference engine, or policy. Truth is used
only after execution. Reports, qualification and likelihood information are
different outcomes; informative reports can be wrong. Failed or missing paired
episodes cannot disappear from a successful aggregate.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import random

from forensics.evaluation.h5_feedback_evaluation import (
    EvaluationError, score_prediction,
)


VERSION = 'h5.reliable_core_evaluation.v1'
POLICIES = ('high_quality_area_cost_greedy', 'static_belief_greedy', 'feedback_belief_greedy')
PRIORS = ('center', 'area_neutral', 'risk_reversed')
PREFIXES = (0, 8, 16, 32)
COST_KEYS = ('request_checks', 'movement', 'preparation', 'acquisition', 'processing')
TOLERANCE = 1e-9


def _need(condition, message):
    if not condition:
        raise EvaluationError(message)


def _number(value, name, nonnegative=False):
    _need(not isinstance(value, bool), name + ': Boolean is not a number')
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise EvaluationError(name + ': finite number required') from exc
    _need(math.isfinite(value) and (not nonnegative or value >= 0), name + ': invalid number')
    return value


def _same(left, right, name):
    _need(abs(left - right) <= TOLERANCE, name)


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _reports(snapshot, pids, supported):
    _need(isinstance(snapshot, dict), 'snapshot must be a public object')
    projection = snapshot.get('projection', {})
    reports = projection.get('payload', {}).get('reports')
    _need(isinstance(reports, list), 'retained public report projection required')
    seen = set()
    for report in reports:
        _need(isinstance(report, dict) and report.get('patch_id') in pids, 'report outside complete scope')
        _need(report['patch_id'] in supported, 'report in a publicly unsupported location')
        rid = report.get('id')
        _need(isinstance(rid, str) and rid and rid not in seen, 'duplicate or invalid projected report id')
        seen.add(rid)
        _need(report.get('source_group') == 'visual_0', 'unexpected evidence source')
        q = _number(report.get('quality'), 'report quality')
        _need(.8 <= q <= 1, 'reliable-core report must satisfy q >= .8')
        r, y = report.get('qualification'), report.get('outcome')
        _need(type(r) is bool and ((not r and y == 'indeterminate') or
            (r and y in ('buckling_cue', 'suspected', 'local_no_detection'))), 'inconsistent R/Y report')
    return reports


def _informative(report):
    # Literal contract: the two other outcomes have equal B0/B1 likelihood.
    return report['qualification'] and report['outcome'] in ('buckling_cue', 'local_no_detection')


def _point(snapshot, cells, areas, supported, prefix, elapsed):
    pids = set(areas)
    reports = _reports(snapshot, pids, supported)
    _need(snapshot.get('status') == 'ready' and snapshot.get('current') is True,
          'blocked/stale posterior cannot be scored or backfilled')
    _need(snapshot['projection'].get('status') == 'ready' and not snapshot.get('execution_gate'),
          'ready snapshot contradicts projection/execution gate')
    seen = {r['patch_id'] for r in reports}
    qualified = {r['patch_id'] for r in reports if r['qualification']}
    informative = {r['patch_id'] for r in reports if _informative(r)}
    cues = {r['patch_id'] for r in reports if r['outcome'] == 'buckling_cue'}
    positive = {p for p in pids if cells[p]['b']}
    supported_positive = positive & supported
    total_area = math.fsum(areas.values())
    score = score_prediction(snapshot.get('posterior'), cells, areas, seen)
    full = score['local']['full_scope']
    metrics = {
        'full_scope.area_brier': full['area_brier'],
        'full_scope.position_brier': full['position_brier'],
        'truth_positive.area_brier': full['truth_positive']['area_brier'],
        'truth_negative.area_brier': full['truth_negative']['area_brier'],
        'truth_positive.mean_probability': full['truth_positive']['mean_probability'],
        'truth_negative.mean_probability': full['truth_negative']['mean_probability'],
        'global_event.brier': score['global_event']['brier'],
        'global_event.probability': score['global_event']['probability'],
        'reported_positions': len(seen),
        'qualified_positions': len(qualified),
        'informative_positions': len(informative),
        'reported_area_fraction': math.fsum(areas[p] for p in seen) / total_area,
        'qualified_area_fraction': math.fsum(areas[p] for p in qualified) / total_area,
        'informative_area_fraction': math.fsum(areas[p] for p in informative) / total_area,
        'true_b_informative_positions': len(informative & positive),
        'true_b_informative_fraction': _fraction(len(informative & positive), len(positive)),
        'supported_true_b_informative_fraction': _fraction(len(informative & supported_positive), len(supported_positive)),
        'true_b_cue_positions': len(cues & positive),
        'false_b_cue_positions': len(cues - positive),
    }
    diagnostics = dict(report_count=len(reports), report_counts_by_patch=dict(sorted(Counter(
        r['patch_id'] for r in reports).items())), report_outcomes=dict(sorted(Counter(
        r['outcome'] for r in reports).items())), reported_patch_ids=sorted(seen),
        qualified_patch_ids=sorted(qualified), informative_patch_ids=sorted(informative),
        no_report_patch_ids=sorted(pids-seen), no_qualified_report_patch_ids=sorted(pids-qualified),
        no_informative_report_patch_ids=sorted(pids-informative),
        unsupported_patch_ids=sorted(pids-supported),
        true_b_informative_denominator=len(positive),
        supported_true_b_informative_denominator=len(supported_positive),
        true_b_informative_numerator=len(informative & positive),
        qualified_not_sufficient=True, informative_not_necessarily_correct=True)
    return dict(prefix=prefix, time_s=elapsed, status='ready', current=True,
                score=score, metrics=metrics, diagnostics=diagnostics)


def score_episode(public, private, supported_patch_ids):
    """Score a complete execution tape; no env/policy object is accepted.

    Inputs follow the existing public start/actions/end and private environment
    records. The caller provides frozen public supported IDs. Metadata accepts
    either base_scene_id or integer world_index; neither enters a selector.
    A technical failure raises rather than contributing a favorable subset.
    """
    _need(isinstance(public, dict) and isinstance(private, dict), 'episode artifacts must be objects')
    meta = private.get('meta', {})
    world_index = meta.get('world_index')
    base_scene_id = meta.get('base_scene_id')
    if base_scene_id is None:
        _need(type(world_index) is int and world_index >= 0, 'private world identity required')
        base_scene_id = f'world_{world_index:04d}'
    _need(isinstance(base_scene_id, str) and base_scene_id, 'valid base_scene_id required')
    policy = meta.get('policy_id', public.get('policy_id'))
    prior = meta.get('prior_variant', public.get('agent_prior_variant', public.get('prior_variant')))
    eid = meta.get('episode_id', public.get('episode_id'))
    _need(policy in POLICIES and prior in PRIORS and isinstance(eid, str) and eid, 'undeclared episode metadata')
    _need(public.get('policy_id') == policy and public.get('episode_id') == eid,
          'public/private episode identity differs')
    _need(public.get('agent_prior_variant', public.get('prior_variant')) == prior,
          'public/private prior differs')
    _need(_number(public.get('illumination'), 'illumination') == 1, 'reliable core requires declared g=1')
    _need(public.get('run_status') == 'PASS', 'failed/incomplete execution cannot be scored as a completed episode')
    start, actions, end = public.get('start'), public.get('actions'), public.get('end')
    _need(isinstance(start, dict) and isinstance(actions, list) and isinstance(end, dict), 'complete tape required')
    _need(start.get('episode_id') == end.get('episode_id') == eid, 'start/end identity differs')
    _need(len(actions) <= 32 and end.get('actions') == len(actions), '32-request contract or tape count violated')
    _need(end.get('completion_claim') is None and end.get('full_task_complete') is False,
          'development trial cannot claim engineering completion')
    base = start.get('base_payload', {})
    rows = base.get('scope', {}).get('patches', [])
    _need(not base.get('reports') and len(rows) == 144 and len({r['id'] for r in rows}) == 144,
          'empty initial evidence and complete 144-position scope required')
    areas = {r['id']: _number(r['area_m2'], 'area', True) for r in rows}
    _need(all(a > 0 for a in areas.values()), 'strictly positive areas required')
    supported = set(supported_patch_ids)
    _need(len(supported_patch_ids) == len(supported) == 132 and supported <= set(areas),
          'approved 132-position support required')
    world = private.get('environment', {}).get('world', {})
    cells = world.get('cells')
    _need(isinstance(cells, dict) and set(cells) == set(areas), 'private truth and public scope differ')
    _need(world.get('source_degraded') is False and world.get('branch') in ('S', 'F'), 'core source/branch invalid')
    for cell in cells.values():
        _need(type(cell.get('b')) is bool and cell.get('e') is True and cell.get('m') is False,
              'declared reliable-core B/E/M conditions violated')
    initial = _point(start['provenance_snapshot'], cells, areas, supported, 0, 0.)
    checkpoints = [initial]
    previous_reports = {}
    _need(initial['diagnostics']['report_count'] == 0, 'initial evidence was not empty')
    elapsed, costs = 0., dict.fromkeys(COST_KEYS, 0.)
    poses, failures = Counter(), Counter()
    details, first_informative_cost, first_informative_prefix = [], None, None
    first_cue_cost = None
    for prefix, action in enumerate(actions, 1):
        execution = action['execution']
        _need(execution.get('episode_id') == eid and execution.get('step_index') == prefix,
              'executed request order or identity differs')
        stage = execution.get('cost_s')
        _need(isinstance(stage, dict) and set(stage) == set(COST_KEYS), 'complete paid stages required')
        values = {k: _number(stage[k], 'paid '+k, True) for k in COST_KEYS}
        delta = math.fsum(values.values())
        current_time = _number(execution['cumulative_s'], 'cumulative cost', True)
        _same(delta, _number(execution['elapsed_s'], 'request cost', True), 'request stage sum differs')
        _same(current_time, elapsed+delta, 'cumulative cost differs')
        _need(current_time <= 600+TOLERANCE, '600-second simulation budget exceeded')
        for key in COST_KEYS:
            costs[key] += values[key]
        pose = execution.get('nominal_camera_pose', {})
        _need(set(pose) >= {'position_m', 'forward'}, 'executed nominal camera geometry required')
        normalized = {}
        for key in ('position_m', 'forward'):
            _need(isinstance(pose[key], (tuple, list)) and len(pose[key]) == 3, '3D camera geometry required')
            normalized[key] = [0. if _number(x, 'camera coordinate') == 0 else _number(x, 'camera coordinate')
                               for x in pose[key]]
        poses[_hash(normalized)] += 1
        _need(poses[_hash(normalized)] <= 3, 'camera geometry request cap exceeded')
        reports = _reports(action['provenance_snapshot'], set(areas), supported)
        report_map = {r['id']: _hash(r) for r in reports}
        _need(all(report_map.get(k) == v for k, v in previous_reports.items()),
              'received evidence was removed or rewritten')
        new = [r for r in reports if r['id'] not in previous_reports]
        _need(type(execution.get('acquisition_success')) is bool and type(execution.get('processing_completed')) is bool,
              'explicit execution flags required')
        _need(not new or (execution['acquisition_success'] and execution['processing_completed']),
              'new reports require successful acquisition and completed processing')
        if first_informative_cost is None and any(cells[r['patch_id']]['b'] and _informative(r) for r in new):
            first_informative_cost, first_informative_prefix = current_time, prefix
        if first_cue_cost is None and any(cells[r['patch_id']]['b'] and r['outcome'] == 'buckling_cue' for r in new):
            first_cue_cost = current_time
        point = _point(action['provenance_snapshot'], cells, areas, supported, prefix, current_time)
        point['action_id'] = execution['action_id']
        checkpoints.append(point)
        reason = execution.get('failure_reason')
        if reason is not None:
            failures[str(reason)] += 1
        details.append(dict(prefix=prefix, action_id=execution['action_id'], time_s=current_time,
            paid_s=delta, acquisition_success=execution['acquisition_success'],
            processing_completed=execution['processing_completed'], failure_reason=reason,
            new_reports=len(new), new_informative_reports=sum(_informative(r) for r in new)))
        previous_reports, elapsed = report_map, current_time
    total = _number(end['simulated_s'], 'terminal cost', True)
    _same(total, elapsed, 'end charged an unrecorded cost')
    _same(total, math.fsum(costs.values()), 'stage sum differs from end cost')
    terminal = _point(end['provenance_snapshot'], cells, areas, supported, len(actions), total)
    end_reports = {r['id']: _hash(r) for r in _reports(end['provenance_snapshot'], set(areas), supported)}
    _need(end_reports == previous_reports, 'end adds/removes unexecuted evidence')
    for key, value in terminal['metrics'].items():
        previous = checkpoints[-1]['metrics'][key]
        _need((value is None) == (previous is None), 'end changes metric availability')
        if value is not None:
            _same(value, previous, 'end changes a probability/coverage without new evidence')
    static = dict(cells={p: {k: cells[p][k] for k in ('b', 'e', 'm')} for p in sorted(cells)},
                  source_degraded=world['source_degraded'], branch=world['branch'], intensity=world.get('lambda'))
    positives = {p for p, c in cells.items() if c['b']}
    truth_support = dict(full_positions=144, supported_positions=132, unsupported_positions=12,
        true_b_positions=len(positives), supported_true_b_positions=len(positives & supported),
        true_b_area_m2=math.fsum(areas[p] for p in positives),
        false_b_area_m2=math.fsum(areas[p] for p in set(areas)-positives),
        any_event=bool(positives), branch=world['branch'], source_degraded=False)
    requested = []
    for prefix in PREFIXES:
        point = checkpoints[prefix] if prefix < len(checkpoints) else None
        requested.append(dict(requested_prefix=prefix, attained=point is not None,
            actual_prefix=point['prefix'] if point else None, time_s=point['time_s'] if point else None,
            metrics=deepcopy(point['metrics']) if point else None,
            reason=None if point else 'episode_ended_before_requested_prefix'))
    deltas = {key: (value-initial['metrics'][key] if value is not None and initial['metrics'][key] is not None else None)
              for key, value in terminal['metrics'].items()}
    return dict(schema_version=VERSION, role='private_evaluation_only', status='PASS',
        episode_id=eid, base_scene_id=base_scene_id, world_index=world_index,
        policy_id=policy, prior_variant=prior, illumination='1',
        scope_sha256=_hash({r['id']: str(r['area_m2']) for r in rows}),
        static_world_sha256=_hash(static), supported_scope_sha256=_hash(sorted(supported)),
        truth_support=truth_support, checkpoints=checkpoints, requested_prefixes=requested,
        initial=deepcopy(initial), terminal=terminal, terminal_minus_initial=deltas,
        action_count=len(actions), total_cost_s=total, cost_by_stage_s=costs,
        action_diagnostics=details, action_failure_counts=dict(sorted(failures.items())),
        acquisition_failures=sum(row['failure_reason'] == 'acquisition_failure' for row in details),
        unsuccessful_acquisition_requests=sum(not row['acquisition_success'] for row in details),
        termination=end.get('driver_end_reason') or end.get('end_reason'),
        first_true_b_informative=dict(applicable=bool(positives), event_observed=first_informative_cost is not None,
            time_s=first_informative_cost, prefix=first_informative_prefix, censor_time_s=total,
            no_event_reason=(None if first_informative_cost is not None else 'no_true_damage_in_world'
                             if not positives else 'not_obtained_before_episode_end')),
        first_true_b_cue_time_s=first_cue_cost, end_is_new_observation=False,
        engineering_completion_assessed=False, policy_utility_used_for_scoring=False)


def compact_score(score):
    """Preserve summary inputs while omitting repeated full patch/score detail."""
    result = deepcopy({k: v for k, v in score.items() if k not in ('checkpoints', 'initial', 'terminal', 'action_diagnostics')})
    for name in ('initial', 'terminal'):
        result[name] = {k: deepcopy(score[name][k]) for k in ('prefix', 'time_s', 'metrics', 'status', 'current')}
    result['checkpoints'] = [{k: deepcopy(p[k]) for k in ('prefix', 'time_s', 'metrics', 'status', 'current')}
                             for p in score['checkpoints']]
    return result


def _quantile(values, probability):
    pos = (len(values)-1)*probability
    lower, upper = math.floor(pos), math.ceil(pos)
    return values[lower] + (values[upper]-values[lower])*(pos-lower)


def _aggregate(values, *, seed, replicates, bootstrap=True):
    """None is a declared zero-denominator condition, never a failed episode."""
    defined = [float(v) for v in values if v is not None]
    result = dict(worlds=len(values), defined_worlds=len(defined), undefined_worlds=len(values)-len(defined),
        mean=math.fsum(defined)/len(defined) if defined else None, ci95_world_bootstrap=None,
        mean_basis='equal weight over worlds with a defined denominator; never count policy derivatives as samples')
    if bootstrap and len(defined) >= 2:
        rng = random.Random(seed)
        samples = sorted(math.fsum(defined[rng.randrange(len(defined))] for _ in defined)/len(defined)
                         for _ in range(replicates))
        result['ci95_world_bootstrap'] = [_quantile(samples, .025), _quantile(samples, .975)]
    return result


def _metric_values(score, phase):
    if phase == 'change':
        return score['terminal_minus_initial']
    return score[phase]['metrics']


def summarize(score_records, *, expected_base_ids=None, expected_worlds=24,
              bootstrap_replicates=2000, bootstrap_seed=20261101):
    """Summarize exactly the frozen 3-policy x 3-prior world-paired design.

    Missing, duplicate, failed, or unpaired inputs raise. Bootstrap intervals
    describe this finite development sample, not engineering risk guarantees.
    """
    _need(type(expected_worlds) is int and expected_worlds > 0, 'positive expected world count required')
    _need(type(bootstrap_replicates) is int and 1 <= bootstrap_replicates <= 2000, 'bounded bootstrap repetitions required')
    _need(type(bootstrap_seed) is int, 'fixed integer bootstrap seed required')
    lookup, ids = {}, set()
    for score in score_records:
        _need(score.get('schema_version') == VERSION and score.get('status') == 'PASS', 'failed or foreign score in summary')
        key = score['base_scene_id'], score['prior_variant'], score['policy_id']
        _need(key[1] in PRIORS and key[2] in POLICIES, 'undeclared summary arm')
        _need(key not in lookup and score['episode_id'] not in ids, 'duplicate episode/arm is not an independent sample')
        lookup[key] = score
        ids.add(score['episode_id'])
    worlds = sorted(set(expected_base_ids) if expected_base_ids is not None else {k[0] for k in lookup})
    _need(len(worlds) == expected_worlds and (expected_base_ids is None or len(expected_base_ids) == expected_worlds),
          'frozen world identities incomplete or duplicated')
    expected = {(w, prior, policy) for w in worlds for prior in PRIORS for policy in POLICIES}
    _need(set(lookup) == expected, 'missing, unexpected, or unpaired scientific episodes')
    _need(len({s['scope_sha256'] for s in lookup.values()}) == 1 and
          len({s['supported_scope_sha256'] for s in lookup.values()}) == 1, 'different evaluation scopes')
    truth = {}
    for world in worlds:
        group = [lookup[world, prior, policy] for prior in PRIORS for policy in POLICIES]
        _need(len({s['static_world_sha256'] for s in group}) == 1, 'paired arms have different private worlds')
        _need(len({_hash(s['truth_support']) for s in group}) == 1, 'paired truth support differs')
        truth[world] = group[0]['truth_support']
    metric_names = tuple(next(iter(lookup.values()))['terminal']['metrics'])
    groups = []
    for prior in PRIORS:
        for policy in POLICIES:
            rows = [lookup[w, prior, policy] for w in worlds]
            entry = dict(prior_variant=prior, policy_id=policy, independent_worlds=expected_worlds,
                metrics={phase: {metric: _aggregate([_metric_values(s, phase)[metric] for s in rows],
                    seed=bootstrap_seed, replicates=bootstrap_replicates, bootstrap=False)
                    for metric in metric_names} for phase in ('initial', 'terminal', 'change')},
                total_cost_s=_aggregate([s['total_cost_s'] for s in rows], seed=bootstrap_seed, replicates=bootstrap_replicates),
                action_count=_aggregate([s['action_count'] for s in rows], seed=bootstrap_seed, replicates=bootstrap_replicates),
                acquisition_failures=sum(s['acquisition_failures'] for s in rows),
                unsuccessful_acquisition_requests=sum(s['unsuccessful_acquisition_requests'] for s in rows),
                termination_counts=dict(sorted(Counter(s['termination'] for s in rows).items())))
            # Conditional Brier pooling uses physical area; the equal-world
            # conditional mean above remains separately visible.
            pooled = {}
            for label, area_key, metric in (('truth_positive', 'true_b_area_m2', 'truth_positive.area_brier'),
                                            ('truth_negative', 'false_b_area_m2', 'truth_negative.area_brier')):
                denominator = math.fsum(s['truth_support'][area_key] for s in rows)
                pooled[label] = dict(area_m2=denominator, worlds_with_area=sum(s['truth_support'][area_key] > 0 for s in rows),
                    area_pooled_brier={phase: _fraction(math.fsum(s['truth_support'][area_key]*
                        (_metric_values(s, phase)[metric] or 0.) for s in rows), denominator)
                        for phase in ('initial', 'terminal', 'change')})
            entry['conditional_area_pooling'] = pooled
            applicable = [s for s in rows if s['first_true_b_informative']['applicable']]
            events = [s for s in applicable if s['first_true_b_informative']['event_observed']]
            entry['first_true_b_informative'] = dict(applicable_worlds=len(applicable), event_worlds=len(events),
                censored_worlds=len(applicable)-len(events), no_damage_worlds=len(rows)-len(applicable),
                event_fraction=_fraction(len(events), len(applicable)),
                conditional_event_cost_mean_s=(math.fsum(s['first_true_b_informative']['time_s'] for s in events)/len(events) if events else None),
                interpretation='cost mean is conditional on observed event; compare with event/censor counts, not alone',
                world_records=[dict(base_scene_id=s['base_scene_id'], **s['first_true_b_informative']) for s in rows])
            entry['prefixes'] = []
            for prefix in PREFIXES:
                points = [next(p for p in s['requested_prefixes'] if p['requested_prefix'] == prefix) for s in rows]
                attained = [p for p in points if p['attained']]
                entry['prefixes'].append(dict(requested_prefix=prefix, attained_worlds=len(attained),
                    ended_before_prefix_worlds=len(rows)-len(attained),
                    metrics=({m: _aggregate([p['metrics'][m] for p in points], seed=bootstrap_seed,
                        replicates=bootstrap_replicates, bootstrap=False) for m in metric_names}
                        if len(attained) == len(rows) else None),
                    incomplete_prefix_aggregate_suppressed=len(attained) != len(rows)))
            groups.append(entry)
    comparisons = []
    pairings = []
    for prior in PRIORS:
        for left, right in ((POLICIES[2], POLICIES[1]), (POLICIES[2], POLICIES[0]), (POLICIES[1], POLICIES[0])):
            pairings.append(((prior, left), (prior, right), 'policy'))
    for policy in POLICIES:
        for left, right in (('center', 'area_neutral'), ('risk_reversed', 'center'), ('risk_reversed', 'area_neutral')):
            pairings.append(((left, policy), (right, policy), 'prior'))
    # Predeclared compact comparison outcomes; initial-state effects are
    # separated via terminal and terminal-minus-initial contrasts.
    paired_metrics = ('full_scope.area_brier', 'truth_positive.area_brier', 'truth_negative.area_brier',
        'global_event.brier', 'true_b_informative_fraction', 'supported_true_b_informative_fraction')
    for left, right, kind in pairings:
        values = {}
        detail = {w: {} for w in worlds}
        for phase in ('terminal', 'change'):
            for metric in paired_metrics:
                key = phase+'.'+metric
                diffs = []
                for world in worlds:
                    a = _metric_values(lookup[world, *left], phase)[metric]
                    b = _metric_values(lookup[world, *right], phase)[metric]
                    difference = a-b if a is not None and b is not None else None
                    diffs.append(difference)
                    detail[world][key] = difference
                values[key] = _aggregate(diffs, seed=bootstrap_seed, replicates=bootstrap_replicates)
        for metric in ('total_cost_s', 'action_count'):
            differences = [lookup[w, *left][metric]-lookup[w, *right][metric] for w in worlds]
            values[metric] = _aggregate(differences, seed=bootstrap_seed, replicates=bootstrap_replicates)
            for w, value in zip(worlds, differences):
                detail[w][metric] = value
        comparisons.append(dict(kind=kind, left=dict(prior_variant=left[0], policy_id=left[1]),
            right=dict(prior_variant=right[0], policy_id=right[1]), direction='left minus right',
            metrics=values, per_world_differences=detail))
    strata = []
    for name, selected in (
        ('structural_branch', [w for w in worlds if truth[w]['branch'] == 'S']),
        ('fallback_branch', [w for w in worlds if truth[w]['branch'] == 'F']),
        ('true_event', [w for w in worlds if truth[w]['any_event']]),
        ('no_event', [w for w in worlds if not truth[w]['any_event']])):
        for prior in PRIORS:
            for policy in POLICIES:
                strata.append(dict(stratum=name, independent_worlds=len(selected), prior_variant=prior, policy_id=policy,
                    metrics={m: _aggregate([lookup[w, prior, policy]['terminal']['metrics'][m] for w in selected],
                        seed=bootstrap_seed, replicates=bootstrap_replicates, bootstrap=False) for m in paired_metrics}))
    # Costs are actual observation completion times. Curves never use a future
    # report and never pretend the point at step 32 exists after earlier ending.
    cost_curves = []
    for world in worlds:
        for prior in PRIORS:
            scores = {policy: lookup[world, prior, policy] for policy in POLICIES}
            traces = {policy: s['checkpoints'] for policy, s in scores.items()}
            clocks = {policy: [p['time_s'] for p in points] for policy, points in traces.items()}
            times = sorted({t for clock in clocks.values() for t in clock})
            curve = []
            for time_s in times:
                point = {}
                for policy in POLICIES:
                    source = traces[policy][bisect_right(clocks[policy], time_s)-1]
                    point[policy] = dict(source_prefix=source['prefix'], source_time_s=source['time_s'],
                        ended=time_s >= scores[policy]['total_cost_s'],
                        post_termination_extension=time_s > scores[policy]['total_cost_s'],
                        metrics={m: source['metrics'][m] for m in paired_metrics})
                curve.append(dict(cost_axis_s=time_s, policies=point))
            cost_curves.append(dict(base_scene_id=world, prior_variant=prior, points=curve))
    return dict(schema_version=VERSION+'.summary', status='PASS', episodes=len(score_records),
        independent_worlds=expected_worlds, world_ids=worlds, sample_role='finite development worlds; not a final test',
        world_truth_support=truth, groups=groups, paired_comparisons=comparisons, strata=strata,
        cost_curves=cost_curves, bootstrap=dict(replicates=bootstrap_replicates, seed=bootstrap_seed,
            sampling_unit='independent world; paired derivatives stay together; conditional metrics use worlds with nonzero denominator'),
        no_completed_or_failed_world_omitted=True, engineering_completion_assessed=False,
        informative_means_likelihood_distinguishing_not_correct_or_sufficient=True)
