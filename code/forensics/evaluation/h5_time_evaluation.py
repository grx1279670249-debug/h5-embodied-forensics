"""Evaluation of the time-budgeted engineering-prior trial.

Truth is evaluator-only. This module never imports a simulator, inference
engine or policy. Reporting beliefs are scored; separately labelled selection
beliefs are retained as diagnostics and must use the same acquired reports.
The arm registry is explicit, so a missing/failed arm cannot silently disappear.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from copy import deepcopy
from itertools import combinations
import math
import random

from forensics.evaluation.h5_feedback_evaluation import EvaluationError
from forensics.evaluation.h5_reliable_evaluation import (
    _aggregate, _fraction, _hash, _informative, _need, _number, _point,
    _reports, _same, COST_KEYS, TOLERANCE,
)


VERSION = 'h5.engineering_time_evaluation.v1'
REQUEST_PREFIXES = (0, 8, 16, 32)
TIME_GRID = (100., 200., 400., 600.)
ARM_FIELDS = ('policy_id', 'selection_prior_variant', 'reporting_prior_variant')
PAIRED_METRICS = ('full_scope.area_brier', 'truth_positive.area_brier',
    'truth_negative.area_brier', 'global_event.brier',
    'true_b_informative_fraction', 'supported_true_b_informative_fraction')


def _label(value, name):
    _need(type(value) is str and bool(value) and value == value.strip(), name+': nonempty label required')
    return value


def _arm(arm_id, record):
    _label(arm_id, 'arm id')
    _need(isinstance(record, dict), 'explicit arm configuration required')
    return dict(arm_id=arm_id, **{name: _label(record.get(name), name) for name in ARM_FIELDS})


def _science_reports(reports):
    """Profile/report aliases may differ; physical R/Y observations may not."""
    return Counter((r['patch_id'], r['source_group'], float(r['quality']),
                    r['qualification'], r['outcome']) for r in reports)


def _prior_signature(snapshot):
    prior = snapshot.get('projection', {}).get('payload', {}).get('prior')
    _need(isinstance(prior, dict) and prior, 'each belief stream must retain its frozen assumed prior')
    return _hash(prior)


def _snapshot_pair(record, pids, supported, report_cap):
    reporting = record.get('provenance_snapshot')
    selection = record.get('selection_provenance_snapshot')
    _need(isinstance(reporting, dict) and isinstance(selection, dict),
          'explicit reporting and selection snapshots required')
    a, b = _reports(reporting, pids, supported), _reports(selection, pids, supported)
    _need(_science_reports(a) == _science_reports(b),
          'selection/reporting beliefs do not use the same acquired evidence')
    for reports in (a, b):
        _need(all(n <= report_cap for n in Counter(r['patch_id'] for r in reports).values()),
              'per-position projected report cap exceeded')
    return reporting, selection, a, b


def _catalog_support(catalog, pids, supported):
    if catalog is None:
        return None
    _need(isinstance(catalog, dict) and set(catalog.get('patches', {})) == pids,
          'public catalog must retain the complete patch scope')
    actions = catalog.get('actions')
    _need(isinstance(actions, list) and 1 <= len(actions) <= 402, 'public action catalog required')
    result = {}
    for action in actions:
        aid = _label(action.get('action_id'), 'catalog action id')
        _need(aid not in result and isinstance(action.get('support'), list), 'duplicate/incomplete catalog action')
        rows = action['support']
        ids = [r.get('patch_id') for r in rows]
        _need(len(ids) == len(set(ids)) and set(ids) <= supported, 'catalog support outside qualified scope')
        _need(all(.8 <= _number(r.get('quality'), 'catalog quality') <= 1 for r in rows),
              'catalog includes below-gate report opportunity')
        result[aid] = set(ids)
    return result


def _scored_point(reporting, selection, cells, areas, supported, targeted, prefix, elapsed):
    result = _point(reporting, cells, areas, supported, prefix, elapsed)
    # Scoring is cheap compared with inference, and checks a blocked selection
    # stream even when the reporting stream happened to remain ready.
    selected = _point(selection, cells, areas, supported, prefix, elapsed)
    result['selection_metrics'] = selected['metrics']
    positive = {p for p in areas if cells[p]['b']}
    seen = set(result['diagnostics']['reported_patch_ids'])
    info = set(result['diagnostics']['informative_patch_ids'])
    if targeted is None:
        funnel = None
    else:
        _need(seen <= targeted, 'report exists outside selected public qualified support')
        funnel = {
            'unsupported_true_b': sorted(positive-supported),
            'supported_never_targeted_true_b': sorted((positive & supported)-targeted),
            'targeted_without_report_true_b': sorted((positive & targeted)-seen),
            'reported_without_information_true_b': sorted((positive & seen)-info),
            'informative_true_b': sorted(positive & info),
        }
        pieces = [set(x) for x in funnel.values()]
        _need(set().union(*pieces) == positive and sum(map(len, pieces)) == len(positive),
              'true-damage evidence funnel is not a partition')
    result['diagnostics'].update(nominal_target_history_available=targeted is not None,
        nominally_targeted_patch_ids=None if targeted is None else sorted(targeted), true_b_funnel=funnel,
        nominal_target_is_not_obtained_evidence=True)
    result['metrics'].update(
        nominally_targeted_positions=None if targeted is None else len(targeted),
        true_b_nominally_targeted_positions=None if targeted is None else len(positive & targeted),
        supported_true_b_never_targeted_positions=None if funnel is None else len(funnel['supported_never_targeted_true_b']),
        true_b_targeted_without_report_positions=None if funnel is None else len(funnel['targeted_without_report_true_b']),
        true_b_reported_without_information_positions=None if funnel is None else len(funnel['reported_without_information_true_b']))
    return result


def _time_points(checkpoints, total, time_grid):
    clocks = [p['time_s'] for p in checkpoints]
    result = []
    for requested in time_grid:
        index = bisect_right(clocks, requested)-1
        source = checkpoints[index]
        next_time = clocks[index+1] if index+1 < len(clocks) else None
        result.append(dict(requested_time_s=requested, source_prefix=source['prefix'],
            source_time_s=source['time_s'], metrics=deepcopy(source['metrics']),
            selection_metrics=deepcopy(source['selection_metrics']),
            reached_requested_time=total >= requested,
            ended=time_s_at_or_after(requested, total),
            post_termination_extension=requested > total,
            action_in_progress=next_time is not None and source['time_s'] < requested < next_time,
            next_publication_time_s=next_time,
            new_evidence_imputed=False,
            interpretation='last completed evidence in the declared full-budget rollout; not a separately reoptimized shorter-budget run'))
    return result


def time_s_at_or_after(value, end):
    return value >= end


def score_episode(public, private, supported_patch_ids, *, expected_arm=None, catalog=None,
                  time_grid=TIME_GRID, request_cap=432, time_budget_s=600., report_cap=32):
    """Validate and score one complete dual-belief execution tape.

provenance_snapshot is the reporting stream; selection_provenance_snapshot is
the action-selection stream. A public catalog makes attempted-view coverage
identifiable even when acquisition fails before the engine emits quality rows.
Without it, the nominal-target funnel is explicitly unavailable, never zero.
"""
    _need(type(request_cap) is int and 1 <= request_cap <= 432, 'request cap outside software envelope')
    _need(type(report_cap) is int and 1 <= report_cap <= 32, 'report cap outside inference envelope')
    budget = _number(time_budget_s, 'simulation budget', True)
    _need(0 < budget <= 600, 'this evaluation version accepts up to 600 simulated seconds')
    grid = tuple(_number(t, 'time-grid value', True) for t in time_grid)
    _need(grid and tuple(sorted(set(grid))) == grid and all(0 < t <= budget for t in grid), 'invalid frozen time grid')
    _need(isinstance(public, dict) and isinstance(private, dict), 'episode objects required')
    meta = private.get('meta', {})
    arm = _arm(meta.get('arm_id'), meta)
    if expected_arm is not None:
        wanted = _arm(expected_arm.get('arm_id', arm['arm_id']), expected_arm)
        _need(arm == wanted, 'episode differs from expected arm')
    for key, value in arm.items():
        _need(public.get(key) == value, 'public/private arm identity differs: '+key)
    eid = _label(meta.get('episode_id'), 'episode id')
    _need(public.get('episode_id') == eid, 'public/private episode identity differs')
    world_index = meta.get('world_index')
    base_id = meta.get('base_scene_id')
    if base_id is None:
        _need(type(world_index) is int and world_index >= 0, 'private independent world id required')
        base_id = f'world_{world_index:04d}'
    _label(base_id, 'base scene id')
    _need(public.get('run_status') == 'PASS', 'failed/incomplete episode cannot be scored as completed')
    _need(_number(public.get('illumination'), 'illumination') == 1, 'reliable reference light required')
    start, actions, end = public.get('start'), public.get('actions'), public.get('end')
    _need(isinstance(start, dict) and isinstance(actions, list) and isinstance(end, dict), 'complete execution tape required')
    _need(start.get('episode_id') == end.get('episode_id') == eid, 'start/end identity differs')
    _need(len(actions) <= request_cap and end.get('actions') == len(actions), 'request envelope/tape count violated')
    _need(end.get('completion_claim') is None and end.get('full_task_complete') is False,
          'development trial cannot claim engineering completion')
    base = start.get('base_payload', {})
    rows = base.get('scope', {}).get('patches', [])
    _need(not base.get('reports') and len(rows) == 144 and len({r['id'] for r in rows}) == 144,
          'empty initial evidence and complete 144-position scope required')
    areas = {r['id']: _number(r['area_m2'], 'area', True) for r in rows}
    _need(all(v > 0 for v in areas.values()), 'positive areas required')
    pids, supported = set(areas), set(supported_patch_ids)
    _need(len(supported_patch_ids) == len(supported) == 132 and supported <= pids, '132-position support required')
    supports = _catalog_support(catalog, pids, supported)
    targeted = set() if supports is not None else None
    world = private.get('environment', {}).get('world', {})
    cells = world.get('cells')
    _need(isinstance(cells, dict) and set(cells) == pids, 'private truth and scope differ')
    _need(world.get('branch') in ('S', 'F') and world.get('source_degraded') is False, 'invalid core world')
    _need(all(type(c.get('b')) is bool and c.get('e') is True and c.get('m') is False for c in cells.values()),
          'declared core B/E/M conditions differ')
    r, s, reports, selection_reports = _snapshot_pair(start, pids, supported, report_cap)
    prior_signatures = (_prior_signature(r), _prior_signature(s))
    _need(not reports and not selection_reports, 'initial evidence is not empty')
    initial = _scored_point(r, s, cells, areas, supported, targeted, 0, 0.)
    checkpoints = [initial]
    previous, previous_selection = {}, {}
    elapsed = 0.; costs = dict.fromkeys(COST_KEYS, 0.)
    poses, failures = Counter(), Counter()
    details = []; first_info = first_cue = first_prefix = first_cue_prefix = None
    for prefix, action in enumerate(actions, 1):
        ex = action['execution']
        _need(ex.get('episode_id') == eid and ex.get('step_index') == prefix, 'executed request order/identity differs')
        stage = ex.get('cost_s')
        _need(isinstance(stage, dict) and set(stage) == set(COST_KEYS), 'complete paid stages required')
        amounts = {k: _number(stage[k], 'paid '+k, True) for k in COST_KEYS}
        delta = math.fsum(amounts.values())
        current = _number(ex['cumulative_s'], 'cumulative cost', True)
        _same(delta, _number(ex['elapsed_s'], 'request cost', True), 'request stage sum differs')
        _same(current, elapsed+delta, 'cumulative cost differs')
        _need(current <= budget+TOLERANCE, 'simulation budget exceeded')
        for k in COST_KEYS: costs[k] += amounts[k]
        aid = _label(ex.get('action_id'), 'executed action id')
        if supports is not None:
            _need(aid in supports, 'executed action absent from frozen public catalog')
            targeted.update(supports[aid])
        pose = ex.get('nominal_camera_pose', {})
        _need(set(pose) >= {'position_m', 'forward'}, 'nominal camera geometry required')
        normalized = {}
        for k in ('position_m', 'forward'):
            _need(isinstance(pose[k], (tuple, list)) and len(pose[k]) == 3, '3D nominal pose required')
            normalized[k] = [0. if _number(v, 'pose coordinate') == 0 else _number(v, 'pose coordinate') for v in pose[k]]
        poses[_hash(normalized)] += 1
        _need(poses[_hash(normalized)] <= 3, 'camera geometry request cap exceeded')
        r, s, reports, selection_reports = _snapshot_pair(action, pids, supported, report_cap)
        _need((_prior_signature(r), _prior_signature(s)) == prior_signatures, 'assumed prior changed within a stream')
        report_map = {x['id']: _hash(x) for x in reports}
        selection_map = {x['id']: _hash(x) for x in selection_reports}
        _need(all(report_map.get(k) == v for k, v in previous.items()), 'reporting evidence removed or rewritten')
        _need(all(selection_map.get(k) == v for k, v in previous_selection.items()), 'selection evidence removed or rewritten')
        new = [x for x in reports if x['id'] not in previous]
        _need(type(ex.get('acquisition_success')) is bool and type(ex.get('processing_completed')) is bool,
              'explicit execution flags required')
        _need(not new or (ex['acquisition_success'] and ex['processing_completed']),
              'new reports require successful acquisition and completed processing')
        if supports is not None:
            _need(all(x['patch_id'] in supports[aid] for x in new), 'new report outside executed qualified support')
        if first_info is None and any(cells[x['patch_id']]['b'] and _informative(x) for x in new):
            first_info, first_prefix = current, prefix
        if first_cue is None and any(cells[x['patch_id']]['b'] and x['outcome'] == 'buckling_cue' for x in new):
            first_cue, first_cue_prefix = current, prefix
        point = _scored_point(r, s, cells, areas, supported, targeted, prefix, current)
        point['action_id'] = aid; checkpoints.append(point)
        reason = ex.get('failure_reason')
        if reason is not None: failures[str(reason)] += 1
        details.append(dict(prefix=prefix, action_id=aid, time_s=current, paid_s=delta,
            acquisition_success=ex['acquisition_success'], processing_completed=ex['processing_completed'],
            failure_reason=reason, new_reports=len(new), new_informative_reports=sum(_informative(x) for x in new)))
        previous, previous_selection, elapsed = report_map, selection_map, current
    total = _number(end['simulated_s'], 'terminal cost', True)
    _same(total, elapsed, 'end charged unrecorded cost')
    _same(total, math.fsum(costs.values()), 'stage sum differs from end cost')
    r, s, reports, selection_reports = _snapshot_pair(end, pids, supported, report_cap)
    _need((_prior_signature(r), _prior_signature(s)) == prior_signatures, 'end changed assumed prior')
    _need({x['id']: _hash(x) for x in reports} == previous and
          {x['id']: _hash(x) for x in selection_reports} == previous_selection, 'end adds/removes unexecuted evidence')
    terminal = _scored_point(r, s, cells, areas, supported, targeted, len(actions), total)
    for field in ('metrics', 'selection_metrics'):
        for key, value in terminal[field].items():
            old = checkpoints[-1][field][key]
            _need((value is None) == (old is None), 'end changed availability without evidence')
            if value is not None: _same(value, old, 'end changed belief without evidence')
    positives = {p for p in pids if cells[p]['b']}
    truth = dict(full_positions=144, supported_positions=132, unsupported_positions=12,
        true_b_positions=len(positives), supported_true_b_positions=len(positives & supported),
        true_b_area_m2=math.fsum(areas[p] for p in positives), false_b_area_m2=math.fsum(areas[p] for p in pids-positives),
        any_event=bool(positives), branch=world['branch'], source_degraded=False)
    static = dict(cells={p:{k:cells[p][k] for k in ('b','e','m')} for p in sorted(pids)},
        source_degraded=False, branch=world['branch'], intensity=world.get('lambda'))
    requested = []
    for prefix in REQUEST_PREFIXES:
        point = checkpoints[prefix] if prefix < len(checkpoints) else None
        requested.append(dict(requested_prefix=prefix, attained=point is not None,
            actual_prefix=None if point is None else point['prefix'], time_s=None if point is None else point['time_s'],
            metrics=None if point is None else deepcopy(point['metrics']),
            reason=None if point is not None else 'episode_ended_before_requested_prefix'))
    deltas = {k:None if v is None or initial['metrics'][k] is None else v-initial['metrics'][k]
              for k,v in terminal['metrics'].items()}
    return dict(schema_version=VERSION, role='private_evaluation_only', status='PASS', episode_id=eid,
        base_scene_id=base_id, world_index=world_index, **arm, illumination='1',
        scope_sha256=_hash({x['id']:str(x['area_m2']) for x in rows}), static_world_sha256=_hash(static),
        supported_scope_sha256=_hash(sorted(supported)), truth_support=truth,
        request_cap=request_cap, report_cap=report_cap, time_budget_s=budget, time_grid_s=list(grid),
        checkpoints=checkpoints, requested_prefixes=requested, time_points=_time_points(checkpoints,total,grid),
        initial=deepcopy(initial), terminal=terminal, terminal_minus_initial=deltas,
        action_count=len(actions), total_cost_s=total, remaining_budget_s=max(0.,budget-total),
        cost_by_stage_s=costs, action_diagnostics=details, action_failure_counts=dict(sorted(failures.items())),
        acquisition_failures=sum(x['failure_reason']=='acquisition_failure' for x in details),
        unsuccessful_acquisition_requests=sum(not x['acquisition_success'] for x in details),
        termination=end.get('driver_end_reason') or end.get('end_reason'),
        first_true_b_informative=dict(applicable=bool(positives),event_observed=first_info is not None,
            time_s=first_info,prefix=first_prefix,censor_time_s=total,
            no_event_reason=None if first_info is not None else 'no_true_damage_in_world' if not positives else 'not_obtained_before_episode_end'),
        first_true_b_cue_time_s=first_cue, evidence_funnel=terminal['diagnostics']['true_b_funnel'],
        first_true_b_cue=dict(applicable=bool(positives),event_observed=first_cue is not None,
            time_s=first_cue,prefix=first_cue_prefix,censor_time_s=total,
            no_event_reason=None if first_cue is not None else 'no_true_damage_in_world' if not positives else 'not_obtained_before_episode_end'),
        reporting_prior_sha256=prior_signatures[0], selection_prior_sha256=prior_signatures[1],
        same_acquired_evidence_in_both_streams=True, engineering_completion_assessed=False,
        end_is_new_observation=False, policy_utility_used_for_scoring=False)


def compact_score(score):
    result = deepcopy({k:v for k,v in score.items() if k not in ('checkpoints','initial','terminal','action_diagnostics')})
    fields = ('prefix','time_s','metrics','selection_metrics','status','current')
    for name in ('initial','terminal'): result[name] = {k:deepcopy(score[name][k]) for k in fields}
    result['checkpoints'] = [{k:deepcopy(p[k]) for k in fields} for p in score['checkpoints']]
    return result


def _values(score,phase):
    return score['terminal_minus_initial'] if phase=='change' else score[phase]['metrics']


def _area_pooled_difference(left,right,phase,area_key,metric,seed,replicates):
    """Ratio-estimator CI: resample independent worlds, retaining paired arms."""
    masses=[];areas=[]
    for a,b in zip(left,right):
        area=a['truth_support'][area_key]
        _same(area,b['truth_support'][area_key],'paired conditional areas differ')
        av,bv=_values(a,phase)[metric],_values(b,phase)[metric]
        _need(area==0 or (av is not None and bv is not None),'positive area with undefined conditional error')
        areas.append(area);masses.append(0. if area==0 else area*(av-bv))
    denominator=math.fsum(areas)
    estimate=_fraction(math.fsum(masses),denominator)
    samples=[];undefined=0
    if denominator>0:
        rng=random.Random(seed)
        for _ in range(replicates):
            indices=[rng.randrange(len(areas)) for _ in areas]
            area=math.fsum(areas[i] for i in indices)
            if area==0:undefined+=1
            else:samples.append(math.fsum(masses[i] for i in indices)/area)
    else:undefined=replicates
    interval=None
    if len(samples)>=2:
        samples.sort()
        def quantile(p):
            pos=(len(samples)-1)*p;lo,hi=math.floor(pos),math.ceil(pos)
            return samples[lo]+(samples[hi]-samples[lo])*(pos-lo)
        interval=[quantile(.025),quantile(.975)]
    return dict(mean=estimate,total_area_m2=denominator,worlds=len(areas),
        worlds_with_area=sum(a>0 for a in areas),ci95_world_bootstrap=interval,
        defined_resamples=len(samples),undefined_resamples=undefined,
        estimand='pooled conditional error-area difference divided by pooled conditional area',
        sampling_unit='all independent worlds with paired arms; zero-area resamples remain explicitly undefined')


def summarize(score_records, *, expected_arms, expected_worlds, expected_base_ids=None,
              comparisons=None, bootstrap_replicates=2000, bootstrap_seed=20261103):
    """Strict world x declared-arm summary; never infer missing cells away.

comparisons is an optional frozen list of {'left':arm_id,'right':arm_id,...}.
When omitted, all unordered pairs in the explicit arm registry are reported.
"""
    _need(isinstance(expected_arms,dict) and expected_arms, 'explicit nonempty expected arm registry required')
    arms={aid:_arm(aid,record) for aid,record in expected_arms.items()}
    _need(type(expected_worlds) is int and expected_worlds>0, 'positive independent world count required')
    _need(type(bootstrap_replicates) is int and 1<=bootstrap_replicates<=2000, 'bounded bootstrap repetitions required')
    _need(type(bootstrap_seed) is int, 'fixed bootstrap seed required')
    lookup={};ids=set()
    for s in score_records:
        _need(s.get('schema_version')==VERSION and s.get('status')=='PASS','failed or foreign score in summary')
        aid=s.get('arm_id');_need(aid in arms and _arm(aid,s)==arms[aid],'score differs from declared arm')
        key=(s['base_scene_id'],aid)
        _need(key not in lookup and s['episode_id'] not in ids,'duplicate world/arm/episode')
        lookup[key]=s;ids.add(s['episode_id'])
    worlds=sorted(set(expected_base_ids) if expected_base_ids is not None else {w for w,_ in lookup})
    _need(len(worlds)==expected_worlds and (expected_base_ids is None or len(expected_base_ids)==len(worlds)),
          'frozen world identities incomplete or duplicated')
    _need(set(lookup)=={(w,a) for w in worlds for a in arms},'missing, unexpected or unpaired episodes')
    for name in ('scope_sha256','supported_scope_sha256','time_budget_s','request_cap','report_cap'):
        _need(len({s[name] for s in lookup.values()})==1,'different declared scope/budget: '+name)
    _need(len({_hash(s['time_grid_s']) for s in lookup.values()})==1,'different time grids')
    truth={}
    for w in worlds:
        rows=[lookup[w,a] for a in arms]
        _need(len({s['static_world_sha256'] for s in rows})==1,'paired arms have different private worlds')
        _need(len({_hash(s['truth_support']) for s in rows})==1,'paired truth supports differ')
        truth[w]=rows[0]['truth_support']
    metric_names=tuple(next(iter(lookup.values()))['terminal']['metrics'])
    agg=lambda values,boot=False:_aggregate(values,seed=bootstrap_seed,replicates=bootstrap_replicates,bootstrap=boot)
    groups=[]
    for aid,arm in arms.items():
        rows=[lookup[w,aid] for w in worlds]
        item=dict(**arm,independent_worlds=expected_worlds,
            metrics={phase:{m:agg([_values(s,phase)[m] for s in rows]) for m in metric_names}
                     for phase in ('initial','terminal','change')},
            selection_terminal_metrics={m:agg([s['terminal']['selection_metrics'][m] for s in rows])
                for m in rows[0]['terminal']['selection_metrics']},
            total_cost_s=agg([s['total_cost_s'] for s in rows],True),
            remaining_budget_s=agg([s['remaining_budget_s'] for s in rows]),
            action_count=agg([s['action_count'] for s in rows],True),
            acquisition_failures=sum(s['acquisition_failures'] for s in rows),
            unsuccessful_acquisition_requests=sum(s['unsuccessful_acquisition_requests'] for s in rows),
            termination_counts=dict(sorted(Counter(s['termination'] for s in rows).items())))
        pooled={}
        for label,key,metric in (('truth_positive','true_b_area_m2','truth_positive.area_brier'),
                                 ('truth_negative','false_b_area_m2','truth_negative.area_brier')):
            denominator=math.fsum(s['truth_support'][key] for s in rows)
            pooled[label]=dict(area_m2=denominator,worlds_with_area=sum(s['truth_support'][key]>0 for s in rows),
                area_pooled_brier={phase:_fraction(math.fsum(s['truth_support'][key]*(_values(s,phase)[metric] or 0.)
                    for s in rows),denominator) for phase in ('initial','terminal','change')})
        item['conditional_area_pooling']=pooled
        applicable=[s for s in rows if s['first_true_b_informative']['applicable']]
        events=[s for s in applicable if s['first_true_b_informative']['event_observed']]
        item['first_true_b_informative']=dict(applicable_worlds=len(applicable),event_worlds=len(events),
            censored_worlds=len(applicable)-len(events),no_damage_worlds=len(rows)-len(applicable),
            event_fraction=_fraction(len(events),len(applicable)),
            conditional_event_cost_mean_s=math.fsum(s['first_true_b_informative']['time_s'] for s in events)/len(events) if events else None,
            interpretation='cost mean conditions on a detected event; report censoring alongside it',
            world_records=[dict(base_scene_id=s['base_scene_id'],**s['first_true_b_informative']) for s in rows])
        cue_events=[s for s in applicable if s['first_true_b_cue']['event_observed']]
        item['first_true_b_cue']=dict(applicable_worlds=len(applicable),event_worlds=len(cue_events),
            censored_worlds=len(applicable)-len(cue_events),no_damage_worlds=len(rows)-len(applicable),
            event_fraction=_fraction(len(cue_events),len(applicable)),
            conditional_event_cost_mean_s=math.fsum(s['first_true_b_cue']['time_s'] for s in cue_events)/len(cue_events) if cue_events else None,
            interpretation='cue in a true-damage position is not a calibrated engineering confirmation',
            world_records=[dict(base_scene_id=s['base_scene_id'],**s['first_true_b_cue']) for s in rows])
        item['funnel_counts']=(None if any(s['evidence_funnel'] is None for s in rows) else
            {name:sum(len(s['evidence_funnel'][name]) for s in rows) for name in rows[0]['evidence_funnel']})
        item['time_points']=[]
        for index,t in enumerate(rows[0]['time_grid_s']):
            points=[s['time_points'][index] for s in rows]
            item['time_points'].append(dict(requested_time_s=t,
                reached_worlds=sum(p['reached_requested_time'] for p in points),
                ended_earlier_worlds=sum(p['post_termination_extension'] for p in points),
                in_progress_worlds=sum(p['action_in_progress'] for p in points),
                source_time_s=agg([p['source_time_s'] for p in points]),
                metrics={m:agg([p['metrics'][m] for p in points]) for m in metric_names},
                new_evidence_imputed=False))
        item['request_prefixes']=[]
        for p in REQUEST_PREFIXES:
            points=[next(x for x in s['requested_prefixes'] if x['requested_prefix']==p) for s in rows]
            complete=all(x['attained'] for x in points)
            item['request_prefixes'].append(dict(requested_prefix=p,attained_worlds=sum(x['attained'] for x in points),
                metrics={m:agg([x['metrics'][m] for x in points]) for m in metric_names} if complete else None,
                incomplete_prefix_aggregate_suppressed=not complete))
        groups.append(item)
    pairs=([dict(left=a,right=b) for a,b in combinations(arms,2)] if comparisons is None else comparisons)
    _need(isinstance(pairs,list),'frozen comparison list required')
    seen_pairs=set();paired=[]
    for pair in pairs:
        _need(isinstance(pair,dict) and pair.get('left') in arms and pair.get('right') in arms,'unknown comparison arm')
        left,right=pair['left'],pair['right']
        _need(left!=right and (left,right) not in seen_pairs,'self or duplicate comparison')
        seen_pairs.add((left,right));values={};details={w:{} for w in worlds}
        for phase in ('terminal','change'):
            for metric in PAIRED_METRICS:
                key=phase+'.'+metric;diffs=[]
                for w in worlds:
                    a,b=_values(lookup[w,left],phase)[metric],_values(lookup[w,right],phase)[metric]
                    value=a-b if a is not None and b is not None else None
                    diffs.append(value);details[w][key]=value
                values[key]=agg(diffs,True)
        for metric in ('total_cost_s','action_count'):
            values[metric]=agg([lookup[w,left][metric]-lookup[w,right][metric] for w in worlds],True)
            for w in worlds:details[w][metric]=lookup[w,left][metric]-lookup[w,right][metric]
        pooled={}
        for label,area_key,metric in (('truth_positive','true_b_area_m2','truth_positive.area_brier'),
                                      ('truth_negative','false_b_area_m2','truth_negative.area_brier')):
            pooled[label]={phase:_area_pooled_difference([lookup[w,left] for w in worlds],
                [lookup[w,right] for w in worlds],phase,area_key,metric,bootstrap_seed,bootstrap_replicates)
                for phase in ('terminal','change')}
        paired.append(dict(left=left,right=right,label=pair.get('label'),direction='left minus right',
            metrics=values,per_world_differences=details,conditional_area_pooled=pooled,
            metric_basis='metrics use equal-world means; conditional_area_pooled is a separate area-weighted estimand'))
    strata=[]
    for name,selected in (
        ('structural_branch',[w for w in worlds if truth[w]['branch']=='S']),
        ('fallback_branch',[w for w in worlds if truth[w]['branch']=='F']),
        ('true_event',[w for w in worlds if truth[w]['any_event']]),
        ('no_event',[w for w in worlds if not truth[w]['any_event']])):
        for aid in arms:
            strata.append(dict(stratum=name,arm_id=aid,independent_worlds=len(selected),
                metrics={m:agg([lookup[w,aid]['terminal']['metrics'][m] for w in selected]) for m in PAIRED_METRICS}))
    return dict(schema_version=VERSION+'.summary',status='PASS',episodes=len(lookup),independent_worlds=expected_worlds,
        world_ids=worlds,expected_arms=arms,world_truth_support=truth,groups=groups,paired_comparisons=paired,strata=strata,
        bootstrap=dict(replicates=bootstrap_replicates,seed=bootstrap_seed,sampling_unit='independent world; paired arms stay together'),
        time_curve_interpretation='completed-evidence prefixes of the declared full-budget rollout, not shorter-budget reoptimization',
        no_failed_or_missing_world_omitted=True,reporting_belief_is_primary=True,engineering_completion_assessed=False,
        sample_role='finite development comparison, not a final test or calibrated engineering completion claim')
