"""Versioned continuous-inventory evaluation, with frozen other-track helpers.

The episode physical-tape driver is copied from h5_mixed_evaluation v1 so its
observer hook is local to this module. No legacy module global is patched.
Severe and bearing observations use the original observer validator; snapshots,
matching, measurement denominators, costs and physical paths use its pure
helpers. Continuous inventory alone removes the unrelated sampled-point gate.
No geometry simulator, world generator or selector is imported here.
"""
from __future__ import annotations
from collections import Counter
import math

from forensics.evaluation.h5_mixed_evaluation import (
    EvaluationConfig, EvaluationError, COST_KEYS, TOL, score_snapshot,
    _need, _number, _same, _canonical_hash, _registry, _map, _pose_key,
    _path, _clock, _source_event, _observation_sources,
    _observation_contract as _legacy_observation_contract,
)

VERSION='h5.continuous_inventory_evaluation.v2'
CONTINUOUS_QUALIFICATION='continuous_instance_centre'
_PRIVATE_PUBLIC_KEYS=frozenset(('truth_id','truth_ids','eligible_truth_ids','ground_truth',
    'true_count','true_number','global_world_seed','component_seed','world_seed','seed',
    'fixed_bias','private_bias','is_false_positive','instance_draws','detection_bindings'))


def _no_private_fields(value):
    if isinstance(value,dict):
        _need(not(set(value)&_PRIVATE_PUBLIC_KEYS),'continuous observation contains a private evaluator field')
        for item in value.values():_no_private_fields(item)
    elif isinstance(value,list):
        for item in value:_no_private_fields(item)


def _unit_interval(value,label):
    result=_number(value,label,minimum=0.)
    _need(result<=1.,label+': exceeds one')
    return result


def _uniform(value,label):
    result=_unit_interval(value,label)
    _need(result<1.,label+': uniform must be below one')
    return result


def _actual_instance_eligibility(obs,audit,entry,private):
    """Check all actual private instance decisions without using truth in policy.

    This recomputes gate and random-draw decisions from the retained private
    geometry record. It is not a second ray-casting implementation.
    """
    cfg=private.get('mixed_world',{}).get('config',{})
    threshold=_unit_interval(entry['quality_min_inclusive'],'continuous task quality threshold')
    _same(cfg.get('inventory_quality_min'),threshold,'observer/task inventory threshold')
    detection_probability=_unit_interval(cfg.get('detection_probability'),'conditional detection probability')
    classification_probability=_unit_interval(cfg.get('classification_correct_probability'),'conditional classification probability')
    false_probability=_unit_interval(cfg.get('false_instance_probability_per_capture'),'false-instance probability')
    raw_truth=private.get('inventory',{}).get(entry['component_id'],{}).get('instances')
    _need(isinstance(raw_truth,list),'full continuous inventory truth required')
    truth={row.get('truth_id'):row for row in raw_truth}
    _need(len(truth)==len(raw_truth) and all(isinstance(k,str) and k for k in truth),'private instance identities differ')
    for row in raw_truth:
        _need(row.get('component_id')==entry['component_id'] and row.get('surface_id')==entry['surface_id'],
              'private instance outside current continuous task')
    draws=audit.get('instance_draws')
    _need(isinstance(draws,list),'complete actual continuous instance decisions required')
    by_truth={row.get('truth_id'):row for row in draws}
    _need(len(by_truth)==len(draws) and set(by_truth)==set(truth),'actual observer omitted or invented private instances')
    qualified=set();detected=set()
    for identity,draw in by_truth.items():
        status=draw.get('geometric_status');q=draw.get('quality')
        _need(status in ('observed','out_of_view','occluded'),'unknown actual continuous geometric status')
        if status=='observed':_unit_interval(q,'actual continuous instance quality')
        else:_need(q is None,'unseen private point invented a quality value')
        expected=status=='observed' and q>=threshold
        _need(type(draw.get('qualified')) is bool and draw['qualified'] is expected,
              'continuous eligibility differs from its actual point status/quality')
        _need(type(draw.get('detected')) is bool,'explicit actual detection decision required')
        if expected:
            qualified.add(identity)
            u=_uniform(draw.get('detection_uniform'),'actual detection uniform')
            _need(draw['detected'] is (u<detection_probability),'actual detection decision differs from frozen conditional probability')
        else:_need(draw['detected'] is False,'unqualified continuous instance produced a detection')
        if draw['detected']:
            detected.add(identity)
            u=_uniform(draw.get('classification_uniform'),'actual classification uniform')
            _need(type(draw.get('classification_correct')) is bool and
                  draw['classification_correct'] is (u<classification_probability),'actual classification decision differs')
    eligible=audit.get('eligible_truth_ids')
    _need(isinstance(eligible,list) and len(eligible)==len(set(eligible)) and set(eligible)==qualified,
          'retained actual continuous eligible set differs')
    bindings=audit.get('detection_bindings')
    _need(isinstance(bindings,list),'actual detection-source bindings required')
    by_detection={row.get('detection_id'):row for row in bindings}
    detection_ids=[d.get('id') for d in obs['detections']]
    _need(len(by_detection)==len(bindings) and len(detection_ids)==len(set(detection_ids)) and
          set(by_detection)==set(detection_ids),'continuous local detection/source binding differs')
    detected_sources=[];false_count=0
    for detection in obs['detections']:
        binding=by_detection[detection['id']]
        _need(type(binding.get('is_false_positive')) is bool,'actual false-instance status required')
        _need(binding.get('reported_category')==detection.get('category') and
              binding.get('reported_uv_m')==detection.get('uv_m'),'published detection differs from retained observer estimate')
        identity=binding.get('truth_id')
        if binding['is_false_positive']:
            false_count+=1
            _need(identity is None and binding.get('attribute_truth_applies') is False,'false observation claims a real private identity')
            qualified_sample_uv=[entry['patches'][pid]['uv_m'] for pid in audit['qualified_patch_ids']]
            _need(binding.get('true_uv_m') in qualified_sample_uv,
                  'false-instance origin is not an actually qualified public sampling centre')
        else:
            _need(identity in detected,'actual detection lacks a qualified detected private source')
            detected_sources.append(identity)
            target=truth[identity];correct=by_truth[identity]['classification_correct']
            _need(binding.get('true_uv_m')==target.get('uv_m'),'actual detection changed its private source location')
            _need((detection['category']==target['category']) is correct and
                  binding.get('attribute_truth_applies') is correct,'reported category/source applicability differs')
    _need(len(detected_sources)==len(set(detected_sources)) and set(detected_sources)==detected,
          'actual detected private source dropped or duplicated')
    _need(type(audit.get('false_instance_generated')) is bool and false_count==int(audit['false_instance_generated']),
          'actual per-capture false-instance count differs')
    false_u=_uniform(audit.get('false_instance_uniform'),'actual false-instance uniform')
    expected_false=bool(audit['qualified_patch_ids']) and false_u<false_probability
    _need(audit['false_instance_generated'] is expected_false,
          'false-instance decision differs from its public-sample prerequisite and probability')


def _observation_contract(obs,execution,acquisition,action,entry,private_audits,private,
                          all_obs_ids,all_captures,all_processing):
    basis=entry.get('qualification_basis')
    if entry['task_kind']!='inventory' or basis is None or basis=='registered_sample_and_instance_centre':
        return _legacy_observation_contract(obs,execution,acquisition,action,entry,private_audits,private,
                                            all_obs_ids,all_captures,all_processing)
    _need(basis==CONTINUOUS_QUALIFICATION,'unsupported inventory qualification basis')
    _no_private_fields(obs)
    _need(obs.get('id') not in all_obs_ids and isinstance(obs.get('id'),str),'duplicate observation identity')
    capture=obs.get('capture_root');processing=obs.get('processing_id')
    _need(capture==acquisition['id'] and capture not in all_captures,'one capture cannot create multiple observations')
    _need(isinstance(processing,str) and processing and processing not in all_processing,'processing identity reused')
    _need(obs.get('execution_id')==execution['id'] and obs.get('processing_profile')==execution.get('processing_profile'),
          'continuous observation is not bound to actual processing')
    _need(capture==execution['id']+':capture' and processing==capture+':processing' and
          obs['id']==processing+':observation','typed observation lineage identifiers differ')
    _observation_sources(entry,[obs])
    _need(obs.get('coverage')==execution.get('frozen_coverage'),'continuous observation changed actual coverage')
    _need(isinstance(obs['detections'],list) and isinstance(obs['measurements'],dict) and isinstance(obs['reports'],list),
          'continuous observation containers required')
    _need(not obs['measurements'] and not obs['reports'],'continuous inventory fabricated other-track evidence')
    support=set(action['qualified_patch_ids']);ids=set(entry['patches']);observed=set();seen=set()
    for row in obs['coverage']:
        pid=row['patch_id'];q=row['quality'];status=row['status']
        _need(pid in ids and pid not in seen,'duplicate or out-of-scope sample');seen.add(pid)
        _need(status in ('observed','no_information','not_observed'),'unknown sample coverage status')
        if q is not None:_unit_interval(q,'actual sample quality')
        if status=='observed':
            _need(pid in support and q is not None and q+TOL>=entry['quality_min_inclusive'],
                  'actual sample coverage exceeds declared support')
            observed.add(pid)
    key=(entry['task_id'],capture)
    _need(key in private_audits,'continuous observation has no actual observer audit')
    audit=private_audits[key]
    _need(audit['action_id']==action['action_id'] and audit['slot_index']==execution['step_index'] and
          audit['component_id']==entry['component_id'] and audit['task_kind']=='inventory' and audit['source_id']==obs['source_id'],
          'continuous observer identity changed')
    body={k:obs[k] for k in ('status','coverage','detections','measurements')}
    _need(audit['public_body_sha256']==_canonical_hash(body),'continuous published body differs from actual observer output')
    _need(set(audit['qualified_patch_ids'])==observed,'actual sample mask differs from public coverage')
    _actual_instance_eligibility(obs,audit,entry,private)
    all_obs_ids.add(obs['id']);all_captures[capture]=entry['task_id'];all_processing.add(processing)


# score_episode below is a local driver copy. Its observable change is the
# locally resolved _observation_contract above and the top-level schema version.

def score_episode(public, private, task=None, *, config=None):
    """Validate one actual shared execution tape, then score its three tracks."""
    _need(isinstance(public, dict) and isinstance(private, dict), 'public episode and private evaluator truth required')
    _need(public.get('run_status') == 'PASS', 'completed technical run status required for episode scores')
    start, actions, end = public.get('start'), public.get('actions'), public.get('end')
    _need(isinstance(start, dict) and isinstance(actions, list) and isinstance(end, dict), 'complete public episode tape required')
    task = start.get('task') if task is None else task
    _need(start.get('task') == task and public.get('task', task) == task,
          'evaluation task differs from the actual initial public contract')
    if 'task_sha256' in task:
        _need(task['task_sha256'] == _canonical_hash({k: v for k, v in task.items() if k != 'task_sha256'}),
              'complete task contract hash differs')
    registry = _registry(task); candidates = _map(task['actions'], 'action_id', 'public actions')
    _need(type(task.get('max_actions')) is int and task['max_actions'] > 0
          and _number(task.get('time_budget_s'), 'time budget') > 0., 'explicit mixed task budget required')
    params = task['execution_parameters']
    speed = _number(params['speed_m_s'], 'speed'); multiplier = _number(params['time_multiplier'], 'time multiplier')
    _need(speed > 0. and multiplier > 0., 'positive movement conversion required')
    movement_rate = multiplier/speed
    profile = _canonical_hash(dict(task_registry=registry, observation_contract=task['observation_contract'],
                                   severe_observation_contract=task['severe_observation_contract'],
                                   source_id='visual_0', kind='typed_current_capture_only'))
    _need(private.get('mixed_world', {}).get('config') == task['observation_contract'],
          'private observer configuration differs from the declared public contract')
    graph = task['nominal_graph']; nodes = {n['id']: n['position_m'] for n in graph['nodes']}
    edges = {}
    _need(len(nodes) == len(graph['nodes']) and graph['one_start'] is True, 'one complete registered graph required')
    for edge in graph['edges']:
        a, b = edge['start'], edge['end']
        _need(a in nodes and b in nodes, 'graph edge endpoint missing')
        distance = _number(edge['length_m'], 'edge distance', minimum=0.)
        _same(distance, math.dist(nodes[a], nodes[b]), 'straight graph edge distance')
        if (a, b) in edges: _same(edges[a, b], distance, 'parallel physical graph edges')
        edges[a, b] = distance
    initial = start['snapshot']; previous = initial
    eid = public.get('episode_id', start.get('episode_id'))
    _need(isinstance(eid, str) and initial.get('episode_id') == end['snapshot'].get('episode_id') == eid,
          'global episode identity differs')
    _need(initial['agent']['node_id'] in nodes
          and initial['agent']['actual_position_m'] == nodes[initial['agent']['node_id']], 'initial physical pose outside registered graph')
    observations = {tid: [] for tid in registry}; reports = {e['component_id']: [] for e in registry.values() if e['task_kind'] == 'severe'}
    targets = {tid: set() for tid in registry}; poses = Counter(); task_poses = Counter()
    seen_executions = set(); seen_observations = set(); seen_captures = {}; seen_processing = set(); raw_report_ids = set()
    observation_order = []
    captured_observations = {}; message_hashes = {}
    external = public.get('external_events', [])
    _need(isinstance(external, list), 'external source events must be explicit records')
    previous_prefix = -1
    for i, event in enumerate(external, 1):
        _need(isinstance(event, dict) and type(event.get('event_index')) is int and event['event_index'] == i,
              'external event identities must form a unique chronological sequence')
        prefix = event.get('after_step')
        _need(type(prefix) is int and previous_prefix <= prefix <= len(actions), 'external event is outside the actual action prefix')
        _need(prefix >= 0, 'external event prefix cannot be negative'); previous_prefix = prefix
    private_audits = {}
    for audit in private.get('observation_audits', []):
        key = (audit['task_id'], audit['capture_root'])
        _need(key not in private_audits, 'duplicate private capture/task audit')
        private_audits[key] = audit
    elapsed = 0.; totals = dict.fromkeys(COST_KEYS, 0.); producer = None; failures = Counter()
    _clock(initial, task, 0, 0., poses, task_poses)
    initial_score = score_snapshot(initial, private, task, observations_by_task=observations,
        reports_by_component=reports, nominal_targets_by_task=targets, config=config)
    checkpoints = [initial_score]; details = []; last_task = None; switches = 0; switch_movement = 0.
    latest_score = initial_score; event_cursor = 0; source_events = []; source_event_checkpoints = []

    def apply_external(prefix, state):
        nonlocal event_cursor, latest_score
        while event_cursor < len(external) and external[event_cursor]['after_step'] == prefix:
            state, event_result = _source_event(external[event_cursor], state, registry, captured_observations, message_hashes)
            _clock(state, task, prefix, elapsed, poses, task_poses, last_task, observation_order)
            latest_score = score_snapshot(state, private, task, observations_by_task=observations,
                reports_by_component=reports, nominal_targets_by_task=targets, config=config)
            source_events.append(event_result)
            source_event_checkpoints.append(dict(event_index=external[event_cursor]['event_index'],
                after_step=prefix, added_cost_s=0., score=latest_score))
            event_cursor += 1
        return state

    previous = apply_external(0, previous)
    for index, step in enumerate(actions, 1):
        ex = step.get('execution', {}); aid = ex.get('action_id')
        _need(aid in candidates and ex.get('id') not in seen_executions and isinstance(ex.get('id'), str),
              'unregistered or duplicate physical execution')
        seen_executions.add(ex['id']); action = candidates[aid]; tid = action['task_id']; entry = registry[tid]
        _need(ex.get('episode_id') == eid and ex.get('step_index') == index and ex.get('task_id') == tid
              and ex.get('task_kind') == entry['task_kind'] and ex.get('component_id') == entry['component_id'],
              'global execution sequence/task identity differs')
        _need(ex.get('processing_profile') == profile, 'execution processor differs from the frozen public task')
        _need(index <= task['max_actions'], 'request envelope exceeded')
        pose = _pose_key(action); task_pose = tid+'|'+pose
        _need(action.get('pose_group_id') == pose, 'declared action pose identity differs')
        poses[pose] += 1; task_poses[task_pose] += 1
        _need(task_poses[task_pose] <= task['request_caps']['per_task_camera_pose'], 'per-task physical pose cap exceeded')
        costs = ex.get('cost_s'); phases = action['phase_costs']
        _need(isinstance(costs, dict) and set(costs) == set(COST_KEYS)
              and set(phases) == set(COST_KEYS)-{'movement'}, 'physical phase cost fields differ')
        for name in COST_KEYS:
            amount = _number(costs[name], 'actual paid '+name, minimum=0.); totals[name] += amount
            if name != 'movement':
                _need(amount <= _number(phases[name], 'declared phase cost', minimum=0.)+TOL, 'phase charged above declared cost')
                _need(amount == 0. or abs(amount-phases[name]) <= TOL, 'discrete phase payment must be zero or fully paid')
        delta = math.fsum(costs.values()); elapsed += delta
        _same(ex.get('elapsed_s'), delta, 'actual action phases'); _same(ex.get('cumulative_s'), elapsed, 'shared cumulative time')
        _need(elapsed <= task['time_budget_s']+TOL, 'global task budget exceeded')
        _path(ex, previous['agent'], nodes, edges)
        _same(costs['movement'], ex['travelled_distance_m']*movement_rate, 'distance-based movement charge')
        if costs['movement'] or ex['traversed_nodes']:
            _same(costs['request_checks'], phases['request_checks'], 'request checks paid before movement')
        _need(ex.get('nominal_camera_pose', {}).get('position_m') == action['camera_position_m']
              and ex.get('nominal_camera_pose', {}).get('forward') == action['forward'], 'executed camera pose differs from chosen view')
        if costs['preparation'] or costs['acquisition'] or costs['processing']:
            _need(ex['actual_node'] == action['node_id'], 'capture phases started before the destination was reached')
            _same(costs['request_checks'], phases['request_checks'], 'request checks paid before capture phases')
        if costs['acquisition'] or costs['processing']:
            _same(costs['preparation'], phases['preparation'], 'preparation paid before acquisition')
        obs_batch = step.get('observations'); raw_reports = step.get('reports'); acquisition = step.get('acquisition')
        _need(isinstance(obs_batch, list) and len(obs_batch) <= 1 and isinstance(raw_reports, list), 'one task/processing observation per capture required')
        _need(type(ex.get('acquisition_success')) is bool and type(ex.get('processing_completed')) is bool,
              'explicit acquisition/processing status required')
        if acquisition is not None:
            _need(acquisition.get('execution_ref') == ex['id'] and acquisition.get('task_id') == tid
                  and acquisition.get('status') in ('captured', 'failed') and acquisition.get('basis') == 'simulated',
                  'actual acquisition/execution binding differs')
            _same(costs['acquisition'], phases['acquisition'], 'actual acquisition payment')
            _need(ex['acquisition_success'] is (acquisition['status'] == 'captured'), 'acquisition success flag differs')
            camera = acquisition.get('pose', {})
            _need(camera.get('frame_id') == 'world' and camera.get('position') == action['camera_position_m']
                  and camera.get('forward') == action['forward'], 'actual capture pose differs from executed view')
            current_producer = acquisition.get('producer_id')
            _need(isinstance(current_producer, str) and current_producer, 'actual visual producer identity required')
            if producer is None: producer = current_producer
            _need(current_producer == producer, 'task switch silently changed the actual visual source')
        else:
            _need(not ex['acquisition_success'] and not ex['processing_completed'] and not obs_batch and not raw_reports,
                  'observation or capture success without an acquisition')
        if costs['processing'] or ex['processing_completed'] or obs_batch or raw_reports:
            _need(ex['acquisition_success'] and acquisition is not None, 'processing/observation without successful paid capture')
        if ex['processing_completed']:
            _same(costs['processing'], phases['processing'], 'completed actual processing payment')
            _need(len(obs_batch) == 1, 'completed typed processing omitted its observation event')
        if obs_batch:
            _need(ex['processing_completed'], 'uncompleted processing published an observation')
            obs = obs_batch[0]
            _observation_contract(obs, ex, acquisition, action, entry, private_audits, private,
                                  seen_observations, seen_captures, seen_processing)
            _need(obs['reports'] == raw_reports, 'severe report list differs from its one typed processing event')
            observations[tid].append(obs)
            observation_order.append(obs)
            captured_observations[obs['capture_root']] = obs
            message_hashes[ex['id']+':delivery'] = _canonical_hash(obs)
        else:
            _need(not raw_reports, 'raw severe reports have no typed processing/capture source')
        if entry['task_kind'] == 'severe':
            for report in raw_reports:
                _need(report['id'] not in raw_report_ids, 'severe report identity duplicated')
                raw_report_ids.add(report['id'])
            reports[entry['component_id']].extend(raw_reports)
        else:
            _need(not raw_reports, 'nonsevere action updated a severe column belief')
        targets[tid].update(action['qualified_patch_ids'])
        state = step.get('snapshot')
        _need(isinstance(state, dict) and state.get('episode_id') == eid, 'execution snapshot episode differs')
        _need(state['agent']['node_id'] == ex['actual_node'] and state['agent']['actual_position_m'] == ex['actual_position_m'],
              'published state moved independently of the paid execution')
        _clock(state, task, index, elapsed, poses, task_poses, tid, observation_order)
        _need(all(c['prior_sha256'] == initial['components'][cid]['prior_sha256'] for cid, c in state['components'].items()),
              'severe prior changed during mixed execution')
        for cid, old in previous['components'].items():
            if entry['task_kind'] == 'severe' and cid == entry['component_id']: continue
            current = state['components'][cid]
            _need(all(current.get(k) == old.get(k) for k in ('posterior', 'reports', 'report_counts', 'prior_sha256', 'current', 'status')),
                  'unobserved severe component changed without its own evidence')
        for other, old in previous['typed_state']['tasks'].items():
            if other != tid:
                _need(state['typed_state']['tasks'][other] == old, 'unobserved typed task changed or lost history')
        current_score = score_snapshot(state, private, task, observations_by_task=observations,
            reports_by_component=reports, nominal_targets_by_task=targets, config=config)
        checkpoints.append(current_score)
        latest_score = current_score
        if last_task is not None and last_task != tid:
            switches += 1; switch_movement += costs['movement']
        last_task = tid
        if ex.get('failure_reason') is not None: failures[ex['failure_reason']] += 1
        details.append(dict(prefix=index, action_id=aid, task_id=tid, task_kind=entry['task_kind'],
            component_id=entry['component_id'], time_s=elapsed, cost_s=delta, movement_s=costs['movement'],
            observations=len(obs_batch), severe_reports=len(raw_reports)))
        previous = apply_external(index, state)
    _need(event_cursor == len(external), 'unhandled external source event')
    _need(end.get('full_task_complete') is False and end.get('completion_claim') is None, 'mixed ending claimed uncalibrated completion')
    terminal_state = end['snapshot']; _clock(terminal_state, task, len(actions), elapsed, poses, task_poses, last_task, observation_order)
    _need(terminal_state['agent'] == previous['agent'], 'ending reset the physical position')
    for cid, old in previous['components'].items():
        _need(all(terminal_state['components'][cid].get(k) == old.get(k)
                  for k in ('posterior', 'reports', 'report_counts', 'prior_sha256', 'current', 'status')),
              'ending changed severe evidence or beliefs')
    _need(terminal_state['typed_state']['tasks'] == previous['typed_state']['tasks'], 'ending changed typed evidence or estimates')
    terminal = score_snapshot(terminal_state, private, task, observations_by_task=observations,
        reports_by_component=reports, nominal_targets_by_task=targets, config=config)
    _need(terminal == latest_score, 'ending introduced an unrecorded evidence or source-status change')
    _same(math.fsum(totals.values()), elapsed, 'single shared episode expense account')
    return dict(schema_version=VERSION, status='PASS', role='private_evaluation_only', episode_id=eid,
        initial=initial_score, terminal=terminal, checkpoints=checkpoints, action_diagnostics=details,
        action_count=len(actions), total_cost_s=elapsed, remaining_budget_s=max(0., task['time_budget_s']-elapsed),
        cost_by_stage_s=totals, task_switches=switches, cross_task_movement_cost_s=switch_movement,
        task_action_counts=dict(Counter(r['task_id'] for r in details)), action_failure_counts=dict(failures),
        typed_observations=len(seen_observations), global_cost_counted_once=True,
        external_source_events=source_events, source_event_checkpoints=source_event_checkpoints,
        external_source_events_are_zero_cost_not_new_observations=True,
        unobserved_task_states_preserved=True, engineering_completion_assessed=False,
        full_task_complete=False, bridge_probability_evaluated=False)
