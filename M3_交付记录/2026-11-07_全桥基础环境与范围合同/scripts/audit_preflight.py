#!/usr/bin/env python3
"""Read-only artifact checks; no geometry construction, world draws or SH calls.

The optional output is a new audit receipt. This does not independently
recompute geometric classification, detector draws or numerical posteriors.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time

VERSION = 'h5.whole_bridge_preflight_artifact_audit.v1'
CLASSES = ('external', 'solid_contact_or_covered', 'boundary_unknown')
COUNTS = {'severe': 6, 'inventory': 8, 'bearing': 20}
COSTS = ('request_checks', 'movement', 'preparation', 'acquisition', 'processing')
NULL_FIELDS = {'damage_grade', 'engineering_grade', 'bridge_grade', 'severity_grade',
               'component_grade', 'whole_bridge_grade', 'whole_bridge_risk', 'bridge_risk',
               'safety_assessment', 'completion_claim', 'bridge_event_probability'}
PRIVATE_FIELDS = {'truth_id', 'truth_ids', 'ground_truth', 'global_world_seed', 'world_seed',
                  'component_seed', 'private_bias', 'latent_bias', 'eligible_truth_ids'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label, minimum=None):
    need(type(value) in (int, float) and math.isfinite(value), label + ': finite number required')
    need(minimum is None or value >= minimum, label + ': below bound')
    return float(value)


def same(a, b, label):
    need(math.isclose(number(a, label), number(b, label), abs_tol=1e-8, rel_tol=1e-10), label + ': differs')


def semantic_sha(value):
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                     allow_nan=False) + '\n').encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def public_boundaries(value):
    if isinstance(value, dict):
        need(not (set(value) & PRIVATE_FIELDS), 'private realized world field found in public artifact')
        for key, child in value.items():
            if key in NULL_FIELDS:
                need(child is None, key + ': undeclared grade/risk/completion claim')
            if key in ('full_task_complete', 'engineering_completion_enabled', 'bridge_probability_enabled'):
                need(child is False, key + ': engineering completion/risk must remain disabled')
            if key in ('engineering_grade_status', 'damage_grade_status'):
                need(child == 'NOT_ASSESSED', key + ': grade assessment is deferred')
            if key == 'grade_contract':
                need(child.get('enabled') is False and child.get('status') == 'NOT_ASSESSED',
                     'grade contract must be disabled and NOT_ASSESSED')
            public_boundaries(child)
    elif isinstance(value, list):
        for child in value:
            public_boundaries(child)
    elif isinstance(value, float):
        need(math.isfinite(value), 'nonfinite public artifact value')


def registry_counts(registry):
    need(isinstance(registry, dict) and len(registry) == 34, 'complete 34-task registry required')
    counts = Counter(entry['task_kind'] for entry in registry.values())
    need(dict(counts) == COUNTS, 'registered 6/8/20 task counts differ')
    typed_components = set()
    for tid, task in registry.items():
        need(task['task_id'] == tid, 'task mapping identity differs')
        key = (task['task_kind'], task['component_id'])
        need(key not in typed_components, 'duplicate component/task-kind obligation')
        typed_components.add(key)
        need(set(task['patches']) == set(task['full_scope_patch_ids']), 'task sample scope incomplete')
        supported = set(task['supported_patch_ids'])
        need(supported <= set(task['patches']) and set(task['unsupported_patch_ids']) == set(task['patches']) - supported,
             'catalogue opportunity partition is not complete')
    need(len({t['surface_id'] for t in registry.values()}) == 28, 'unique target surface count differs')
    bearings = [t for t in registry.values() if t['task_kind'] == 'bearing']
    need(len({t['reference_id'] for t in bearings}) == 20, 'twenty distinct bearing references required')
    for task in bearings:
        need(set(task['required_properties']) == {'offset_m', 'gap_m'}, 'bearing property obligations differ')
        need(task['reference_id'] != task['surface_id'], 'bearing target is its own reference')
    return dict(task_count=34, task_counts=COUNTS, target_surfaces=28, bearing_property_obligations=40)


def audit_component_roles(catalog):
    """Check declared roles, without reconstructing a second bridge/CAD model."""
    registry, roles = catalog['tasks'], catalog['component_roles']
    targets = {t['component_id'] for t in registry.values()}
    references = {catalog['surfaces'][t['reference_id']]['component_id']
                  for t in registry.values() if t['task_kind'] == 'bearing'}
    need(len(targets) == 28 and targets == set(catalog['component_ids']), '28 target component registry differs')
    need(len(references) == 20 and not targets & references, 'reference component roles overlap or differ')
    need(targets | references <= set(roles), 'declared target/reference role missing')
    counts = Counter()
    for cid, role in roles.items():
        need(role['component_id'] == cid, 'component role mapping identity differs')
        tids = sorted(tid for tid, task in registry.items() if task['component_id'] == cid)
        expected = 'inspection_target' if cid in targets else 'measurement_reference_only' if cid in references else 'context_geometry_only'
        need(role['role'] == expected and role['registered_task_ids'] == tids, 'component role invents or drops a diagnostic task')
        need(role['diagnostic_task_registered'] is (cid in targets), 'nontarget entity claims a diagnostic registration')
        need(role['excluded_from_diagnostic_completion'] is (cid not in targets), 'nontarget entity enters diagnostic completion scope')
        counts[expected] += 1
    need(catalog['engineering_completion_enabled'] is False and catalog['bridge_probability_enabled'] is False,
         'target registry implies engineering completion or bridge probability')
    return dict(status='PASS', declared_component_count=len(roles), role_counts=dict(counts),
                target_component_count=28, unregistered_entities_not_counted_as_diagnosed=True,
                independent_complete_cad_entity_inventory_verified=False)


def audit_scope(scope, registry):
    need(set(scope['tasks']) == set(registry), 'surface partition omitted registered tasks')
    surfaces = {}
    for tid, task in registry.items():
        part = scope['tasks'][tid]
        need(part['surface_id'] == task['surface_id'] and part['component_id'] == task['component_id'],
             'scope target ownership differs')
        need(set(part['samples']) == set(task['patches']), 'scope sample partition incomplete')
        area = {kind: [] for kind in CLASSES}
        counts = Counter()
        for pid, sample in part['samples'].items():
            kind = sample['classification']
            need(kind in CLASSES, 'unknown public surface classification')
            same(sample['area_m2'], task['patches'][pid]['area_m2'], 'sample area')
            need(sample['uv_m'] == task['patches'][pid]['uv_m'], 'scope point differs from registered sample')
            relations = set(sample['inside_solid_ids']) | set(sample['contact_solid_ids']) | set(sample['boundary_solid_ids'])
            need(relations == set(sample['other_solid_ids']), 'scope solid relation identities differ')
            if kind == 'external':
                need(not relations, 'external point has a covering/boundary relation')
            if kind == 'solid_contact_or_covered':
                need(bool(sample['inside_solid_ids'] or sample['contact_solid_ids']), 'covered point lacks a public relation')
            if kind == 'boundary_unknown':
                need(bool(sample['boundary_solid_ids']) and not sample['inside_solid_ids'] and not sample['contact_solid_ids'],
                     'unknown boundary relation differs')
            area[kind].append(number(sample['area_m2'], 'positive sample area', 0.))
            counts[kind] += 1
        full = math.fsum(math.fsum(values) for values in area.values())
        same(full, part['full_area_m2'], 'task class area conservation')
        same(full, task['surface']['width_m'] * task['surface']['height_m'], 'full registered surface area')
        need(sum(counts.values()) == part['full_sample_count'], 'class sample count conservation')
        for kind in CLASSES:
            same(math.fsum(area[kind]), part['area_by_class_m2'][kind], 'class area sum')
            need(counts[kind] == part['sample_count_by_class'][kind], 'class sample count sum')
        surfaces.setdefault(task['surface_id'], []).append(tid)
    need(set(scope['physical_surfaces']) == set(surfaces), 'unique physical surface registry differs')
    for sid, tids in surfaces.items():
        selected = min(tids, key=lambda tid: (registry[tid]['task_kind'] != 'inventory',
                                              -len(registry[tid]['patches']), tid))
        physical = scope['physical_surfaces'][sid]
        need(physical['accounting_task_id'] == selected and set(physical['task_ids']) == set(tids),
             'shared surface accounting selection differs')
        for kind in CLASSES:
            same(physical['area_by_class_m2'][kind], scope['tasks'][selected]['area_by_class_m2'][kind],
                 'unique physical class area')
        same(physical['full_area_m2'], scope['tasks'][selected]['full_area_m2'], 'unique physical area')
    same(scope['physical_area_m2'], math.fsum(p['full_area_m2'] for p in scope['physical_surfaces'].values()),
         'deduplicated physical area')
    for kind in CLASSES:
        same(scope['physical_area_by_class_m2'][kind],
             math.fsum(p['area_by_class_m2'][kind] for p in scope['physical_surfaces'].values()), 'total class area')
    references = {t['reference_id'] for t in registry.values() if t['task_kind'] == 'bearing'}
    need(set(scope['reference_only_surface_ids']) == references - set(surfaces), 'reference-only area exclusion differs')
    return dict(task_partitions=34, unique_physical_surfaces=28, reference_only_surfaces=20,
                area_conservation=True, classifications_recomputed=False,
                area_is_finite_sample_quadrature=True)


def audit_opportunities(directory, catalog, scope):
    opportunities = read_json(directory / 'task_opportunities.json')['tasks']
    crosscheck = read_json(directory / 'scope_opportunity_crosscheck.json')['tasks']
    bearing_file = read_json(directory / 'bearing_opportunities.json')
    start, nodes, edges = graph_records(catalog)
    adjacent = {n: [] for n in nodes}
    for a, b in edges:
        adjacent[a].append(b)
    reachable, pending = {start}, [start]
    while pending:
        for other in adjacent[pending.pop()]:
            if other not in reachable:
                reachable.add(other); pending.append(other)
    registry = catalog['tasks']
    need(set(opportunities) == set(crosscheck) == set(registry), 'public opportunity files omit tasks')
    for tid, task in registry.items():
        op = opportunities[tid]
        counts, reached = Counter(), Counter()
        poses, reached_poses = {pid: set() for pid in task['patches']}, {pid: set() for pid in task['patches']}
        need(set(op['points']) == set(task['patches']), 'opportunity sample set differs')
        need(op['candidate_count'] == len(task['action_ids']), 'candidate count differs')
        for aid in task['action_ids']:
            action = catalog['actions'][aid]
            need(action['task_id'] == tid and action['component_id'] == task['component_id'], 'candidate task ownership differs')
            ids = action['qualified_patch_ids']
            need(len(ids) == len(set(ids)) and set(ids) <= set(task['patches']), 'candidate support duplicates or changes task')
            need({r['patch_id'] for r in action['support']} == set(ids), 'candidate support IDs differ')
            for row in action['support']:
                need(task['quality_min_inclusive'] <= row['quality'] <= 1., 'nominal quality is outside eligibility gate')
            for pid in ids:
                counts[pid] += 1; poses[pid].add(action['pose_group_id'])
                if action['node_id'] in reachable:
                    reached[pid] += 1; reached_poses[pid].add(action['pose_group_id'])
        need({p for p in task['patches'] if counts[p]} == set(task['supported_patch_ids']), 'supported union differs')
        for pid, row in op['points'].items():
            need(row == dict(qualified_action_count=counts[pid], distinct_qualified_pose_count=len(poses[pid]),
                             reachable_qualified_action_count=reached[pid],
                             reachable_distinct_qualified_pose_count=len(reached_poses[pid])), 'qualified opportunity count differs')
        need(op['reachable_candidate_count'] == sum(catalog['actions'][aid]['node_id'] in reachable for aid in task['action_ids']),
             'reachable candidate count differs')
        for kind in CLASSES:
            ids = [pid for pid, sample in scope['tasks'][tid]['samples'].items() if sample['classification'] == kind]
            row = crosscheck[tid][kind]
            need(row['sample_count'] == len(ids) and row['qualified_sample_count'] == sum(counts[p] > 0 for p in ids),
                 'topology/opportunity crosscheck counts differ')
            same(row['area_m2'], math.fsum(task['patches'][p]['area_m2'] for p in ids), 'topology class crosscheck area')
            same(row['area_with_qualified_pose_m2'], math.fsum(task['patches'][p]['area_m2'] for p in ids if counts[p]),
                 'topology/qualified crosscheck area')
    bearings = bearing_file['bearings']
    need(set(bearings) == {tid for tid, t in registry.items() if t['task_kind'] == 'bearing'} and
         bearing_file['required_attribute_count'] == 40, 'bearing/reference obligations differ')
    for tid, row in bearings.items():
        task = registry[tid]
        need(row['reference_id'] == task['reference_id'] and row['property_contracts'] == task['property_contracts'],
             'bearing/reference property definitions differ')
        need(set(row['candidates']) == set(task['action_ids']), 'bearing opportunity candidates differ')
        for aid, visibility in row['candidates'].items():
            action = catalog['actions'][aid]
            need(visibility['measurement_qualified'] and visibility['target_quality'] >= .6 and visibility['reference_quality'] >= .6,
                 'bearing target/reference qualification missing')
            need(visibility['target_surface_id'] == task['surface_id'] and visibility['reference_id'] == task['reference_id'],
                 'bearing opportunity target/reference identity differs')
            need(visibility['reachable_from_start'] is (action['node_id'] in reachable), 'bearing reachability differs')
    return dict(status='PASS', reachable_node_count=len(reachable),
                public_opportunity_counts_recomputed=True, ray_casting_recomputed=False)


def audit_preflight(directory):
    summary = read_json(directory / 'public_preflight.json')
    records = summary['artifacts']
    need(isinstance(records, dict) and bool(records), 'explicit preflight artifact hashes required')
    verified = {}
    for name, record in records.items():
        path = (directory / name).resolve()
        need(path.is_relative_to(directory.resolve()) and path.is_file(), 'artifact escapes or is absent from preflight directory')
        need(file_sha(path) == record['sha256'] and path.stat().st_size == record['bytes'], 'preflight artifact hash/size mismatch: ' + name)
        verified[name] = record
    for required in ('catalog.json', 'geometry_diagnostics.json', 'surface_scope.json',
                     'task_opportunities.json', 'scope_opportunity_crosscheck.json', 'bearing_opportunities.json'):
        need(required in verified, 'required artifact not bound by preflight receipt: ' + required)
    catalog = read_json(directory / 'catalog.json')
    diagnostics = read_json(directory / 'geometry_diagnostics.json')
    scope = read_json(directory / 'surface_scope.json')
    for value in (summary, catalog, diagnostics, scope):
        public_boundaries(value)
    expected_hash = semantic_sha({k: v for k, v in catalog.items() if k != 'catalog_sha256'})
    need(catalog['catalog_sha256'] == summary['catalog_semantic_sha256'] == expected_hash, 'catalog semantic hash differs')
    counts = registry_counts(catalog['tasks'])
    roles = audit_component_roles(catalog)
    need(summary['task_count'] == 34 and summary['task_counts'] == COUNTS, 'preflight summary task counts differ')
    need(summary['physical_platform_count'] == 1 and summary['platform_id'] == 'spatial' and
         all(action['agent_id'] == 'spatial' for action in catalog['actions'].values()), 'public preflight has multiple platforms')
    need(catalog['source_id'] == 'visual_0' and catalog['source_changes_on_task_switch'] is False,
         'public physical-source contract differs')
    need(diagnostics['tasks'] == 34 and diagnostics['task_counts'] == COUNTS, 'geometry diagnostics task count differs')
    need(diagnostics['no_worlds_or_observations'] is True, 'public preflight claims world or observation work')
    partition = audit_scope(scope, catalog['tasks'])
    opportunities = audit_opportunities(directory, catalog, scope)
    same(catalog['physical_scope_area_m2'], scope['physical_area_m2'], 'catalog/scope unique physical area')
    return catalog, dict(status='PASS', **counts, surface_scope=partition, opportunities=opportunities,
                         component_roles=roles, nominal_single_source_contract_verified=True,
                         actual_capture_source_verified=False,
                         artifact_hashes_verified=verified, no_geometry_or_world_reexecution=True)


def graph_records(task):
    graph = task['nominal_graph']
    need(graph['one_start'] is True, 'one registered physical start required')
    nodes = {r['id']: r['position_m'] for r in graph['nodes']}
    need(len(nodes) == len(graph['nodes']), 'duplicate graph node identity')
    edges = {}
    for row in graph['edges']:
        a, b = row['start'], row['end']
        need(a in nodes and b in nodes, 'graph edge outside node registry')
        same(row['length_m'], math.dist(nodes[a], nodes[b]), 'registered graph edge length')
        if (a, b) in edges:
            same(edges[a, b], row['length_m'], 'parallel graph edge length')
        edges[a, b] = row['length_m']
    return graph['start'], nodes, edges


def audit_episode(public, catalog):
    public_boundaries(public)
    need(public.get('run_status') == 'PASS', 'completed functional episode artifact required')
    task, initial = public['start']['task'], public['start']['snapshot']
    registry_counts(task['registry'])
    need(task['geometry_catalog_sha256'] == catalog['catalog_sha256'], 'episode uses another public geometry catalog')
    need(task['task_sha256'] == semantic_sha({k: v for k, v in task.items() if k != 'task_sha256'}), 'episode task hash differs')
    for tid, row in task['registry'].items():
        original = catalog['tasks'][tid]
        for key in ('component_id', 'task_kind', 'surface_id', 'patches', 'full_scope_patch_ids',
                    'supported_patch_ids', 'unsupported_patch_ids', 'action_ids', 'quality_min_inclusive'):
            need(row[key] == original[key], 'execution changed preflight registry: ' + key)
    registry, actions = task['registry'], task['actions']
    need(actions == catalog['actions'], 'execution changed public action catalog')
    start, nodes, edges = graph_records(task)
    need(initial['agent']['node_id'] == start and initial['agent']['actual_position_m'] == nodes[start], 'episode reset at another start')
    expected_profile = semantic_sha(dict(task_registry=registry, observation_contract=task['observation_contract'],
        severe_observation_contract=task['severe_observation_contract'], source_id='visual_0', kind='typed_current_capture_only'))
    speed = number(task['execution_parameters']['speed_m_s'], 'speed', 0.)
    need(speed > 0, 'positive speed required')
    multiplier = number(task['execution_parameters']['time_multiplier'], 'time multiplier', 0.)
    seen_exec, seen_capture, seen_obs, seen_processing = set(), set(), set(), set()
    counts, successful = Counter(), Counter()
    elapsed, previous = 0., initial
    producer, originals = None, {}
    phases_total = {name: 0. for name in COSTS}
    events = public.get('external_events', [])
    need(isinstance(events, list), 'explicit external-event sequence required')
    cursor = 0

    def deliveries(prefix, current):
        nonlocal cursor
        while cursor < len(events) and events[cursor]['after_step'] == prefix:
            event = events[cursor]; cursor += 1
            need(event['event_index'] == cursor and event['added_cost_s'] == 0., 'external delivery changes costs/order')
            need(event['before_snapshot_id'] == current['snapshot_id'], 'external delivery prefix differs')
            obs, receipt = event['observation'], event['receipt']
            need(obs['capture_root'] in originals, 'delivery invented an unexecuted capture')
            origin = originals[obs['capture_root']]
            need(receipt.get('new_evidence') is False, 're-delivery invents evidence')
            for key in ('id', 'task_id', 'execution_id', 'capture_root', 'processing_id', 'processing_profile'):
                need(obs[key] == origin[key], 'delivery changes capture identity')
            need(receipt['status'] in ('duplicate', 'conflict'), 'unexpected delivery disposition')
            state = event['snapshot']
            need(state['agent'] == current['agent'] and state['execution'] == current['execution'], 'delivery changes physical state')
            for cid, old in current['components'].items():
                if cid != origin['component_id'] or origin['task_kind'] != 'severe':
                    need(state['components'][cid] == old, 'delivery changes another severe task')
            for tid, old in current['typed_state']['tasks'].items():
                if tid != origin['task_id']:
                    need(state['typed_state']['tasks'][tid] == old, 'delivery changes another typed task')
            if receipt['status'] == 'duplicate':
                need(obs == origin, 'duplicate body differs from actual capture')
                need(state['components'] == current['components'] and state['typed_state'] == current['typed_state'],
                     'duplicate delivery changed evidence or uncertainty')
            current = state
        return current

    previous = deliveries(0, previous)
    for index, row in enumerate(public['actions'], 1):
        ex = row['execution']; aid, tid = ex['action_id'], ex['task_id']
        need(aid in actions and actions[aid]['task_id'] == tid and tid in registry, 'execution outside task registry')
        action, entry = actions[aid], registry[tid]
        need(ex['id'] not in seen_exec and ex['step_index'] == index, 'execution identity/chronology reused')
        seen_exec.add(ex['id']); counts[tid] += 1
        need(ex['component_id'] == entry['component_id'] and ex['task_kind'] == entry['task_kind'], 'execution ownership differs')
        need(ex['processing_profile'] == expected_profile, 'execution processing contract differs')
        need(ex['nominal_camera_pose']['position_m'] == action['camera_position_m'] and
             ex['nominal_camera_pose']['forward'] == action['forward'], 'execution nominal camera pose differs')
        cost = ex['cost_s']
        need(set(cost) == set(COSTS), 'actual cost stages differ')
        for name in COSTS:
            value = number(cost[name], 'paid ' + name, 0.)
            phases_total[name] += value
            if name != 'movement':
                need(value == 0 or math.isclose(value, action['phase_costs'][name], abs_tol=1e-10), 'partial/unregistered phase charge')
        delta = math.fsum(cost.values()); elapsed += delta
        same(ex['elapsed_s'], delta, 'action elapsed cost')
        same(ex['cumulative_s'], elapsed, 'global elapsed cost')
        need(elapsed <= task['time_budget_s'] + 1e-8 and index <= task['max_actions'], 'declared task budget exceeded')
        distance = number(ex['travelled_distance_m'], 'movement distance', 0.)
        same(cost['movement'], distance * multiplier / speed, 'distance movement charge')
        route = ex['traversed_nodes']; before = previous['agent']
        if route:
            need(route[0] == before['node_id'] and nodes[route[0]] == before['actual_position_m'], 'path reset or teleport')
            need(all((a, b) in edges for a, b in zip(route, route[1:])), 'path follows an unregistered edge')
            complete = math.fsum(edges[a, b] for a, b in zip(route, route[1:]))
            residual = distance - complete
            need(residual >= -1e-8, 'movement shorter than recorded path')
            position = ex['actual_position_m']
            if residual > 1e-8:
                last = route[-1]; need(ex['actual_node'] is None, 'partial segment claims registered node')
                possible = False
                for (a, b), length in edges.items():
                    if a != last or residual >= length + 1e-8 or length == 0:
                        continue
                    projection = [x + residual / length * (y - x) for x, y in zip(nodes[a], nodes[b])]
                    possible |= math.dist(projection, position) <= 1e-8
                need(possible, 'partial movement endpoint is not on a registered directed edge')
            else:
                need(ex['actual_node'] == route[-1] and position == nodes[route[-1]], 'registered path endpoint differs')
        else:
            same(distance, 0., 'no-path movement')
            need(ex['actual_node'] == before['node_id'] and ex['actual_position_m'] == before['actual_position_m'], 'no-path teleport')
        if distance > 0 or any(cost[name] > 0 for name in ('preparation', 'acquisition', 'processing')):
            same(cost['request_checks'], action['phase_costs']['request_checks'], 'request checks before execution')
        if any(cost[name] > 0 for name in ('preparation', 'acquisition', 'processing')):
            need(ex['actual_node'] == action['node_id'], 'capture phases before destination')
        capture, observations = row['acquisition'], row['observations']
        need(isinstance(observations, list) and len(observations) <= 1, 'one observation per physical capture required')
        if capture is not None:
            need(capture['id'] == ex['id'] + ':capture' and capture['id'] not in seen_capture, 'capture identity reused')
            seen_capture.add(capture['id'])
            need(capture['execution_ref'] == ex['id'] and capture['task_id'] == tid, 'capture execution/task binding differs')
            need(capture['status'] in ('captured', 'failed') and capture['basis'] == 'simulated', 'capture status/basis differs')
            same(cost['preparation'], action['phase_costs']['preparation'], 'capture preparation fee')
            same(cost['acquisition'], action['phase_costs']['acquisition'], 'capture fee')
            need(capture['pose']['position'] == action['camera_position_m'] and capture['pose']['forward'] == action['forward'], 'capture pose differs')
            producer = capture['producer_id'] if producer is None else producer
            need(capture['producer_id'] == producer, 'task switch creates a new physical source')
            need(ex['acquisition_success'] is (capture['status'] == 'captured'), 'capture success flag differs')
        else:
            need(not ex['acquisition_success'] and not observations and not ex['processing_completed'], 'evidence without capture')
        need(ex['processing_completed'] is bool(observations), 'observation without completed processing or vice versa')
        if observations:
            obs = observations[0]
            need(capture is not None and capture['status'] == 'captured', 'observation from failed capture')
            same(cost['processing'], action['phase_costs']['processing'], 'processing fee')
            need(obs['capture_root'] == capture['id'] and obs['execution_id'] == ex['id'] and obs['task_id'] == tid, 'observation lineage differs')
            need(obs['component_id'] == entry['component_id'] and obs['task_kind'] == entry['task_kind'] and
                 obs['scope_ref'] == entry['scope_ref'] and obs['status'] == 'completed', 'typed observation ownership/status differs')
            need(obs['processing_id'] == capture['id'] + ':processing' and obs['id'] == obs['processing_id'] + ':observation', 'typed processing identity differs')
            need(obs['id'] not in seen_obs and obs['processing_id'] not in seen_processing, 'processing or observation identity reused')
            seen_obs.add(obs['id']); seen_processing.add(obs['processing_id']); originals[capture['id']] = obs
            need(obs['source_id'] == 'visual_0' and obs['processing_profile'] == expected_profile, 'typed physical source or processing differs')
            need(obs['coverage'] == ex['frozen_coverage'] and obs['reports'] == row['reports'], 'observation differs from execution record')
            for sample in obs['coverage']:
                need(sample['patch_id'] in entry['patches'], 'coverage outside target task')
                if sample['status'] == 'observed':
                    need(sample['patch_id'] in action['qualified_patch_ids'] and sample['quality'] >= entry['quality_min_inclusive'], 'unqualified registered sample admitted')
            successful[tid] += 1
        else:
            need(not row['reports'], 'reports without actual typed processing')
        state = row['snapshot']
        same(state['execution']['elapsed_s'], elapsed, 'snapshot global expense')
        need(state['execution']['requests_used'] == index and state['agent']['node_id'] == ex['actual_node'] and
             state['agent']['actual_position_m'] == ex['actual_position_m'], 'snapshot disagrees with physical execution')
        for cid, old in previous['components'].items():
            if entry['task_kind'] != 'severe' or entry['component_id'] != cid:
                need(state['components'][cid] == old, 'unobserved severe component changed')
        for other, old in previous['typed_state']['tasks'].items():
            if other != tid:
                need(state['typed_state']['tasks'][other] == old, 'unobserved typed task changed')
        previous = deliveries(index, state)
    need(cursor == len(events), 'external event chronology is not processed')
    end = public['end']['snapshot']
    need(end['agent'] == previous['agent'] and end['components'] == previous['components'] and
         end['typed_state']['tasks'] == previous['typed_state']['tasks'], 'finish changed position or evidence')
    same(end['execution']['elapsed_s'], elapsed, 'terminal expense')
    same(math.fsum(phases_total.values()), elapsed, 'global expense counted once')
    return dict(status='PASS', action_count=len(public['actions']), capture_count=len(seen_capture),
                observation_count=len(seen_obs), external_deliveries=len(events), elapsed_simulated_s=elapsed,
                costs_by_stage_s=phases_total, task_action_counts=dict(counts), successful_observation_counts=dict(successful),
                unrequested_task_ids=sorted(set(registry) - set(counts)),
                source_path_cost_checks=True, numeric_posterior_recomputed=False,
                actual_single_source_capture_count=len(seen_capture), actual_capture_source_verified=bool(seen_capture),
                actual_capture_producer_id=producer,
                geometric_visibility_or_private_truth_recomputed=False,
                engineering_completion_assessed=False, engineering_grade=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-dir', type=Path, required=True)
    parser.add_argument('--episode', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    started = time.process_time()
    result = dict(schema_version=VERSION, status='FAIL', role='artifact_consistency_audit',
                  scientific_effectiveness_assessed=False, engineering_grade=None,
                  engineering_grade_status='NOT_ASSESSED', old_frozen_artifacts_modified=False)
    try:
        catalog, result['public_preflight'] = audit_preflight(args.preflight_dir)
        result['episodes'] = []
        for path in args.episode:
            checked = audit_episode(read_json(path), catalog)
            result['episodes'].append(dict(path=str(path), sha256=file_sha(path), audit=checked))
        result['status'] = 'PASS'
    except Exception as exc:
        result['error'] = dict(type=type(exc).__name__, message=str(exc))
    result['resource_usage'] = dict(cpu_seconds=time.process_time() - started,
                                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result['coverage_limits'] = ['No geometry reconstruction or ray casting',
        'No hidden-world draw or detector replay', 'No SH posterior or confidence calibration recomputation',
        'No scientific effectiveness or engineering completion assessment']
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(text)
    print(text, end='')
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
