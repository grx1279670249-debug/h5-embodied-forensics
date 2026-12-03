#!/usr/bin/env python3
"""Build and audit only the public whole-bridge registry, never a world.

Run under the package's bounded launcher.  Output must be a new directory.
This script does not call reset, step, private world generation, SH inference,
or empirical-effectiveness evaluation.  Finite grid opportunities are public
geometry diagnostics, not continuous completeness or engineering completion.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time
import traceback


SCHEMA_VERSION = 'h5.whole_bridge_public_preflight.v1'
MAX_OUTPUT_BYTES = 4 * 1024 ** 3  # Strictly below the package's 5 GiB envelope.


def require(value, message):
    if not value:
        raise ValueError(message)


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def usage():
    measured = resource.getrusage(resource.RUSAGE_SELF)
    return dict(user_cpu_s=measured.ru_utime, system_cpu_s=measured.ru_stime,
                total_cpu_s=measured.ru_utime + measured.ru_stime,
                peak_rss_native=measured.ru_maxrss,
                peak_rss_bytes=int(measured.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
                peak_rss_native_unit='bytes' if sys.platform == 'darwin' else 'KiB')


class Outputs:
    """Stream canonical JSON with a cumulative output limit and file hashes."""
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=False)
        self.directory, self.artifacts = directory, {}
        self.bytes = 0

    def write(self, name, value):
        require(Path(name).name == name and name.endswith('.json'), 'one local JSON filename required')
        target = self.directory / name
        partial = self.directory / (name + '.partial')
        require(not target.exists(), 'refusing to overwrite an existing preflight artifact')
        digest, size = hashlib.sha256(), 0
        encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        with partial.open('xb') as handle:
            for token in encoder.iterencode(value):
                raw = token.encode('utf-8')
                require(self.bytes + size + len(raw) + 1 <= MAX_OUTPUT_BYTES,
                        'public output exceeded the strict 4 GiB writer ceiling')
                handle.write(raw)
                digest.update(raw)
                size += len(raw)
            handle.write(b'\n')
            digest.update(b'\n')
            size += 1
        partial.replace(target)
        self.bytes += size
        record = dict(sha256=digest.hexdigest(), bytes=size)
        self.artifacts[name] = record
        return record


def reachable_nodes(geometry):
    """Independent unweighted reachability; preserve all disconnected nodes."""
    require(geometry.start in geometry.nodes, 'declared global start is missing')
    seen, queue = {geometry.start}, deque([geometry.start])
    while queue:
        node = queue.popleft()
        for after, length, edge_id in geometry.adjacency[node]:
            require(after in geometry.nodes, 'route edge endpoint is absent')
            require(math.isfinite(length) and length >= 0., 'route edge has invalid length')
            require(math.isclose(length, math.dist(geometry.nodes[node], geometry.nodes[after]), abs_tol=1e-9, rel_tol=1e-12),
                    'edge length differs from physical coordinates')
            require(edge_id == node + '>' + after, 'route edge identity differs from endpoints')
            if after not in seen:
                seen.add(after)
                queue.append(after)
    return seen


def task_opportunities(geometry, reachable):
    """Use the frozen support arrays' public action lists, without new rays."""
    tasks = {}
    for tid, task in sorted(geometry.tasks.items()):
        ids = task['full_scope_patch_ids']
        counts, reached = Counter(), Counter()
        poses, reached_poses = {pid: set() for pid in ids}, {pid: set() for pid in ids}
        action_ids = task['action_ids']
        require(len(action_ids) == len(set(action_ids)), 'task repeats an action identity')
        for aid in action_ids:
            action = geometry.actions[aid]
            require(action['task_id'] == tid and action['component_id'] == task['component_id'], 'action/task ownership differs')
            qualified = action['qualified_patch_ids']
            require(len(qualified) == len(set(qualified)) and set(qualified) <= set(ids), 'action support is not task-local and unique')
            require({r['patch_id'] for r in action['support']} == set(qualified), 'qualified IDs and support rows differ')
            require(all(math.isfinite(r['quality']) and task['quality_min_inclusive'] <= r['quality'] <= 1.
                        for r in action['support']), 'qualified support violates its registered quality threshold')
            on_graph = action['node_id'] in reachable
            for pid in qualified:
                counts[pid] += 1
                poses[pid].add(action['pose_group_id'])
                if on_graph:
                    reached[pid] += 1
                    reached_poses[pid].add(action['pose_group_id'])
        supported = {pid for pid in ids if counts[pid]}
        require(supported == set(task['supported_patch_ids']), 'registered supported sample union differs')
        require(set(ids) - supported == set(task['unsupported_patch_ids']), 'registered unsupported samples are omitted')
        points = {pid: dict(qualified_action_count=counts[pid], distinct_qualified_pose_count=len(poses[pid]),
                            reachable_qualified_action_count=reached[pid],
                            reachable_distinct_qualified_pose_count=len(reached_poses[pid])) for pid in ids}
        area = lambda predicate: math.fsum(task['patches'][pid]['area_m2'] for pid in ids if predicate(pid))
        tasks[tid] = dict(task_id=tid, task_kind=task['task_kind'], component_id=task['component_id'],
            surface_id=task['surface_id'], quality_min_inclusive=task['quality_min_inclusive'],
            candidate_count=len(action_ids), reachable_candidate_count=sum(geometry.actions[a]['node_id'] in reachable for a in action_ids),
            physical_pose_count=len({geometry.actions[a]['pose_group_id'] for a in action_ids}),
            full_scope_patch_count=len(ids), supported_patch_count=len(supported), unsupported_patch_count=len(ids) - len(supported),
            full_area_m2=area(lambda _: True), area_with_qualified_pose_m2=area(lambda pid: bool(poses[pid])),
            area_with_three_qualified_poses_m2=area(lambda pid: len(poses[pid]) >= 3),
            area_without_qualified_pose_m2=area(lambda pid: not poses[pid]),
            area_with_reachable_qualified_pose_m2=area(lambda pid: bool(reached_poses[pid])),
            points=points, finite_sample_opportunity_only=True,
            distinct_pose_is_not_independent_evidence_count=True, all_obligations_retained=True)
    return dict(schema_version=SCHEMA_VERSION + '.task_opportunities', tasks=tasks,
                continuous_surface_completeness_assessed=False, actual_observations_generated=False)


def bearing_opportunities(geometry, reachable):
    bearings = {}
    for tid, task in sorted(geometry.tasks.items()):
        if task['task_kind'] != 'bearing':
            continue
        candidates = {}
        for aid in task['action_ids']:
            visible = geometry.bearing_reference_visibility(aid)
            require(visible['target_surface_id'] == task['surface_id'] and visible['reference_id'] == task['reference_id'],
                    'bearing target/reference differs from the registered task')
            require(visible['measurement_qualified'] and visible['target_quality'] >= .6 and visible['reference_quality'] >= .6,
                    'registered bearing proposal lacks a qualified target or reference')
            quote = geometry.nominal_action_costs(aid)
            candidates[aid] = dict(visible, node_id=geometry.actions[aid]['node_id'],
                                  reachable_from_start=geometry.actions[aid]['node_id'] in reachable,
                                  nominal_cost_from_start=quote)
        bearings[tid] = dict(task_id=tid, component_id=task['component_id'], surface_id=task['surface_id'],
                             reference_id=task['reference_id'], property_contracts=task['property_contracts'],
                             full_scope_patch_count=len(task['full_scope_patch_ids']),
                             candidate_count=len(candidates), candidates=candidates,
                             zero_opportunities_remove_no_obligation=True)
    require(len(bearings) == 20, 'exactly twenty registered bearing obligations required')
    return dict(schema_version=SCHEMA_VERSION + '.bearing_opportunities', bearings=bearings,
                required_attribute_count=40, engineering_tolerances_assessed=False)


def sources(root):
    """Hash the executed local Python source closure, including this runner."""
    paths = {Path(__file__).resolve()}
    package = (root / 'code' / 'forensics').resolve()
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename is None:
            continue
        path = Path(filename).resolve()
        if path.suffix == '.py' and path.is_relative_to(package) and path.is_file():
            paths.add(path)
    result = {}
    for path in sorted(paths):
        name = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        result[name] = dict(sha256=sha_file(path), bytes=path.stat().st_size)
    return dict(schema_version=SCHEMA_VERSION + '.executed_sources', files=result,
                meaning='imported local source closure; external dependencies reported by version')


def run(args):
    root = args.root.resolve()
    require((root / 'code' / 'forensics').is_dir(), 'project root does not contain code/forensics')
    sys.path.insert(0, str(root / 'code'))
    outputs = Outputs(args.output.resolve())
    start_time, start_usage = time.monotonic(), usage()
    phases = []
    started = datetime.now(timezone.utc).isoformat()

    def phase(name):
        phases.append(dict(phase=name, wall_s_since_start=time.monotonic() - start_time, rusage=usage()))

    try:
        import numpy as np
        from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig
        from forensics.sim.h5_bridge_surface_scope import audit_task_surface_scope

        config = WholeBridgeGeometryConfig(column_inventory_extra_limit=args.column_inventory_extra_limit)
        phase('public_modules_imported')
        geometry = WholeBridgeGeometry(config)
        phase('public_geometry_constructed')
        catalog = geometry.public_catalog()
        counts = Counter(t['task_kind'] for t in geometry.tasks.values())
        require(counts == {'severe': 6, 'inventory': 8, 'bearing': 20} and len(geometry.tasks) == 34,
                'whole-bridge registry differs from the frozen 6/8/20 task contract')
        require(len(catalog['component_ids']) == len(set(catalog['component_ids'])) == 28,
                'exactly 28 distinct target components required')
        require(all(t['engineering_completion_enabled'] is False for t in geometry.tasks.values()),
                'engineering completion is not enabled by public preflight')
        outputs.write('catalog.json', catalog)
        diagnostics = geometry.diagnostics()
        outputs.write('geometry_diagnostics.json', diagnostics)
        reachable = reachable_nodes(geometry)
        unreachable_actions = sorted(aid for aid, a in geometry.actions.items() if a['node_id'] not in reachable)
        require(unreachable_actions == diagnostics['unreachable_action_ids'], 'two public reachability checks disagree')
        opportunities = task_opportunities(geometry, reachable)
        outputs.write('task_opportunities.json', opportunities)
        bearings = bearing_opportunities(geometry, reachable)
        outputs.write('bearing_opportunities.json', bearings)
        phase('catalog_routes_and_opportunities_written')
        scope = audit_task_surface_scope(geometry.geometry, geometry.tasks)
        require(scope['task_count'] == 34 and scope['unique_target_surface_count'] == 28,
                'surface scope registry differs from physical target count')
        require(len(scope['reference_only_surface_ids']) == 20, 'all twenty reference faces must stay outside target area')
        require(math.isclose(scope['physical_area_m2'], catalog['physical_scope_area_m2'], abs_tol=1e-8, rel_tol=1e-10),
                'surface classification lost or duplicated physical target area')
        # Surface topology and current catalog support remain separate axes.
        for tid, task in scope['tasks'].items():
            opportunity = opportunities['tasks'][tid]
            opportunity['scope_class_opportunity'] = {}
            for name in task['area_by_class_m2']:
                samples = {pid: row for pid, row in task['samples'].items() if row['classification'] == name}
                opportunity['scope_class_opportunity'][name] = dict(
                    sample_count=len(samples), area_m2=math.fsum(p['area_m2'] for p in samples.values()),
                    qualified_sample_count=sum(opportunity['points'][pid]['distinct_qualified_pose_count'] > 0 for pid in samples),
                    area_with_qualified_pose_m2=math.fsum(p['area_m2'] for pid, p in samples.items()
                                                        if opportunity['points'][pid]['distinct_qualified_pose_count'] > 0))
        outputs.write('surface_scope.json', scope)
        # The joint table is separate, so the earlier support-only file remains immutable.
        outputs.write('scope_opportunity_crosscheck.json', dict(schema_version=SCHEMA_VERSION + '.scope_opportunities',
            tasks={tid: value['scope_class_opportunity'] for tid, value in opportunities['tasks'].items()},
            topology_not_derived_from_catalogue=True, visibility_not_equated_with_external_surface=True))
        phase('public_surface_scope_written')
        source_records = sources(root)
        outputs.write('source_manifest.json', source_records)
        scope_summary = {key: scope[key] for key in ('task_count', 'unique_target_surface_count', 'physical_area_m2',
                         'physical_area_by_class_m2', 'reference_only_surface_ids', 'unique_surface_grid_rule')}
        summary = dict(schema_version=SCHEMA_VERSION, status='PASS_PUBLIC_REGISTRY_PREFLIGHT', started_utc=started,
            completed_utc=datetime.now(timezone.utc).isoformat(), configuration=asdict(config),
            task_count=len(geometry.tasks), task_counts=dict(counts), component_count=len(catalog['component_ids']),
            action_count=len(geometry.actions), node_count=len(geometry.nodes),
            directed_edge_count=sum(map(len, geometry.adjacency.values())), reachable_node_count=len(reachable),
            unreachable_node_count=len(geometry.nodes) - len(reachable), unreachable_action_ids=unreachable_actions,
            zero_candidate_task_ids=diagnostics['tasks_without_actions'], global_start_node=geometry.start,
            physical_platform_count=1, platform_id=geometry.agent.agent_id,
            catalog_semantic_sha256=catalog['catalog_sha256'], catalog_json_bytes=outputs.artifacts['catalog.json']['bytes'],
            artifacts=dict(outputs.artifacts), surface_scope=scope_summary,
            source_count=len(source_records['files']), public_geometry_only=True,
            no_private_world_generated=True, no_observation_generated=True, no_sh_inference_executed=True,
            nominal_opportunity_is_not_continuous_completeness=True, reference_poses_are_not_independent_evidence=True,
            engineering_grade=None, engineering_grade_status='NOT_ASSESSED', full_task_complete=False,
            safety_assessment=None, completion_claim=None, scientific_method_effectiveness_assessed=False,
            output_ceiling_bytes=MAX_OUTPUT_BYTES,
            interpretation='registry, finite public geometry and scale diagnostics only; gaps do not fail or remove obligations')
        outputs.write('public_preflight.json', summary)
        phase('summary_written')
        resource_record = dict(schema_version=SCHEMA_VERSION + '.resources', process_scope='this worker only',
            started_utc=started, wall_s=time.monotonic() - start_time,
            start_rusage=start_usage, final_rusage=usage(), phase_snapshots=phases,
            python_version=platform.python_version(), numpy_version=np.__version__, platform=platform.platform(),
            simulation_time_s=None, actual_observation_count=0, private_world_count=0,
            note='rusage is not the outer bounded-launcher receipt; final manifest serialization is outside this snapshot')
        outputs.write('resource_usage.json', resource_record)
        outputs.write('manifest.json', dict(schema_version=SCHEMA_VERSION + '.artifact_manifest',
            artifacts=dict(outputs.artifacts), total_listed_bytes=outputs.bytes,
            manifest_excludes_itself=True, hard_output_ceiling_bytes=MAX_OUTPUT_BYTES,
            no_private_artifacts=True))
        require(outputs.bytes < 5 * 1024 ** 3, 'aggregate public output reached 5 GiB')
        print(json.dumps(dict(status=summary['status'], output=str(outputs.directory), tasks=34,
                              components=28, actions=len(geometry.actions), bytes=outputs.bytes,
                              catalog_semantic_sha256=catalog['catalog_sha256']), ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        # Never overwrite partial evidence or silently retry a failed build.
        failure = dict(schema_version=SCHEMA_VERSION + '.failure', status='FAILED',
                       exception_type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(),
                       wall_s=time.monotonic() - start_time, rusage=usage(), phases=phases,
                       completed_artifacts=dict(outputs.artifacts), automatic_retry_performed=False)
        if outputs.bytes < MAX_OUTPUT_BYTES - 1024 * 1024:
            try:
                outputs.write('failure.json', failure)
            except Exception:
                pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output', type=Path, required=True, help='New output directory; existing directories are refused.')
    parser.add_argument('--column-inventory-extra-limit', type=int, default=0,
                        help='Frozen public-grid additions per column, 0 by default; never tuned using private instances.')
    args = parser.parse_args()
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
