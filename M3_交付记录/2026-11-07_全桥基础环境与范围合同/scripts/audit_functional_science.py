#!/usr/bin/env python3
"""Audit archived truth, public external centres and main/refined agreement.

No worlds, candidate graphs, observations or SH integrations are constructed.
Surface classification reuses the production analytic classifier; it is not an
independent CAD/Boolean-solid algorithm. The general artifact audit separately
checks physical actions, provenance, costs and paths.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
VERSION = 'h5.whole_bridge_functional_science_audit.v1'
EPISODES = ('fixed_34_tasks', 'compiled_policy_48')
TOLERANCE = 1e-9
LEAF_COUNT = 439
MEMORY_LIMIT = 4 * 1024**3
CPU_LIMIT = 200
NULL_GRADES = {'engineering_grade', 'damage_grade', 'bridge_grade', 'severity_grade',
               'component_grade', 'whole_bridge_grade', 'whole_bridge_risk',
               'bridge_risk', 'safety_assessment', 'bridge_event_probability', 'completion_claim'}


def need(value, message):
    if not value:
        raise ValueError(message)


def bounded_resources():
    """Only tighten inherited limits; an outer runner remains authoritative."""
    limits = {}
    for name, kind, requested in (('address_space_bytes', resource.RLIMIT_AS, MEMORY_LIMIT),
                                   ('cpu_seconds', resource.RLIMIT_CPU, CPU_LIMIT)):
        soft, hard = resource.getrlimit(kind)
        effective = min([requested] + [v for v in (soft, hard) if v != resource.RLIM_INFINITY])
        resource.setrlimit(kind, (effective, hard))
        limits[name] = effective
    return limits


def load(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def file_sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for part in iter(lambda: handle.read(1024**2), b''):
            value.update(part)
    return value.hexdigest()


def semantic_sha(value):
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    for part in encoder.iterencode(value):
        digest.update(part.encode())
    digest.update(b'\n')
    return digest.hexdigest()


def without_observation_audits(value):
    if isinstance(value, dict):
        return {key: without_observation_audits(child) for key, child in value.items()
                if key != 'observation_audits'}
    if isinstance(value, list):
        return [without_observation_audits(child) for child in value]
    return value


def grades_disabled(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in NULL_GRADES:
                need(child is None, 'engineering grade/risk/completion must remain null: ' + key)
            if key in {'full_task_complete', 'engineering_completion_enabled', 'bridge_probability_enabled',
                       'engineering_completion_assessed', 'engineering_sufficiency_assessed'}:
                need(child is False, 'engineering completion must remain disabled: ' + key)
            if key.endswith('_grade_status'):
                need(child == 'NOT_ASSESSED', 'grade status must remain NOT_ASSESSED')
            if key == 'grade_contract':
                need(child.get('enabled') is False and child.get('status') == 'NOT_ASSESSED',
                     'grade contract is not disabled')
            grades_disabled(child)
    elif isinstance(value, list):
        for child in value:
            grades_disabled(child)


def probability_leaves(posterior):
    """Stdlib extraction matching h5_component_core._probability_leaves."""
    need(posterior.get('status') == 'ok', 'archived SH posterior unavailable')
    result = {'component/' + name: posterior['global'][name]
              for name in ('any_event', 'branch_structural', 'source_degraded')}
    result.update({'branch_source/' + name: value for name, value in posterior['global']['branch_source'].items()})
    for pid, row in posterior['patches'].items():
        for name in ('event', 'eligible', 'mimic'):
            result[pid + '/' + name] = row[name]
    need(len(result) == LEAF_COUNT, 'archived posterior does not have all 439 probability leaves')
    need(all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
             for value in result.values()), 'archived probability leaf is not finite and bounded')
    return result


def snapshot_numerical_refs(snapshot, references):
    need(len(snapshot['components']) == 6, 'six severe components required in every archived state')
    for cid, component in snapshot['components'].items():
        ref = component.get('numerical_ref')
        need(component.get('current') is True and isinstance(ref, str), 'current archived numerical reference required')
        # Re-key the public mapped view to the frozen numerical coordinate names.
        leaves = probability_leaves(component['posterior'])
        canonical = {}
        for key, value in leaves.items():
            if key.startswith(cid + ':'):
                key = 'P2_C1' + key[len(cid):]
            canonical[key] = value
        proof = dict(component_id=cid, probabilities_sha256=semantic_sha(canonical),
                     comparison=component['numerical_validation'])
        if ref in references:
            need(references[ref] == proof, 'one numerical reference changed its public probability content')
        else:
            references[ref] = proof


def audit_numerical(archive, references, expected_views):
    views = archive.get('views')
    need(isinstance(views, dict) and set(views) == set(references), 'numerical archive/reference set differs')
    need(len(views) == expected_views, 'archived numerical view count differs from initial and severe-update counts')
    rows, worst_all, comparisons = [], 0., 0
    by_component = Counter()
    for ref, view in sorted(views.items()):
        validation = view['numerical_validation']
        declaration = validation['comparison']
        main = probability_leaves(view['canonical_posterior'])
        refined = probability_leaves(validation['refined'])
        need(set(main) == set(refined), 'main/refined probability identities differ')
        delta = {name: abs(main[name] - refined[name]) for name in main}
        worst = max(delta, key=delta.get)
        maximum = delta[worst]
        need(maximum <= TOLERANCE, 'main/refined archived probabilities differ by more than 1e-9')
        need(declaration.get('status') == 'PASS' and declaration.get('probability_leaf_count') == LEAF_COUNT,
             'declared main/refined status/count differs')
        need(declaration.get('threshold') == TOLERANCE, 'declared refinement threshold differs')
        need(declaration.get('max_probability_absolute_difference') == maximum,
             'declared maximum probability difference differs from archived values')
        declared_worst = declaration.get('worst_probability_path')
        need(declared_worst in delta and delta[declared_worst] == maximum,
             'declared worst probability path is not a maximum')
        proof = references[ref]
        need(proof['component_id'] == view['component_id'] and proof['comparison'] == declaration,
             'public reference component/comparison differs from numerical archive')
        need(proof['probabilities_sha256'] == semantic_sha(main), 'public posterior differs from archived main probabilities')
        need(ref == view['component_id'] + ':' + validation['input_sha256'], 'numerical reference input identity differs')
        payload = view['projection']['payload']
        need(semantic_sha(payload) == validation['input_sha256'], 'archived numerical input hash differs')
        counts = Counter(row['patch_id'] for row in view['reports'])
        need(set(counts) <= set(view['report_counts']), 'archived report references an unregistered position')
        need(view['report_counts'] == {pid: counts[pid] for pid in view['report_counts']},
             'archived numerical report counters differ from retained reports')
        need(len(view['report_counts']) == 144 and len(payload['reports']) == len(view['reports']),
             'archived complete position/report counts differ')
        comparisons += len(delta)
        by_component[view['component_id']] += 1
        worst_all = max(worst_all, maximum)
        rows.append(dict(numerical_ref=ref, component_id=view['component_id'], probability_leaves=LEAF_COUNT,
                         report_count=len(view['reports']), maximum_absolute_difference=maximum,
                         worst_probability_path=declared_worst))
    return dict(status='PASS', archived_views=len(views), expected_views=expected_views,
                views_by_component=dict(by_component), probability_pairs_compared=comparisons,
                maximum_absolute_difference=worst_all, threshold=TOLERANCE, views=rows,
                archived_main_refined_agreement_checked=True, numerical_integrations_rerun=False)


def audit_truth(initial, final, registry, geometry, classify, classifier_version):
    hashes = {}
    for name in ('inventory', 'bearings', 'worlds'):
        before = without_observation_audits(initial[name])
        after = without_observation_audits(final[name])
        need(before == after, 'initial/final static private truth differs: ' + name)
        hashes[name] = semantic_sha(before)
    before = without_observation_audits(initial['mixed_world'])
    after = without_observation_audits(final['mixed_world'])
    need(before == after, 'initial/final mixed world truth/configuration/fixed bias differs')
    for record in (initial, final):
        need(record['inventory'] == record['mixed_world']['inventory']
             and record['bearings'] == record['mixed_world']['bearings'], 'private top-level truth aliases differ')
    domain = final['mixed_world']['inventory_truth_scope']
    need(domain['truth_domain'] == 'public_external_centres' and domain['classification'] == 'external', 'unsupported truth domain')
    need(domain['classifier_version'] == classifier_version, 'production classifier version differs from archive')
    need(domain['nonexternal_fixtures_allowed'] is False and domain['candidate_support_conditioned'] is False
         and domain['count_model_area_scaled'] is False, 'external truth generation contract differs')
    tolerance = domain['tolerance_m']
    need(type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance > 0, 'invalid classifier tolerance')
    inventory, total_categories, identities = {}, Counter(), set()
    inv_tasks = {t['component_id']: t for t in registry.values() if t['task_kind'] == 'inventory'}
    bearing_tasks = {t['component_id']: t for t in registry.values() if t['task_kind'] == 'bearing'}
    severe_tasks = {t['component_id']: t for t in registry.values() if t['task_kind'] == 'severe'}
    need(set(final['inventory']) == set(inv_tasks) and len(inv_tasks) == 8, 'eight inventory obligations differ')
    need(set(final['bearings']) == set(bearing_tasks) and len(bearing_tasks) == 20, 'twenty bearing obligations differ')
    need(set(final['worlds']) == set(severe_tasks) and len(severe_tasks) == 6, 'six severe truth worlds differ')
    for cid, row in sorted(final['inventory'].items()):
        surface_id = inv_tasks[cid]['surface_id']
        categories = Counter()
        for instance in row['instances']:
            need(instance['truth_id'] not in identities, 'duplicate private instance identity')
            identities.add(instance['truth_id'])
            need(instance['component_id'] == cid and instance['surface_id'] == surface_id, 'instance surface ownership differs')
            need(instance.get('mechanism_fixture_exception') is None, 'nonexternal mechanism fixture is forbidden')
            stored = instance['surface_scope']
            replay = classify(geometry, surface_id, instance['uv_m'], tolerance_m=tolerance)
            need(stored['schema_version'] == classifier_version and stored['tolerance_m'] == tolerance,
                 'stored instance classifier metadata differs')
            need(stored['classification'] == replay['classification'] == 'external', 'private instance centre is not public external')
            need(not replay['other_solid_ids'], 'external centre has an unresolved other-solid relation')
            categories[instance['category']] += 1
        total_categories.update(categories)
        inventory[cid] = dict(surface_id=surface_id, true_instances=len(row['instances']),
                              categories=dict(categories), all_centres_external=True)
    severe = {}
    for cid, row in sorted(final['worlds'].items()):
        need(set(row['cells']) == set(severe_tasks[cid]['full_scope_patch_ids']) and len(row['cells']) == 144,
             'severe full truth denominator differs')
        need(all(type(cell['b']) is bool for cell in row['cells'].values()), 'severe truth event is not Boolean')
        severe[cid] = dict(true_positions=144, true_positive_positions=sum(cell['b'] for cell in row['cells'].values()),
                           latent_branch=row['branch'])
    for cid, row in final['bearings'].items():
        need(row['reference_id'] == bearing_tasks[cid]['reference_id'], 'bearing truth reference differs')
        need(all(type(row[prop]) in (int, float) and math.isfinite(row[prop]) for prop in ('offset_m', 'gap_m')),
             'bearing numeric truth is not finite')
        need(row['gap_m'] >= 0, 'bearing true gap is negative')
    return dict(status='PASS', static_truth_sha256=hashes, initial_final_truth_identical=True,
                excluded_volatile_key='observation_audits', inventory=inventory,
                inventory_true_instances=len(identities), inventory_categories=dict(total_categories),
                bearing_assets=len(bearing_tasks), bearing_true_properties=2*len(bearing_tasks),
                severe=severe, severe_true_positions=sum(v['true_positions'] for v in severe.values()),
                severe_true_positive_positions=sum(v['true_positive_positions'] for v in severe.values()),
                production_classifier_recheck=True, independent_cad_algorithm=False,
                classifier_version=classifier_version, tolerance_m=tolerance,
                hidden_labels_used_to_change_public_scope=False)


def audit_episode(directory, catalog, geometry, classify, classifier_version):
    started = time.process_time()
    paths = {name: directory / (name + '.json.gz')
             for name in ('public', 'initial_private', 'private', 'numerical', 'scores')}
    need(all(path.is_file() for path in paths.values()), 'required completed science artifacts missing: ' + str(directory))
    initial, final = load(paths['initial_private']), load(paths['private'])
    public = load(paths['public'])  # Exactly one public-episode load; released before numerical/scores.
    need(public['run_status'] == 'PASS', 'public episode is not technically complete')
    task = public['start']['task']
    need(task['geometry_catalog_sha256'] == catalog['catalog_sha256'], 'episode uses a different final public geometry catalog')
    need(task['observation_details']['inventory_truth_scope'] == final['mixed_world']['inventory_truth_scope'],
         'public/private inventory truth-domain contract differs')
    grades_disabled(public)
    truth = audit_truth(initial, final, task['registry'], geometry, classify, classifier_version)
    references = {}
    snapshot_numerical_refs(public['start']['snapshot'], references)
    updates = 0
    action_counts, kind_counts, observation_counts = Counter(), Counter(), Counter()
    step = None
    for step in public['actions']:
        action_counts[step['execution']['task_id']] += 1
        kind_counts[step['execution']['task_kind']] += 1
        for observation in step['observations']:
            observation_counts[observation['task_kind']] += 1
        if step['execution']['task_kind'] == 'severe' and step['reports']:
            updates += 1
        snapshot_numerical_refs(step['snapshot'], references)
    need(not public.get('external_events'), 'this bounded science audit expects no external delivery events')
    snapshot_numerical_refs(public['end']['snapshot'], references)
    episode_id, action_count = public['episode_id'], len(public['actions'])
    counts = dict(actions=action_count, task_action_counts=dict(action_counts),
                  action_counts_by_track=dict(kind_counts), observation_counts_by_track=dict(observation_counts),
                  severe_updates_with_reports=updates)
    registry = {tid: dict(task_kind=row['task_kind'], component_id=row['component_id'])
                for tid, row in task['registry'].items()}
    del public, task, initial, final, step
    gc.collect()
    numerical = load(paths['numerical'])
    numerical_result = audit_numerical(numerical, references, expected_views=6+updates)
    del numerical, references
    gc.collect()
    scores = load(paths['scores'])
    grades_disabled(scores)
    need(scores.get('status') == 'PASS' and scores.get('adapter_schema_version') == 'h5.whole_bridge_functional_evaluation.v1',
         'final score does not declare the whole-bridge PASS adapter')
    need(scores.get('truth_domain') == 'public_external_centres' and scores.get('all_truth_instances_in_declared_domain_counted') is True,
         'score instance denominator domain differs')
    need(scores['episode_id'] == episode_id and scores['action_count'] == action_count
         and scores['task_action_counts'] == dict(action_counts), 'score basic execution counts differ')
    terminal = scores['terminal']
    for tid, summary in terminal['inventory']['tasks'].items():
        cid = registry[tid]['component_id']
        need(summary['true_instance_count'] == truth['inventory'][cid]['true_instances'], 'score per-task inventory truth count differs')
    inv = terminal['inventory']['overall']
    if inv is not None:
        need(inv['true_instance_count'] == truth['inventory_true_instances'], 'score inventory truth total differs')
    bearing = terminal['bearings']['overall']
    need(bearing['registered_asset_count'] == truth['bearing_assets']
         and bearing['required_property_count'] == truth['bearing_true_properties'], 'score bearing denominator differs')
    for cid, summary in terminal['severe']['components'].items():
        need(summary['true_b_positions'] == truth['severe'][cid]['true_positive_positions'], 'score severe positive count differs')
    score_summary = dict(status=scores['status'], adapter_schema_version=scores['adapter_schema_version'],
        truth_domain=scores['truth_domain'], action_count=scores['action_count'],
        inventory_true_instances=None if inv is None else inv['true_instance_count'],
        bearing_assets=bearing['registered_asset_count'], required_bearing_properties=bearing['required_property_count'])
    del scores, terminal, inv, bearing
    gc.collect()
    return dict(episode_id=episode_id, status='PASS', truth=truth, numerical=numerical_result,
                archived_counts=counts, final_score_checks=score_summary,
                source_artifacts={name: dict(path=str(path), bytes=path.stat().st_size, sha256=file_sha(path))
                                  for name, path in paths.items()}, cpu_s=time.process_time()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--functional-dir', required=True, type=Path)
    parser.add_argument('--catalog', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    need(not args.output.exists(), 'output must be a new JSON receipt; overwrite is not allowed')
    limits = bounded_resources()
    start, cpu = time.monotonic(), time.process_time()
    result = dict(schema_version=VERSION, status='FAIL', resource_limits=limits, episodes=[],
                  engineering_grade=None, engineering_grade_status='NOT_ASSESSED',
                  grade_contract=dict(enabled=False, status='NOT_ASSESSED'),
                  new_world_sampling=False, new_numerical_integration=False,
                  whole_bridge_candidate_geometry_constructed=False,
                  production_classifier_recheck_is_not_independent_cad_algorithm=True)
    exit_code = 1
    try:
        sys.path.insert(0, str(ROOT / 'code'))
        from forensics.sim.bridge_geometry import build_bridge
        from forensics.sim.bridge_reference import DrawingBridgeConfig
        from forensics.sim.h5_bridge_surface_scope import classify_surface_point, VERSION as CLASSIFIER_VERSION
        catalog = load(args.catalog)
        need(semantic_sha({key: value for key, value in catalog.items() if key != 'catalog_sha256'}) == catalog['catalog_sha256'],
             'catalog semantic hash differs from stored final catalog hash')
        grades_disabled(catalog)
        geometry = build_bridge(DrawingBridgeConfig(**catalog['bridge_config']))
        result['catalog'] = dict(path=str(args.catalog), file_sha256=file_sha(args.catalog),
                                 catalog_sha256=catalog['catalog_sha256'])
        for name in EPISODES:
            result['episodes'].append(audit_episode(args.functional_dir / name, catalog, geometry,
                                                    classify_surface_point, CLASSIFIER_VERSION))
            gc.collect()
        result['status'] = 'PASS'
        exit_code = 0
    except Exception:
        result['failure'] = traceback.format_exc()
    result.update(cpu_s=time.process_time()-cpu, wall_s=time.monotonic()-start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(status=result['status'], output=str(args.output),
                         cpu_s=result['cpu_s'], peak_rss_kib=result['peak_rss_kib']), ensure_ascii=False))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
