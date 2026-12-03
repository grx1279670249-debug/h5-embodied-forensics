#!/usr/bin/env python3
"""Independent stdlib scheduler-comparison checks; never constructs a world.

User authorizes the next package and generation order. Numerical resource and
matrix choices are explicit operator settings, not quoted as user-specified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import resource
import time

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]
ARMS = ('N-S', 'P-S', 'M-S')
CONDITIONS = ('aligned', 'uniform', 'reversed')
PRIVATE_KEYS = frozenset(('seed', 'world_seed', 'global_world_seed', 'private_condition',
    'world_condition', 'generation_condition', 'distribution_condition', 'condition_id',
    'truth_id', 'true_instance_count', 'realized_truth', 'private_world', 'condition_label',
    'worlds', 'private', 'truth', 'remaining_instances'))


def need(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    path = Path(path)
    with (gzip.open(path, 'rt', encoding='utf8') if path.suffix == '.gz'
          else path.open(encoding='utf8')) as stream:
        return json.load(stream)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, sort_keys=True,
        indent=2, allow_nan=False)+'\n').encode()).hexdigest()


def verify_proposal(proposal=None, *, project_root=ROOT):
    p = load(PACKAGE/'proposal.json') if proposal is None else proposal
    need(p['schema'] == 'm3.rail_batch_scheduler_proposal.v1', 'proposal schema differs')
    need(p['task_count_main'] == 34 and p['main_bearing_properties'] == ['offset_m','gap_m']
         and p['main_bearing_obligations'] == 40, 'main task or property scope changed')
    need(p['primary_categories'] == ['crack','spall'] and p['prior_is_calibrated_probability'] is False,
         'prior targets or calibration claim changed')
    hot = p['hotspot']
    need(hot['bottom_width_m'] == 1 and hot['top_width_m'] == .5
         and hot['mid_connection_band_included'] is False and hot['azimuth_preference'] is None,
         'approved hotspot changed')
    arms = {a['id']:a for a in p['arms']}
    need(len(p['arms']) == len(arms) == 3 and set(arms) == set(ARMS), 'arm set differs')
    for arm, row in arms.items():
        need(row['priority_ratio'] == ([1,1] if arm[0]=='N' else [3,1]), 'arm priority changed')
        need(row['search_coverage'] == 'requested_nominal_plan', 'new coverage feedback mechanism introduced')
    s = p['scheduler']
    need(s['max_accepted_requests_per_visit'] == 8 and s['failures_count_toward_visit_cap'] is True
         and s['per_region_round_robin_pointer_persists'] is True and s['return_visits_allowed'] is True
         and s['changes_factual_last_task_id'] is False, 'scheduler contract changed')
    new=p['new_scheduler']
    need(new==dict(mode='rail_block4',scope='rail_span_only',preferred_consecutive_requests=4,
         per_side_hard_cap=False,region_max_accepted_requests=8,
         first_side='existing persistent zone task pointer',
         other_side_unavailable='continue current side if executable; retain true accepted-run count',
         accepted_failures_count=True,station_selection_rule='unchanged for identical public input',
         physical_last_task_id_modified=False), 'approved rail batching rule changed')
    need(p['new_main_episodes']==p['baseline_episodes']==36 and p['total_comparison_records']==72
         and p['new_independent_worlds']==0, 'historical reuse/new-world sample accounting differs')
    groups = {c['id']:c for c in p['world_conditions']}
    need(len(groups)==3 and set(groups)==set(CONDITIONS), 'world conditions differ')
    ratios = {'aligned':[3,1], 'uniform':[1,1], 'reversed':[1,3]}
    expected = set()
    for condition,c in groups.items():
        need(c['column_crack_spall_position_ratio']==ratios[condition]
             and c['private_evaluation_only'] is True and len(c['seeds'])==4,
             'world condition parameters differ')
        expected.update((condition,seed,arm) for seed in c['seeds'] for arm in ARMS)
    triples = [(r['private_condition'],r['seed'],r['arm']) for r in p['runs']]
    need(len(triples)==len(set(triples))==36 and set(triples)==expected, '36 registered runs differ')
    need({r[1] for r in triples}==set(range(2026111401,2026111413)) and p['worlds_independent']==12,
         'twelve preregistered independent seeds required')
    need(groups['aligned']['seeds']==list(range(2026111401,2026111405))
         and groups['uniform']['seeds']==list(range(2026111405,2026111409))
         and groups['reversed']['seeds']==list(range(2026111409,2026111413)), 'condition-to-seed registration changed')
    need(p['time_budget_s']==6332 and p['max_requests']==2263, 'main execution budget changed')
    rs = p['resources']
    need(rs['new_cpu_cap_s']==432000 and rs['new_cpu_cap_h']==120
         and sum(rs['initial_partition_h'].values())==120 and rs['max_concurrency']==16
         and rs['worker_threads']==1 and rs['forecast_margin']==1.25, 'resource scope changed')
    need(rs['main_worker_cpu_limit_s']==14400 and rs['audit_worker_cpu_limit_s']==7200
         and rs['analysis_worker_cpu_limit_s']==1200,
         'per-worker CPU ceiling changed')
    need(rs['initial_partition_h']==dict(preparation_fixtures_and_probe=8,main=80,
         audit_analysis_delivery=30,orchestration_auxiliary_contingency=2)
         and rs['main_worker_memory_gib']==12 and rs['audit_worker_memory_gib']==8
         and rs['analysis_worker_memory_gib']==6 and rs['new_storage_limit_gib']==16,
         'resource partition or address-space/storage ceilings changed')
    need(rs['max_technical_retries']==2 and rs['no_scientific_or_seed_changes_on_retry'] is True,
         'retry contract changed')
    source = p['base_declared_plan']; path = project_root/source['path']
    need(file_sha(path)==source['sha256'], 'approved base declaration changed')
    old = load(path)
    need(old['world_config']==p['base_world_config'] and old['geometry_config']==p['base_geometry_config'],
         'base configuration differs from frozen reference')
    protected = []
    for rel, sha in p['old_source_protection'].items():
        need(file_sha(project_root/rel)==sha, 'protected old source changed: '+rel)
        protected.append(rel)
    ref=p['baseline_reuse']['index'];relative=Path(ref['path'])
    need(not relative.is_absolute() and '..' not in relative.parts,'unsafe baseline index path')
    index_path=(project_root/relative if relative.parts[0]=='M3_交付记录' else PACKAGE/relative)
    need(file_sha(index_path)==ref['sha256'],'signed baseline index changed')
    index=load(index_path)
    need(index['status']=='PASS' and index['baseline_scheduler_mode']=='baseline'
         and index['old_results_are_reused_not_rerun'] is True, 'historical baseline reuse scope differs')
    oldrows={(r['private_condition'],r['seed'],r['arm']) for r in index['entries']}
    need(len(index['entries'])==36 and oldrows==expected,'historical baseline pair registration differs')
    need(index['shared_production_sha256']==p['shared_production_sha256'], 'shared production source set differs')
    for rel,sha in p['shared_production_sha256'].items():
        need(file_sha(project_root/rel)==sha,'shared scientific production source changed: '+rel)
    need(file_sha(PACKAGE/'实施规格.md')==p['spec_sha256'], 'frozen execution specification bytes changed')
    auth=load(PACKAGE/'授权记录.json')
    need(auth['status']=='AUTHORIZED' and auth['approved_proposal_sha256']==file_sha(PACKAGE/'proposal.json')
         and auth['spec_sha256']==p['spec_sha256'] and auth['numeric_choices_not_quoted_as_user_words'] is True,
         'scope authorization or numerical-choice attribution differs')
    need(p['generation_order']==['freeze_public_geometry_scenario_rules_and_all_prior_variants',
         'draw_private_world','generate_observations_only_after_actual_actions'], 'generation order changed')
    need(p['x_branch']['mandatory_for_package_acceptance'] is False and p['x_branch']['in_main_comparison'] is False
         and p['x_branch']['reused_accepted_branch'] is True, 'new x experiments entered location-only package')
    return dict(status='PASS', registered_main_combinations=36, independent_worlds=12,
                worlds_previously_seen=True,new_independent_worlds=0,historical_baseline_runs_reused=36,
                scheduler_mode='rail_block4',baseline_index_sha256=ref['sha256'],
                protected_old_sources=protected, private_condition_labels=list(CONDITIONS),
                proposal_sha256=file_sha(PACKAGE/'proposal.json'), authorization_assessed=True,
                numeric_resource_and_matrix_choices='explicit operator bounds under user start authorization')


def reject_private(value, seeds=(), path='$'):
    """Schema/identifier isolation, not an adversarial execution sandbox."""
    if isinstance(value, dict):
        bad = set(value) & PRIVATE_KEYS
        need(not bad, 'private realized state field at '+path+': '+str(sorted(bad)))
        for key, child in value.items():
            reject_private(child, seeds, path+'.'+key)
    elif isinstance(value, (list,tuple)):
        for i,child in enumerate(value): reject_private(child,seeds,path+f'[{i}]')
    elif isinstance(value, str):
        need(not any(str(seed) in value for seed in seeds), 'private seed appears in public text at '+path)
        if path.endswith(('_id','.id','_root')):
            tokens = value.lower().replace(':','_').replace('-','_').split('_')
            need(not(set(tokens)&set(CONDITIONS)), 'world condition in public identifier at '+path)
    elif isinstance(value, float):
        need(math.isfinite(value), 'nonfinite public value at '+path)
        need(value not in seeds, 'private seed appears as public numeric value at '+path)
    elif type(value) is int:
        need(value not in seeds, 'private seed appears as public numeric value at '+path)


def verify_episode_contract(plan, task, private, proposal, *, role=None):
    role = plan.get('execution_role') if role is None else role
    need(role in ('main','fixture','probe'), 'explicit execution_role required')
    need(plan['arm'] in ARMS and plan['private_condition'] in CONDITIONS, 'unknown private arm/condition')
    need(plan['world_config']==proposal['base_world_config']
         and plan['geometry_config']==proposal['base_geometry_config'], 'episode changed frozen base configuration')
    need(plan['proposal_sha256']==file_sha(PACKAGE/'proposal.json'), 'episode proposal SHA mismatch')
    if role=='main':
        triple=(plan['private_condition'],plan['seed'],plan['arm'])
        registered={(r['private_condition'],r['seed'],r['arm']) for r in proposal['runs']}
        need(triple in registered, 'unregistered main world/arm')
        need(plan['config']==dict(time_budget_s=6332,max_actions=2263), 'main budget changed')
        need(plan.get('scheduler_mode')=='rail_block4', 'main run must use new rail-block scheduler')
        need(isinstance(plan.get('baseline_episode_id'),str) and plan['baseline_episode_id']
             and isinstance(plan.get('baseline_evidence_sha256'),str)
             and len(plan['baseline_evidence_sha256'])==64, 'main run missing signed historical pair binding')
    else:
        need(plan['seed'] not in {r['seed'] for r in proposal['runs']}, 'main seed used during preparation')
        need(plan.get('scheduler_mode') in ('baseline','rail_block4'), 'unknown preparation scheduler mode')
    registry=task['registry']
    need(len(registry)==34 and Counter(t['task_kind'] for t in registry.values())
         == {'severe':6,'inventory':8,'bearing':20}, 'task registry changed')
    need(all(t['required_properties']==['offset_m','gap_m'] for t in registry.values()
             if t['task_kind']=='bearing'), 'x or other properties leaked into main environment')
    need(task['observation_contract']==proposal['base_world_config'], 'public observer changed')
    need(task['time_budget_s']==plan['config']['time_budget_s']
         and task['max_actions']==plan['config']['max_actions'], 'public/private execution budget differs')
    need(private['global_world_seed']==plan['seed'], 'private world seed mismatch')
    reject_private(task, (plan['seed'],))
    return dict(status='PASS',execution_role=role,scheduler_mode=plan['scheduler_mode'],main_scope_34_tasks=True,bearing_yz_obligations=40,
                public_condition_seed_isolation=True,no_worlds_generated=True)


def verify_paired_worlds(receipts, proposal):
    expected={(r['private_condition'],r['seed'],r['arm']) for r in proposal['runs']}
    seen=set();by_seed=defaultdict(set)
    for d in receipts:
        c=d['contract'];triple=(c['private_condition'],c['seed'],c['arm'])
        need(d['status']=='PASS' and triple in expected and triple not in seen,
             'matrix receipt failed, duplicated or unregistered')
        need(c.get('scheduler_mode')=='rail_block4' and d['baseline']['status']=='PASS'
             and d['baseline']['static_private_sha256']==d['truth']['static_private_object_sha256'],
             'new matrix entry lacks its signed unchanged-scheduler pair')
        seen.add(triple);by_seed[c['seed']].add(d['truth']['static_private_object_sha256'])
    need(seen==expected, 'matrix not complete')
    need(len(by_seed)==12 and all(len(v)==1 for v in by_seed.values()), 'same-world arm truth differs')
    return dict(status='PASS',receipts=36,independent_worlds=12,worlds_previously_seen=True,
                new_scheduler_runs=36,historical_baseline_runs_reused=36,independent_unseen_test_claimed=False,
                static_world_sha256={str(s):next(iter(v)) for s,v in sorted(by_seed.items())})


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--matrix-receipts',type=Path);a=p.parse_args();t=time.process_time()
    need(not a.output.exists(), 'output already exists')
    try:
        result=verify_proposal()
        if a.matrix_receipts:
            result['paired_worlds']=verify_paired_worlds([load(f) for f in sorted(a.matrix_receipts.glob('*.json'))],load(PACKAGE/'proposal.json'))
    except Exception as e:result=dict(status='FAIL',error_type=type(e).__name__,error=str(e))
    result['cpu_s']=time.process_time()-t;result['script_sha256']=file_sha(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:result.get(k) for k in ('status','cpu_s','error')},ensure_ascii=False))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
