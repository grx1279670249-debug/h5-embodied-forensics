#!/usr/bin/env python3
"""Archive-only full audit for the approved four-arm column-priority pilot.

Policy replay uses the production selector; coverage masks, request accounting,
priority arithmetic and source bindings receive separate checks. No simulator,
world sampling or posterior integration is called by this script.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gc
import importlib.util
import json
import math
from pathlib import Path
import resource
import sys
import time
import traceback

HERE=Path(__file__).resolve(); ROOT=HERE.parents[3]; PACKAGE=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from verify_contracts import need,load,file_sha,digest,reject_private,verify_episode_contract


def old_audit_module():
    directory=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略/正式核查_2026-11-11/scripts'
    sys.path[:0]=[str(ROOT/'code'),str(directory)]
    spec=importlib.util.spec_from_file_location('prior_pilot_frozen_archive_audit',directory/'audit_episode_science.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def verify_priority_table(task, table, classifications=None):
    """Independent arithmetic, given public geometric classifications."""
    need(table['schema_version']=='h5.column_inventory_location_priority.v1','priority schema differs')
    need(table['priority_sha256']==digest({k:v for k,v in table.items() if k!='priority_sha256'}),'priority SHA differs')
    need(table['categories']==['crack','spall'] and table['categories_share_one_area'] is True
         and table['calibrated_probability'] is False and table['nonexternal_obligations_retained'] is True,
         'priority scientific scope changed')
    need(table['bottom_width_m']==1 and table['top_width_m']==.5 and table['mid_connection_band_included'] is False
         and table['engineering_ratio']==[3,1] and table['neutral_ratio']==[1,1], 'hotspot rule changed')
    need(table['geometry_catalog_sha256']==task['geometry_catalog_sha256'], 'priority geometry differs')
    entries={tid:e for tid,e in task['registry'].items() if e['task_kind']=='inventory'
             and e['component_id'] in task['column_component_ids']}
    need(len(entries)==6 and set(table['tasks'])==set(entries),'priority used outside six column inventory tasks')
    class_rows={};points=0
    for tid,entry in entries.items():
        row=table['tasks'][tid];patches=entry['patches'];height=task['surfaces'][entry['surface_id']]['height_m']
        need(set(row['patches'])==set(patches)==set(entry['full_scope_patch_ids']),'priority scope dropped positions')
        need(row['component_id']==entry['component_id'] and row['surface_id']==entry['surface_id']
             and row['height_m']==height,'priority ownership differs')
        class_rows[tid]={};raw={}
        for pid,p in patches.items():
            rec=row['patches'][pid];cls=rec['classification'];z=p['uv_m'][1]
            need(cls in ('external','solid_contact_or_covered','boundary_unknown'),'unknown public classification')
            if classifications is not None:need(cls==classifications[tid][pid],'prior class differs from actual public geometry')
            hot=(0<=z<=min(1.,height)) or (max(0.,height-.5)<=z<=height)
            need(rec['area_m2']==p['area_m2'] and rec['uv_m']==p['uv_m'] and rec['hotspot'] is hot,
                 'prior changes coordinates/areas/hotspot')
            need(rec['location_weight_neutral']==1 and rec['location_weight_engineering']==(3 if hot else 1)
                 and rec['scoring_domain'] is (cls=='external'), 'prior raw weight differs')
            raw[pid]=(p['area_m2'] if cls=='external' else 0.,3 if hot else 1)
            class_rows[tid][pid]=cls;points+=1
        area=math.fsum(a for a,w in raw.values());weighted=math.fsum(a*w for a,w in raw.values())
        need(area>0 and weighted>0, 'no public external scoring domain')
        need(math.isclose(row['external_area_m2'],area,rel_tol=1e-12,abs_tol=1e-12)
             and math.isclose(row['weighted_external_area_m2'],weighted,rel_tol=1e-12,abs_tol=1e-12), 'priority area normalization differs')
        for pid,(a,w) in raw.items():
            rec=row['patches'][pid]
            need(math.isclose(rec['pi_N'],a/area,rel_tol=1e-12,abs_tol=1e-14)
                 and math.isclose(rec['pi_P'],a*w/weighted,rel_tol=1e-12,abs_tol=1e-14),'normalized priority differs')
    need(table['scope_classification_sha256']==digest(class_rows),'classification binding differs')
    return dict(status='PASS',column_tasks=6,registered_points=points,
                independent_weight_arithmetic=True,public_geometry_classification_checked=classifications is not None,
                calibrated_probability=False)


def independent_zones(task):
    stations=('A0','P1','P2','P3','A4');zones=[];x=[0.]
    for length in task['bridge_config']['spans_m']:x.append(x[-1]+length)
    for i,st in enumerate(stations):
        members=[tid for tid in task['scheduler_task_order'] if not task['registry'][tid]['component_id'].startswith('RAIL_')
                 and task['registry'][tid]['component_id'].startswith(st+'_')]
        need(members,'empty public station')
        zones.append(dict(zone_id='station:'+st,task_ids=members,rail_x_range=None))
        if i<4:zones.append(dict(zone_id=f'rail_span:{i}',task_ids=[tid for tid in task['scheduler_task_order']
            if task['registry'][tid]['component_id'].startswith('RAIL_')],rail_x_range=[x[i],x[i+1]]))
    return zones


def verify_sidecar_hash(state):
    need(state['sidecar_sha256']==digest({k:v for k,v in state.items() if k!='sidecar_sha256'}),'sidecar SHA differs')
    need(state['max_accepted_requests_per_visit']==8 and state['inventory_probability_assessed'] is False
         and state['engineering_completion_assessed'] is False,'sidecar scope differs')
    for ids in state['search_covered_patch_ids_by_task'].values():need(ids==sorted(set(ids)), 'duplicate or unsorted mask entries')


def verify_sidecar_transition(before, decision, step, after, task, arm):
    """Independent request count, persistent pointer and S/F mask equations."""
    verify_sidecar_hash(before);verify_sidecar_hash(after)
    need(before['arm']==after['arm']==decision['arm']==arm,'arm changed during execution')
    need(before['priority_sha256']==after['priority_sha256']==decision['priority_sha256'],'priority changed during execution')
    need(decision['choose_input_sidecar_sha256']==before['sidecar_sha256'],'choose used another caller sidecar')
    ex=step['execution'];index=ex['step_index'];zones=independent_zones(task)
    zone=zones[decision['zone_index']];tid=ex['task_id'];aid=ex['action_id']
    need(tid==decision['task_id'] and aid==decision['action_id'] and tid in zone['task_ids'],'chosen task outside bounded region')
    need(after['zone_index']==decision['zone_index'] and after['visit_index']==decision['visit_index'], 'observe changed active visit')
    orders={z['zone_id']:z['task_ids'] for z in zones}
    need(before['region_task_order_by_zone']==after['region_task_order_by_zone']==orders,'within-region task order changed')
    history=before['zone_transitions'];transitions=after['zone_transitions']
    need(transitions[:len(history)]==history,'past region transitions rewritten')
    zi,vi,n=before['zone_index'],before['visit_index'],before['accepted_requests_in_visit']
    for row in transitions[len(history):]:
        need(row['from_zone']==zi and row['visit_index']==vi and row['accepted_requests']==n
             and row['after_step']==before['last_accepted_step'],'region transition accounting differs')
        need(row['reason'] in ('accepted_request_visit_cap','no_legal_affordable_positive_search_or_review_action'),
             'unregistered region transition cause')
        if row['reason']=='accepted_request_visit_cap':need(n==8,'region request cap asserted prematurely')
        zi=(zi+1)%len(zones);vi+=1;n=0
    need((zi,vi,n)==(decision['zone_index'],decision['visit_index'],decision['accepted_requests_before']),
         'selected region/visit differs from transition history')
    need(after['last_accepted_step']==before['last_accepted_step']+1==index
         and after['accepted_requests_total']==before['accepted_requests_total']+1==index,'accepted request counter changed')
    need(0<=decision['accepted_requests_before']<8 and after['accepted_requests_in_visit']==decision['accepted_requests_before']+1<=8,
         'eight-request visit cap violated')
    need(decision['region_pointer_before']==before['next_task_index_by_zone'][zone['zone_id']], 'region pointer did not persist')
    pointers=dict(before['next_task_index_by_zone']);pointers[zone['zone_id']]=(zone['task_ids'].index(tid)+1)%len(zone['task_ids'])
    need(after['next_task_index_by_zone']==pointers,'unselected region pointer changed or selected pointer wrong')
    need(after['episode_id']==ex['episode_id']==step['snapshot']['episode_id'],'sidecar episode differs')
    need(before['episode_id'] in (None,after['episode_id']),'sidecar crosses episodes')
    covered={k:set(v) for k,v in before['search_covered_patch_ids_by_task'].items()}
    columns={k for k,e in task['registry'].items() if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    need(set(covered)==columns and set(after['search_covered_patch_ids_by_task'])==columns,'mask scope differs')
    if tid in covered and decision['request_mode']=='search':
        if arm[-1]=='S':covered[tid].update(task['actions'][aid]['qualified_patch_ids'])
        else:
            threshold=task['registry'][tid]['quality_min_inclusive']
            for obs in step['observations']:
                need(obs['status']=='completed' and obs['execution_id']==ex['id'] and obs['task_id']==tid,
                     'feedback mask used unexecuted observation')
                need(ex['processing_completed'] is True and ex['acquisition_success'] is True,
                     'feedback observation without successful processing')
                covered[tid].update(r['patch_id'] for r in obs['coverage'] if r['status']=='observed'
                                   and type(r.get('quality')) in (int,float) and math.isfinite(r['quality']) and r['quality']>=threshold)
    need(after['search_covered_patch_ids_by_task']=={k:sorted(v) for k,v in covered.items()},'nominal/actual mask evolution differs')
    return dict(mask_update_checked=True,visit_request_cap_checked=True,persistent_region_pointer_checked=True)


def verify_generation(private,task,condition,geometry,role):
    """Check recorded accepted draws, not resample private worlds or RNGs."""
    from forensics.sim.h5_bridge_surface_scope import classify_surface_point
    contract=private['mixed_world']['position_generation_contract']
    need(contract['condition']==condition and contract['condition_exposed_to_policy'] is False
         and contract['calibrated_engineering_probability'] is False,'private generation contract differs')
    ratios={'aligned':(3.,1.),'uniform':(1.,1.),'reversed':(1.,3.)}
    inside,outside=ratios[condition];columns=task['column_component_ids'];count=points=0
    for cid in columns:
        data=private['inventory'][cid];generation=data['generation'];instances=data['instances']
        if generation.get('mode')!='hurdle_count_with_constrained_continuous_position_density':
            need(role=='fixture','main/probe world replaced by arbitrary explicit inventory fixtures')
            continue
        count+=1
        need(generation['private_condition']==condition and generation['inside_outside_ratio']==list(ratios[condition])
             and generation['priority_band']==dict(bottom_m=1.,top_m=.5,azimuth_bias=False), 'private spatial condition changed')
        need(generation['catalogue_support_used'] is False and generation['private_truth_labels_used'] is False
             and generation['declared_count']==len(instances), 'generation selected worlds by opportunity/truth')
        audits=generation['placement_audits'];need(len(audits)==len(instances),'private placement audit missing')
        surface=geometry.geometry.surface(data['surface_id']);height=surface.height
        previous=[]
        for i,(instance,audit) in enumerate(zip(instances,audits)):
            uv=instance['uv_m'];hot=(0<=uv[1]<=min(1.,height)) or max(0.,height-.5)<=uv[1]<=height
            category=instance['category'];weight=(inside if hot else outside) if category in ('crack','spall') else 1.
            maximum=max(inside,outside) if category in ('crack','spall') else 1.;probability=weight/maximum
            need(audit['instance_index']==i and audit['category']==category and audit['in_priority_band'] is hot
                 and audit['accepted_weight']==weight and audit['acceptance_probability']==probability,
                 'accepted class/centre spatial weight differs')
            draw=audit['acceptance_uniform']
            need(draw is None if probability==1 else type(draw) in (int,float) and 0<=draw<probability,
                 'density rejection acceptance invalid')
            need(1<=audit['proposal_count']<=1024 and all(type(v) is int and v>=0 for v in audit['rejections'].values())
                 and sum(audit['rejections'].values())==audit['proposal_count']-1,'proposal/rejection accounting differs')
            actual=classify_surface_point(geometry.geometry,surface,uv,tolerance_m=generation['tolerance_m'])
            need(actual['classification']=='external' and actual==audit['accepted_external_scope'],
                 'accepted centre outside public external domain or classification altered')
            need(all(surface.distance_uv(uv,p)>=task['observation_contract']['inventory_min_centroid_separation_m']
                     for p in previous),'accepted centres violate common sequential spacing')
            previous.append(uv);points+=1
    if role in ('main','probe'):need(count==6,'natural six-column generator audit incomplete')
    return dict(status='PASS',natural_column_generators=count,accepted_instances_checked=points,
                accepted_density_and_scope_arithmetic_checked=True,rejection_history_rng_replayed=False,
                rust_uniform_proposals_with_shared_spacing_coupling=True)


def verify_runtime_sources(directory,plan,*,explicit_root=None,explicit_manifest=None):
    """Verify the actually recorded execution tree, not today's working tree."""
    path=directory/'source_binding.json';need(file_sha(path)==plan['source_binding_sha256'],'source binding file changed')
    binding=load(path);need(binding['before_world_generation'] is True,'run source binding was not before world generation')
    actual=Path(binding['environment']['execution_root']).resolve()
    anchor=next((p for p in (ROOT,*ROOT.parents) if p.name=='final_embodied_AI'),ROOT).resolve()
    if explicit_root is not None:
        need(actual==Path(explicit_root).resolve(),'explicit execution root differs from recorded run root')
    else:
        need(actual==anchor or anchor in actual.parents,'recorded execution tree is outside the trusted project')
    need(actual.is_dir(),'recorded execution tree is unavailable; supply its explicitly verified local root')
    def checked_file(rel,expected):
        relative=Path(rel);need(not relative.is_absolute() and '..' not in relative.parts,'unsafe source relative path')
        target=(actual/relative).resolve();need(actual in target.parents,'source symlink escapes execution tree')
        need(target.is_file() and file_sha(target)==expected,'run source differs: '+rel)
    for rel,expected in binding['files'].items():checked_file(rel,expected)
    necessary=('code/forensics/sim/h5_column_prior_world.py','code/forensics/sim/h5_column_prior_env.py',
               'code/forensics/policies/h5_column_prior_policy.py','code/forensics/inference/h5_column_inventory_priority.py')
    need(all(rel in binding['files'] for rel in necessary),'essential new production source missing from binding')
    need(Path(binding['new_env_source']).resolve()==(actual/necessary[1]).resolve(),'actually imported environment path differs')
    manifest_sha=binding.get('source_manifest_sha256');manifest_count=0
    if manifest_sha is not None:
        mp=Path(explicit_manifest) if explicit_manifest is not None else Path(binding.get('source_manifest_path',actual.parent/'source_manifest.json'))
        need(mp.is_file() and file_sha(mp)==manifest_sha,'original complete execution source manifest unavailable or changed')
        manifest=load(mp)
        for rel,expected in manifest['files'].items():checked_file(rel,expected)
        manifest_count=len(manifest['files'])
        need(manifest['file_count']==manifest_count,'complete execution manifest file count differs')
        need(all(manifest['files'].get(rel)==expected for rel,expected in binding['files'].items()),
             'run-time production source set differs from complete frozen manifest')
    else:need(plan['execution_role']!='main','main run missing complete source manifest')
    return dict(status='PASS',execution_root=str(actual),production_files_checked=len(binding['files']),
        complete_manifest_files_checked=manifest_count,source_binding_sha256=file_sha(path),
        complete_manifest_sha256=manifest_sha,recorded_environment=binding['environment'],
        before_world_source_identity_verified=True,current_worktree_substituted_for_execution_root=False)


def verify_replay_source_identity(runtime):
    """Current production modules used for replay must match the frozen run."""
    runroot=Path(runtime['execution_root']);checked=[]
    for name,module in sorted(sys.modules.items()):
        if not name.startswith('forensics.') or not getattr(module,'__file__',None):continue
        path=Path(module.__file__).resolve()
        if path.suffix!='.py':continue
        try:rel=path.relative_to(ROOT)
        except ValueError:raise ValueError('forensics replay import outside current audit tree: '+str(path))
        target=runroot/rel
        need(target.is_file() and file_sha(path)==file_sha(target),'replay production import differs from recorded run: '+str(rel))
        checked.append(str(rel))
    return dict(status='PASS',production_imports_checked=len(checked),paths=checked,
                new_auditor_is_separately_versioned=True)


def _sidecar_file(directory,index):
    return directory/'steps'/f'{index:04d}.policy.json.gz'


def stream_checks(old,public,directory,plan,g,priority):
    from forensics.policies.h5_column_prior_policy import ColumnPriorPolicy
    from forensics.sim.h5_inventory_review_geometry import ReviewOpportunityProvider
    task=public['start']['task'];previous=public['start']['snapshot']
    policy=ColumnPriorPolicy(task,priority,plan['arm']);provider=ReviewOpportunityProvider(g)
    refs={};old_components={};executed={cid:[] for cid in previous['components']}
    slim=[];acquisitions=[];last_sidecar=policy.snapshot();checks=Counter()
    metadata=load(directory/'episode_meta.json')
    initial=metadata['policy_initial'];need(initial==last_sidecar,'initial policy sidecar differs')

    def inspect(snapshot):
        for cid,comp in snapshot['components'].items():
            if old_components.get(cid) is comp:continue
            need(comp['current'] is True,'noncurrent severe posterior')
            actual=[old.normalize_report(r) for r in comp['reports']]
            need(actual==executed[cid],'severe posterior uses unexecuted report prefix')
            proof=dict(component_id=cid,posterior_sha256=old.sha(comp['posterior']),reports_sha256=old.sha(actual),
                report_counts=comp['report_counts'],comparison=comp['numerical_validation'],prior_sha256=comp['prior_sha256'])
            ref=comp['numerical_ref']
            if ref in refs:need(refs[ref]==proof,'numerical reference reused with changed content')
            else:refs[ref]=proof
            old_components[cid]=comp

    inspect(previous);reject_private(public['start'],(plan['seed'],));reject_private(priority,(plan['seed'],))
    for index,step in enumerate(public['actions'],1):
        decision=load(directory/'steps'/f'{index:04d}.decision.json.gz');side=load(_sidecar_file(directory,index))
        need(set(side)=={'before','after'},'explicit before/after policy archive required')
        need(side['before']==last_sidecar==policy.snapshot(),'sidecar chronology differs')
        before_factual_last=previous['execution'].get('last_task_id')
        quotes=old.quotes_for(g,previous);ops=provider.query(previous)
        again=policy.choose(previous,quotes,previous['review_state'],ops)
        need(again==decision and decision['status']=='chosen','public prior-policy decision replay differs at '+str(index))
        need(previous['execution'].get('last_task_id')==before_factual_last,'planner altered factual task history')
        need(decision['action_id']==step['execution']['action_id'],'decision/execution action mismatch')
        intent=step.get('request_intent')
        need((intent is None)==(decision.get('review_target_track_id') is None),'review/search intent differs')
        if intent is not None:
            need(intent['target_track_id']==decision['review_target_track_id']
                 and intent['target_snapshot_id']==decision['review_target_snapshot_id']
                 and intent['nominal_opportunity']==decision['nominal_review_opportunity'],'review target/source differs')
        after=policy.observe(step,decision);need(after==side['after'],'post-observation sidecar replay differs')
        verify_sidecar_transition(side['before'],decision,step,after,task,plan['arm'])
        reject_private(decision,(plan['seed'],));reject_private(step,(plan['seed'],));reject_private(after,(plan['seed'],))
        ex=step['execution']
        if ex['task_kind']=='severe':executed[ex['component_id']].extend(old.normalize_report(r) for r in step['reports'])
        slim.append(dict(execution=ex,observations=step['observations']))
        if step['acquisition'] is not None:acquisitions.append(step['acquisition'])
        inspect(step['snapshot']);previous=step['snapshot'];last_sidecar=after
        checks['decisions_replayed']+=1;checks['independent_sidecar_transitions']+=1
        del quotes,ops,again,side
    termination=public['controller_termination']
    if termination['status']=='terminated':
        again=policy.choose(previous,old.quotes_for(g,previous),previous['review_state'],provider.query(previous))
        need(again==termination,'terminal policy decision replay differs');checks['terminal_replayed']+=1
    else:
        need(termination['status'] in ('executor_ended','request_protection_limit'),'unexpected termination')
        if termination['status']=='request_protection_limit':need(len(slim)==task['max_actions'],'premature request-cap termination')
    need(policy.snapshot()==metadata['policy_final'],'final policy state differs')
    inspect(public['end']['snapshot']);facts=load(directory/'facts.json.gz');typed=load(directory/'typed_audit.json.gz')
    expected=[dict(s['execution'],frozen_observation_sha256=old.sha(s['observations'][0]) if s['observations'] else None) for s in slim]
    need(facts['executions']==expected and facts['acquisitions']==acquisitions,'physical/factual chain differs')
    need(facts['projection']==public['end']['snapshot']['factual_projection'],'terminal factual projection differs')
    source=old.legacy.check_source_chains(dict(actions=slim,external_events=public['external_events']),facts,typed)
    del facts,typed,expected,slim,acquisitions,policy,provider,previous,executed,old_components
    g.clear_route_cache();gc.collect()
    return refs,dict(status='PASS',**checks,exact_production_selector_replay=True,
                     independent_mask_and_quota_arithmetic=True,private_condition_seed_fields_absent=True,
                     independently_implemented_selector=False),source


def audit(directory,*,execution_root=None,source_manifest=None):
    old=old_audit_module();directory=Path(directory).resolve()
    proposal=load(PACKAGE/'proposal.json');plan=load(directory/'declared_plan.json')
    result=load(directory/'result.json');meta=load(directory/'episode_meta.json')
    need(result['status']=='PASS' and result['actions']==meta['steps'],'episode is incomplete')
    runtime=verify_runtime_sources(directory,plan,explicit_root=execution_root,explicit_manifest=source_manifest)
    count=meta['steps']
    for suffix in ('decision','policy','delta'):
        need(len(list((directory/'steps').glob('*.'+suffix+'.json.gz')))==count,'extra/missing '+suffix+' files')
    public=old.lazy_public(directory,episode_id=result['episode_id'],count=count,
        external_events=meta['external_events'],termination=meta['controller_termination'])
    need(not public['external_events'],'main pilot does not support external fixture deliveries')
    private=load(directory/'private.json.gz');initial=load(directory/'initial_private.json.gz')
    contract=verify_episode_contract(plan,public['start']['task'],private,proposal)
    contract.update(arm=plan['arm'],seed=plan['seed'],private_condition=plan['private_condition'])
    t=time.process_time();truth=old.audit_truth_records(initial,private,plan['seed']);del initial
    phases={'truth_initial_final':time.process_time()-t};t=time.process_time()
    g=old.AuditGeometry(old.WholeBridgeGeometryConfig(**plan['geometry_config']))
    task=public['start']['task'];need(g.public_catalog()['catalog_sha256']==task['geometry_catalog_sha256'],'public geometry differs')
    from forensics.inference.h5_component_core import ComponentBinding,build_component_priors
    from forensics.sim.h5_reliable_core_world import make_reliable_payload
    severe={cid:build_component_priors(ComponentBinding(entry))['public_priors']['structural']
            for cid,entry in g.components.items()}
    need(task['severe_priors']==severe,'severe reporting prior changed across inventory arms')
    core=make_reliable_payload()
    channel=dict(model=core['model'],observation_model=core['observation_model'],eligibility='E1',
                 mimic='M0',source='known_normal',illumination=1.,quality_min=.8)
    need(task['severe_observation_contract']==channel,'severe likelihood contract changed')
    contract['severe_reporting_prior_and_likelihood_preserved']=True
    from forensics.sim.h5_bridge_surface_scope import classify_surface_point
    classes={tid:{pid:classify_surface_point(g.geometry,g.geometry.surface(e['surface_id']),p['uv_m'])['classification']
                  for pid,p in e['patches'].items()} for tid,e in task['registry'].items()
             if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    priority=load(directory/'priority_table.json.gz');prior_check=verify_priority_table(task,priority,classes)
    need(plan['priority_sha256']==priority['priority_sha256'],'declared priority SHA differs')
    generation=verify_generation(private,task,plan['private_condition'],g,plan['execution_role'])
    phases['public_geometry_prior']=time.process_time()-t;t=time.process_time()
    catalog=old.load(old.OLD/'public_preflight_v2/catalog.json')
    physical=old.execution_audit.audit_episode(public,catalog)
    phases['physical_execution']=time.process_time()-t;t=time.process_time()
    refs,policy,sources=stream_checks(old,public,directory,plan,g,priority)
    phases['policy_sidecars_sources']=time.process_time()-t;t=time.process_time()
    numerical=old.numerical_checks(directory,refs,task)
    phases['numerical_archive']=time.process_time()-t;t=time.process_time()
    reviewed=old.score_review_episode(public,load(directory/'review_audit.json.gz'),geometry=g,
                                      geometry_audits=private['review_geometry_audits'])
    need(reviewed==load(directory/'review_scores.json.gz'),'review evaluator differs')
    scored,cache=old.score_episode_cached(public,private)
    need(scored==load(directory/'scores.json.gz'),'all-prefix evaluator differs')
    phases['truth_review_evaluation']=time.process_time()-t
    replay_sources=verify_replay_source_identity(runtime)
    runtime_after=verify_runtime_sources(directory,plan,explicit_root=execution_root,explicit_manifest=source_manifest)
    need(runtime_after==runtime,'execution source binding changed during audit')
    return dict(status='PASS',episode_id=result['episode_id'],directory=str(directory),contract=contract,
        physical_execution=physical,priority=prior_check,policy=policy,source_chains=sources,numerical=numerical,
        truth=truth,generation=generation,review=dict(status='PASS',frozen_evaluator_replayed=True),
        scoring=dict(status='PASS',all_archived_checkpoints_replayed=True,frozen_production_evaluator_replay=True,
                     independent_evaluator_implementation=False,exact_value_cache=cache),
        runtime_sources=runtime,replay_sources=replay_sources,phases_cpu_s=phases,worlds_generated=0,
        observations_generated=0,new_numerical_integrations=0,missing_required_checks=[],
        complete_output_artifact_manifest_binding_assessed_separately=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-limit-s',type=int,default=3600)
    p.add_argument('--memory-gib',type=float,default=6);p.add_argument('--execution-root',type=Path)
    p.add_argument('--source-manifest',type=Path);a=p.parse_args()
    need(not a.output.exists(),'output already exists')
    need(0<a.cpu_limit_s<=3600 and 0<a.memory_gib<=6,'audit hard limits exceed approval')
    for kind,n in ((resource.RLIMIT_CPU,a.cpu_limit_s),(resource.RLIMIT_AS,int(a.memory_gib*1024**3))):
        soft,hard=resource.getrlimit(kind);n=min([n]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY])
        resource.setrlimit(kind,(n,hard))
    t=time.process_time();wall=time.monotonic()
    try:receipt=audit(a.episode,execution_root=a.execution_root,source_manifest=a.source_manifest)
    except Exception:receipt=dict(status='FAIL',episode=str(a.episode),traceback=traceback.format_exc())
    receipt.update(cpu_s=time.process_time()-t,wall_s=time.monotonic()-wall,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,audit_script_sha256=file_sha(HERE))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:receipt.get(k) for k in ('status','cpu_s','peak_rss_kib','traceback')},ensure_ascii=False))
    return 0 if receipt['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
