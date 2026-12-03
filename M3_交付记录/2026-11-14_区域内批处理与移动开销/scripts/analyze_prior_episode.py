#!/usr/bin/env python3
"""Archive-only prior-study analysis; no world generation or posterior update."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve();ROOT=HERE.parents[3];PKG=HERE.parents[1]
OLD=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略'
sys.path[:0]=[str(ROOT/'code'),str(OLD/'scripts')]
spec=importlib.util.spec_from_file_location('frozen_budget_analysis_helpers',OLD/'正式核查_2026-11-11/scripts/analysis_episode.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from streaming_eval import LazySteps
from forensics.evaluation.h5_bridge_evaluation import score_snapshot
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.inference.h5_column_location_controls import in_hotspot,digest,validate_priority_table
load=old.load;sha=old.sha
VERSION='h5.rail_batch_episode_analysis.v1'


def fraction(a,b):return a/b if b else None
def peak_vmsize_kib():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmPeak:'):return int(line.split()[1])
    raise RuntimeError('Linux VmPeak is required for resource-gated analysis')


def primary_score(score,snapshot,instances,first_detected,first_correct,cutoff):
    """Category-aware one-to-one matching stays separate from source evidence."""
    wanted={i:r for i,r in instances.items() if r['primary']};truth_ids=set(wanted)
    matched={m['truth_id'] for tid,t in score['inventory']['tasks'].items() for m in t['instance_metrics']['matches'] if m['truth_id'] in truth_ids}
    attrs=[p for t in score['inventory']['tasks'].values() for p in t['attribute_metrics']['per_property'] if p['truth_id'] in truth_ids]
    predictions=[]
    for tid,t in score['inventory']['tasks'].items():
        if not tid.startswith('inventory:P'):continue
        unmatched=set(t['instance_metrics']['unmatched_track_ids'])
        for track in snapshot['typed_state']['tasks'][tid]['tracks']:
            if track['category'] in ('crack','spall'):
                predictions.append(dict(track_id=track['track_id'],task_id=tid,category=track['category'],unmatched=track['track_id'] in unmatched))
    groups={}
    definitions={'all':truth_ids,'hotspot':{i for i,r in wanted.items() if r['hotspot']},
                 'outside':{i for i,r in wanted.items() if not r['hotspot']}}
    definitions.update({'category:'+cat:{i for i,r in wanted.items() if r['category']==cat} for cat in ('crack','spall')})
    definitions.update({tid:{i for i,r in wanted.items() if r['task_id']==tid}
                        for tid in sorted(score['inventory']['tasks']) if tid.startswith('inventory:P')})
    for group,ids in definitions.items():
        det=ids&set(first_detected);correct=ids&set(first_correct);ms=ids&matched
        relevant=[r for r in attrs if r['truth_id'] in ids]
        groups[group]=dict(truth=len(ids),source_detected=len(det),correctly_classified=len(correct),matched=len(ms),omitted=len(ids-ms),
            source_detection_rate=fraction(len(det),len(ids)),correct_classification_rate=fraction(len(correct),len(ids)),match_recall=fraction(len(ms),len(ids)),
            required_attributes=len(relevant),compared_attributes=sum(r['compared'] for r in relevant),
            matched_without_detected_source=sorted(ms-det),matched_without_correct_source=sorted(ms-correct))
    detected_times=[first_detected[i] for i in truth_ids&set(first_detected)]
    correct_times=[first_correct[i] for i in truth_ids&set(first_correct)]
    return dict(groups=groups,reported_candidates=len(predictions),unmatched_candidates=sum(r['unmatched'] for r in predictions),
        candidate_precision=fraction(len(matched),len(predictions)),
        attribute_results=attrs,
        first_discovery=dict(truth_instances=len(truth_ids),source_detected=len(detected_times),correctly_classified=len(correct_times),
            no_source_detection=len(truth_ids)-len(detected_times),no_correct_classification=len(truth_ids)-len(correct_times),
            first_any_source_detection_cost_s=min(detected_times,default=None),
            first_any_correct_classification_cost_s=min(correct_times,default=None),assigned_budget_horizon_s=cutoff,
            per_instance={i:dict(first_source_detection_cost_s=first_detected.get(i),first_correct_classification_cost_s=first_correct.get(i),
                not_source_detected=i not in first_detected,not_correctly_classified=i not in first_correct) for i in sorted(truth_ids)},
            null_is_not_discovered_not_zero_cost=True,first_matching_cost_not_assessed=True))


def coverage_summary(priority,covered,area_sum,requests,review_covered,review_area_sum):
    tasks={}
    for tid,t in priority['tasks'].items():
        patches=t['patches'];external={p for p,r in patches.items() if r['scoring_domain']}
        area=math.fsum(patches[p]['area_m2'] for p in external)
        full_area=math.fsum(r['area_m2'] for r in patches.values())
        unique=math.fsum(patches[p]['area_m2'] for p in covered[tid]&external)
        review_unique=math.fsum(patches[p]['area_m2'] for p in review_covered[tid]&external)
        tasks[tid]=dict(full_registered_area_m2=full_area,nonexternal_unassessed_area_m2=full_area-area,
            external_area_m2=area,actual_search_unique_external_area_m2=unique,
            actual_search_qualified_area_sum_m2=area_sum[tid],actual_search_repeat_area_m2=max(0.,area_sum[tid]-unique),
            ordinary_search_coverage_fraction=fraction(unique,area),search_requests=requests[tid],
            repeat_fraction=fraction(max(0.,area_sum[tid]-unique),area_sum[tid]),
            review_unique_external_area_m2=review_unique,review_qualified_area_sum_m2=review_area_sum[tid])
    numeric=('full_registered_area_m2','nonexternal_unassessed_area_m2','external_area_m2','actual_search_unique_external_area_m2','actual_search_qualified_area_sum_m2','actual_search_repeat_area_m2',
             'search_requests','review_unique_external_area_m2','review_qualified_area_sum_m2')
    total={k:math.fsum(r[k] for r in tasks.values()) for k in numeric}
    total.update(ordinary_search_coverage_fraction=fraction(total['actual_search_unique_external_area_m2'],total['external_area_m2']),
                 repeat_fraction=fraction(total['actual_search_repeat_area_m2'],total['actual_search_qualified_area_sum_m2']))
    return dict(tasks=tasks,total=total,prior_weights_used=False,geometry_grid_is_not_continuous_instance_coverage=True,
                search_and_review_counted_separately=True,nonexternal_obligations_not_declared_negative=True)


def analyze(directory):
    d=Path(directory);cpu=time.process_time();wall=time.monotonic()
    plan=load(d/'declared_plan.json');meta=load(d/'episode_meta.json');start=load(d/'start.json.gz');private=load(d/'private.json.gz')
    result=load(d/'result.json');priority=load(d/'priority_table.json.gz');task=start['task']
    if plan['arm'] not in ('N-S','P-S','M-S'):raise ValueError('only frozen nominal-coverage attribution arms are allowed')
    scheduler=plan.get('scheduler_mode')
    if scheduler not in ('baseline','rail_block4') or result.get('scheduler_mode')!=scheduler:
        raise ValueError('explicit consistent scheduler mode required')
    if plan['execution_role']=='main' and scheduler!='rail_block4':
        raise ValueError('new main matrix must contain rail_block4 only; accepted baseline is reused unchanged')
    baseline_pairing=load(d/'baseline_pairing_receipt.json')
    if plan['execution_role']=='main':
        if (baseline_pairing.get('status')!='PASS' or baseline_pairing.get('before_first_action') is not True
                or baseline_pairing.get('baseline_episode_id')!=plan.get('baseline_episode_id')
                or baseline_pairing.get('baseline_evidence_sha256')!=plan.get('baseline_evidence_sha256')):
            raise ValueError('main initial-state baseline pairing was not established before action')
    elif baseline_pairing.get('status')!='NOT_APPLICABLE' or baseline_pairing.get('before_first_action') is not True:
        raise ValueError('non-main analysis must not claim registered baseline pairing')
    if result['status']!='PASS' or meta['external_events']:raise ValueError('completed episode without external source fixtures required')
    condition=private['mixed_world']['position_generation_contract']['condition']
    if condition!=plan['private_condition']:raise ValueError('private generation condition differs from declaration')
    validate_priority_table(task,priority)
    if priority['priority_sha256']!=plan['priority_sha256']:raise ValueError('frozen priority differs')
    g=WholeBridgeGeometry(WholeBridgeGeometryConfig(**plan['geometry_config']))
    opportunities=old.catalog_opportunities(g,task,private)
    for row in opportunities.values():
        row['primary']=row['component_id'] in task['column_component_ids'] and row['category'] in ('crack','spall')
        row['hotspot']=in_hotspot(row['uv_m'][1],task['surfaces'][row['surface_id']]['height_m']) if row['component_id'] in task['column_component_ids'] else None
    action_truth=defaultdict(list)
    for identity,row in opportunities.items():
        for aid in row['qualified_action_ids']:action_truth[aid].append(identity)
    registry=task['registry'];audits={(a['task_id'],a['capture_root']):a for a in private['observation_audits']}
    if len(audits)!=len(private['observation_audits']):raise ValueError('duplicate actual observation audit')
    observations={tid:[] for tid in registry};reports={e['component_id']:[] for e in registry.values() if e['task_kind']=='severe'}
    targets={tid:set() for tid in registry};counts=defaultdict(Counter);first_detected={};first_correct={}
    search_seen=defaultdict(set);review_seen=defaultdict(set);search_area=Counter();review_area=Counter();search_requests=Counter()
    costs=Counter();by_task=defaultdict(Counter);by_kind=defaultdict(Counter);failures=Counter();mode_counts=Counter()
    switches=0;last_tid=None;cross_movement=0.;previous=start['snapshot'];checkpoints=[];cursor=0;fractions=[.25,.5,.75,1.];budget=task['time_budget_s']
    checked_instances=0;checked_bindings=0
    def checkpoint(f):
        scored=score_snapshot(previous,private,task,observations_by_task=observations,reports_by_component=reports,nominal_targets_by_task=targets)
        funnel=old.funnel(opportunities,counts,scored)
        primary=primary_score(scored,previous,opportunities,first_detected,first_correct,f*budget)
        rust_ids={i for i,r in opportunities.items() if r['component_id'] in task['column_component_ids'] and r['category']=='rust'}
        rust_matches={m['truth_id'] for t in scored['inventory']['tasks'].values() for m in t['instance_metrics']['matches'] if m['truth_id'] in rust_ids}
        rust_tracks=[];rust_unmatched=0
        for tid,t in scored['inventory']['tasks'].items():
            if tid not in priority['tasks']:continue
            extra=set(t['instance_metrics']['unmatched_track_ids'])
            for track in previous['typed_state']['tasks'][tid]['tracks']:
                if track['category']=='rust':rust_tracks.append(track['track_id']);rust_unmatched+=track['track_id'] in extra
        rust=dict(truth=len(rust_ids),matched=len(rust_matches),omitted=len(rust_ids-rust_matches),
                  reported_candidates=len(rust_tracks),unmatched_candidates=rust_unmatched,recall=fraction(len(rust_matches),len(rust_ids)))
        primary['opportunity_funnel']={}
        for group,select in [('all',lambda r:r['primary']),('hotspot',lambda r:r['primary'] and r['hotspot']),('outside',lambda r:r['primary'] and not r['hotspot'])]+[
                ('category:'+cat,lambda r,cat=cat:r['primary'] and r['category']==cat) for cat in ('crack','spall')]:
            rows=[r for r in funnel['instances'] if select(r)];c=Counter()
            for r in rows:
                c.update({k:int(v) for k,v in r['stages'].items()});c['exclusive:'+r['exclusive_status']]+=1
            primary['opportunity_funnel'][group]=dict(c)
        checkpoints.append(dict(fraction=f,cutoff_s=f*budget,score=old.compact_score(scored),primary=primary,secondary_inventory=dict(column_rust=rust),
            inventory_funnel=funnel,ordinary_coverage=coverage_summary(priority,search_seen,search_area,search_requests,review_seen,review_area),
            costs=dict(by_stage_s=dict(costs),by_task={k:dict(v) for k,v in by_task.items()},by_kind={k:dict(v) for k,v in by_kind.items()},
                task_switches=switches,cross_task_movement_s=cross_movement,movement_fraction=old.mean([costs['movement']/sum(costs.values())]) if sum(costs.values()) else None,
                failures=dict(failures),request_modes=dict(mode_counts))))
    for index,step in enumerate(LazySteps(d/'steps',meta['steps'],start['snapshot']),1):
        ex=step['execution'];elapsed=ex['cumulative_s'];aid=ex['action_id'];tid=ex['task_id'];entry=registry[tid]
        while cursor<len(fractions) and elapsed>fractions[cursor]*budget+1e-9:checkpoint(fractions[cursor]);cursor+=1
        decision=load(d/'steps'/f'{index:04d}.decision.json.gz')
        if decision['action_id']!=aid or ex['step_index']!=index:raise ValueError('decision/execution identity differs')
        mode=decision['request_mode'];mode_counts[mode]+=1
        if tid in priority['tasks'] and mode=='search':search_requests[tid]+=1
        for identity in action_truth[aid]:counts[identity]['selected_qualified']+=1
        for obs in step['observations']:
            observations[tid].append(obs)
            if entry['task_kind']=='inventory':
                audit=audits[(tid,obs['capture_root'])]
                if audit['action_id']!=aid:raise ValueError('capture audit action differs')
                truth_ids={r['truth_id'] for r in private['inventory'][entry['component_id']]['instances']}
                if len(audit['instance_draws'])!=len(truth_ids) or {r['truth_id'] for r in audit['instance_draws']}!=truth_ids:raise ValueError('instance audit count differs')
                detected=set();qualified=set()
                for draw in audit['instance_draws']:
                    identity=draw['truth_id'];row=opportunities[identity]
                    status,q=g.inventory_point_quality(aid,row['uv_m'],audit['fixture_overrides']['occluders'])
                    ok=status=='observed' and q is not None and q>=entry['quality_min_inclusive']
                    if draw['geometric_status']!=status or draw['qualified'] is not ok or ((q is None)!=(draw['quality'] is None)):raise ValueError('actual centre eligibility differs')
                    if q is not None and abs(q-draw['quality'])>1e-12:raise ValueError('actual centre quality differs')
                    checked_instances+=1;counts[identity]['actual_qualified']+=int(ok);counts[identity]['detected']+=int(draw['detected'])
                    if ok:qualified.add(identity)
                    if draw['detected']:
                        if not ok:raise ValueError('detected unqualified instance')
                        detected.add(identity);first_detected.setdefault(identity,elapsed)
                if set(audit['eligible_truth_ids'])!=qualified:raise ValueError('eligible set differs')
                correct,n=old.verify_detection_bindings(obs,audit,opportunities,detected);checked_bindings+=n
                for identity,ok in correct.items():
                    counts[identity]['correctly_classified']+=int(ok)
                    if ok:first_correct.setdefault(identity,elapsed)
                if tid in priority['tasks']:
                    p=priority['tasks'][tid]['patches'];ids={r['patch_id'] for r in obs['coverage'] if r['status']=='observed' and r['quality'] is not None and r['quality']>=entry['quality_min_inclusive']}
                    ext={pid for pid in ids if p[pid]['scoring_domain']};area=math.fsum(p[pid]['area_m2'] for pid in ext)
                    if mode=='search':search_seen[tid].update(ext);search_area[tid]+=area
                    elif mode=='review':review_seen[tid].update(ext);review_area[tid]+=area
                    else:raise ValueError('inventory action lacks search/review mode')
        if entry['task_kind']=='severe':reports[entry['component_id']].extend(step['reports'])
        targets[tid].update(task['actions'][aid]['qualified_patch_ids'])
        for stage,value in ex['cost_s'].items():costs[stage]+=value;by_task[tid][stage]+=value;by_kind[entry['task_kind']][stage]+=value
        by_task[tid]['requests']+=1;by_kind[entry['task_kind']]['requests']+=1
        if last_tid is not None and tid!=last_tid:switches+=1;cross_movement+=ex['cost_s']['movement']
        last_tid=tid
        if ex.get('failure_reason'):failures[ex['failure_reason']]+=1
        previous=step['snapshot']
    while cursor<len(fractions):checkpoint(fractions[cursor]);cursor+=1
    end=load(d/'end.json.gz')['snapshot']
    if previous['components']!=end['components'] or previous['typed_state']!=end['typed_state']:raise ValueError('ending changed evidence')
    if abs(sum(costs.values())-previous['execution']['elapsed_s'])>1e-6:raise ValueError('shared cost sum differs')
    truth_binding=digest(dict(inventory=private['inventory'],bearings=private['bearings'],severe_cells={cid:w['cells'] for cid,w in private['worlds'].items()},fixed_bias=private['mixed_world']['fixed_bias']))
    return dict(schema_version=VERSION,status='PASS',episode_id=plan['episode_id'],arm=plan['arm'],scheduler_mode=scheduler,private_condition=condition,
        baseline_episode_id=plan.get('baseline_episode_id'),baseline_evidence_sha256=plan.get('baseline_evidence_sha256'),
        baseline_static_private_sha256=baseline_pairing.get('static_private_sha256'),
        world_seed=plan['seed'],execution_role=plan['execution_role'],frozen_budget_s=budget,max_requests=task['max_actions'],
        proposal_sha256=plan['proposal_sha256'],priority_sha256=priority['priority_sha256'],paired_truth_sha256=truth_binding,
        location_controls=dict(variant_sha256s=priority['variant_sha256s'],legacy_priority_sha256=priority['legacy_priority_sha256'],
            contract=priority['location_control_contract'],per_task={tid:r['permutation']['diagnostics'] for tid,r in priority['tasks'].items()}),
        action_count=meta['steps'],checkpoints=checkpoints,
        checks=dict(actual_continuous_instance_decisions_recomputed=checked_instances,public_detection_bindings_verified=checked_bindings),
        input_sha256={n:sha(d/n) for n in ['declared_plan.json','start.json.gz','end.json.gz','private.json.gz','episode_meta.json','priority_table.json.gz','prior_freeze.json','world_generation_receipt.json','baseline_pairing_receipt.json','source_binding.json','result.json']},
        scope=dict(primary='six column crack/spall only',private_condition_evaluation_only=True,ordinary_coverage_is_unweighted=True,
            comparison='same-world same-prior rail_block4 minus accepted baseline; prior-by-scheduler contrasts are descriptive',
            baseline_main_rerun=False,reused_development_worlds=True,
            M_is_rigid_spatial_translation=False,prior_table_contains_all_three_maps_before_reset=True,
            first_discovery='actual source-backed detection and correct-category events; no first-match time claim',
            no_discovery='null time with non-discovery denominator; not zero cost',new_worlds=0,new_observations=0,new_posteriors=0,
            calibration_or_engineering_completion_assessed=False,formal_effectiveness_claim=False),
        resources=dict(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_vmsize_kib=peak_vmsize_kib()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--episode',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    result=analyze(args.episode);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='PASS',episode_id=result['episode_id'],role=result['execution_role'],resources=result['resources'])))


if __name__=='__main__':main()
