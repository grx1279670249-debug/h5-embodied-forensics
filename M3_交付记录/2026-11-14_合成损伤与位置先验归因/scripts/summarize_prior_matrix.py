#!/usr/bin/env python3
"""Strict 36-main-run attribution pairing; four independent worlds per condition."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path

ARMS=('N-S','P-S','M-S');FRACTIONS=(.25,.5,.75,1.)
SCHEMA='h5.column_location_attribution_episode_analysis.v1'
WORLD_SEEDS={'aligned':tuple(range(2026111401,2026111405)), 'uniform':tuple(range(2026111405,2026111409)), 'reversed':tuple(range(2026111409,2026111413))}
CONTRASTS=(('P-S','N-S'),('P-S','M-S'),('M-S','N-S'))


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rate(a,b):return a/b if b else None
def stats(values):
    valid=[v for v in values if v is not None]
    return dict(n=len(valid),undefined=len(values)-len(valid),mean=math.fsum(valid)/len(valid) if valid else None,
                min=min(valid) if valid else None,max=max(valid) if valid else None)


def summarize_checkpoints(cps):
    primary={};group_ids=sorted({k for c in cps for k in c['primary']['groups']})
    counts=('truth','source_detected','correctly_classified','matched','omitted','required_attributes','compared_attributes')
    for group in group_ids:
        rows=[c['primary']['groups'][group] for c in cps]
        total={k:sum(r[k] for r in rows) for k in counts}
        primary[group]=dict(pooled_counts=total,world_rates={k:stats([r[k] for r in rows]) for k in ('source_detection_rate','correct_classification_rate','match_recall')},
            pooled_source_detection_rate=rate(total['source_detected'],total['truth']),
            pooled_correct_classification_rate=rate(total['correctly_classified'],total['truth']),pooled_match_recall=rate(total['matched'],total['truth']),
            pooled_attribute_availability=rate(total['compared_attributes'],total['required_attributes']))
    discovery=[c['primary']['first_discovery'] for c in cps]
    total_truth=sum(r['truth_instances'] for r in discovery);detected=sum(r['source_detected'] for r in discovery);correct=sum(r['correctly_classified'] for r in discovery)
    first=dict(worlds_with_primary_truth=sum(r['truth_instances']>0 for r in discovery),
        worlds_without_primary_truth=sum(r['truth_instances']==0 for r in discovery),
        worlds_with_any_source_detection=sum(r['first_any_source_detection_cost_s'] is not None for r in discovery),
        worlds_with_any_correct_classification=sum(r['first_any_correct_classification_cost_s'] is not None for r in discovery),
        true_instances=total_truth,not_source_detected=total_truth-detected,not_correctly_classified=total_truth-correct,
        instance_non_detection_rate=rate(total_truth-detected,total_truth),instance_no_correct_classification_rate=rate(total_truth-correct,total_truth),
        successful_world_first_source_detection_cost_s=stats([r['first_any_source_detection_cost_s'] for r in discovery]),
        successful_world_first_correct_classification_cost_s=stats([r['first_any_correct_classification_cost_s'] for r in discovery]),
        warning='Cost means are conditional on success; use paired discovery statuses/non-discovery denominators. Missing times are not zero and not observed budget-valued times.')
    covs=[c['ordinary_coverage']['total'] for c in cps]
    coverage={k:stats([v[k] for v in covs]) for k in covs[0]}
    funnel={group:dict(sum((Counter(c['primary']['opportunity_funnel'][group]) for c in cps),Counter())) for group in ('all','hotspot','outside','category:crack','category:spall')}
    severe={k:stats([c['score']['severe'][k] for c in cps]) for k in ('full_area_brier','positive_area_brier','negative_area_brier','column_event_brier','positive_column_brier','negative_column_brier')}
    severe['evidence_funnel']=dict(sum((Counter(c['score']['severe']['evidence_funnel']) for c in cps),Counter()))
    bearing={k:sum(c['score']['bearing'][k] for c in cps) for k in ('required_property_count','current_estimated_properties','properties_with_valid_numeric_observation','actual_status_observed_properties')}
    bearing['current_rate']=rate(bearing['current_estimated_properties'],bearing['required_property_count'])
    bearing['conditional_world_mean_errors_m']={prop:{metric:stats([c['score']['bearing']['current_errors'][prop][metric] for c in cps]) for metric in ('mae','rmse','signed_bias')} for prop in ('offset_m','gap_m')}
    rails=Counter()
    for c in cps:
        for tid,row in c['score']['inventory']['tasks'].items():
            if tid.startswith('inventory:RAIL_'):rails.update({k:row[k] for k in ('truth','reported','matched','omissions','false_positives','required_properties','compared_properties')})
    rust={k:sum(c['secondary_inventory']['column_rust'][k] for c in cps) for k in ('truth','matched','omitted','reported_candidates','unmatched_candidates')}
    costs={k:stats([c['costs'][k] for c in cps]) for k in ('movement_fraction','task_switches','cross_task_movement_s')}
    for level in ('by_stage_s','by_kind','by_task'):
        ids=sorted({k for c in cps for k in c['costs'][level]})
        if level=='by_stage_s':costs[level]={k:stats([c['costs'][level].get(k,0) for c in cps]) for k in ids}
        else:costs[level]={k:{f:stats([c['costs'][level].get(k,{}).get(f,0) for c in cps]) for f in sorted({f for c in cps for f in c['costs'][level].get(k,{})})} for k in ids}
    costs['request_modes']=dict(sum((Counter(c['costs']['request_modes']) for c in cps),Counter()))
    return dict(independent_world_count=len(cps),primary=primary,primary_candidates=dict(
        reported=sum(c['primary']['reported_candidates'] for c in cps),unmatched=sum(c['primary']['unmatched_candidates'] for c in cps),
        world_candidate_precision=stats([c['primary']['candidate_precision'] for c in cps])),
        first_discovery=first,ordinary_unweighted_search_coverage=coverage,primary_opportunity_funnel=funnel,
        other_tracks=dict(severe=severe,bearing=bearing,rails=dict(rails),column_rust=rust),costs=costs,
        elapsed_s=stats([c['score']['time_s'] for c in cps]),requests=stats([c['score']['prefix'] for c in cps]))


def scalar_metrics(c):
    p=c['primary'];a=p['groups']['all'];cov=c['ordinary_coverage']['total']
    values=dict(primary_source_detection_rate=a['source_detection_rate'],primary_correct_classification_rate=a['correct_classification_rate'],primary_match_recall=a['match_recall'],
        primary_matched=a['matched'],primary_omitted=a['omitted'],primary_unmatched_candidates=p['unmatched_candidates'],
        primary_attribute_availability=rate(a['compared_attributes'],a['required_attributes']),
        hotspot_omitted=p['groups']['hotspot']['omitted'],outside_omitted=p['groups']['outside']['omitted'],
        ordinary_coverage_fraction=cov['ordinary_search_coverage_fraction'],repeat_area_m2=cov['actual_search_repeat_area_m2'],
        movement_fraction=c['costs']['movement_fraction'],severe_column_brier=c['score']['severe']['column_event_brier'],
        bearing_current=c['score']['bearing']['current_estimated_properties'])
    values.update(primary_source_detected=a['source_detected'],primary_correctly_classified=a['correctly_classified'],
        primary_compared_attributes=a['compared_attributes'],elapsed_s=c['score']['time_s'],
        requests=c['score']['prefix'],task_switches=c['costs']['task_switches'],
        cross_task_movement_s=c['costs']['cross_task_movement_s'],column_rust_recall=c['secondary_inventory']['column_rust']['recall'])
    for key in ('full_area_brier','positive_area_brier','negative_area_brier','positive_column_brier','negative_column_brier'):
        values['severe_'+key]=c['score']['severe'][key]
    for prop in ('offset_m','gap_m'):
        for metric in ('mae','rmse','signed_bias'):
            values['bearing_'+prop+'_'+metric]=c['score']['bearing']['current_errors'][prop][metric]
    for stage,amount in c['costs']['by_stage_s'].items():values['cost_stage_'+stage+'_s']=amount
    for kind in ('severe','inventory','bearing'):
        row=c['costs']['by_kind'].get(kind,{})
        values['cost_kind_'+kind+'_s']=math.fsum(row.get(k,0.) for k in ('request_checks','movement','preparation','acquisition','processing'))
        values['requests_kind_'+kind]=row.get('requests',0)
    rails=[v for tid,v in c['score']['inventory']['tasks'].items() if tid.startswith('inventory:RAIL_')]
    rail_truth=sum(v['truth'] for v in rails);rail_matched=sum(v['matched'] for v in rails)
    values.update(rail_recall=rate(rail_matched,rail_truth),rail_omitted=sum(v['omissions'] for v in rails),
                  rail_false_positives=sum(v['false_positives'] for v in rails))
    return values


def summarize(paths,proposal,proposal_sha):
    expected={(r['private_condition'],r['seed'],r['arm']) for r in proposal['runs']}
    registered={(c,s,a) for c,seeds in WORLD_SEEDS.items() for s in seeds for a in ARMS}
    if len(proposal['runs'])!=36 or expected!=registered:raise ValueError('registered proposal is not the exact 36 runs / 12 independent worlds')
    by={};inputs=[]
    for path in paths:
        d=json.loads(Path(path).read_text())
        if d.get('schema_version')!=SCHEMA:raise ValueError('non-analysis JSON in input directory: '+str(path))
        if d.get('status')!='PASS' or d.get('execution_role')!='main':raise ValueError('fixture/probe/non-PASS must not enter main summary')
        key=(d['private_condition'],d['world_seed'],d['arm'])
        if key not in expected or key in by:raise ValueError('unregistered or duplicate main combination: '+str(key))
        if d['frozen_budget_s']!=6332 or d['max_requests']!=2263 or d['proposal_sha256']!=proposal_sha:raise ValueError('main budget/envelope/proposal binding differs')
        if [c['fraction'] for c in d['checkpoints']]!=list(FRACTIONS):raise ValueError('four ordered budget checkpoints required')
        by[key]=d;inputs.append(dict(path=str(path),sha256=sha(path)))
    if set(by)!=expected:raise ValueError('main matrix incomplete: '+str(sorted(expected-set(by))))
    conditions=sorted({k[0] for k in expected});groups={};pairings={};contrasts={};per_world={}
    if len(conditions)!=3:raise ValueError('three frozen generation conditions required')
    priorities={d['priority_sha256'] for d in by.values()}
    if len(priorities)!=1:raise ValueError('public priority table differs across worlds/arms')
    controls=[d.get('location_controls') for d in by.values()]
    if not controls or not isinstance(controls[0],dict) or any(c!=controls[0] for c in controls):
        raise ValueError('public N/P/M diagnostic maps differ across paired analyses')
    for condition in conditions:
        seeds=sorted({k[1] for k in expected if k[0]==condition})
        if len(seeds)!=4:raise ValueError('exactly four independent worlds per condition required')
        for seed in seeds:
            rows=[by[(condition,seed,arm)] for arm in ARMS]
            if len({r['paired_truth_sha256'] for r in rows})!=1:raise ValueError('paired latent truth differs across arms')
            pairings[str(seed)]=dict(private_condition=condition,arms=list(ARMS),truth_sha256=rows[0]['paired_truth_sha256'],episode_ids=[r['episode_id'] for r in rows])
            per_world[str(seed)]={a:dict(episode_id=by[(condition,seed,a)]['episode_id'],checkpoints=by[(condition,seed,a)]['checkpoints']) for a in ARMS}
            for i in range(4):
                denoms=[(r['checkpoints'][i]['primary']['groups']['all']['truth'],r['checkpoints'][i]['primary']['groups']['all']['required_attributes']) for r in rows]
                if len(set(denoms))!=1:raise ValueError('paired primary truth/attribute denominators differ')
        groups[condition]={}
        for arm in ARMS:
            rows=[by[(condition,s,arm)] for s in seeds]
            groups[condition][arm]=dict(worlds=seeds,checkpoints={str(f):summarize_checkpoints([d['checkpoints'][i] for d in rows]) for i,f in enumerate(FRACTIONS)})
        contrasts[condition]={}
        for left,right in CONTRASTS:
            cps={}
            for i,f in enumerate(FRACTIONS):
                diffs=defaultdict(list);details=[]
                for seed in seeds:
                    a=by[(condition,seed,left)]['checkpoints'][i];b=by[(condition,seed,right)]['checkpoints'][i]
                    av=scalar_metrics(a);bv=scalar_metrics(b);row={k:(av[k]-bv[k] if av[k] is not None and bv[k] is not None else None) for k in av}
                    for k,v in row.items():diffs[k].append(v)
                    discovery={}
                    for key in ('first_any_source_detection_cost_s','first_any_correct_classification_cost_s'):
                        x=a['primary']['first_discovery'][key];y=b['primary']['first_discovery'][key]
                        discovery[key]=dict(left=x,right=y,both_discovered=x is not None and y is not None,
                            left_only=x is not None and y is None,right_only=x is None and y is not None,
                            neither=x is None and y is None,paired_difference_only_if_both=x-y if x is not None and y is not None else None,
                            truth_denominator=a['primary']['groups']['all']['truth'],
                            eligible_for_discovery_comparison=a['primary']['groups']['all']['truth']>0)
                    details.append(dict(world_seed=seed,differences=row,first_discovery=discovery))
                cps[str(f)]=dict(worlds=details,descriptive_difference={k:stats(v) for k,v in diffs.items()})
            contrasts[condition][left+' minus '+right]=cps
    return dict(schema_version='h5.column_location_attribution_matrix_summary.v1',status='PASS',main_episodes=36,independent_worlds=12,
        independent_worlds_per_condition=4,arms=list(ARMS),groups=groups,paired_contrasts=contrasts,per_world_checkpoints=per_world,
        paired_world_bindings=pairings,input_analyses=inputs,proposal_sha256=proposal_sha,priority_sha256=next(iter(priorities)),
        location_controls=controls[0],
        interpretation=dict(primary='six column crack/spall only',coverage_mode='same frozen nominal planned search coverage in all three arms; no feedback contrast',
            M_control='P weights permuted within exact equal-area groups; not a rigid spatial displacement',
            rates='world-level rates and pooled counts separately; zero truth denominator stays undefined',
            first_discovery='non-discovery and successful-only costs are jointly reported; paired time differences only when both discover',
            statistical_unit='base world; four per condition; three arms and four checkpoints are not independent replicates',
            formal_significance_testing=False,engineering_grade_assessed=False,stopping_risk_assessed=False,H5_effectiveness_proved=False,
            negative_or_zero_results_preserved=True))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',required=True);ap.add_argument('--proposal',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    result=summarize(sorted(Path(args.inputs).glob('*.json')),json.loads(Path(args.proposal).read_text()),sha(args.proposal))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='PASS',main_episodes=36,independent_worlds=12,independent_worlds_per_condition=4)))


if __name__=='__main__':main()
