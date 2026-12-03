#!/usr/bin/env python3
"""Paired new-versus-accepted scheduler comparison on twelve seen worlds."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
from baseline_evidence_reader import load_baseline_evidence

ARMS=('N-S','P-S','M-S');FRACTIONS=(.25,.5,.75,1.)
SCHEMA='h5.rail_batch_episode_analysis.v1'
MODES=('baseline','rail_block4')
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


def discover_pair(new,old):
    result={}
    for key in ('first_any_source_detection_cost_s','first_any_correct_classification_cost_s'):
        a=new['primary']['first_discovery'][key];b=old['primary']['first_discovery'][key]
        result[key]=dict(new=a,baseline=b,both_discovered=a is not None and b is not None,
            new_only=a is not None and b is None,baseline_only=a is None and b is not None,
            neither=a is None and b is None,paired_difference_only_if_both=a-b if a is not None and b is not None else None,
            truth_denominator=new['primary']['groups']['all']['truth'],
            eligible_for_discovery_comparison=new['primary']['groups']['all']['truth']>0)
    return result


def summarize(paths,proposal,proposal_sha,*,baseline_index=None,baseline_bundle=None):
    expected={(c,s,a) for c,seeds in WORLD_SEEDS.items() for s in seeds for a in ARMS}
    if len(proposal.get('runs',[]))!=36 or {(r['private_condition'],r['seed'],r['arm']) for r in proposal['runs']}!=expected:
        raise ValueError('exact thirty-six new world/prior combinations are required')
    if proposal.get('new_scheduler',{}).get('mode')!='rail_block4':raise ValueError('new scheduler is not the declared rail_block4')
    ref=proposal['baseline_reuse']['index']
    if baseline_index is None:baseline_index=Path(__file__).resolve().parents[1]/ref['path']
    baseline=load_baseline_evidence(baseline_index,expected_index_sha256=ref['sha256']) if baseline_bundle is None else baseline_bundle
    if baseline['index_sha256']!=ref['sha256'] or set(baseline['entries'])!=expected:
        raise ValueError('accepted baseline index/combination set differs')
    by={};inputs=[]
    for key,row in baseline['entries'].items():
        d=row['analysis'];by[(*key,'baseline')]=d
        inputs.append(dict(path=str(row['paths']['analysis']),sha256=sha(row['paths']['analysis']),scheduler_mode='baseline',
            inherited_unchanged=True,original_schema=d['schema_version']))
    seen=set()
    for path in paths:
        d=json.loads(Path(path).read_text());key=(d['private_condition'],d['world_seed'],d['arm'])
        if d.get('schema_version')!=SCHEMA or d.get('status')!='PASS' or d.get('execution_role')!='main':
            raise ValueError('only successful new main analyses may enter the comparison')
        if d.get('scheduler_mode')!='rail_block4':raise ValueError('new analyses must explicitly identify rail_block4')
        if key not in expected or key in seen:raise ValueError('unregistered or duplicate new analysis')
        if d['frozen_budget_s']!=6332 or d['max_requests']!=2263 or d['proposal_sha256']!=proposal_sha:
            raise ValueError('new proposal/budget changed')
        if [c['fraction'] for c in d['checkpoints']]!=list(FRACTIONS):raise ValueError('four ordered checkpoints required')
        old=by[(*key,'baseline')]
        if d.get('baseline_episode_id')!=old['episode_id'] or d.get('baseline_evidence_sha256')!=baseline['index_sha256']:
            raise ValueError('new analysis is not bound to the named accepted baseline/index')
        if d['paired_truth_sha256']!=old['paired_truth_sha256'] or d['paired_truth_sha256']!=baseline['entries'][key]['paired_truth_sha256']:
            raise ValueError('new and accepted baseline are not the same actual damage world')
        if d['priority_sha256']!=old['priority_sha256'] or d['location_controls']!=old['location_controls']:
            raise ValueError('scheduler comparison also changed the location prior')
        for a,b in zip(d['checkpoints'],old['checkpoints']):
            if (a['cutoff_s'],a['primary']['groups']['all']['truth'],a['primary']['groups']['all']['required_attributes'])!=(b['cutoff_s'],b['primary']['groups']['all']['truth'],b['primary']['groups']['all']['required_attributes']):
                raise ValueError('paired checkpoint horizon/truth/attribute denominator differs')
        seen.add(key);by[(*key,'rail_block4')]=d
        inputs.append(dict(path=str(path),sha256=sha(path),scheduler_mode='rail_block4',inherited_unchanged=False,original_schema=d['schema_version']))
    if seen!=expected:raise ValueError('new main analysis matrix incomplete')
    groups={};scheduler_contrasts={};prior_contrasts={};interactions={};per_world={};bindings={}
    for condition,seeds in WORLD_SEEDS.items():
        groups[condition]={mode:{} for mode in MODES};scheduler_contrasts[condition]={};prior_contrasts[condition]={mode:{} for mode in MODES};interactions[condition]={}
        for seed in seeds:
            rows=[by[(condition,seed,arm,mode)] for mode in MODES for arm in ARMS]
            if len({d['paired_truth_sha256'] for d in rows})!=1:raise ValueError('six trajectories do not share one base world')
            bindings[str(seed)]=dict(private_condition=condition,paired_truth_sha256=rows[0]['paired_truth_sha256'],
                reused_development_world=True,trajectories=6,new_independent_world=False)
            per_world[str(seed)]={mode:{arm:dict(episode_id=by[(condition,seed,arm,mode)]['episode_id'],
                original_schema=by[(condition,seed,arm,mode)]['schema_version'],checkpoints=by[(condition,seed,arm,mode)]['checkpoints']) for arm in ARMS} for mode in MODES}
        for mode in MODES:
            for arm in ARMS:
                groups[condition][mode][arm]=dict(worlds=list(seeds),checkpoints={str(f):summarize_checkpoints([by[(condition,s,arm,mode)]['checkpoints'][i] for s in seeds]) for i,f in enumerate(FRACTIONS)})
        for arm in ARMS:
            cps={}
            for i,f in enumerate(FRACTIONS):
                aggregate=defaultdict(list);details=[]
                for seed in seeds:
                    new=by[(condition,seed,arm,'rail_block4')]['checkpoints'][i];old=by[(condition,seed,arm,'baseline')]['checkpoints'][i]
                    nv,ov=scalar_metrics(new),scalar_metrics(old)
                    differences={k:nv[k]-ov[k] if nv[k] is not None and ov[k] is not None else None for k in nv}
                    for k,v in differences.items():aggregate[k].append(v)
                    details.append(dict(world_seed=seed,new_episode_id=by[(condition,seed,arm,'rail_block4')]['episode_id'],
                        baseline_episode_id=by[(condition,seed,arm,'baseline')]['episode_id'],differences=differences,first_discovery=discover_pair(new,old)))
                cps[str(f)]=dict(worlds=details,descriptive_difference={k:stats(v) for k,v in aggregate.items()})
            scheduler_contrasts[condition][arm]=cps
        for left,right in CONTRASTS:
            label=left+' minus '+right
            for mode in MODES:
                cps={}
                for i,f in enumerate(FRACTIONS):
                    aggregate=defaultdict(list);details=[]
                    for seed in seeds:
                        a=by[(condition,seed,left,mode)]['checkpoints'][i];b=by[(condition,seed,right,mode)]['checkpoints'][i]
                        av,bv=scalar_metrics(a),scalar_metrics(b);differences={k:av[k]-bv[k] if av[k] is not None and bv[k] is not None else None for k in av}
                        for k,v in differences.items():aggregate[k].append(v)
                        details.append(dict(world_seed=seed,differences=differences))
                    cps[str(f)]=dict(worlds=details,descriptive_difference={k:stats(v) for k,v in aggregate.items()})
                prior_contrasts[condition][mode][label]=cps
            cps={}
            for i,f in enumerate(FRACTIONS):
                aggregate=defaultdict(list);details=[]
                for seed in seeds:
                    v={mode:{arm:scalar_metrics(by[(condition,seed,arm,mode)]['checkpoints'][i]) for arm in (left,right)} for mode in MODES}
                    differences={k:(v['rail_block4'][left][k]-v['rail_block4'][right][k])-(v['baseline'][left][k]-v['baseline'][right][k])
                        if all(v[mode][arm][k] is not None for mode in MODES for arm in (left,right)) else None for k in v['baseline'][left]}
                    for k,val in differences.items():aggregate[k].append(val)
                    first={}
                    for event in ('first_any_source_detection_cost_s','first_any_correct_classification_cost_s'):
                        times={mode:{arm:by[(condition,seed,arm,mode)]['checkpoints'][i]['primary']['first_discovery'][event] for arm in (left,right)} for mode in MODES}
                        all_found=all(times[mode][arm] is not None for mode in MODES for arm in (left,right))
                        first[event]=dict(times=times,all_four_discovered=all_found,
                            difference_of_differences_only_if_all_four=(times['rail_block4'][left]-times['rail_block4'][right])-(times['baseline'][left]-times['baseline'][right]) if all_found else None)
                    details.append(dict(world_seed=seed,difference_of_differences=differences,first_discovery=first))
                cps[str(f)]=dict(worlds=details,descriptive_difference={k:stats(v) for k,v in aggregate.items()})
            interactions[condition][label]=cps
    return dict(schema_version='h5.rail_batch_scheduler_comparison.v1',status='PASS',comparison_records=72,new_main_episodes=36,
        accepted_baseline_episodes=36,independent_worlds=12,previously_seen_development_worlds=12,new_independent_worlds=0,
        worlds_per_condition=4,arms=list(ARMS),scheduler_modes=list(MODES),groups=groups,
        scheduler_contrasts=scheduler_contrasts,prior_contrasts=prior_contrasts,descriptive_prior_scheduler_interactions=interactions,
        per_world_checkpoints=per_world,paired_world_bindings=bindings,input_analyses=inputs,
        baseline_evidence=baseline['receipt'],proposal_sha256=proposal_sha,
        interpretation=dict(scheduler_contrast='rail_block4 minus immutable accepted baseline, same world and same prior',
            interaction='(prior contrast under rail_block4) minus (same prior contrast under baseline)',
            static_coverage_unchanged=True,M_control='equal-area permutation of P; not reversed-density oracle',
            first_discovery='paired time differences require discovery on both sides; interaction times require all four; all missing times retained as null',
            statistical_unit='12 previously seen damage worlds on one geometry; 72 trajectories and four checkpoints are not independent samples',
            formal_significance_testing=False,H5_effectiveness_proved=False,negative_or_zero_results_preserved=True,
            old_analysis_bytes_modified=False,baseline_reexecuted=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',required=True);ap.add_argument('--proposal',required=True)
    ap.add_argument('--baseline-index',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    result=summarize(sorted(Path(a.inputs).glob('*.json')),json.loads(Path(a.proposal).read_text()),sha(a.proposal),baseline_index=a.baseline_index)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='PASS',comparison_records=72,new_main_episodes=36,previously_seen_development_worlds=12)))


if __name__=='__main__':main()
