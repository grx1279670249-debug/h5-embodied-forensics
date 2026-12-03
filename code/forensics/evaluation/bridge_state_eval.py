"""Independent task outcome checks using private truth and acquisition audit.

Matching tolerance is fixed here, independent of sensor/association/spacing.
Coverage is recomputed from private acquisition masks, not consumer scores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass,field,asdict
from forensics.evidence.bridge_state_contract import surface_distance,END_REASONS


@dataclass(frozen=True)
class EvaluationConfig:
    match_tolerance_m: float = .10
    attribute_tolerances: dict = field(default_factory=lambda:dict(width_m=.00075,length_m=.05,area_m2=.02,
        exposed_rebar=.5,offset_m=.01,gap_m=.005,surface_intensity=.2))

    def __post_init__(self):
        if not math.isfinite(self.match_tolerance_m) or self.match_tolerance_m<=0 or any(not math.isfinite(v) or v<=0 for v in self.attribute_tolerances.values()):
            raise ValueError('fixed finite evaluation tolerances required')


def match_instances(truth:list[dict],predictions:list[dict],surfaces:dict,tolerance:float) -> dict[int,int]:
    adjacency={}
    for i,p in enumerate(predictions):
        adjacency[i]=sorted((surface_distance(surfaces[t['surface_id']],p['uv_m'],(t['u_m'],t['v_m'])),j)
            for j,t in enumerate(truth) if p['surface_id']==t['surface_id'] and
            surface_distance(surfaces[t['surface_id']],p['uv_m'],(t['u_m'],t['v_m']))<=tolerance)
    owner={}
    def augment(i,seen):
        for _,j in adjacency[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen):
                owner[j]=i;return True
        return False
    for i in sorted(adjacency):augment(i,set())
    return {i:j for j,i in owner.items()}


def evaluate(task:dict,private:dict,end:dict,config:EvaluationConfig|None=None) -> dict:
    cfg=config or EvaluationConfig();report=end['report'];surfaces={s['id']:s for s in task['surfaces']}
    truth=[d for d in private['defects'] if d['task_kind']=='instances'];known=[d for d in private['defects'] if d['task_kind']=='known_asset']
    predictions=report.get('targets',[]);matches=match_instances(truth,predictions,surfaces,cfg.match_tolerance_m)
    omitted=set(range(len(truth)))-set(matches.values());extra=set(range(len(predictions)))-set(matches)
    duplicate_indices=set();merge_indices=set()
    for i in extra:
        p=predictions[i]
        if any(p['surface_id']==t['surface_id'] and surface_distance(surfaces[t['surface_id']],p['uv_m'],(t['u_m'],t['v_m']))<=cfg.match_tolerance_m for t in truth):
            duplicate_indices.add(i)
    for j in omitted:
        t=truth[j]
        if any(predictions[i]['surface_id']==t['surface_id'] and surface_distance(surfaces[t['surface_id']],predictions[i]['uv_m'],(t['u_m'],t['v_m']))<=cfg.match_tolerance_m for i in matches):
            merge_indices.add(j)
    duplicates=len(duplicate_indices);merges=len(merge_indices)
    category_error_indices=set();attribute_errors=[];property_checks=[]
    property_evidence={}
    for acquisition in private['acquisitions']:
        for entry in acquisition.get('attribute_evidence',[]):
            if entry['truth_id'] is not None:
                property_evidence.setdefault(entry['truth_id'],[]).append(entry)
    def attributes(t,p,keys):
        for key in keys:
            value=p.get('attributes',{}).get(key,{})
            reason=None
            if not any(key in e['measured_properties'] and e['observation_id'] in p.get('sources',[]) for e in property_evidence.get(t['truth_id'],[])):
                reason='no_actual_measurement_evidence'
            elif value.get('status')!='estimated' or key not in t['attributes'] or key not in cfg.attribute_tolerances:
                reason='unconfirmed'
            elif abs(value['value']-t['attributes'][key])>cfg.attribute_tolerances[key]:
                reason='outside_tolerance'
            if reason is not None:
                attribute_errors.append(dict(object=t['surface_id'],property=key,reason=reason))
            property_checks.append(dict(surface_id=t['surface_id'],property=key,qualified=reason is None))
    for i,j in matches.items():
        t,p=truth[j],predictions[i]
        if p.get('category')!=t['category']:
            category_error_indices.add(i)
        attributes(t,p,task['attribute_requirements'].get(t['category'],[]))
    for j in omitted:
        t=truth[j]
        property_checks.extend(dict(surface_id=t['surface_id'],property=key,qualified=False)
                               for key in task['attribute_requirements'].get(t['category'],[]))
    assets={p['surface_id']:p for p in report.get('assets',[])}
    for t in known:
        attributes(t,assets.get(t['surface_id'],{}),task['attribute_requirements']['bearing_anomaly'])
    # Known assets are obligations even when their private reference state is
    # absent. Missing truth must never make a bearing denominator disappear.
    required_known={r['surface_id'] for r in task['regions'] if r['required'] and r['task_kind']=='known_asset'}
    for sid in sorted(required_known-{t['surface_id'] for t in known}):
        keys={k for r in task['regions'] if r['surface_id']==sid for k in r['required_attributes']}
        for key in sorted(keys):
            attribute_errors.append(dict(object=sid,property=key,reason='missing_private_reference_state'))
            property_checks.append(dict(surface_id=sid,property=key,qualified=False))
    best={};conditions={}
    for audit in private['acquisitions']:
        for sid,q in audit['coverage'].items():
            best[sid]=max(best.get(sid,0.),q)
            if q>=task['quality_threshold']:
                conditions.setdefault(sid,set()).add((audit['agent_id'],audit['viewpoint_id']))
    coverage_gaps=[];region_checks=[]
    for r in task['regions']:
        total=sum(p['area_m2'] for p in r['samples'])
        good=sum(p['area_m2'] for p in r['samples'] if best.get(p['id'],-1)>=task['quality_threshold'] and
                 len(conditions.get(p['id'],()))>=r['min_distinct_conditions'])
        if r['required'] and good/total+1e-9<r['min_qualified_fraction']:
            coverage_gaps.append(r['id'])
        region_checks.append(dict(region_id=r['id'],surface_id=r['surface_id'],required=r['required'],
            total_area_m2=total,qualified_area_m2=good,qualified_fraction=good/total,
            qualified=good/total+1e-9>=r['min_qualified_fraction']))
    category_errors=len(category_error_indices)
    claimed=end['end_reason']=='declared_complete'
    correct=not (omitted or extra or category_errors or attribute_errors or coverage_gaps)
    if end['end_reason'] not in END_REASONS:
        raise ValueError('invalid end reason')
    def diagnose(sids):
        regions=[r for r in region_checks if r['surface_id'] in sids and r['required']]
        properties=[p for p in property_checks if p['surface_id'] in sids]
        truth_indices={j for j,t in enumerate(truth) if t['surface_id'] in sids}
        prediction_indices={i for i,p in enumerate(predictions) if p['surface_id'] in sids}
        missing=omitted&truth_indices;additional=extra&prediction_indices
        repeated=duplicate_indices&prediction_indices;merged=merge_indices&truth_indices
        cats=category_error_indices&prediction_indices
        errors=[e for e in attribute_errors if e['object'] in sids]
        gaps=[r['region_id'] for r in regions if not r['qualified']]
        known_sids=required_known&sids
        applicable=bool(regions or truth_indices or known_sids)
        qualified=not (missing or additional or cats or errors or gaps) if applicable else None
        total_area=sum(r['total_area_m2'] for r in regions)
        acquired_area=sum(r['qualified_area_m2'] for r in regions)
        return dict(applicable=applicable,correct_and_qualified=qualified,
            task_kinds=sorted({r['task_kind'] for r in task['regions'] if r['surface_id'] in sids}),
            required_region_count=len(regions),qualified_region_count=sum(r['qualified'] for r in regions),
            coverage_gaps=gaps,required_area_m2=total_area,qualified_area_m2=acquired_area,
            qualified_area_fraction=None if total_area==0 else acquired_area/total_area,
            true_instance_count=len(truth_indices),reported_instance_count=len(prediction_indices),
            omissions=len(missing),false_positives=len(additional)-len(repeated),
            duplicate_counts=len(repeated),merge_diagnostics=len(merged),category_errors=len(cats),
            attribute_errors=errors,required_property_count=len(properties),
            qualified_property_count=sum(p['qualified'] for p in properties),
            known_asset_count=len(known_sids),reported_known_asset_count=len(known_sids&set(assets)),
            missing_known_asset_count=len(known_sids-set(assets)))

    # Component inventory is the requested task, not every geometric object in
    # the bridge model. These are diagnostics of acquisition and properties,
    # never buckling decisions or a calibrated stop criterion.
    component_ids=sorted({r['component_id'] for r in task['regions']})
    per_component={cid:diagnose({r['surface_id'] for r in task['regions'] if r['component_id']==cid})
                   for cid in component_ids}
    task_tracks={name:diagnose({r['surface_id'] for r in task['regions'] if r['task_kind']==kind})
                 for name,kind in [('surface_instances','instances'),('known_asset_properties','known_asset')]}
    unresolved=[cid for cid,d in per_component.items() if d['correct_and_qualified'] is not True]
    return dict(schema_version='bridge_evaluation.v1',episode_id=end['episode_id'],end_reason=end['end_reason'],
        declared_complete=claimed,correct_and_qualified=correct,false_completion=claimed and not correct,
        autonomous_success=claimed and correct,omissions=len(omitted),false_positives=len(extra)-duplicates,
        duplicate_counts=duplicates,merge_diagnostics=merges,category_errors=category_errors,
        attribute_errors=attribute_errors,coverage_gaps=coverage_gaps,true_instance_count=len(truth),
        reported_instance_count=len(predictions),strong_negative_declaration=claimed and len(predictions)==0,
        strong_negative_scope='declared_unknown_surface_instances_only; bearing_properties_evaluated_separately',
        false_strong_negative=claimed and not predictions and bool(truth),
        simulated_s=end['simulated_s'],actions=end['actions'],evaluation_protocol=asdict(cfg),
        per_component=per_component,task_tracks=task_tracks,region_checks=region_checks,
        work_order=dict(required_component_count=len(component_ids),
            qualified_component_count=len(component_ids)-len(unresolved),unresolved_components=unresolved,
            all_components_qualified=not unresolved and correct,
            status='qualified' if not unresolved and correct else 'evidence_or_property_gaps',
            scope='surface_instance_completeness_and_known_asset_measurement_only',
            buckling_events_assessed=False,calibrated_stop_assessed=False))


def aggregate(results:list[dict]) -> dict:
    n=len(results)
    if not n:raise ValueError('no evaluation episodes')
    declared=sum(r['declared_complete'] for r in results);wrong=sum(r['false_completion'] for r in results)
    negatives=sum(r['strong_negative_declaration'] for r in results);nonempty=sum(r['true_instance_count']>0 for r in results)
    fn=sum(r['false_strong_negative'] for r in results)
    summary=dict(episodes=n,declared_complete=declared,false_completion_marginal=wrong/n,
        false_completion_conditional=None if not declared else wrong/declared,
        autonomous_success_rate=sum(r['autonomous_success'] for r in results)/n,
        end_reason_rates={reason:sum(r['end_reason']==reason for r in results)/n for reason in sorted(END_REASONS)},
        mean_simulated_s=sum(r['simulated_s'] for r in results)/n,
        false_strong_negative_per_zero_declaration=None if not negatives else fn/negatives,
        false_strong_negative_per_nonempty_scene=None if not nonempty else fn/nonempty,
        denominators=dict(all_episodes=n,completion_declarations=declared,zero_declarations=negatives,nonempty_scenes=nonempty),
        claims='engineering/development results only; no calibrated risk guarantee')
    # Archived v1 metrics may lack the additive diagnostics. They remain valid
    # inputs and are excluded explicitly, rather than counted as failures or
    # silently included in a smaller denominator.
    available=[r for r in results if 'task_tracks' in r and 'per_component' in r]
    summary['diagnostic_episodes']=len(available)
    tracks={}
    for name in ('surface_instances','known_asset_properties'):
        rows=[r['task_tracks'][name] for r in available if r['task_tracks'][name]['applicable']]
        kind='known_asset' if name=='known_asset_properties' else 'instances'
        component_rows=[d for r in available for d in r['per_component'].values()
                        if d['applicable'] and kind in d['task_kinds']]
        regions=sum(r['required_region_count'] for r in rows)
        properties=sum(r['required_property_count'] for r in rows)
        tracks[name]=dict(denominators=dict(applicable_episodes=len(rows),component_episodes=len(component_rows),
            required_region_episodes=regions,required_property_episodes=properties,
            true_instance_episodes=sum(r['true_instance_count'] for r in rows),
            known_asset_episodes=sum(r['known_asset_count'] for r in rows)),
            qualified_episode_rate=None if not rows else sum(r['correct_and_qualified'] for r in rows)/len(rows),
            qualified_component_rate=None if not component_rows else sum(r['correct_and_qualified'] for r in component_rows)/len(component_rows),
            qualified_region_rate=None if not regions else sum(r['qualified_region_count'] for r in rows)/regions,
            qualified_property_rate=None if not properties else sum(r['qualified_property_count'] for r in rows)/properties)
    summary['task_tracks']=tracks
    summary['work_order']=dict(denominators=dict(episodes_with_component_diagnostics=len(available),
        component_episodes=sum(len(r['per_component']) for r in available)),
        all_components_qualified_rate=None if not available else sum(r['work_order']['all_components_qualified'] for r in available)/len(available))
    return summary
