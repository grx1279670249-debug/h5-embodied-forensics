from pathlib import Path
import json,math,collections
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'M3_交付记录/2026-10-29_信念反馈补证/结果回收/run_v2/trial/main'
paths=sorted(DATA.glob('**/evaluation/score.json'))
rows=[json.loads(p.read_text()) for p in paths]
assert len(rows)==1200
policies=('fixed8','static_belief_greedy','feedback_belief_greedy')
lights=('1','0.20')
worlds=sorted({r['base_scene_id'] for r in rows});assert len(worlds)==200
lookup={(r['base_scene_id'],r['illumination'],r['policy_id']):r for r in rows}
assert len(lookup)==1200 and set(lookup)=={(w,l,p) for w in worlds for l in lights for p in policies}
assert all(r['replicate_id'] is None and r['status']=='PASS' and r['terminal']['current'] for r in rows)
def mean(vals):return math.fsum(vals)/len(vals)
def per_episode(r):
 d=r['terminal']['diagnostics'];q=d['quality'];s=d['support'];score=r['terminal']['score'];a=r['action_diagnostics']
 m={
 'full_area_brier':score['local']['full_scope']['area_brier'],
 'full_position_brier':score['local']['full_scope']['position_brier'],
 'global_brier':score['global_event']['brier'],
 'mean_global_probability':score['global_event']['probability'],
 'observed_positions':d['observed_positions'],
 'observed_position_fraction':d['observed_positions']/144,
 'observed_area_m2':s['observed_positions']['area_m2'],
 'observed_area_fraction':s['observed_positions']['area_m2']/s['full_scope']['area_m2'],
 'qualified_positions':144-len(d['no_qualified_report_patch_ids']),
 'qualified_position_fraction':(144-len(d['no_qualified_report_patch_ids']))/144,
 'report_count':d['report_count'],
 'reports_per_observed_position':d['report_count']/d['observed_positions'] if d['observed_positions'] else None,
 'qualified_report_count':d['report_count']-d['report_outcomes'].get('indeterminate',0),
 'repeated_positions':d['repeated_positions'],
 'extra_reports_after_first_per_position':d['report_count']-d['observed_positions'],
 'repeat_geometry_requests':sum(x['same_geometry_request_number']>1 for x in a),
 'unique_geometries':sum(x['same_geometry_request_number']==1 for x in a),
 'unique_action_ids':len({x['action_id'] for x in a}),
 'requests':r['action_count'],
 'travelled_distance_m':sum(x['travelled_distance_m'] for x in a),
 'simulated_cost_s':r['total_cost_s'],
 'failed_acquisitions':sum(not x['acquisition_success'] for x in a),
 'failed_acquisition_fraction':sum(not x['acquisition_success'] for x in a)/len(a),
 'any_failed_acquisition':int(any(not x['acquisition_success'] for x in a)),
 'incomplete_processing_requests':sum(not x['processing_completed'] for x in a),
 'observed_true_b_positions':s['observed_positions']['true_b_positions'],
 'observed_true_m_positions':s['observed_positions']['true_m_positions'],
 'report_mean_q_macro':q['mean'],
 'reference_quality_reports':q['reference_quality_reports'],
 'below_reference_reports':q['below_reference_reports'],
 'true_b_reports':q['true_b_reports'],
 'true_b_reference_quality_reports':q['true_b_reference_quality_reports'],
 'observed_subset_area_brier':score['local']['observed_positions']['area_brier'],
 'unobserved_subset_area_brier':score['local']['unobserved_positions']['area_brier'],
 'initial_area_brier':r['checkpoints'][0]['score']['local']['full_scope']['area_brier'],
 'initial_global_brier':r['checkpoints'][0]['score']['global_event']['brier'],
 }
 for k,v in r['cost_by_stage_s'].items():m['cost_s_'+k]=v
 for outcome in ('buckling_cue','suspected','local_no_detection','indeterminate'):m['reports_'+outcome]=d['report_outcomes'].get(outcome,0)
 return m
out={'source':'1200 main score.json only; no raw inference/simulation','worlds':200,'replicas_included':0,'means_definition':'both: per-world equal mean of 2 illumination derivatives then equal mean over 200 worlds; each policy has 400 records, not 400 independent worlds','groups':[]}
for light in ('1','0.20','both'):
 for policy in policies:
  group=[r for r in rows if r['policy_id']==policy and (light=='both' or r['illumination']==light)]
  ms=[per_episode(r) for r in group];vals={k:mean([m[k] for m in ms]) for k in ms[0] if all(m[k] is not None for m in ms)}
  pos=sum(r['truth_support']['true_b_positions'] for r in group);touched=sum(r['terminal']['diagnostics']['support']['observed_positions']['true_b_positions'] for r in group)
  nreports=sum(r['terminal']['diagnostics']['report_count'] for r in group)
  vals.update(true_b_touch_pooled=touched/pos,positive_position_records=pos,positive_position_records_touched=touched,reference_report_fraction_pooled=sum(r['terminal']['diagnostics']['quality']['reference_quality_reports'] for r in group)/nreports,qualified_report_fraction_pooled=sum(m['qualified_report_count'] for m in ms)/nreports,report_q_pooled=sum(r['terminal']['diagnostics']['quality']['mean']*r['terminal']['diagnostics']['quality']['count'] for r in group)/nreports)
  vals['true_b_touch_macro_positive_worlds']=mean([r['terminal']['diagnostics']['support']['observed_positions']['true_b_positions']/r['truth_support']['true_b_positions'] for r in group if r['truth_support']['true_b_positions']])
  out['groups'].append({'light':light,'policy':policy,'episodes':len(group),'means':vals,'termination_counts':dict(collections.Counter(r['termination'] for r in group)),'failure_reasons':dict(sum((collections.Counter(r['action_failure_counts']) for r in group),collections.Counter())),'technical_failures':sum(r['technical_failure'] for r in group)})
Path(__file__).with_name('完整指标汇总.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
for group in out['groups']:
 if group['light']=='both':print(json.dumps(group,ensure_ascii=False,indent=2))
