from pathlib import Path
import json,math,collections
root=Path(__file__).resolve().parents[2]/'M3_交付记录/2026-10-29_信念反馈补证/结果回收/run_v2/trial/main'
rows=[json.loads(p.read_text()) for p in sorted(root.rglob('score.json'))]
assert len(rows)==1200 and all(x['replicate_id'] is None for x in rows)
worlds=collections.defaultdict(list)
for r in rows:worlds[r['base_scene_id']].append(r)
assert len(worlds)==200 and all(len(v)==6 for v in worlds.values())
for v in worlds.values():
 assert len({json.dumps(x['truth_support'],sort_keys=True) for x in v})==1
 assert len({x['static_world_sha256'] for x in v})==1
representative=[v[0] for v in worlds.values()]
full_area=sum(r['terminal']['score']['local']['full_scope']['area_m2'] for r in representative)
pos_area=sum(r['terminal']['score']['local']['full_scope']['truth_positive']['area_m2'] for r in representative)
pos_count=sum(r['truth_support']['true_b_positions'] for r in representative)
out={'worlds':200,'positions':28800,'true_positions':pos_count,'position_prevalence':pos_count/28800,'positive_worlds':sum(r['truth_support']['any_event'] for r in representative),'total_area':full_area,'positive_area':pos_area,'area_prevalence':pos_area/full_area,'zero_forecast_area_brier':sum(r['terminal']['score']['local']['full_scope']['truth_positive']['area_m2']/r['terminal']['score']['local']['full_scope']['area_m2'] for r in representative)/200,'groups':[]}
for light in ('1','0.20','both'):
 for policy in ('fixed8','static_belief_greedy','feedback_belief_greedy'):
  group=[r for r in rows if r['policy_id']==policy and (light=='both' or r['illumination']==light)]
  fields={}
  for phase in ('start','end'):
   scores=[(r['checkpoints'][0] if phase=='start' else r['terminal'])['score'] for r in group]
   loc=[s['local']['full_scope'] for s in scores]
   f={'area_brier':sum(s['area_brier'] for s in loc)/len(loc),'global_brier':sum(s['global_event']['brier'] for s in scores)/len(scores)}
   for label in ('truth_positive','truth_negative'):
    z=[s[label] for s in loc if s[label]['positions']>0]
    area=sum(s['area_m2'] for s in z)
    count=sum(s['positions'] for s in z)
    f[label]={'nonempty_rows':len(z),'positions':count,'area_brier_micro':sum(s['area_brier']*s['area_m2'] for s in z)/area,'area_brier_macro':sum(s['area_brier'] for s in z)/len(z),'probability_area_micro':sum(s['area_weighted_probability']*s['area_m2'] for s in z)/area,'probability_macro':sum(s['area_weighted_probability'] for s in z)/len(z),'probability_position_micro':sum(s['mean_probability']*s['positions'] for s in z)/count}
   fields[phase]=f
  fields['delta_area_brier']=fields['end']['area_brier']-fields['start']['area_brier']
  fields['brier_skill_vs_start']=1-fields['end']['area_brier']/fields['start']['area_brier']
  out['groups'].append({'light':light,'policy':policy,**fields})
Path(__file__).with_name('指标分层复算.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))
for x in out['groups']:
 print(x['light'],x['policy'], 'start',x['start']['area_brier'],'end',x['end']['area_brier'],'skill',x['brier_skill_vs_start'])
 print('positive',x['end']['truth_positive']);print('negative',x['end']['truth_negative'])
# Additional identities: full-area means can be pooled because scope area is fixed.
full_area_values=sorted({r['terminal']['score']['local']['full_scope']['area_m2'] for r in rows})
assert len(full_area_values)==1
out['common_full_scope_area_m2']=full_area_values[0]
out['initial_global_probabilities']=sorted({r['checkpoints'][0]['score']['global_event']['probability'] for r in rows})
out['initial_area_mean_probabilities']=sorted({r['checkpoints'][0]['score']['local']['full_scope']['area_weighted_probability'] for r in rows})
errors=[]
for g in out['groups']:
 for phase in ('start','end'):
  fields=g[phase]
  reconstructed=out['area_prevalence']*fields['truth_positive']['area_brier_micro']+(1-out['area_prevalence'])*fields['truth_negative']['area_brier_micro']
  error=abs(reconstructed-fields['area_brier']);errors.append(error)
  fields['area_prevalence_weighted_reconstruction']=reconstructed
  fields['reconstruction_error']=error
assert max(errors)<1e-14
out['max_reconstruction_error']=max(errors)
out['aggregation']='micro: sum(subgroup area * subgroup quantity) / sum(subgroup area); macro: equal mean over nonempty world-condition rows; 200 independent worlds, paired lights, replicas excluded'
Path(__file__).with_name('指标分层复算.json').write_text(json.dumps(out,indent=2))
