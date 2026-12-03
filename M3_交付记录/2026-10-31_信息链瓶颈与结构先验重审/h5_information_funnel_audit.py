from pathlib import Path
import json,math,collections,hashlib,tarfile
ROOT=Path('/home/gu/大论文/final_embodied_AI')
DATA=ROOT/'M3_交付记录/2026-10-29_信念反馈补证/结果回收/run_v2/trial'
paths=sorted((DATA/'main').glob('**/evaluation/score.json'))
rows=[json.loads(p.read_text()) for p in paths]
assert len(rows)==1200 and all(r['replicate_id'] is None for r in rows)
policies=['fixed8','static_belief_greedy','feedback_belief_greedy']
worlds=sorted({r['base_scene_id'] for r in rows});assert len(worlds)==200
lookup={(r['base_scene_id'],r['illumination'],r['policy_id']):r for r in rows}
assert set(lookup)=={(w,l,p) for w in worlds for l in ('1','0.20') for p in policies}
for w in worlds:
 group=[r for r in rows if r['base_scene_id']==w]
 assert len({r['static_world_sha256'] for r in group})==1
 assert len({json.dumps(r['truth_support'],sort_keys=True) for r in group})==1
representative=[lookup[(w,'1','fixed8')] for w in worlds]
assert sum(r['truth_support']['true_b_positions'] for r in representative)==173
out={'scope':'read-only existing score aggregates; no private world reconstruction','independent_worlds':200,'true_b_positions_once_per_world':173,'positive_worlds':sum(r['truth_support']['any_event'] for r in representative),'groups':[],'coverage_limits':[]}
for light in ('1','0.20'):
 for policy in policies:
  g=[lookup[(w,light,policy)] for w in worlds]
  posg=[r for r in g if r['truth_support']['any_event']]
  finals=[r['terminal']['diagnostics'] for r in g]
  touch=sum(d['support']['observed_positions']['true_b_positions'] for d in finals)
  high=sum(d['quality']['true_b_reference_quality_reports'] for d in finals)
  reports=sum(d['quality']['true_b_reports'] for d in finals)
  subsets={}
  for label in ('full_scope','observed_positions','unobserved_positions'):
   z=[r['terminal']['score']['local'][label]['truth_positive'] for r in g]
   nz=[v for v in z if v['positions']>0]
   area=math.fsum(v['area_m2'] for v in nz)
   subsets[label]={'true_b_positions':sum(v['positions'] for v in z),'area_m2':area,'positive_worlds':len(nz),'positive_probability_area_micro':math.fsum(v['area_weighted_probability']*v['area_m2'] for v in nz)/area,'positive_brier_area_micro':math.fsum(v['area_brier']*v['area_m2'] for v in nz)/area}
  by_prefix=[]
  for k in range(9):
   diags=[r['checkpoints'][k]['diagnostics'] for r in g]
   by_prefix.append({'prefix':k,'true_b_positions_touched':sum(d['support']['observed_positions']['true_b_positions'] for d in diags),'true_b_reports':sum(d['quality']['true_b_reports'] for d in diags),'true_b_high_q_reports':sum(d['quality']['true_b_reference_quality_reports'] for d in diags)})
  out['groups'].append({'light':light,'policy':policy,'worlds':200,'positive_worlds':106,'true_b_positions_total':173,'true_b_positions_touched':touch,'true_b_positions_untouched':173-touch,'touch_rate':touch/173,'true_b_report_count':reports,'true_b_reference_q_report_count':high,'reference_q_share_of_true_b_reports':high/reports,'positive_worlds_with_any_b_report':sum(r['terminal']['diagnostics']['quality']['true_b_reports']>0 for r in posg),'positive_worlds_with_any_b_reference_q_report':sum(r['terminal']['diagnostics']['quality']['true_b_reference_quality_reports']>0 for r in posg),'true_b_subset_scores':subsets,'prefixes':by_prefix})
manifest=json.loads((DATA/'summary/completion.json').read_text())['file_hashes']
out['local_artifacts']={'present_noncompressed_files':sum((DATA/p).exists() for p in manifest if not p.endswith('.gz')),'expected_noncompressed_files':sum(not p.endswith('.gz') for p in manifest),'present_compressed_files':sum((DATA/p).exists() for p in manifest if p.endswith('.gz')),'expected_compressed_files':sum(p.endswith('.gz') for p in manifest)}
out['coverage_limits']=['No realised per-patch B/E/M map in the recovered main scores; plan seeds do not supply observed truth positions.','High-q report counts are report counts, not unique touched-position counts or independent evidence.','Cannot separate unknown B-specific geometry opportunity, E=0, M and C mechanisms from score aggregates alone.','Observed true-B probability/Brier are conditional on strategy-selected subsets, diagnostic only.']
archives=[]
for archive in sorted(DATA.parents[2].rglob('*.tar.gz')):
 with tarfile.open(archive) as bundle:
  names=bundle.getnames()
  relevant=[n for n in names if '/trial/main/' in n or n.startswith('trial/main/') or ('/feedback_episode_' in n and (n.endswith('public/episode.json.gz') or n.endswith('private/audit.json.gz')))]
 archives.append({'path':str(archive.relative_to(ROOT)),'member_count':len(names),'matching_main_result_entries':len(relevant)})
out['archive_inventory']=archives
recovery=[]
for score_path,row in zip(paths,rows):
 base=score_path.parent.parent
 names=['public/episode.json.gz']
 if row['policy_id']=='fixed8' and row['illumination']=='1':names.append('private/audit.json.gz')
 receipt=json.loads((base/'receipt.json').read_text())
 for name in names:
  logical=name[:-3]
  recovery.append({'path':str((base/name).relative_to(DATA)),'file_sha256':receipt['files'][name],'logical_sha256':receipt['logical_content_sha256'][logical],'kind':'private' if name.startswith('private') else 'public'})
assert len(recovery)==1400 and sum(x['kind']=='private' for x in recovery)==200
out['minimum_recovery_scope']={'independent_main_worlds':200,'main_public_episodes':1200,'representative_private_world_audits':200,'total_gzip_files':1400,'replicas':0,'reference_arm':'fixed8 and illumination=1','binding':'check compressed and decompressed SHA; recompute shared static_world_sha256 before reusing truth across six arms','not_included':'raw_engine, numerics, runtime gzip, replicas; not full-chain scientific re-audit'}
Path('/tmp/h5_information_funnel_minimum_recovery.json').write_text(json.dumps(recovery,ensure_ascii=False,indent=2)+'\n')
Path(__file__).with_suffix('.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='groups'},ensure_ascii=False))
for r in out['groups']:
 print(json.dumps({k:v for k,v in r.items() if k not in ['true_b_subset_scores','prefixes']},ensure_ascii=False))
 print('true B mean p observed/unobserved',r['true_b_subset_scores']['observed_positions']['positive_probability_area_micro'],r['true_b_subset_scores']['unobserved_positions']['positive_probability_area_micro'])
