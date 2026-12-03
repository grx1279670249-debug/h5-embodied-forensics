"""Read-only descriptive analysis and fixed-position geometry probes."""
from pathlib import Path
from collections import Counter
import argparse,gzip,hashlib,importlib.util,json,math,sys,time,gc
PKG=Path(__file__).resolve().parents[1];ROOT=PKG.parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import candidate_review_summary as candidates
from forensics.sim.h5_inventory_geometry_v2 import InventoryGeometryV2,InventoryGeometryV2Config

def read(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt') as f:return json.load(f)
    return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();started=time.process_time()
    assert not a.output.exists();a.output.mkdir(parents=True)
    manifest=read(PKG/'prepared_run_v4/manifest.json')
    for relative,digest in manifest['sources'].items():assert sha(ROOT/relative)==digest,relative
    old=ROOT/'M3_交付记录/2026-11-04_P2三轨混合任务/independent_review/summarize_results.py'
    spec=importlib.util.spec_from_file_location('frozen_pure_metric_arithmetic',old);stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
    indexes=sorted((PKG/'main_v1').glob('*/result.json'));assert len(indexes)==4
    rows=[];source_hashes={};review_rows=[]
    for path in indexes:
        r=read(path);score_meta=r['artifacts']['scores'];score=stats.optional_score(PKG/score_meta['path'],score_meta,r)
        rows.append(dict(episode_id=r['spec']['episode_id'],world_index=r['spec']['world_index'],
            actions=r['actions'],total_cost_s=r['total_cost_s'],task_action_counts=r['task_action_counts'],end_reason=r['end_reason'],
            terminal=stats.extract_terminal(r['terminal']),supplemental_score=score))
        source_hashes[str(path.relative_to(ROOT))]=sha(path)
        review_rows.append(candidates.analyze_episode(path.parent))
    aggregate=stats.aggregate_budget(rows)
    save(a.output/'metrics.json',dict(status='PASS',independent_worlds=4,episodes=rows,aggregate=aggregate,
        statistic_unit='world; asset/cell/instance summaries are descriptive denominators, not independent replicates',
        old_new_causal_comparison=False,public_parameters_selected_before_these_worlds=True,
        metric_arithmetic_source_sha256=sha(old),input_sha256=source_hashes))
    review_report=dict(schema_version=candidates.SCHEMA,role='private_evaluation_only',analysis_script_sha256=sha(Path(candidates.__file__)),
        independent_acceptance_audit=False,new_sampling=False,policy_inference=False,geometry_recomputed=False,
        terminal_matching_recomputed=False,old_new_causal_comparison=False,engineering_completion_assessed=False,
        method='Archived source joins and counts only; private labels never become selector inputs',
        aggregate=candidates.aggregate(review_rows),episodes=review_rows)
    save(a.output/'candidate_review_private.json',review_report)
    (a.output/'candidate_review_notes_zh.txt').write_text(candidates.chinese_notes(review_report))
    del review_rows;gc.collect()
    selected=read(PKG/'prepared_design_v1/selection.json');g=InventoryGeometryV2(InventoryGeometryV2Config(**selected['geometry_config']))
    assert g.public_catalog()['catalog_sha256']==selected['catalog_sha256']
    probes=[]
    for path in indexes:
        r=read(path);private=read(path.parent/'private.json.gz')
        for cid,task in private['inventory'].items():
            tid='inventory:'+cid;matches={m['truth_id'] for m in r['terminal']['inventory']['tasks'][tid]['instance_metrics']['matches']}
            for item in task['instances']:
                seen=[];qualified=[];statuses=Counter();occluders=Counter();surface=g.geometry.surface(item['surface_id']);point=surface.point(*item['uv_m'])
                for aid in g.tasks[tid]['action_ids']:
                    status,q=g.inventory_point_quality(aid,item['uv_m']);statuses[status]+=1
                    if status=='observed':
                        seen.append((q,aid))
                        if q>=selected['geometry_config']['quality_min']:qualified.append(aid)
                    elif status=='occluded':
                        camera=tuple(g.actions[aid]['camera_position_m'])
                        for solid in g.geometry.solids:
                            if solid.intersects(camera,point):occluders[solid.component_id]+=1
                containing=[dict(solid_id=s.solid_id,component_id=s.component_id,kind=s.kind,
                    local_point_m=list(s.frame.local(point)),size=list(s.size)) for s in g.geometry.solids
                    if s.component_id!=cid and s.intersects(point,point,open_ends=False)]
                actual=[z for z in private['observation_audits'] if z['task_id']==tid]
                probes.append(dict(episode_id=r['spec']['episode_id'],component_id=cid,truth_id=item['truth_id'],category=item['category'],uv_m=item['uv_m'],
                    matched=item['truth_id'] in matches,nominal_geometric_status_counts=dict(statuses),nominal_geometrically_visible=len(seen),
                    nominal_qualified_actions=len(qualified),best_nominal_quality=max((q for q,aid in seen),default=None),
                    actual_eligible_captures=sum(item['truth_id'] in z['eligible_truth_ids'] for z in actual),
                    occluding_component_ray_hits=dict(occluders),other_solids_containing_or_touching_target_point=containing,
                    geometrically_unavailable_means_only_current_registered_catalog=True))
    save(a.output/'instance_opportunity_probe.json',dict(status='PASS',private_evaluator_only=True,new_worlds=0,new_observations=0,
        threshold=selected['geometry_config']['quality_min'],catalog_sha256=selected['catalog_sha256'],instances=probes,
        true_instances=len(probes),nominally_qualified=sum(x['nominal_qualified_actions']>0 for x in probes),
        actually_qualified=sum(x['actual_eligible_captures']>0 for x in probes),matched=sum(x['matched'] for x in probes),
        caution='Point-in-solid includes contact boundaries; it is not an independently validated exposed-surface taxonomy. No change to masks or truth.'))
    for relative,digest in manifest['sources'].items():assert sha(ROOT/relative)==digest,relative
    save(a.output/'analysis_receipt.json',dict(status='PASS',cpu_s=time.process_time()-started,new_worlds=0,new_observations=0,
        no_protected_code_or_main_artifacts_modified=True,source_manifest_sha256=sha(PKG/'prepared_run_v4/manifest.json'),
        script_sha256=sha(Path(__file__))))
    print(json.dumps(dict(status='PASS',cpu_s=time.process_time()-started,instances=len(probes),qualified=sum(x['nominal_qualified_actions']>0 for x in probes))),flush=True)
if __name__=='__main__':main()
