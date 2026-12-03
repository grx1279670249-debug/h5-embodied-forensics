"""Fixed-pose inventory quality diagnosis. No world, detector or posterior."""
import argparse, collections, math, time
import sys
from common import FROZEN, PREVIOUS, ROOT as PROJECT
sys.path.insert(0, str(FROZEN / PREVIOUS.relative_to(PROJECT) / "scripts"))
from contracts import ROOT,PACKAGE,load,save,file_sha,need
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_surface_scope import classify_surface_point
from policy_adapter import ROUTE

def covered_area(patches, external, poses):
    """Summarize only grid points with a real pose, without mutating the lookup."""
    supported = {point for point in external if poses.get(point)}
    counts = collections.Counter(len(poses.get(point, ())) for point in external)
    area = math.fsum(patches[point]["area_m2"] for point in supported)
    zero_area = math.fsum(patches[point]["area_m2"] for point in external - supported)
    total_area = math.fsum(patches[point]["area_m2"] for point in external)
    need(len(supported) + counts[0] == len(external), "zero-opportunity count mismatch")
    need(math.isclose(area + zero_area, total_area, abs_tol=1e-12), "zero-opportunity area mismatch")
    return area, counts

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args()
    p=load(PACKAGE/'proposal.json');t=time.process_time();g=WholeBridgeGeometry(WholeBridgeGeometryConfig(**p['base_geometry_config']))
    q_values=p['public_diagnosis']['q_values'];tasks={};footprints={};action_masks={}
    for tid,task in g.tasks.items():
        if task['task_kind']!='inventory':continue
        surface=g.geometry.surface(task['surface_id']);patches=task['patches']
        external={pid for pid,r in patches.items() if classify_surface_point(g.geometry,surface,r['uv_m'])['classification']=='external'}
        area=math.fsum(patches[pid]['area_m2'] for pid in external);poses={q:collections.defaultdict(set) for q in q_values}
        footprint_rows=[]
        for aid in task['action_ids']:
            rows=g.quality_rows(aid);pose=g.actions[aid]['pose_group_id'];masks={}
            for q in q_values:
                ids={r['patch_id'] for r in rows if r['patch_id'] in external and r['geometric_status']=='observed' and r['quality_proxy'] is not None and r['quality_proxy']>=q}
                masks[q]=ids
                for pid in ids:poses[q][pid].add(pose)
            action_masks[aid]=masks
            footprint_rows.append(dict(action_id=aid,pose_group_id=pose,external_qualified_area_m2={str(q):math.fsum(patches[pid]['area_m2'] for pid in masks[q]) for q in q_values}))
        results={}
        for q in q_values:
            union,counts=covered_area(patches,external,poses[q])
            values=sorted(r['external_qualified_area_m2'][str(q)] for r in footprint_rows)
            results[str(q)]=dict(union_area_m2=union,
                union_fraction=union/area,
                distinct_pose_redundancy_point_counts=dict(counts),
                footprint_area_m2=dict(min=values[0],median=values[len(values)//2],max=values[-1],mean=math.fsum(values)/len(values)))
        tasks[tid]=dict(component_id=task['component_id'],external_area_m2=area,registered_external_points=len(external),thresholds=results)
        footprints[tid]=footprint_rows
    route=load(ROUTE);need(len(route['steps'])==1729,'reference route changed')
    seen={q:collections.defaultdict(set) for q in q_values};curve=[]
    for i,step in enumerate(route['steps']):
        aid=step['action_id'];tid=step['task_id']
        if aid in action_masks:
            for q in q_values:seen[q][tid].update(action_masks[aid][q])
        curve.append(dict(route_index=i,cumulative_nominal_s=step['cumulative_s'],thresholds={str(q):{
            'column_inventory_qualified_area_m2':math.fsum(g.tasks[tid]['patches'][pid]['area_m2'] for tid,ids in seen[q].items() if not g.tasks[tid]['component_id'].startswith('RAIL_') for pid in ids),
            'rail_inventory_qualified_area_m2':math.fsum(g.tasks[tid]['patches'][pid]['area_m2'] for tid,ids in seen[q].items() if g.tasks[tid]['component_id'].startswith('RAIL_') for pid in ids)} for q in q_values}))
    need(abs(curve[-1]['cumulative_nominal_s']-12662.373848215297)<1e-8,'nominal route cost changed')
    for tid,v in tasks.items():
        vals=[v['thresholds'][str(q)]['union_area_m2'] for q in q_values]
        need(vals==sorted(vals,reverse=True),'threshold eligibility is not nested')
    result=dict(status='PASS',schema='quality_budget.public_diagnosis.v2',q_values=q_values,task_summaries=tasks,
        per_action_footprints=footprints,route_curve=curve,route_sha256=file_sha(ROUTE),geometry_config=p['base_geometry_config'],
        geometry_catalog_sha256=g.public_catalog()['catalog_sha256'],nominal_success_only=True,
        finite_registered_grid_not_continuous_completeness=True,new_worlds=0,new_detector_reports=0,new_posteriors=0,
        q_main_unchanged=.75,cpu_s=time.process_time()-t)
    save(a.output,result);print({'status':'PASS','inventory_tasks':len(tasks),'actions':len(action_masks),'cpu_s':result['cpu_s']})
if __name__=='__main__':main()
