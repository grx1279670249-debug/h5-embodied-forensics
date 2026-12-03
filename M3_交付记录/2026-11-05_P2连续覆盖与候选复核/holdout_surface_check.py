"""Third public lattice check of frozen catalogs; no candidate redesign/worlds."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,math,time
import numpy as np

from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_inventory_geometry_v2 import PublicQualityBatch,THRESHOLDS,canonical,digest
from forensics.policies.h5_feedback_policy import pose_group_id

STEP=.2
PHASE_U=.37
PHASE_V=.23


def need(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(path.read_text())


def grid(surface):
    nu=math.ceil(surface.width/STEP);nv=math.ceil(surface.height/STEP)
    du,dv=surface.width/nu,surface.height/nv
    points=[dict(id=f'{surface.component_id}:holdout037023:u{i:03d}:v{j:03d}',
        surface_id=surface.surface_id,component_id=surface.component_id,
        uv_m=[(i+PHASE_U)*du,(j+PHASE_V)*dv],area_m2=du*dv)
        for j in range(nv) for i in range(nu)]
    need(len({tuple(p['uv_m']) for p in points})==len(points),'holdout lattice contains duplicates')
    need(abs(math.fsum(p['area_m2'] for p in points)-surface.width*surface.height)<=1e-9,'holdout weights do not preserve area')
    return points,dict(requested_max_pitch_m=STEP,actual_pitch_uv_m=[du,dv],phase_uv=[PHASE_U,PHASE_V],
        points=len(points),area_m2=surface.width*surface.height,periodic_u=True,periodic_v=False,
        all_points_inside_the_bounded_surface=True,continuous_coverage_guarantee=False)


def ratio(mask,weights,domain=None):
    mask=np.asarray(mask,dtype=bool);weights=np.asarray(weights)
    if domain is None:domain=np.ones(mask.size,dtype=bool)
    denominator=float(np.sum(weights[domain]));point_denominator=int(np.count_nonzero(domain))
    selected=mask&domain
    return dict(points=int(np.count_nonzero(selected)),point_denominator=point_denominator,
        point_fraction=None if not point_denominator else float(np.count_nonzero(selected)/point_denominator),
        area_m2=float(np.sum(weights[selected])),area_denominator_m2=denominator,
        area_fraction=None if denominator==0 else float(np.sum(weights[selected])/denominator))


def distribution(values):
    v=np.asarray(values,dtype=float);v=v[np.isfinite(v)]
    if not len(v):return dict(visible_points=0,percentiles=None,histogram=None)
    edges=[0.,.60,.70,.75,.80,.85,.90,1.0000000001]
    counts,_=np.histogram(v,bins=edges)
    return dict(visible_points=len(v),percentiles={str(p):float(np.percentile(v,p)) for p in (0,5,25,50,75,95,100)},
        histogram=dict(edges=edges,counts=counts.tolist(),convention='left-inclusive/right-exclusive except final bin'))


def validate_catalog(value,baseline,label,threshold,gate):
    need(value['catalog_sha256']==digest({k:v for k,v in value.items() if k!='catalog_sha256'}),'catalog digest differs: '+label)
    for field in ('geometry_revision','surfaces','execution_parameters','position_basis'):
        need(value[field]==baseline[field],'shared public geometry/agent declaration differs: '+field)
    for aid,action in baseline['actions'].items():
        if action['task_kind']!='inventory':need(value['actions'][aid]==action,'severe/bearing action changed')
    graph=value['nominal_graph'];nodes={n['id']:n['position_m'] for n in graph['nodes']}
    need(len(nodes)==len(graph['nodes']) and graph['one_start'] is True and graph['hidden_obstacles_used'] is False,'invalid public route graph')
    adjacency={n:[] for n in nodes}
    for edge in graph['edges']:
        a,b=edge['start'],edge['end'];need(a in nodes and b in nodes,'unregistered graph endpoint')
        need(abs(edge['length_m']-math.dist(nodes[a],nodes[b]))<=1e-9,'public physical edge length differs')
        adjacency[a].append(b)
    seen={graph['start']};queue=[graph['start']]
    for node in queue:
        for after in adjacency[node]:
            if after not in seen:seen.add(after);queue.append(after)
    for cid in ('P2_C1','P2_C2'):
        task=value['tasks']['inventory:'+cid]
        need(task['quality_min_inclusive']==threshold,'wrong frozen option threshold')
        need(task.get('registered_support_required',True) is gate,'wrong frozen option registration rule')
        for aid in task['action_ids']:
            a=value['actions'][aid]
            need(a['task_id']==task['task_id'] and a['component_id']==cid and a['surface_id']==task['surface_id'],'action surface/task binding differs')
            need(a['agent_id']=='spatial' and a['node_id'] in nodes and a['platform_position_m']==nodes[a['node_id']],'action physical position differs')
            need(a['pose_group_id']==pose_group_id(a['camera_position_m'],a['forward']),'physical pose digest differs')
    return seen


def check_column(g,catalog,cid,points,reachable,threshold,gate,validation_views):
    task=catalog['tasks']['inventory:'+cid];actions=[catalog['actions'][aid] for aid in sorted(task['action_ids'])]
    poses=sorted({a['pose_group_id'] for a in actions});lookup={p:i for i,p in enumerate(poses)}
    engine=PublicQualityBatch(g,g.geometry.surface(task['surface_id']),points);n=len(points)
    visible=np.zeros((len(poses),n),dtype=bool)
    masks={q:np.zeros((len(poses),n),dtype=bool) for q in THRESHOLDS}
    linked={q:np.zeros((len(poses),n),dtype=bool) for q in THRESHOLDS}
    best=np.full(n,-math.inf);checks=set(np.linspace(0,len(actions)-1,min(validation_views,len(actions)),dtype=int).tolist())
    for index,action in enumerate(actions):
        status,quality=engine.one(action)
        if index in checks:engine.check(action,status,quality)
        if action['node_id'] not in reachable:continue
        pose=lookup[action['pose_group_id']];observed=status==2
        visible[pose]|=observed;best=np.maximum(best,np.where(observed,quality,-math.inf))
        for q in THRESHOLDS:
            qualified=observed&(quality>=q);masks[q][pose]|=qualified
            if action['qualified_patch_ids']:linked[q][pose]|=qualified
    any_visible=np.any(visible,axis=0);weights=[p['area_m2'] for p in points];sensitivity={}
    for q in THRESHOLDS:
        count=np.sum(masks[q],axis=0);linked_count=np.sum(linked[q],axis=0)
        sensitivity[format(q,'.2f')]=dict(
            quality_only={str(k):dict(full_surface=ratio(count>=k,weights),within_catalog_visible=ratio(count>=k,weights,any_visible)) for k in (1,3)},
            configured_registration_gate={str(k):dict(full_surface=ratio(linked_count>=k,weights),within_catalog_visible=ratio(linked_count>=k,weights,any_visible)) for k in (1,3)})
    operative=np.sum(linked[threshold] if gate else masks[threshold],axis=0)
    coordinates={tuple(round(x,12) for x in p['uv_m']) for p in points}
    registered={tuple(round(x,12) for x in p['uv_m']) for p in task['patches'].values()}
    proposals=catalog.get('inventory_candidate_design',{}).get(cid,{}).get('proposals',[])
    design={tuple(round(x,12) for x in r['target_uv_m']) for r in proposals}
    need(not(coordinates&registered) and not(coordinates&design),'holdout coordinates were used as registration/proposal targets')
    result=dict(candidate_actions=len(actions),distinct_physical_poses=len(poses),quality_min=threshold,
        registered_support_required=gate,geometric_visibility=ratio(any_visible,weights),
        operative_coverage={str(k):dict(full_surface=ratio(operative>=k,weights),within_catalog_visible=ratio(operative>=k,weights,any_visible)) for k in (1,3)},
        best_geometric_q_distribution=distribution(best),threshold_sensitivity=sensitivity,
        scalar_validation=dict(status='PASS',checked_pairs=engine.scalar_checks,status_counts=dict(engine.checked_statuses),
            max_quality_absolute_difference=engine.max_quality_difference,tolerance=1e-12,
            boundary_scalar_fallback_pairs=engine.boundary_scalar_calls),
        holdout_registration_coordinate_overlap=0,holdout_proposal_coordinate_overlap=0,
        points=[dict(point_id=p['id'],uv_m=p['uv_m'],area_m2=p['area_m2'],geometrically_visible=bool(any_visible[i]),
            best_q=None if not np.isfinite(best[i]) else float(best[i]),qualified_distinct_poses=int(operative[i])) for i,p in enumerate(points)])
    return result,any_visible,operative


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-catalog',type=Path,required=True);p.add_argument('--q80-catalog',type=Path,required=True)
    p.add_argument('--q75-catalog',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--validation-views',type=int,default=12);a=p.parse_args()
    need(not a.output.exists(),'fresh holdout output required');need(a.validation_views>=1,'scalar checks cannot be disabled')
    started=time.process_time();g=MixedGeometry();baseline=read(a.baseline_catalog)
    need(g.public_catalog()==baseline,'baseline catalog differs from the public solids/agent constructor')
    paths={'baseline_q80':a.baseline_catalog,'candidate_q80':a.q80_catalog,'candidate_q75':a.q75_catalog}
    options={name:read(path) for name,path in paths.items()};settings={'baseline_q80':(.8,True),'candidate_q80':(.8,False),'candidate_q75':(.75,False)}
    reachable={name:validate_catalog(c,baseline,name,*settings[name]) for name,c in options.items()}
    output=dict(schema_version='h5.inventory_public_holdout_audit.v1',scope='third public lattice, unused for candidate proposal/ranking',
        fixed_phase_uv=[PHASE_U,PHASE_V],requested_max_pitch_m=STEP,columns={},
        scalar_geometry_profile=dict(family=g.column_geometry._public_quality.config.family,quality_scale=g.column_geometry._public_quality.config.quality_scale,
            platform_quality_multiplier=g.agent.quality_multiplier,max_range_m=g.agent.max_range_m,fov_deg=g.agent.fov_deg),
        input_file_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()},
        catalog_sha256={name:c['catalog_sha256'] for name,c in options.items()},inventory_v2_candidate_reconstruction_performed=False,baseline_constructor_used=True,
        candidate_placement_or_ranking_changed=False,worlds_sampled=0,observations_generated=0,posterior_inferences=0,
        historical_private_positions_read=False,finite_grid_not_continuous_guarantee=True,pose_redundancy_is_not_independent_evidence=True)
    for cid in ('P2_C1','P2_C2'):
        points,description=grid(g.geometry.surface(cid+':shell'));results={};visibility={};counts={}
        for name,catalog in options.items():
            results[name],visibility[name],counts[name]=check_column(g,catalog,cid,points,reachable[name],*settings[name],a.validation_views)
        common=np.logical_or.reduce(list(visibility.values()));weights=[r['area_m2'] for r in points]
        for name in results:
            results[name]['operative_coverage_within_union_visible']={str(k):ratio(counts[name]>=k,weights,common) for k in (1,3)}
        output['columns'][cid]=dict(grid=description,union_geometric_visibility=ratio(common,weights),options=results)
    output['cpu_s']=time.process_time()-started;output['worker_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as stream:stream.write(canonical(output))
    print(json.dumps({'status':'PASS','cpu_s':output['cpu_s'],'worlds_sampled':0,'inventory_v2_candidate_reconstruction_performed':False,'baseline_constructor_used':True}),flush=True)


if __name__=='__main__':main()
