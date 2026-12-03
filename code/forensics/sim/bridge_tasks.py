"""Public finite tasks and nominal candidate generation; no private damage input."""
from __future__ import annotations

import math
from dataclasses import asdict
from forensics.evidence.schema import (TaskSpec,InspectionRegion,SurfacePoint,CandidateView,SensorPose,task_to_dict)
from forensics.evidence.bridge_state_contract import VERSION, public_copy,validate_task
from forensics.sim.bridge_geometry import BridgeGeometry,sub,add,mul,unit
from forensics.sim.bridge_agents import AgentConfig,MODES
from forensics.sim.bridge_motion import MotionGraph
from forensics.sim.bridge_scope import (TASK_REVISIONS,FULL_COLUMN_REVISIONS,full_column_partitions,
    column_priority_zones,rail_partitions,validate_scope_parameters)


def build_task(geometry: BridgeGeometry, agents: tuple[AgentConfig,...],graphs: dict[str,MotionGraph],
               *, scope='p2_mixed', samples_per_axis=3, max_actions=32, time_budget_s=240.,
               quality_threshold=.3,railing_region_max_length_m=4.,
               column_priority_bottom_m=1.,column_priority_top_m=.5,
               column_priority_connection_margin_m=.25) -> dict:
    if scope not in {'p2_mixed','ground_core','spatial_core','whole_bridge','p2_c1'} or not isinstance(samples_per_axis,int) or not 2<=samples_per_axis<=20:
        raise ValueError('invalid finite task scope/sampling density')
    if not math.isfinite(time_budget_s) or time_budget_s<=0 or not isinstance(max_actions,int) or max_actions<1 or not 0<quality_threshold<=1:
        raise ValueError('invalid budgets/quality threshold')
    validate_scope_parameters(railing_region_max_length_m,column_priority_bottom_m,
        column_priority_top_m,column_priority_connection_margin_m)
    cfg=geometry.config; focus=cfg.axes_x[2]; regions=[]; candidates=[]; public_surfaces=[]
    reference=getattr(cfg,'prototype',None)=='four_box_reference_v1'
    revision=getattr(cfg,'geometry_revision',None)
    full_columns=reference and revision in FULL_COLUMN_REVISIONS
    if scope=='whole_bridge' and not full_columns:
        raise ValueError('whole_bridge requires the revised full-column geometry')
    if scope=='p2_c1' and not full_columns:
        raise ValueError('p2_c1 requires the revised full-column geometry')
    priority_zones=[];priority_area={}
    component_info={c['component_id']:c for c in geometry.components}
    for s in geometry.surfaces:
        info=component_info.get(s.component_id,{})
        spatial_target=(info.get('support_id')=='P2' and info.get('inspection_role') in {'column','bearing'}) if reference else s.component_id in {'P2_C1','P2_C2','P2_B_L','P2_B_R'}
        selected=(s.surface_id=='RAIL_R:inner' and scope in {'p2_mixed','ground_core'}) or (
            spatial_target and scope in {'p2_mixed','spatial_core'})
        if scope=='whole_bridge':
            selected=(s.surface_id in {'RAIL_L:inner','RAIL_R:inner'} or
                info.get('inspection_role') in {'column','bearing'})
        if scope=='p2_c1':
            selected=s.component_id=='P2_C1'
        if not selected:
            continue
        public_surfaces.append(dict(id=s.surface_id,component_id=s.component_id,kind=s.kind,
            width_m=s.width,height_m=s.height,radius_m=s.radius,frame=asdict(s.frame),
            task_kind=s.task_kind,reference_surface=s.reference_surface,categories=list(s.categories)))
        if s.component_id.startswith('RAIL'):
            partitions=rail_partitions(s,railing_region_max_length_m) if scope=='whole_bridge' else [
                (focus-2+cfg.overhang_m,focus+cfg.overhang_m,0.,s.height),
                (focus+cfg.overhang_m,focus+2+cfg.overhang_m,0.,s.height)]
        elif s.kind=='cylinder':
            if full_columns:
                partitions=full_column_partitions(s,cfg)
                zones,area=column_priority_zones(s,cfg,bottom_m=column_priority_bottom_m,
                    top_m=column_priority_top_m,connection_margin_m=column_priority_connection_margin_m)
                priority_zones.extend(zones);priority_area[s.component_id]=area
            else:
                # Historical finite bands retain their original local coordinates.
                partitions=[(i*s.width/4,(i+1)*s.width/4,z0,z1) for i in range(4) for z0,z1 in ((.2,1.5),(1.5,3.))]
        else:
            partitions=[(0.,s.width,0.,s.height)]
        for index,bounds in enumerate(partitions):
            u0,u1,v0,v1=bounds;area=(u1-u0)*(v1-v0);rid=s.surface_id+f':r{index:02d}'
            samples=[dict(id=f'{rid}:s{j}_{i}',uv_m=[u0+(i+.5)*(u1-u0)/samples_per_axis,v0+(j+.5)*(v1-v0)/samples_per_axis],
                          area_m2=area/samples_per_axis**2) for j in range(samples_per_axis) for i in range(samples_per_axis)]
            attrs=(['offset_m','gap_m'] if s.task_kind=='known_asset' else ['class_and_extent'])
            regions.append(dict(id=rid,surface_id=s.surface_id,component_id=s.component_id,required=True,
                task_kind=s.task_kind,bounds_uv_m=list(bounds),area_m2=area,samples=samples,
                required_attributes=attrs,min_distinct_conditions=1,min_qualified_fraction=.85,
                min_target_scale_m=.0005))
            if full_columns and s.kind=='cylinder':
                relevant=[z for z in priority_zones if z['surface_id']==s.surface_id
                    and min(v1,z['bounds_uv_m'][3])>max(v0,z['bounds_uv_m'][2])]
                union=[]
                for a,b in sorted((max(v0,z['bounds_uv_m'][2]),min(v1,z['bounds_uv_m'][3])) for z in relevant):
                    if union and a<=union[-1][1]:union[-1][1]=max(union[-1][1],b)
                    else:union.append([a,b])
                regions[-1]['synthetic_priority']=dict(source_kind='synthetic_geometric_priority',
                    zone_ids=[z['id'] for z in relevant],overlap_fraction=sum(b-a for a,b in union)/(v1-v0),
                    planning_only=True)
    for agent in agents:
        graph=graphs[agent.agent_id]
        reachable=graph.reachable()
        # Camera feasibility is a node property, not a region property.
        camera_nodes=[]
        for nid,node in graph.nodes.items():
            if nid not in reachable or (agent.agent_id=='ground' and node.layer!='deck'):
                continue
            camera=add(node.position,(0.,0.,.5 if agent.agent_id=='ground' else 0.))
            if math.dist(camera,node.position)<=agent.camera_reach_m and not geometry.blocked(node.position,camera):
                camera_nodes.append((nid,camera))
        for region in regions:
            s=geometry.surface(region['surface_id']);u0,u1,v0,v1=region['bounds_uv_m'];u,v=(u0+u1)/2,(v0+v1)/2
            target=s.point(u,v); options=[]
            ref=geometry.surface(s.reference_surface) if s.reference_surface else None
            ref_target=ref.point(ref.width/2,ref.height/2) if ref else None
            # Ground vehicle remains on the deck, with no bridge-underpass link.
            if agent.agent_id=='ground' and component_info[s.component_id].get('inspection_role') in {'column','bearing'}:
                continue
            for nid,camera in camera_nodes:
                distance=math.dist(camera,target)
                if distance<.25 or distance>agent.max_range_m or sum(a*b for a,b in zip(sub(camera,target),s.normal(u,v)))<=0:
                    continue
                target_visible=not geometry.blocked(camera,target)
                ref_visible=None
                if ref is not None:
                    toward_ref=sub(ref_target,camera);ref_distance=math.dist(camera,ref_target)
                    ref_visible=(.1<=ref_distance<=agent.max_range_m and
                        sum(a*b for a,b in zip(sub(camera,ref_target),ref.normal(ref.width/2,ref.height/2)))>0 and
                        sum(a*b for a,b in zip(unit(sub(target,camera)),unit(toward_ref)))>=math.cos(math.radians(agent.fov_deg/2)) and
                        not geometry.blocked(camera,ref_target))
                options.append((not target_visible,distance,nid,camera,ref_visible))
            # Nominal alternatives selected only from public geometry.
            good=sorted(x for x in options if not x[0]);bad=sorted(x for x in options if x[0])
            if not good:
                continue  # no nominal observing opportunity; region still required
            selected=good[:2]+(bad[:1] if bad else good[-1:] if len(good)>2 else [])
            if full_columns and ref is not None:
                dual=[x for x in good if x[4]]
                reference_missing=[x for x in good if not x[4]]
                # Preserve counterexamples without allowing them to displace
                # feasible measurement views. No private damage is consulted.
                selected=dual[:2]+reference_missing[:1]+bad[:1]
                if not selected:selected=good[:2]
            for target_blocked,distance,nid,camera,ref_visible in selected:
                forward=unit(sub(target,camera))
                for mode in MODES:
                    vid=len(candidates)
                    candidates.append(dict(id=f'action_{vid:04d}',viewpoint_id=vid,agent_id=agent.agent_id,
                        region_id=region['id'],surface_id=s.surface_id,component_id=s.component_id,node_id=nid,
                        platform_position_m=list(graph.nodes[nid].position),camera_position_m=list(camera),
                        forward=list(forward),mode=mode,nominal_distance_m=distance,
                        nominal_target_visible=not target_blocked,
                        nominal_reference_visible=ref_visible,
                        nominal_measurement_opportunity=(s.task_kind=='known_asset' and
                            not target_blocked and ref_visible is True and MODES[mode]['measure']),
                        reachability_basis='nominal_geometry_and_workspace',actual_reachability='unknown'))
                    if 'synthetic_priority' in region:
                        candidates[-1]['synthetic_priority']=region['synthetic_priority']
    m2_regions=tuple(InspectionRegion(r['id'],r['surface_id'],r['surface_id']+':uv',
        tuple(SurfacePoint(p['id'],*p['uv_m']) for p in r['samples']),component_id=r['component_id']) for r in regions)
    views=tuple(CandidateView(c['viewpoint_id'],c['agent_id'],SensorPose('bridge_world',tuple(c['camera_position_m']),tuple(c['forward']),basis='nominal_candidate')) for c in candidates)
    cats=tuple(sorted({c for s in public_surfaces for c in s['categories']}))
    if full_columns:
        if revision not in TASK_REVISIONS:
            raise ValueError('full-column geometry requires an explicit task version')
        task_id=f'bridge_{"whole" if scope=="whole_bridge" else "p2"}_four_box_{TASK_REVISIONS[revision]}'
        if scope=='p2_c1':
            task_id=f'bridge_p2_c1_four_box_{TASK_REVISIONS[revision]}'
    else:
        task_id='bridge_p2_four_box_v1' if reference else 'bridge_p2_v1'
    m2=task_to_dict(TaskSpec(task_id,regions[0]['component_id'],regions[0]['surface_id'],m2_regions,views,cats,'m',max_actions,quality_threshold)) if views else None
    task=dict(schema_version=VERSION,id=task_id,scope=scope,regions=regions,candidates=candidates,
        surfaces=public_surfaces,components=list(geometry.components),bridge_config=asdict(cfg),
        agents=[dict(id=a.agent_id,**asdict(a)) for a in agents],
        nominal_graphs={aid:dict(start=g.start,nodes=[asdict(n) for n in g.nodes.values()],edges=[asdict(e) for e in g.edges.values()],discretization=g.discretization) for aid,g in graphs.items()},
        priority_zones=priority_zones,priority_area_by_component_m2=priority_area,
        priority_semantics='public synthetic planning zones; no event labels or inspection exemptions; overlapping area counted once',
        partition_parameters=dict(railing_region_max_length_m=railing_region_max_length_m,
            column_sectors=4,column_full_height=full_columns,column_base_band_m=1.,
            column_priority_bottom_m=column_priority_bottom_m,column_priority_top_m=column_priority_top_m,
            column_priority_connection_margin_m=column_priority_connection_margin_m),
        max_actions=max_actions,time_budget_s=time_budget_s,primary_budget='simulated_seconds',
        quality_threshold=quality_threshold,m2_task=m2,geometry_basis='drawing_constrained_simplified_bridge' if reference else 'synthetic_nominal_parametric_bridge',
        instance_rule='one connected physical episode; exposed rebar is spall attribute',
        attribute_requirements=dict(crack=['length_m','width_m'],pavement_crack=['length_m','width_m'],
            spall=['area_m2','exposed_rebar'],rust=['area_m2'],bearing_anomaly=['offset_m','gap_m']),
        current_visibility_basis='ideal_geometric_sensor_proxy',length_unit='m',time_unit='s',angle_unit='rad')
    validate_task(task)
    return public_copy(task)
