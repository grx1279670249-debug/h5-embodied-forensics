"""Public continuous-surface opportunity audit and versioned inventory helpers.

No historical private positions, worlds or observations are read. Batch quality
uses the existing exact solid-ray blocker; only range/FOV/incidence arithmetic
is vectorized. Boundary decisions are sent back to the scalar public kernel.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass,asdict
import copy,hashlib,json,math
import numpy as np

from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_multi_geometry import COMPONENT_IDS
from forensics.sim.column_view_candidates import _Connections
from forensics.sim.bridge_geometry import unit,sub
from forensics.policies.h5_feedback_policy import pose_group_id

VERSION='h5.inventory_public_surface_audit.v1'
THRESHOLDS=(.60,.70,.75,.80)
STATUS_NAMES=('out_of_view','occluded','observed')


def require(value,message):
    if not value:raise ValueError(message)


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def surface_grid(surface,step_m=.2,*,offset=False,identity_prefix=None):
    """Periodic u, bounded v: nodal/trapezoid and half-cell validation grids."""
    require(type(step_m) in (int,float) and math.isfinite(step_m) and step_m>0,'positive public sampling pitch required')
    require(surface.kind=='cylinder','first audit is limited to the registered column cylinders')
    nu=max(1,math.ceil(surface.width/step_m));nv=max(1,math.ceil(surface.height/step_m))
    du,dv=surface.width/nu,surface.height/nv
    prefix=identity_prefix or surface.component_id+(':inventory.offset' if offset else ':inventory.nodes')
    rows=[]
    for j in range(nv if offset else nv+1):
        v=(j+.5)*dv if offset else j*dv
        vertical_weight=dv if offset or 0<j<nv else dv/2
        for i in range(nu):
            u=(i+.5)*du if offset else i*du
            rows.append(dict(id=f'{prefix}:u{i:03d}:v{j:03d}',component_id=surface.component_id,
                surface_id=surface.surface_id,uv_m=[u,v],area_m2=du*vertical_weight))
    require(abs(math.fsum(r['area_m2'] for r in rows)-surface.width*surface.height)<=1e-9,'grid weights do not preserve surface area')
    return dict(grid_kind='half_cell_offset' if offset else 'periodic_u_bounded_v_nodes',
        requested_max_pitch_m=step_m,actual_pitch_uv_m=[du,dv],periodic_u=True,periodic_v=False,
        boundary_rule='u circumference endpoint is not duplicated; nodal v endpoints use half weights',
        points=rows,area_m2=surface.width*surface.height,
        interpretation='deterministic finite public quadrature, not a guarantee for every continuous surface point')


class PublicQualityBatch:
    """Compute each pose/point q once and reuse it for all public thresholds."""
    def __init__(self,mixed_geometry,surface,points):
        self.g=mixed_geometry;self.surface=surface;self.rows=points
        self.xyz=np.asarray([surface.point(*p['uv_m']) for p in points],dtype=np.float64)
        self.normals=np.asarray([surface.normal(*p['uv_m']) for p in points],dtype=np.float64)
        self.xyz_tuples=[tuple(float(x) for x in point) for point in self.xyz]
        self.oracle=mixed_geometry.column_geometry._public_quality
        require(self.oracle.config.family in ('rational','exponential'),'unknown frozen geometric quality family')
        self.boundary_scalar_calls=0;self.scalar_checks=0;self.max_quality_difference=0.;self.checked_statuses=Counter()

    def one(self,action):
        camera=tuple(action['camera_position_m']);forward=np.asarray(action['forward'],dtype=np.float64)
        delta=self.xyz-np.asarray(camera);distance=np.sqrt(np.sum(delta*delta,axis=1))
        safe=distance>1e-9;inv=np.zeros_like(distance);inv[safe]=1./distance[safe]
        direction=delta*inv[:,None]
        cosine=np.sum(direction*forward,axis=1);incidence=np.sum(-direction*self.normals,axis=1)
        fov=math.cos(math.radians(self.g.agent.fov_deg/2))
        eligible=safe&(distance<=self.g.agent.max_range_m)&(cosine>=fov)&(incidence>0.)
        statuses=np.zeros(len(self.rows),dtype=np.uint8);qualities=np.full(len(self.rows),np.nan,dtype=np.float64)
        attenuation=(1./(1.+(distance/5.)**2) if self.oracle.config.family=='rational' else np.exp(-distance/7.))
        nominal=np.clip(self.oracle.config.quality_scale*self.g.agent.quality_multiplier*incidence*attenuation,0.,1.)
        boundary=(np.abs(distance-self.g.agent.max_range_m)<=1e-10)|(np.abs(distance-1e-9)<=1e-12)|\
                 (np.abs(cosine-fov)<=1e-10)|(np.abs(incidence)<=1e-10)
        for threshold in THRESHOLDS:boundary|=eligible&(np.abs(nominal-threshold)<=1e-10)
        for i in np.flatnonzero(eligible&~boundary):
            if self.g.geometry.blocked(camera,self.xyz_tuples[i]):statuses[i]=1
            else:statuses[i]=2;qualities[i]=nominal[i]
        for i in np.flatnonzero(boundary):
            status,q=self.oracle.point_quality(camera,tuple(action['forward']),self.surface,*self.rows[i]['uv_m'],self.g.agent)
            statuses[i]=STATUS_NAMES.index(status)
            if q is not None:qualities[i]=q
            self.boundary_scalar_calls+=1
        return statuses,qualities

    def check(self,action,statuses,qualities,limit=12):
        indices=set(np.linspace(0,len(self.rows)-1,min(limit,len(self.rows)),dtype=int).tolist())
        for code in range(3):indices.update(np.flatnonzero(statuses==code)[:3].tolist())
        for i in sorted(indices):
            status,q=self.oracle.point_quality(tuple(action['camera_position_m']),tuple(action['forward']),
                self.surface,*self.rows[i]['uv_m'],self.g.agent)
            require(STATUS_NAMES[int(statuses[i])]==status,'vector/scalar visibility disagreement')
            self.checked_statuses[status]+=1;self.scalar_checks+=1
            if q is None:require(not np.isfinite(qualities[i]),'unavailable scalar q became a quality')
            else:
                difference=abs(float(qualities[i])-q);self.max_quality_difference=max(self.max_quality_difference,difference)
                require(difference<=1e-12,'vector/scalar quality differs beyond 1e-12')
                for threshold in THRESHOLDS:
                    require((qualities[i]>=threshold)==(q>=threshold),'vector/scalar qualification disagreement')


def _coverage_stats(counts,weights):
    counts=np.asarray(counts);weights=np.asarray(weights);area=float(np.sum(weights))
    result=dict(points=int(counts.size),point_count_histogram={str(int(k)):int(v) for k,v in
        zip(*np.unique(counts,return_counts=True))},minimum=int(np.min(counts)),maximum=int(np.max(counts)),
        mean=float(np.mean(counts)))
    for n in (1,2,3,5):
        mask=counts>=n;result['at_least_'+str(n)]=dict(points=int(np.count_nonzero(mask)),
            point_fraction=float(np.mean(mask)),area_fraction=float(np.sum(weights[mask])/area))
    return result


def audit_inventory_geometry(g,*,step_m=.2,validation_views=12):
    require(isinstance(g,MixedGeometry),'registered mixed geometry required')
    reachable={g.start};queue=[g.start]
    for node in queue:
        for other,_,_ in g.adjacency[node]:
            if other not in reachable:reachable.add(other);queue.append(other)
    result=dict(schema_version=VERSION,source_kind='public_geometry_only',step_m=step_m,thresholds=list(THRESHOLDS),
        catalog_sha256=g.public_catalog()['catalog_sha256'],columns={},worlds_sampled=0,observations_generated=0,
        posterior_inferences=0,historical_private_positions_read=False,
        coupling_definitions=dict(quality_only='point q passes and registered action has a public route',
            same_threshold_registered_gate='point q passes and at least one OLD registered sample passes this same threshold',
            frozen_v1_registered_gate='point q passes and the original .8 registered-sample prerequisite is satisfied'),
        redundancy_counts='distinct physical camera position+direction hashes; not independent evidence',
        lower_threshold_does_not_reconstruct_previously_rejected_candidates=True,
        continuous_coverage_guarantee=False)
    for cid in COMPONENT_IDS:
        surface=g.geometry.surface(cid+':shell');task=g.tasks['inventory:'+cid]
        action_ids=sorted(task['action_ids']);require(len(action_ids)==402,'frozen baseline must contain 402 inventory views per column')
        actions=[g.actions[a] for a in action_ids]
        poses=sorted({a['pose_group_id'] for a in actions});pose_index={p:i for i,p in enumerate(poses)}
        registration=[]
        for aid in action_ids:
            q=[r['quality_proxy'] for r in g.quality_rows(aid) if r['geometric_status']=='observed' and r['quality_proxy'] is not None]
            registration.append(max(q,default=-math.inf))
        gates={threshold:np.asarray([q>=threshold for q in registration],dtype=bool) for threshold in THRESHOLDS}
        frozen=np.asarray([bool(a['qualified_patch_ids']) for a in actions],dtype=bool)
        require(np.array_equal(frozen,gates[.8]),'registered .8 support and public cached q disagree')
        route_ok=np.asarray([a['node_id'] in reachable for a in actions],dtype=bool)
        grids={}
        for offset in (False,True):
            grid=surface_grid(surface,step_m,offset=offset);points=grid['points'];engine=PublicQualityBatch(g,surface,points)
            n=len(points);status=np.zeros((len(actions),n),dtype=np.uint8);q=np.full((len(actions),n),np.nan)
            checks=set(np.linspace(0,len(actions)-1,min(validation_views,len(actions)),dtype=int).tolist())
            for i,action in enumerate(actions):
                status[i],q[i]=engine.one(action)
                if i in checks:engine.check(action,status[i],q[i])
            observed=(status==2)&route_ok[:,None]
            any_observed=np.any(observed,axis=0);any_potential=np.any((status!=0)&route_ok[:,None],axis=0)
            visible_poses=np.zeros((len(poses),n),dtype=bool)
            for i,action in enumerate(actions):visible_poses[pose_index[action['pose_group_id']]]|=observed[i]
            visible_count=np.sum(visible_poses,axis=0);max_q=np.max(np.where(observed,q,-math.inf),axis=0)
            point_rows=[dict(point_id=p['id'],uv_m=p['uv_m'],area_m2=p['area_m2'],
                geometrically_visible_pose_count=int(visible_count[j]),
                max_geometric_quality=None if not np.isfinite(max_q[j]) else float(max_q[j]),thresholds={}) for j,p in enumerate(points)]
            sensitivity={};weights=[p['area_m2'] for p in points]
            for threshold in THRESHOLDS:
                raw=observed&(q>=threshold)
                sets={'quality_only':raw,'same_threshold_registered_gate':raw&gates[threshold][:,None],
                      'frozen_v1_registered_gate':raw&frozen[:,None]}
                counts={};stats={}
                for name,mask in sets.items():
                    unique=np.zeros((len(poses),n),dtype=bool)
                    for i,action in enumerate(actions):unique[pose_index[action['pose_group_id']]]|=mask[i]
                    counts[name]=np.sum(unique,axis=0)
                    stats[name]=dict(distinct_pose_coverage=_coverage_stats(counts[name],weights),
                                     action_coverage=_coverage_stats(np.sum(mask,axis=0),weights))
                reasons=[]
                for j,point in enumerate(point_rows):
                    reason=('all_views_out_of_view_or_range' if not any_potential[j] else
                            'all_potential_views_occluded' if not any_observed[j] else
                            'visible_but_quality_insufficient' if counts['quality_only'][j]==0 else
                            'frozen_registered_support_gate_loss' if counts['frozen_v1_registered_gate'][j]==0 else 'available')
                    reasons.append(reason)
                    point['thresholds'][format(threshold,'.2f')]={**{name:int(c[j]) for name,c in counts.items()},'frozen_v1_reason':reason}
                stats['reason_counts']=dict(Counter(reasons));stats['qualified_registered_actions_at_same_threshold']=int(np.count_nonzero(gates[threshold]&route_ok))
                sensitivity[format(threshold,'.2f')]=stats
            grids[grid['grid_kind']]=dict(grid={k:v for k,v in grid.items() if k!='points'},points=point_rows,
                visibility=_coverage_stats(visible_count,weights),threshold_sensitivity=sensitivity,
                scalar_validation=dict(status='PASS',checked_pairs=engine.scalar_checks,
                    status_counts=dict(engine.checked_statuses),max_quality_absolute_difference=engine.max_quality_difference,
                    tolerance=1e-12,boundary_scalar_fallback_pairs=engine.boundary_scalar_calls),
                pose_point_quality_pairs_evaluated=len(actions)*n,thresholds_reuse_the_same_quality_matrix=True)
        design=g.column_geometry.candidate_designs[cid]
        result['columns'][cid]=dict(component_id=cid,surface_id=surface.surface_id,registered_patch_count=len(task['full_scope_patch_ids']),
            candidate_count=len(actions),physical_pose_count=len(poses),unreachable_action_ids=[a['action_id'] for a,ok in zip(actions,route_ok) if not ok],
            old_candidate_construction_summary=design['summary'],grids=grids)
    return result


@dataclass(frozen=True)
class InventoryGeometryV2Config:
    """Future v2 choices must be supplied explicitly after the public audit."""
    grid_step_m:float
    quality_min:float
    registered_support_required:bool
    max_inventory_actions_per_column:int=800
    desired_pose_redundancy:int=3

    def __post_init__(self):
        require(type(self.grid_step_m) in (int,float) and math.isfinite(self.grid_step_m) and 0<self.grid_step_m<=.2,'explicit grid pitch up to .2m required')
        require(self.quality_min in THRESHOLDS,'quality threshold must be one of the audited public settings')
        require(type(self.registered_support_required) is bool,'explicit registered-support choice required')
        require(type(self.max_inventory_actions_per_column) is int and 402<=self.max_inventory_actions_per_column<=800,'bounded inventory catalog required')
        require(type(self.desired_pose_redundancy) is int and 1<=self.desired_pose_redundancy<=5,'bounded public pose redundancy target required')


class InventoryGeometryV2(MixedGeometry):
    """Bounded public-grid additions, leaving severe and bearing views intact."""
    def __init__(self,config,base_geometry=None):
        require(type(config) is InventoryGeometryV2Config,'explicit inventory v2 choices required')
        self._inventory_v2_ready=False
        super().__init__(column_geometry=None if base_geometry is None else base_geometry.column_geometry)
        self.inventory_v2_config=config;self.inventory_v2_design={}
        preserved={aid:copy.deepcopy(a) for aid,a in self.actions.items() if a['task_kind']!='inventory'}
        adjacency={n:list(edges) for n,edges in self.adjacency.items()}
        connector=_Connections(self.geometry,self.column_geometry.legacy_graph,self.agent.radius_m)
        for cid in COMPONENT_IDS:
            task=self.tasks['inventory:'+cid];surface=self.geometry.surface(task['surface_id'])
            support=surface_grid(surface,config.grid_step_m,offset=True,identity_prefix=surface.surface_id+':inventory_v2')
            nodes=surface_grid(surface,config.grid_step_m,offset=False,identity_prefix=surface.surface_id+':inventory_v2_design')
            design_points=nodes['points']+support['points'];support_start=len(nodes['points'])
            engine=PublicQualityBatch(self,surface,design_points)
            weights=np.asarray([p['area_m2']/2 for p in design_points]);counts=np.zeros(len(design_points),dtype=np.int32)
            original_ids=list(task['action_ids']);require(len(original_ids)==402,'v2 must retain all original 402 inventory actions')
            seen_poses=set();matrices={}
            for aid in original_ids:
                action=self.actions[aid];status,q=engine.one(action);matrices[aid]=(status,q)
                if action['pose_group_id'] not in seen_poses:
                    counts+=(status==2)&(q>=config.quality_min);seen_poses.add(action['pose_group_id'])
            initial=counts.copy();options={};exhausted=set();proposal_records=[];selected=[]
            while len(task['action_ids'])<config.max_inventory_actions_per_column:
                available=[i for i,n in enumerate(counts) if n<config.desired_pose_redundancy and i not in exhausted]
                if not available:break
                index=min(available,key=lambda i:(int(counts[i]),-weights[i],design_points[i]['id']))
                point=design_points[index]
                if index not in options:
                    choices=[];target=surface.point(*point['uv_m']);normal=surface.normal(*point['uv_m'])
                    for offset_index,offset in enumerate((.5,1.,1.5)):
                        camera=tuple(a+offset*b for a,b in zip(target,normal));forward=unit(sub(target,camera))
                        pose=pose_group_id(camera,forward)
                        record=dict(target_public_point_id=point['id'],target_uv_m=point['uv_m'],offset_m=offset,
                            camera_position_m=list(camera),forward=list(forward),pose_group_id=pose,status='rejected',reason=None)
                        if pose in seen_poses:record['reason']='already_registered_physical_pose'
                        elif connector.blocked(camera,camera):record['reason']='pose_collision'
                        else:
                            status,q=self.column_geometry._public_quality.point_quality(camera,forward,surface,*point['uv_m'],self.agent)
                            record.update(target_geometric_status=status,target_quality=q)
                            if status!='observed':record['reason']='target_'+status
                            elif q<config.quality_min:record['reason']='target_quality_below_v2_threshold'
                            else:
                                connection,diagnostic=connector.find(camera)
                                if connection is None:
                                    record.update(reason='no_connection_in_declared_axis_family',connection_diagnostic=diagnostic)
                                else:
                                    candidate=dict(camera_position_m=list(camera),forward=list(forward))
                                    statuses,qualities=engine.one(candidate)
                                    mask=(statuses==2)&(qualities>=config.quality_min)
                                    require(mask[index],'constructed candidate lost its qualified design point')
                                    record.update(status='available',reason=None,connection=connection)
                                    choices.append(dict(record=record,index=index,offset_index=offset_index,status=statuses,q=qualities,mask=mask))
                        proposal_records.append(record)
                    options[index]=choices
                choices=[c for c in options[index] if c['record']['pose_group_id'] not in seen_poses]
                if not choices:exhausted.add(index);continue
                deficit=np.maximum(config.desired_pose_redundancy-counts,0)
                for choice in choices:choice['gain']=float(np.sum(weights*deficit*choice['mask']))
                chosen=min(choices,key=lambda c:(-c['gain'],c['offset_index']))
                require(chosen['gain']>0,'deficient public point produced no marginal opportunity')
                record=chosen['record'];connection=record['connection'];previous=connection['anchor_node_id']
                local=f'public_v2_{index:04d}_{chosen["offset_index"]:02d}'
                for part,raw_point in enumerate(connection['polyline_m'][1:],1):
                    position=tuple(raw_point)
                    if position==self.nodes[previous]:continue
                    node=f'p2_inventory_v2:{cid}:{local}:p{part:02d}'
                    require(node not in self.nodes,'duplicate v2 connector identity')
                    require(not self.geometry.blocked(self.nodes[previous],position,margin=self.agent.radius_m,navigation=True),'v2 connector crosses a public solid')
                    self.nodes[node]=position;adjacency[node]=[];distance=math.dist(self.nodes[previous],position)
                    adjacency[previous].append((node,distance,previous+'>'+node));adjacency[node].append((previous,distance,node+'>'+previous))
                    previous=node
                aid='inventory_v2:'+cid+'::'+local
                action=dict(id=aid,action_id=aid,local_action_id=local,component_id=cid,surface_id=surface.surface_id,
                    node_id=previous,platform_position_m=list(self.nodes[previous]),camera_position_m=record['camera_position_m'],
                    forward=record['forward'],agent_id='spatial',modality='visual',method='unknown_instance_inventory',mode='confirm',
                    proposal_target_public_point_id=point['id'],target_scope_policy='requested inventory surface only')
                self._register(action,task['task_id'],'inventory',aid)
                matrices[aid]=(chosen['status'],chosen['q']);seen_poses.add(record['pose_group_id']);counts+=chosen['mask']
                record.update(status='selected',action_id=aid,selection_gain=chosen['gain'])
                selected.append(aid)
            task.update(scope_ref=cid+':inventory.grid.v2',quality_min_inclusive=config.quality_min,
                qualification_basis='continuous_instance_centre',registered_support_required=config.registered_support_required,
                patches={p['id']:copy.deepcopy(p) for p in support['points']},
                full_scope_patch_ids=[p['id'] for p in support['points']],action_ids=sorted(task['action_ids']),
                coverage_basis='independent inventory half-cell public grid; continuous instance qualification is separate',
                support_grid={k:v for k,v in support.items() if k!='points'},
                geometry_version='inventory_v2',engineering_completion_enabled=False)
            for patch in support['points']:
                self.patches[patch['id']]=copy.deepcopy(patch);self.patch_owners[patch['id']]=cid
            for aid in task['action_ids']:
                action=self.actions[aid]
                action.update(scope_ref=task['scope_ref'],quality_min_inclusive=config.quality_min,
                    qualification_basis='continuous_instance_centre',registered_support_required=config.registered_support_required)
                statuses,qualities=matrices[aid]
                rows=self._array_rows(action,support['points'],statuses[support_start:],qualities[support_start:])
                self._nominal_rows[aid]=rows
                action['support']=[dict(patch_id=r['patch_id'],quality=r['quality_proxy']) for r in rows if r['model_scope_supported']]
                action['qualified_patch_ids']=[r['patch_id'] for r in action['support']]
            supported={p for aid in task['action_ids'] for p in self.actions[aid]['qualified_patch_ids']}
            task['supported_patch_ids']=sorted(supported);task['unsupported_patch_ids']=sorted(set(task['full_scope_patch_ids'])-supported)
            self.inventory_v2_design[cid]=dict(original_inventory_actions=402,added_action_ids=selected,
                final_inventory_actions=len(task['action_ids']),cap=config.max_inventory_actions_per_column,
                quality_min=config.quality_min,desired_pose_redundancy=config.desired_pose_redundancy,
                public_design_point_count=len(design_points),selection='lowest current public pose redundancy, then largest quadrature weight and point ID; best marginal area-weighted deficit among normal offsets',
                proposal_offsets_m=[.5,1.,1.5],initial_pose_redundancy=_coverage_stats(initial,weights),
                final_pose_redundancy=_coverage_stats(counts,weights),proposals=proposal_records,
                remaining_below_target_point_ids=[p['id'] for p,n in zip(design_points,counts) if n<config.desired_pose_redundancy],
                remaining_holes_do_not_prove_physical_infeasibility=True,private_positions_used=False,
                new_branches_attach_to_one_legacy_anchor=True)
        self.adjacency={node:tuple(sorted(edges,key=lambda e:(e[0],e[2]))) for node,edges in adjacency.items()}
        self._inventory_v2_ready=True;self.clear_route_cache()
        require(all(self.actions[aid]==action for aid,action in preserved.items()),'noninventory actions changed')
        self.supported_patch_ids=tuple(sorted({p for t in self.tasks.values() for p in t['supported_patch_ids']}))
        self.unsupported_patch_ids=tuple(sorted(set(self.patches)-set(self.supported_patch_ids)))

    def _array_rows(self,action,points,statuses,qualities):
        rows=[]
        for p,status,q in zip(points,statuses,qualities):
            state=STATUS_NAMES[int(status)];quality=None if not np.isfinite(q) else float(q)
            supported=state=='observed' and quality is not None and quality>=self.inventory_v2_config.quality_min
            rows.append(dict(component_id=action['component_id'],patch_id=p['id'],geometric_status=state,quality_proxy=quality,
                model_scope_supported=supported,assessment='pending' if supported else 'not_assessed',
                view_reason='inventory_v2_qualified_sample' if supported else 'quality_precondition_insufficient' if state=='observed' else state))
        return rows

    def _quality_rows(self,action_id,boxes):
        if not self._inventory_v2_ready or self.actions[action_id]['task_kind']!='inventory':
            return super()._quality_rows(action_id,boxes)
        action=self.actions[action_id];surface=self.geometry.surface(action['surface_id']);rows=[]
        for pid,p in sorted(self.tasks[action['task_id']]['patches'].items()):
            status,q=self._point_quality(action['camera_position_m'],action['forward'],surface,p['uv_m'],boxes)
            supported=status=='observed' and q is not None and q>=self.inventory_v2_config.quality_min
            rows.append(dict(component_id=action['component_id'],patch_id=pid,geometric_status=status,quality_proxy=q,
                model_scope_supported=supported,assessment='pending' if supported else 'not_assessed',
                view_reason='inventory_v2_qualified_sample' if supported else 'quality_precondition_insufficient' if status=='observed' else status))
        return rows

    def public_catalog(self):
        value=super().public_catalog();value.pop('catalog_sha256')
        value.update(schema_version='h5.p2_mixed_inventory_v2_catalog.v1',scope_ref='P2:mixed_inventory_v2.v1',
            inventory_geometry_configuration=asdict(self.inventory_v2_config),inventory_candidate_design=self.inventory_v2_design,
            overlapping_task_discretizations=True,physical_area_aggregation='sum unique target surface areas, not overlapping task-grid weights')
        surfaces={t['surface_id'] for t in self.tasks.values()}
        value['physical_scope_area_m2']=math.fsum(self.surfaces[s]['width_m']*self.surfaces[s]['height_m'] for s in surfaces)
        value['catalog_sha256']=digest(value);return value


P2InventoryGeometryV2=InventoryGeometryV2


def audit_inventory_geometry_generic(g,*,step_m=.2,validation_views=12):
    require(isinstance(g,MixedGeometry),'registered mixed geometry required')
    reachable={g.start};queue=[g.start]
    for node in queue:
        for other,_,_ in g.adjacency[node]:
            if other not in reachable:reachable.add(other);queue.append(other)
    result=dict(schema_version=VERSION,source_kind='public_geometry_only',step_m=step_m,thresholds=list(THRESHOLDS),
        catalog_sha256=g.public_catalog()['catalog_sha256'],columns={},worlds_sampled=0,observations_generated=0,
        posterior_inferences=0,historical_private_positions_read=False,
        coupling_definitions=dict(quality_only='point q passes and registered action has a public route',
            same_threshold_registered_gate='point q passes and at least one CURRENT inventory registered sample passes this same threshold',
            configured_registered_gate='point q passes and the configured inventory registered-sample prerequisite is satisfied'),
        redundancy_counts='distinct physical camera position+direction hashes; not independent evidence',
        lower_threshold_does_not_reconstruct_previously_rejected_candidates=True,
        operative_qualification_basis='continuous_instance_centre',registered_support_required=g.inventory_v2_config.registered_support_required,
        configured_inventory_quality_min=g.inventory_v2_config.quality_min,
        continuous_coverage_guarantee=False)
    for cid in COMPONENT_IDS:
        surface=g.geometry.surface(cid+':shell');task=g.tasks['inventory:'+cid]
        action_ids=sorted(task['action_ids']);require(402<=len(action_ids)<=800,'generic inventory action cap changed')
        actions=[g.actions[a] for a in action_ids]
        poses=sorted({a['pose_group_id'] for a in actions});pose_index={p:i for i,p in enumerate(poses)}
        registration=[]
        for aid in action_ids:
            q=[r['quality_proxy'] for r in g.quality_rows(aid) if r['geometric_status']=='observed' and r['quality_proxy'] is not None]
            registration.append(max(q,default=-math.inf))
        gates={threshold:np.asarray([q>=threshold for q in registration],dtype=bool) for threshold in THRESHOLDS}
        frozen=np.asarray([bool(a['qualified_patch_ids']) for a in actions],dtype=bool)
        require(np.array_equal(frozen,gates[task['quality_min_inclusive']]),'configured registered support and public cached q disagree')
        route_ok=np.asarray([a['node_id'] in reachable for a in actions],dtype=bool)
        grids={}
        for offset in (False,True):
            grid=surface_grid(surface,step_m,offset=offset);points=grid['points'];engine=PublicQualityBatch(g,surface,points)
            n=len(points);status=np.zeros((len(actions),n),dtype=np.uint8);q=np.full((len(actions),n),np.nan)
            checks=set(np.linspace(0,len(actions)-1,min(validation_views,len(actions)),dtype=int).tolist())
            for i,action in enumerate(actions):
                status[i],q[i]=engine.one(action)
                if i in checks:engine.check(action,status[i],q[i])
            observed=(status==2)&route_ok[:,None]
            any_observed=np.any(observed,axis=0);any_potential=np.any((status!=0)&route_ok[:,None],axis=0)
            visible_poses=np.zeros((len(poses),n),dtype=bool)
            for i,action in enumerate(actions):visible_poses[pose_index[action['pose_group_id']]]|=observed[i]
            visible_count=np.sum(visible_poses,axis=0);max_q=np.max(np.where(observed,q,-math.inf),axis=0)
            point_rows=[dict(point_id=p['id'],uv_m=p['uv_m'],area_m2=p['area_m2'],
                geometrically_visible_pose_count=int(visible_count[j]),
                max_geometric_quality=None if not np.isfinite(max_q[j]) else float(max_q[j]),thresholds={}) for j,p in enumerate(points)]
            sensitivity={};weights=[p['area_m2'] for p in points]
            for threshold in THRESHOLDS:
                raw=observed&(q>=threshold)
                sets={'quality_only':raw,'same_threshold_registered_gate':raw&gates[threshold][:,None],
                      'configured_registered_gate':raw&frozen[:,None]}
                counts={};stats={}
                for name,mask in sets.items():
                    unique=np.zeros((len(poses),n),dtype=bool)
                    for i,action in enumerate(actions):unique[pose_index[action['pose_group_id']]]|=mask[i]
                    counts[name]=np.sum(unique,axis=0)
                    stats[name]=dict(distinct_pose_coverage=_coverage_stats(counts[name],weights),
                                     action_coverage=_coverage_stats(np.sum(mask,axis=0),weights))
                reasons=[]
                for j,point in enumerate(point_rows):
                    reason=('all_views_out_of_view_or_range' if not any_potential[j] else
                            'all_potential_views_occluded' if not any_observed[j] else
                            'visible_but_quality_insufficient' if counts['quality_only'][j]==0 else
                            'configured_registered_support_gate_loss' if counts['configured_registered_gate'][j]==0 else 'available')
                    reasons.append(reason)
                    point['thresholds'][format(threshold,'.2f')]={**{name:int(c[j]) for name,c in counts.items()},'configured_gate_reason':reason}
                stats['reason_counts']=dict(Counter(reasons));stats['qualified_registered_actions_at_same_threshold']=int(np.count_nonzero(gates[threshold]&route_ok))
                sensitivity[format(threshold,'.2f')]=stats
            grids[grid['grid_kind']]=dict(grid={k:v for k,v in grid.items() if k!='points'},points=point_rows,
                visibility=_coverage_stats(visible_count,weights),threshold_sensitivity=sensitivity,
                scalar_validation=dict(status='PASS',checked_pairs=engine.scalar_checks,
                    status_counts=dict(engine.checked_statuses),max_quality_absolute_difference=engine.max_quality_difference,
                    tolerance=1e-12,boundary_scalar_fallback_pairs=engine.boundary_scalar_calls),
                pose_point_quality_pairs_evaluated=len(actions)*n,thresholds_reuse_the_same_quality_matrix=True)
        design=g.column_geometry.candidate_designs[cid]
        result['columns'][cid]=dict(component_id=cid,surface_id=surface.surface_id,registered_patch_count=len(task['full_scope_patch_ids']),
            candidate_count=len(actions),physical_pose_count=len(poses),unreachable_action_ids=[a['action_id'] for a,ok in zip(actions,route_ok) if not ok],
            old_candidate_construction_summary=design['summary'],grids=grids)
    return result

