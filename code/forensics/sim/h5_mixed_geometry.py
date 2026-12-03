"""Public P2 geometry for separate severe, inventory and bearing tasks.

Existing 804 severe views are preserved. Inventory reuses their physical
poses with separate processing identities. Bearing views jointly qualify
the real bearing front and its pedestal reference, and attach as leaf paths
to the existing public graph. This is a calibrated-coordinate synthetic
measurement proxy, not pixel-based or field-calibrated metrology.
"""
from __future__ import annotations

from dataclasses import asdict
import copy,hashlib,heapq,json,math

from forensics.sim.h5_multi_geometry import P2MultiGeometry,COMPONENT_IDS
from forensics.sim.column_view_candidates import _Connections
from forensics.sim.h5_model_a_geometry import boxes_from_records
from forensics.sim.bridge_geometry import unit,sub
from forensics.sim.motion_protocol import Polyline,travel_time_s
from forensics.policies.h5_feedback_policy import pose_group_id

VERSION='h5.p2_mixed_geometry.v1'
CATALOG_VERSION='h5.p2_mixed_catalog.v1'
BEARING_IDS=tuple(f'P2_B_G{i}' for i in range(1,5))
INVENTORY_PROPERTIES={'crack':['length_m','width_m'],'spall':['area_m2','exposed_rebar'],'rust':['area_m2']}
TASK_SCOPE_POLICY='one capture is processed for one registered task; other tasks receive no implicit evidence'


def _copy(value):return json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))


def _sha(value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    return hashlib.sha256(raw).hexdigest()


def _require(condition,message):
    if not condition:raise ValueError(message)


def _surface_record(surface):
    return _copy(dict(surface_id=surface.surface_id,component_id=surface.component_id,kind=surface.kind,
        width_m=surface.width,height_m=surface.height,radius_m=surface.radius,
        periodic_u=surface.kind=='cylinder',frame=asdict(surface.frame),categories=list(surface.categories)))


def _phase_costs(kind):
    return dict(request_checks=.5,preparation=.3,acquisition=4. if kind=='bearing' else 2.,
                processing=.8 if kind=='bearing' else .4)


class MixedGeometry:
    """One public route graph and eight task-specific evidence scopes."""
    def __init__(self,column_geometry=None):
        self.column_geometry=P2MultiGeometry() if column_geometry is None else column_geometry
        _require(isinstance(self.column_geometry,P2MultiGeometry),'registered P2 column geometry required')
        self.geometry=self.column_geometry.geometry;self.agent=self.column_geometry.agent
        self.start=self.column_geometry.start;self.components=self.column_geometry.components
        self.nodes=dict(self.column_geometry.nodes)
        adjacency={key:list(value) for key,value in self.column_geometry.adjacency.items()}
        self.patches=copy.deepcopy(self.column_geometry.patches);self.patch_owners=dict(self.column_geometry.patch_owners)
        for pid,patch in self.patches.items():patch['component_id']=self.patch_owners[pid]
        self.surfaces={};self.tasks={};self.actions={};self.bearing_candidate_diagnostics={};self._trees={}
        self._inventory_original={};self._nominal_rows={};self._bearing_visibility={}
        for cid in COMPONENT_IDS:
            surface=self.geometry.surface(cid+':shell');public_surface=_surface_record(surface)
            self.surfaces[surface.surface_id]=public_surface
            entry=self.components[cid]
            for kind in ('severe','inventory'):
                tid=f'{kind}:{cid}'
                self.tasks[tid]=dict(task_id=tid,task_kind=kind,component_id=cid,surface_id=surface.surface_id,
                    scope_ref=entry['scope_ref'] if kind=='severe' else cid+':inventory.grid.v1',
                    semantic_declaration=('at_least_one_severe_buckling_event' if kind=='severe' else 'unknown_surface_instance_inventory'),
                    required_properties=['buckling_presence'] if kind=='severe' else copy.deepcopy(INVENTORY_PROPERTIES),
                    reference_id=None,property_contracts={},surface=copy.deepcopy(public_surface),
                    patches={pid:copy.deepcopy(self.patches[pid]) for pid in entry['patches']},full_scope_patch_ids=sorted(entry['patches']),
                    supported_patch_ids=list(entry['supported_patch_ids']),unsupported_patch_ids=list(entry['unsupported_patch_ids']),
                    action_ids=[],quality_min_inclusive=.8,physical_area_m2=entry['total_area_m2'],
                    coverage_basis='fixed registered sample positions; not continuous-surface completeness',
                    engineering_completion_enabled=False)
            for old_id in entry['action_ids']:
                original=self.column_geometry.actions[old_id]
                severe=copy.deepcopy(original)
                self._register(severe,'severe:'+cid,'severe',old_id)
                inventory=copy.deepcopy(original)
                inventory['method']='unknown_instance_inventory'
                new_id='inventory:'+old_id
                self._inventory_original[new_id]=old_id
                self._register(inventory,'inventory:'+cid,'inventory',new_id)

        connector=_Connections(self.geometry,self.column_geometry.legacy_graph,self.agent.radius_m)
        cfg=self.geometry.config
        for cid in BEARING_IDS:
            surface=self.geometry.surface(cid+':front');reference_id=surface.reference_surface
            _require(reference_id==cid+'_PED:front','bearing reference identity differs')
            reference=self.geometry.surface(reference_id)
            self.surfaces[surface.surface_id]=_surface_record(surface)
            self.surfaces[reference_id]=_surface_record(reference)
            target_centre=surface.point(surface.width/2,surface.height/2)
            reference_centre=reference.point(reference.width/2,reference.height/2)
            _require(abs(target_centre[1]-reference_centre[1])<=1e-12,'nominal bearing/pedestal transverse centres differ')
            _require(surface.normal(surface.width/2,surface.height/2)==(-1.,0.,0.),'first mixed contract requires the flat-bridge west-facing front')
            contact_z=cfg.girder_bottom-cfg.bearing_height_m
            reference_contact_z=cfg.cap_top+cfg.pedestal_height_m
            _require(abs(contact_z-reference_contact_z)<=1e-12,'nominal contact planes have a nonzero gap')
            contracts={
                'offset_m':dict(axis='world_y_positive',axis_vector_world=[0.,1.,0.],reference_id=reference_id,
                    nominal_value=0.,unit='m',target_feature='registered_bearing_front_centre',
                    reference_feature='registered_pedestal_front_centre',
                    nominal_target_position_m=list(target_centre),nominal_reference_position_m=list(reference_centre),
                    definition='transverse signed target-minus-reference centre displacement after subtracting the nominal aligned value'),
                'gap_m':dict(axis='world_z_positive',axis_vector_world=[0.,0.,1.],reference_id=reference_id,
                    nominal_value=0.,unit='m',target_feature='bearing_bottom_contact_plane',
                    reference_feature='pedestal_top_contact_plane',nominal_target_plane_z_m=contact_z,
                    nominal_reference_plane_z_m=reference_contact_z,
                    definition='nonnegative true local opening of the specified bottom/top contact planes; noisy estimates may be negative'),
            }
            for contract in contracts.values():
                contract.update(measurement_basis='synthetic_geometry_assisted_relative_measurement_with_declared_scale_and_registration',
                    actual_pixel_metrology_or_field_calibration=False,longitudinal_x_displacement_in_scope=False,
                    latent_attribute_does_not_deform_collision_geometry=True)
            patches={}
            for j in range(3):
                for i in range(3):
                    pid=surface.surface_id+f':r00:s{j}_{i}'
                    patches[pid]=dict(id=pid,component_id=cid,surface_id=surface.surface_id,region_id=surface.surface_id+':r00',
                        uv_m=[(i+.5)*surface.width/3,(j+.5)*surface.height/3],area_m2=surface.width*surface.height/9)
                    self.patches[pid]=copy.deepcopy(patches[pid]);self.patch_owners[pid]=cid
            tid='bearing:'+cid
            self.tasks[tid]=dict(task_id=tid,task_kind='bearing',component_id=cid,surface_id=surface.surface_id,
                scope_ref=cid+':relative_measurement.v1',semantic_declaration='known_bearing_relative_quantification',
                required_properties=['offset_m','gap_m'],reference_id=reference_id,property_contracts=contracts,
                surface=copy.deepcopy(self.surfaces[surface.surface_id]),reference_surface=copy.deepcopy(self.surfaces[reference_id]),
                patches=patches,full_scope_patch_ids=sorted(patches),supported_patch_ids=[],unsupported_patch_ids=[],
                action_ids=[],quality_min_inclusive=.6,physical_area_m2=surface.width*surface.height,
                coverage_basis='target front samples; reference surface is supporting geometry, not another asset obligation',
                reference_observed_means='reference centre geometrically observed with quality at least .6',
                measurement_qualification='both registered target and reference centres observed at quality at least .6',
                engineering_completion_enabled=False)
            focus=tuple((a+b)/2 for a,b in zip(target_centre,reference_centre))
            records=[];index=0
            for x_offset in (1.,1.5,2.):
                for side in (-1.,1.):
                    for dz in (-.05,0.,.05):
                        local=f'joint_reference_{index:03d}';index+=1
                        camera=(reference_centre[0]-x_offset,target_centre[1]+side*.9,focus[2]+dz)
                        forward=unit(sub(focus,camera))
                        proposal=dict(local_action_id=local,camera_position_m=list(camera),forward=list(forward),
                            x_standoff_m=x_offset,lateral_offset_m=side*.9,vertical_offset_m=dz)
                        if self.geometry.blocked(camera,camera,margin=self.agent.radius_m,navigation=True):
                            records.append(dict(proposal,status='rejected_camera_collision'));continue
                        visibility=self._reference_quality(camera,forward,surface,reference,())
                        proposal['reference_visibility']=visibility
                        if not visibility['measurement_qualified']:
                            records.append(dict(proposal,status='rejected_joint_quality'));continue
                        connection,diagnostic=connector.find(camera)
                        if connection is None:
                            records.append(dict(proposal,status='rejected_public_connection',connection_diagnostic=diagnostic));continue
                        previous=connection['anchor_node_id']
                        for part,raw in enumerate(connection['polyline_m'][1:],1):
                            point=tuple(raw)
                            if point==self.nodes[previous]:continue
                            node=f'p2_mixed:{cid}:{local}:p{part:02d}'
                            _require(node not in self.nodes,'duplicate bearing connector node')
                            _require(not self.geometry.blocked(self.nodes[previous],point,margin=self.agent.radius_m,navigation=True),
                                'bearing connector crosses public geometry')
                            self.nodes[node]=point;adjacency[node]=[]
                            distance=math.dist(self.nodes[previous],point)
                            adjacency[previous].append((node,distance,previous+'>'+node))
                            adjacency[node].append((previous,distance,node+'>'+previous));previous=node
                        _require(self.nodes[previous]==camera,'bearing camera does not end on its connector')
                        aid=cid+'::'+local
                        action=dict(id=aid,action_id=aid,local_action_id=local,component_id=cid,surface_id=surface.surface_id,
                            agent_id='spatial',modality='visual',method='registered_relative_measurement',mode='measure',
                            node_id=previous,platform_position_m=list(camera),camera_position_m=list(camera),forward=list(forward),
                            reference_id=reference_id,target_scope_policy='requested bearing front and its declared reference only')
                        self._register(action,tid,'bearing',aid)
                        records.append(dict(proposal,status='accepted',action_id=aid,connection=connection))
            self.bearing_candidate_diagnostics[cid]=dict(proposals=records,nominal_candidates=len(self.tasks[tid]['action_ids']),
                no_candidate_is_not_global_infeasibility_proof=True)
        self.adjacency={n:tuple(sorted(edges,key=lambda e:(e[0],e[2]))) for n,edges in adjacency.items()}
        for aid,action in self.actions.items():
            self._nominal_rows[aid]=self._quality_rows(aid,())
            action['scope_ref']=self.tasks[action['task_id']]['scope_ref']
            action['support']=[dict(patch_id=r['patch_id'],quality=r['quality_proxy'])
                               for r in self._nominal_rows[aid] if r['model_scope_supported']]
            action['qualified_patch_ids']=[r['patch_id'] for r in action['support']]
            if action['task_kind']=='bearing':
                self._bearing_visibility[aid]=self._bearing_reference_visibility(aid,())
                action['reference_visibility']=copy.deepcopy(self._bearing_visibility[aid])
        for task in self.tasks.values():
            supported={row['patch_id'] for aid in task['action_ids'] for row in self._nominal_rows[aid] if row['model_scope_supported']}
            task['action_ids']=sorted(task['action_ids']);task['supported_patch_ids']=sorted(supported)
            task['unsupported_patch_ids']=sorted(set(task['full_scope_patch_ids'])-supported)
        self.supported_patch_ids=tuple(sorted({p for t in self.tasks.values() for p in t['supported_patch_ids']}))
        self.unsupported_patch_ids=tuple(sorted(set(self.patches)-set(self.supported_patch_ids)))

    def _register(self,row,task_id,kind,action_id):
        _require(action_id not in self.actions,'duplicate mixed action identity')
        action=copy.deepcopy(row)
        action.update(id=action_id,action_id=action_id,task_id=task_id,task_kind=kind,
            task_scope_policy=TASK_SCOPE_POLICY,phase_costs=_phase_costs(kind),quality_min_inclusive=.6 if kind=='bearing' else .8,
            pose_group_id=pose_group_id(action['camera_position_m'],action['forward']))
        self.actions[action_id]=action;self.tasks[task_id]['action_ids'].append(action_id)

    def _point_quality(self,camera,forward,surface,uv,boxes):
        status,quality=self.column_geometry._public_quality.point_quality(tuple(camera),tuple(forward),surface,*uv,self.agent)
        if status=='observed' and any(b.intersects(tuple(camera),surface.point(*uv)) for b in boxes):
            return 'occluded',None
        return status,quality

    def _reference_quality(self,camera,forward,surface,reference,boxes):
        target_uv=(surface.width/2,surface.height/2);reference_uv=(reference.width/2,reference.height/2)
        ts,tq=self._point_quality(camera,forward,surface,target_uv,boxes)
        rs,rq=self._point_quality(camera,forward,reference,reference_uv,boxes)
        target=ts=='observed' and tq is not None and tq>=.6
        ref=rs=='observed' and rq is not None and rq>=.6
        reason=('target_not_visible' if ts!='observed' else 'target_quality_below_threshold' if not target else
                'reference_not_visible' if rs!='observed' else 'reference_quality_below_threshold' if not ref else
                'qualified_target_and_reference')
        return dict(target_surface_id=surface.surface_id,reference_id=reference.surface_id,
            target_geometric_status=ts,target_quality=tq,reference_geometric_status=rs,reference_quality=rq,
            target_qualified=target,reference_qualified=ref,measurement_qualified=target and ref,reason=reason,
            target_marker_world_m=list(surface.point(*target_uv)),reference_marker_world_m=list(reference.point(*reference_uv)))

    def _quality_rows(self,action_id,boxes):
        action=self.actions[action_id];kind=action['task_kind']
        if kind in ('severe','inventory'):
            old=action_id if kind=='severe' else self._inventory_original[action_id]
            if not boxes:return self.column_geometry.quality_rows(old)
            return self.column_geometry._quality_rows(old,boxes)
        surface=self.geometry.surface(action['surface_id']);task=self.tasks[action['task_id']];rows=[]
        for pid,patch in sorted(task['patches'].items()):
            status,q=self._point_quality(action['camera_position_m'],action['forward'],surface,patch['uv_m'],boxes)
            supported=status=='observed' and q is not None and q>=.6
            rows.append(dict(component_id=action['component_id'],patch_id=pid,geometric_status=status,quality_proxy=q,
                model_scope_supported=supported,assessment='pending' if supported else 'not_assessed',
                view_reason='qualified_target_sample' if supported else 'quality_precondition_insufficient' if status=='observed' else status))
        return rows

    def quality_rows(self,action_id,occluders=()):
        _require(action_id in self.actions,'unknown mixed action')
        return self._quality_rows(action_id,boxes_from_records(occluders)) if occluders else copy.deepcopy(self._nominal_rows[action_id])

    def coverage_rows(self,action_id,occluders=()):
        return [dict(patch_id=r['patch_id'],status='observed' if r['model_scope_supported'] else
                     'no_information' if r['geometric_status']=='observed' else 'not_observed',quality=r['quality_proxy'])
                for r in self.quality_rows(action_id,occluders)]

    def severe_quality_rows(self,action_id,occluders=()):
        _require(action_id in self.actions and self.actions[action_id]['task_kind']=='severe','severe action required')
        return self.column_geometry.quality_rows(action_id,occluders)

    def inventory_visible_support(self,action_id,occluders=()):
        _require(self.actions[action_id]['task_kind']=='inventory','inventory action required')
        return [r['patch_id'] for r in self.quality_rows(action_id,occluders) if r['model_scope_supported']]

    def inventory_point_quality(self,action_id,uv_m,occluders=()):
        _require(action_id in self.actions and self.actions[action_id]['task_kind']=='inventory','inventory action required')
        action=self.actions[action_id];surface=self.geometry.surface(action['surface_id'])
        _require(len(uv_m)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in uv_m),'finite UV pair required')
        _require(0<=uv_m[0]<surface.width and 0<=uv_m[1]<=surface.height,'true instance centre outside registered surface')
        return self._point_quality(action['camera_position_m'],action['forward'],surface,uv_m,boxes_from_records(occluders))

    def _bearing_reference_visibility(self,action_id,boxes):
        action=self.actions[action_id]
        return self._reference_quality(action['camera_position_m'],action['forward'],self.geometry.surface(action['surface_id']),
                                       self.geometry.surface(action['reference_id']),boxes)

    def bearing_reference_visibility(self,action_id,occluders=()):
        _require(action_id in self.actions and self.actions[action_id]['task_kind']=='bearing','bearing action required')
        return self._bearing_reference_visibility(action_id,boxes_from_records(occluders)) if occluders else copy.deepcopy(self._bearing_visibility[action_id])

    def _tree(self,start):
        _require(start in self.nodes,'unknown shared route node')
        if start in self._trees:return self._trees[start]
        distances={start:0.};paths={start:(start,)};queue=[(0.,start)]
        while queue:
            distance,node=heapq.heappop(queue)
            if distance!=distances[node]:continue
            for after,length,_ in self.adjacency[node]:
                total=distance+length
                if total<distances.get(after,math.inf):
                    distances[after]=total;paths[after]=paths[node]+(after,);heapq.heappush(queue,(total,after))
        self._trees[start]=(distances,paths);return self._trees[start]

    def route_nodes(self,start_node,action_id):
        _require(action_id in self.actions,'unknown mixed action')
        return self._tree(start_node)[1].get(self.actions[action_id]['node_id'])

    def route(self,start_node,action_id):
        nodes=self.route_nodes(start_node,action_id)
        return None if nodes is None else Polyline(tuple(self.nodes[n] for n in nodes))

    def nominal_action_costs(self,action_id,from_node=None):
        route=self.route(self.start if from_node is None else from_node,action_id)
        if route is None:return None
        phases=copy.deepcopy(self.actions[action_id]['phase_costs'])
        phases['movement']=travel_time_s(route.length_m,speed_m_s=self.agent.speed_m_s,time_multiplier=self.agent.time_multiplier)
        return {**phases,'distance_m':route.length_m,'total':math.fsum(phases.values())}

    def route_is_publicly_clear(self,route):
        _require(isinstance(route,Polyline),'physical Polyline required')
        segments=list(zip(route.points,route.points[1:])) or [(route.points[0],route.points[0])]
        return all(not self.geometry.blocked(a,b,margin=self.agent.radius_m,navigation=True) for a,b in segments)

    def clear_route_cache(self):
        count=len(self._trees);self._trees.clear();self.column_geometry.clear_route_cache();return count

    def public_catalog(self):
        value=_copy(dict(schema_version=CATALOG_VERSION,scope_ref='P2:mixed_tasks.v1',tasks=self.tasks,surfaces=self.surfaces,
            patches=self.patches,actions=self.actions,component_ids=list(COMPONENT_IDS)+list(BEARING_IDS),
            nominal_graph=dict(start=self.start,nodes=[dict(id=n,position_m=list(p)) for n,p in sorted(self.nodes.items())],
                edges=[dict(id=eid,start=n,end=other,length_m=length) for n,edges in sorted(self.adjacency.items()) for other,length,eid in edges],
                one_start=True,weight='physical_length_m',hidden_obstacles_used=False),
            execution_parameters=dict(speed_m_s=self.agent.speed_m_s,time_multiplier=self.agent.time_multiplier,
                phase_cost_basis='declared synthetic acquisition/processing profile, not field timing calibration'),
            physical_scope_patch_ids=sorted(self.patches),physical_scope_area_m2=math.fsum(p['area_m2'] for p in self.patches.values()),
            same_surface_shared_across_tasks_is_not_double_physical_area=True,
            task_scope_policy=TASK_SCOPE_POLICY,source_id='visual_0',source_changes_on_task_switch=False,
            geometry_revision=self.geometry.config.geometry_revision,camera_calibration='not_field_calibrated',
            position_basis='ideal_registered_surface_coordinates',engineering_completion_enabled=False,
            bridge_probability_enabled=False,bearing_candidate_diagnostics=self.bearing_candidate_diagnostics))
        value['catalog_sha256']=_sha(value);return value

    def public_task(self):return self.public_catalog()
    def public_task_geometry(self):return self.public_catalog()


P2MixedGeometry=MixedGeometry
