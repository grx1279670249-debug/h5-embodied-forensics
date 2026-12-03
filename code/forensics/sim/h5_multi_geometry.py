"""Public P2 two-column registry and one shared physical motion graph.

Both columns are generated on their actual surfaces of the existing bridge.
Only the deterministic geometry and candidate-generation functions are reused;
no legacy world reset, observation sampling, posterior or private labels run.

The first version retains the established P2 navigation grid.  It already
contains both columns, so C1 candidates remain a regression reference while
cross-column actions pay routes through the same graph and share one start.
Whole-bridge longitudinal expansion is a separate future graph version.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import heapq
import math

from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_geometry import build_bridge
from forensics.sim.bridge_agents import platforms
from forensics.sim.bridge_motion import build_graph
from forensics.sim.bridge_tasks import build_task
from forensics.sim.bridge_scope import column_priority_zones
from forensics.sim.column_view_candidates import build_column_candidates
from forensics.sim.h5_model_a_geometry import boxes_from_records, _point
from forensics.sim.h5_sequential_env import _PublicGeometryQuality
from forensics.sim.motion_protocol import Polyline, travel_time_s


VERSION='h5.p2_shared_geometry.v1'
COMPONENT_IDS=('P2_C1','P2_C2')
QUALITY_MIN=.8
TARGET_SCOPE_POLICY='requested_component_only; other components are not assessed, never negative'


class P2MultiGeometry:
    """Immutable-by-convention nominal registry; returned records are copies."""
    def __init__(self):
        self.geometry=build_bridge(DrawingBridgeConfig())
        self.agent=platforms(('spatial',))[0]
        # p2_c1 and p2_mixed currently share this geometric grid. Retaining the
        # original tag and node identities allows exact C1 geometry regression.
        self.legacy_graph=build_graph(self.geometry,self.agent,
            self.geometry.config.axes_x[2],scope='p2_c1')
        task=build_task(self.geometry,(self.agent,),{'spatial':self.legacy_graph},
            scope='spatial_core',samples_per_axis=3,max_actions=32,time_budget_s=600.,quality_threshold=.3)
        self.start=self.legacy_graph.start
        self.nodes={key:tuple(node.position) for key,node in self.legacy_graph.nodes.items()}
        adjacency={key:[] for key in self.nodes}
        for edge in sorted(self.legacy_graph.edges.values(),key=lambda e:e.edge_id):
            adjacency[edge.start].append((edge.end,edge.length_m,edge.edge_id))
        self.components={};self.surfaces={};self.patches={};self.actions={}
        self.candidate_designs={};self._trees={};self._nominal_rows={}
        self._public_quality=_PublicGeometryQuality(self.geometry)
        for cid in COMPONENT_IDS:
            surface=self.geometry.surface(cid+':shell')
            self.surfaces[cid]=surface
            regions=[r for r in task['regions'] if r['component_id']==cid]
            if len(regions)!=16:
                raise ValueError('P2 column must retain its complete 16-region partition')
            patches={p['id']:dict(id=p['id'],region_id=r['id'],surface_id=r['surface_id'],
                uv_m=copy.deepcopy(p['uv_m']),area_m2=p['area_m2'],
                priority_overlap=r['synthetic_priority']['overlap_fraction'])
                for r in regions for p in r['samples']}
            if len(patches)!=144:
                raise ValueError('each P2 column must retain 144 registered positions')
            canonical_to_global={'P2_C1'+pid[len(cid):]:pid for pid in patches}
            if len(canonical_to_global)!=144:
                raise ValueError('component-to-kernel identity mapping is not bijective')
            zones,_=column_priority_zones(surface,self.geometry.config)
            entry=dict(component_id=cid,surface_id=surface.surface_id,scope_ref=cid+':grid.v1',
                patches=patches,priority_zones=copy.deepcopy(zones),
                canonical_to_global_patch_ids=canonical_to_global,
                global_to_canonical_patch_ids={v:k for k,v in canonical_to_global.items()},
                local_to_global_action_ids={},global_to_local_action_ids={},action_ids=[])
            self.components[cid]=entry
            self.patches.update(patches)
            # Candidate choice in build_task is region-local. Reindex after
            # selecting one component so its old action IDs retain their role.
            local_candidates=[c for c in task['candidates'] if c['component_id']==cid]
            legacy=[]
            for index,candidate in enumerate(local_candidates):
                if candidate['mode']!='confirm':continue
                local_id=f'visual_action_{index:04d}'
                row=copy.deepcopy(candidate)
                row.pop('viewpoint_id',None)
                row.update(local_viewpoint_id=index,modality='visual',method='direct_morphology')
                self._register_action(entry,local_id,row)
                legacy.append(local_id)
            if len(legacy)!=42:
                raise ValueError('actual P2 geometry changed the declared 42 legacy views')
            design=build_column_candidates(self.geometry,surface,list(patches.values()),
                self.legacy_graph,self.agent,offsets_m=(.5,1.,1.5),q_min=QUALITY_MIN)
            if len(design['candidates'])!=360:
                raise ValueError('actual P2 surface changed the 360 qualified-view construction')
            self.candidate_designs[cid]=design
            for candidate in design['candidates']:
                local_id=candidate['id'];connection=candidate['connection']
                previous=connection['anchor_node_id']
                if tuple(connection['polyline_m'][0])!=self.nodes[previous]:
                    raise ValueError('candidate connection does not start on the shared graph')
                for index,raw_point in enumerate(connection['polyline_m'][1:],1):
                    point=_point(raw_point)
                    if point==self.nodes[previous]:continue
                    nid=f'p2_multi:{cid}:{local_id}:p{index:02d}'
                    if nid in self.nodes:raise ValueError('duplicate global candidate node')
                    if self.geometry.blocked(self.nodes[previous],point,
                            margin=self.agent.radius_m,navigation=True):
                        raise ValueError('candidate connection intersects actual public bridge geometry')
                    self.nodes[nid]=point;adjacency[nid]=[]
                    length=math.dist(self.nodes[previous],point)
                    adjacency[previous].append((nid,length,previous+'>'+nid))
                    adjacency[nid].append((previous,length,nid+'>'+previous))
                    previous=nid
                if self.nodes[previous]!=tuple(candidate['camera_position_m']):
                    raise ValueError('connected candidate endpoint differs from its actual camera')
                row=dict(modality='visual',method='direct_morphology',agent_id='spatial',
                    node_id=previous,platform_position_m=list(self.nodes[previous]),
                    camera_position_m=copy.deepcopy(candidate['camera_position_m']),
                    forward=copy.deepcopy(candidate['forward']),component_id=cid,
                    surface_id=surface.surface_id,proposal_target_patch_id=candidate['patch_id'])
                self._register_action(entry,local_id,row)
            if len(entry['action_ids'])!=402:
                raise ValueError('each component must retain its full 402-action catalog')
            entry['action_ids']=tuple(sorted(entry['action_ids']))
            entry['legacy_local_action_ids']=tuple(sorted(legacy))
        self.adjacency={key:tuple(sorted(value,key=lambda x:(x[0],x[2]))) for key,value in adjacency.items()}
        if len(self.patches)!=288 or len(self.actions)!=804:
            raise ValueError('two complete disjoint scopes and catalogs required')
        for aid in sorted(self.actions):self._nominal_rows[aid]=self._quality_rows(aid,())
        for cid,entry in self.components.items():
            supported={r['patch_id'] for aid in entry['action_ids'] for r in self._nominal_rows[aid]
                       if r['model_scope_supported']}
            entry['supported_patch_ids']=tuple(sorted(supported))
            entry['unsupported_patch_ids']=tuple(sorted(set(entry['patches'])-supported))
            entry['total_area_m2']=math.fsum(p['area_m2'] for p in entry['patches'].values())
            entry['target_scope_policy']=TARGET_SCOPE_POLICY
        self.patch_owners={pid:cid for cid,entry in self.components.items() for pid in entry['patches']}
        self.supported_patch_ids=tuple(sorted(p for entry in self.components.values() for p in entry['supported_patch_ids']))
        self.unsupported_patch_ids=tuple(sorted(p for entry in self.components.values() for p in entry['unsupported_patch_ids']))

    def _register_action(self,entry,local_id,row):
        cid=entry['component_id'];aid=cid+'::'+local_id
        if aid in self.actions or local_id in entry['local_to_global_action_ids']:
            raise ValueError('duplicate global or local action identity')
        if row['component_id']!=cid or row['surface_id']!=entry['surface_id']:
            raise ValueError('candidate does not belong to registered component')
        value=copy.deepcopy(row)
        value.update(id=aid,action_id=aid,component_id=cid,local_action_id=local_id,
                     target_scope_policy=TARGET_SCOPE_POLICY)
        self.actions[aid]=value;entry['action_ids'].append(aid)
        entry['local_to_global_action_ids'][local_id]=aid
        entry['global_to_local_action_ids'][aid]=local_id

    def _tree(self,start):
        if start not in self.nodes:raise ValueError('unknown shared-graph start node')
        if start in self._trees:return self._trees[start]
        distance,paths={start:0.},{start:(start,)};queue=[(0.,start)]
        while queue:
            cost,node=heapq.heappop(queue)
            if cost!=distance[node]:continue
            for other,length,edge in self.adjacency[node]:
                total=cost+length
                if total<distance.get(other,math.inf):
                    distance[other]=total;paths[other]=paths[node]+(other,)
                    heapq.heappush(queue,(total,other))
        self._trees[start]=(distance,paths)
        return self._trees[start]

    def route_nodes(self,start_node,action_id):
        if action_id not in self.actions:raise ValueError('unknown globally registered action')
        _,paths=self._tree(start_node)
        path=paths.get(self.actions[action_id]['node_id'])
        return None if path is None else tuple(path)

    def route(self,start_node,action_id):
        nodes=self.route_nodes(start_node,action_id)
        return None if nodes is None else Polyline(tuple(self.nodes[n] for n in nodes))

    def nominal_action_costs(self,action_id,from_node=None):
        route=self.route(self.start if from_node is None else from_node,action_id)
        if route is None:return None
        costs=dict(request_checks=.5,movement=travel_time_s(route.length_m,
            speed_m_s=self.agent.speed_m_s,time_multiplier=self.agent.time_multiplier),
            preparation=.3,acquisition=2.,processing=.4)
        return {**costs,'distance_m':route.length_m,'total':math.fsum(costs.values())}

    def _quality_rows(self,action_id,boxes):
        action=self.actions[action_id];cid=action['component_id'];surface=self.surfaces[cid]
        camera,forward=tuple(action['camera_position_m']),tuple(action['forward'])
        rows=[]
        for pid,patch in sorted(self.components[cid]['patches'].items()):
            status,q=self._public_quality.point_quality(camera,forward,surface,*patch['uv_m'],self.agent)
            if status=='observed' and any(box.intersects(camera,surface.point(*patch['uv_m'])) for box in boxes):
                status,q='occluded',None
            supported=status=='observed' and q is not None and q>=QUALITY_MIN
            rows.append(dict(component_id=cid,patch_id=pid,geometric_status=status,quality_proxy=q,
                model_scope_supported=supported,assessment='pending' if supported else 'not_assessed',
                view_reason='reliable_core_qualified_target' if supported else
                    'quality_precondition_insufficient' if status=='observed' else status))
        return rows

    def quality_rows(self,action_id,occluders=()):
        if action_id not in self.actions:raise ValueError('unknown globally registered action')
        return (self._quality_rows(action_id,boxes_from_records(occluders)) if occluders
                else copy.deepcopy(self._nominal_rows[action_id]))

    def route_is_publicly_clear(self,route):
        if not isinstance(route,Polyline):raise ValueError('a physical Polyline is required')
        segments=list(zip(route.points,route.points[1:])) or [(route.points[0],route.points[0])]
        return all(not self.geometry.blocked(a,b,margin=self.agent.radius_m,navigation=True) for a,b in segments)

    def clear_route_cache(self):
        count=len(self._trees);self._trees.clear();return count

    def public_task_geometry(self):
        components={cid:{key:copy.deepcopy(entry[key]) for key in
            ('component_id','surface_id','scope_ref','patches','priority_zones','action_ids',
             'supported_patch_ids','unsupported_patch_ids','total_area_m2','target_scope_policy')}
            for cid,entry in self.components.items()}
        for row in components.values():
            for key in ('action_ids','supported_patch_ids','unsupported_patch_ids'):
                row[key]=list(row[key])
        return dict(schema_version=VERSION,scope='P2_two_columns',scope_ref='P2:columns:grid.v1',component_ids=list(COMPONENT_IDS),
            geometry_revision=self.geometry.config.geometry_revision,components=components,
            full_scope_patch_ids=sorted(self.patches),full_scope_patch_count=len(self.patches),
            supported_patch_ids=list(self.supported_patch_ids),unsupported_patch_ids=list(self.unsupported_patch_ids),
            actions=[copy.deepcopy(self.actions[a]) for a in sorted(self.actions)],
            nominal_graph=dict(start=self.start,nodes=[dict(id=n,position_m=list(p)) for n,p in sorted(self.nodes.items())],
                edges=[dict(id=eid,start=n,end=other,length_m=length)
                       for n,edges in sorted(self.adjacency.items()) for other,length,eid in edges],
                weight='physical_length_m',hidden_obstacles_used=False,
                scope='shared_existing_P2_grid_in_full_bridge_geometry',one_start=True),
            model_quality_min_inclusive=QUALITY_MIN,target_scope_policy=TARGET_SCOPE_POLICY,
            camera_calibration='not_provided',gsd='not_assessed',
            position_basis='ideal_registered_fixed_sample_positions',
            costs='one global action; 0.5 checks + distance travel + 0.3 preparation + 2 acquisition + 0.4 processing')


@lru_cache(maxsize=1)
def get_p2_geometry():
    return P2MultiGeometry()
