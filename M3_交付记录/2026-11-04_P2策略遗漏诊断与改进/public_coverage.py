"""Public-geometry coverage witnesses; no world, observer or inference imports.

The three deterministic constructions are a global new-position/cost greedy
route and the same rule under each complete-column-first ordering. Nominal
success means only that an executed, successfully processed view would cover
its declared quality-qualified support. It does not mean an informative or
correct report, a found defect, calibrated sufficiency, or an optimal route.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from dataclasses import asdict,dataclass
import hashlib,heapq,json,math,time
from pathlib import Path

VERSION='h5.p2_public_coverage_diagnostic.v1'
CATALOG_VERSION='h5.multi_column.catalog.v1'
GEOMETRY_VERSION='h5.p2_shared_geometry.v1'
TOL=1e-9


def need(value,message):
    if not value:raise ValueError(message)


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def number(value,label,minimum=0.):
    need(type(value) in (int,float) and math.isfinite(value) and value>=minimum,label+': finite bounded number required')
    return float(value)


@dataclass(frozen=True)
class CostProfile:
    # Numeric travel parameters are explicit: geometry.json only describes
    # distance travel textually. Existing spatial speed=time_multiplier=1.5
    # gives movement_seconds_per_m=1; callers must supply the ratio at the CLI.
    movement_seconds_per_m:float
    request_checks_s:float=.5
    preparation_s:float=.3
    acquisition_s:float=2.
    processing_s:float=.4
    pose_cap:int=3
    report_cap:int=32
    request_cap:int=864

    def __post_init__(self):
        for name in ('movement_seconds_per_m','request_checks_s','preparation_s','acquisition_s','processing_s'):
            number(getattr(self,name),name)
        need(self.movement_seconds_per_m>0,'positive travel conversion required')
        need(self.fixed_cost_s>0,'positive fixed action cost required')
        for name in ('pose_cap','report_cap','request_cap'):
            need(type(getattr(self,name)) is int and getattr(self,name)>0,name+': positive integer required')

    @property
    def fixed_cost_s(self):
        return math.fsum((self.request_checks_s,self.preparation_s,self.acquisition_s,self.processing_s))


class PublicCoverage:
    def __init__(self,catalog,geometry,profile):
        need(isinstance(profile,CostProfile),'explicit cost profile required')
        need(catalog.get('schema_version')==CATALOG_VERSION,'unsupported public catalog')
        unsigned={k:v for k,v in catalog.items() if k!='catalog_sha256'}
        need(catalog.get('catalog_sha256')==digest(unsigned),'catalog hash mismatch')
        need(geometry.get('schema_version')==GEOMETRY_VERSION,'unsupported public geometry')
        self.catalog_hash=catalog['catalog_sha256'];self.geometry_hash=digest(geometry)
        self.profile=profile
        self.components=tuple(sorted(catalog['components']))
        need(self.components and set(self.components)==set(geometry['component_ids']),'component registry differs')
        self.patches=catalog['patches'];self.ids=set(self.patches)
        self.areas={p:number(row['area_m2'],'patch area') for p,row in self.patches.items()}
        need(all(a>0 for a in self.areas.values()),'positive represented areas required')
        total=math.fsum(self.areas.values())
        for p,row in self.patches.items():
            need(row['component_id'] in self.components,'unknown patch owner')
            need(abs(number(row['area_fraction'],'area fraction')-self.areas[p]/total)<=1e-12,'global area fraction differs')
        partition=set();self.supported=set();self.by_component={}
        for cid in self.components:
            entry=catalog['components'][cid]
            ids=set(entry['patch_ids']);supported=set(entry['supported_patch_ids'])
            need(len(ids)==len(entry['patch_ids']) and not(ids&partition),'duplicate component scope')
            need(ids<=self.ids and supported<=ids,'invalid supported scope')
            need(all(self.patches[p]['component_id']==cid for p in ids),'component ownership differs')
            self.by_component[cid]=ids;partition|=ids;self.supported|=supported
        need(partition==self.ids,'component partition omitted positions')
        self.unsupported=self.ids-self.supported
        need(set(geometry['full_scope_patch_ids'])==self.ids and geometry['full_scope_patch_count']==len(self.ids),'geometry full scope differs')
        need(set(geometry['supported_patch_ids'])==self.supported and set(geometry['unsupported_patch_ids'])==self.unsupported,'geometry support differs')
        graph=geometry['nominal_graph']
        need(graph['one_start'] is True and graph['hidden_obstacles_used'] is False,'one public physical graph required')
        need(graph['weight']=='physical_length_m','graph must use physical distance')
        self.nodes={row['id']:tuple(row['position_m']) for row in graph['nodes']}
        need(len(self.nodes)==len(graph['nodes']) and self.nodes,'duplicate or missing graph nodes')
        for position in self.nodes.values():
            need(len(position)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in position),'finite 3D graph node required')
        self.start=graph['start'];need(self.start in self.nodes,'shared start absent')
        self.edges={};self.adjacency={n:[] for n in self.nodes}
        for row in graph['edges']:
            a,b=row['start'],row['end'];length=number(row['length_m'],'edge distance')
            need(a in self.nodes and b in self.nodes,'edge endpoint absent')
            need(abs(length-math.dist(self.nodes[a],self.nodes[b]))<=TOL,'edge length differs from public straight segment')
            key=(a,b,row['id']);need(key not in self.edges,'duplicate directed edge identity')
            self.edges[key]=length;self.adjacency[a].append((b,length,row['id']))
        for edges in self.adjacency.values():edges.sort()
        geometric_actions={r['action_id']:r for r in geometry['actions']}
        need(len(geometric_actions)==len(geometry['actions']),'duplicate geometric action')
        self.actions={};actual_support=set();poses={}
        for row in sorted(catalog['actions'],key=lambda a:a['action_id']):
            aid=row['action_id'];cid=row['component_id'];node=row['node_id'];pose=row['pose_group_id']
            need(aid not in self.actions and cid in self.components and node in self.nodes,'invalid action binding')
            need(aid in geometric_actions,'action absent from public geometry')
            g=geometric_actions[aid]
            need(all(g[k]==row[k] for k in ('component_id','local_action_id','node_id','camera_position_m','forward')),'catalog/geometry action identity differs')
            need(tuple(g['platform_position_m'])==self.nodes[node],'action destination differs from shared graph')
            camera=tuple(row['camera_position_m']);forward=tuple(row['forward'])
            need(len(camera)==len(forward)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in camera+forward),'invalid camera pose')
            need(abs(math.hypot(*forward)-1.)<=1e-12,'unit camera direction required')
            normalized=dict(camera_position_m=[0. if x==0 else float(x) for x in camera],
                            forward=[0. if x==0 else float(x) for x in forward])
            need(pose=='pose:'+digest(normalized),'global camera pose hash differs')
            if pose in poses:need(poses[pose]==normalized,'same pose ID has different physical cameras')
            poses[pose]=normalized
            support={r['patch_id'] for r in row['support']}
            need(len(support)==len(row['support']) and support<=self.by_component[cid],'support belongs to another component')
            for r in row['support']:need(.8<=number(r['quality'],'support quality')<=1.,'unqualified nominal support')
            actual_support|=support
            self.actions[aid]=dict(action_id=aid,component_id=cid,node_id=node,pose_group_id=pose,support=frozenset(support))
        need(set(self.actions)==set(geometric_actions),'geometric action partition differs')
        need(actual_support==self.supported,'declared support differs from action union')

    def shortest_tree(self,start):
        need(start in self.nodes,'route starts outside the shared graph')
        distance={start:0.};previous={};queue=[(0.,start)]
        while queue:
            d,node=heapq.heappop(queue)
            if d!=distance[node]:continue
            for after,length,eid in self.adjacency[node]:
                candidate=d+length
                # Strict relaxation and sorted graph/heap produce stable ties,
                # including coincident nodes joined by zero-length edges.
                if candidate<distance.get(after,math.inf):
                    distance[after]=candidate;previous[after]=(node,eid,length)
                    heapq.heappush(queue,(candidate,after))
        return distance,previous

    def route(self,start,end,tree):
        distance,previous=tree
        need(end in distance,'unreachable action cannot produce a route')
        route=[];node=end;visited=set()
        while node!=start:
            need(node not in visited and node in previous,'invalid predecessor chain')
            visited.add(node);before,eid,length=previous[node]
            need(self.edges.get((before,node,eid))==length,'route used an undeclared edge')
            route.append(dict(start=before,end=node,edge_id=eid,length_m=length));node=before
        route.reverse();length=math.fsum(e['length_m'] for e in route)
        need(abs(length-distance[end])<=TOL,'route sum differs from shortest-path distance')
        return route,length

    def _summary(self,steps,covered,counts,poses,node,elapsed,reason,order,budget):
        movement=math.fsum(s['movement_s'] for s in steps)
        fixed=len(steps)*self.profile.fixed_cost_s
        need(abs(elapsed-movement-fixed)<=TOL,'global nominal cost was double counted')
        overlap=sum(len(s['repeated_qualified_patch_ids']) for s in steps)
        supported_area=math.fsum(self.areas[p] for p in self.supported)
        return dict(actions=len(steps),nominal_total_cost_s=elapsed,movement_s=movement,
            fixed_phase_cost_s=fixed,cost_by_stage_s=dict(request_checks=len(steps)*self.profile.request_checks_s,
                movement=movement,preparation=len(steps)*self.profile.preparation_s,
                acquisition=len(steps)*self.profile.acquisition_s,processing=len(steps)*self.profile.processing_s),
            travelled_distance_m=math.fsum(s['distance_m'] for s in steps),
            component_action_counts=dict(Counter(s['component_id'] for s in steps)),
            component_switches=sum(a['component_id']!=b['component_id'] for a,b in zip(steps,steps[1:])),
            cross_component_movement_s=math.fsum(b['movement_s'] for a,b in zip(steps,steps[1:]) if a['component_id']!=b['component_id']),
            distinct_nominally_targeted_positions=len(covered),nominally_targeted_patch_ids=sorted(covered),
            nominally_unvisited_supported_patch_ids=sorted(self.supported-covered),
            nominal_target_area_m2=math.fsum(self.areas[p] for p in covered),
            nominal_supported_area_fraction=math.fsum(self.areas[p] for p in covered)/supported_area if supported_area else None,
            nominal_full_scope_area_fraction=math.fsum(self.areas[p] for p in covered)/math.fsum(self.areas.values()),
            total_qualified_position_occurrences=sum(counts.values()),repeated_qualified_position_occurrences=overlap,
            new_position_occurrences=len(covered),max_nominal_position_report_occurrences=max(counts.values(),default=0),
            max_global_pose_attempts=max(poses.values(),default=0),
            full_supported_nominal_coverage=covered==self.supported,
            final_node=node,final_position_m=list(self.nodes[node]),end_reason=reason,
            component_order=None if order is None else list(order),budget_s=budget,
            remaining_budget_s=None if budget is None else max(0.,budget-elapsed),
            path_basis='each movement is a continuous chain of registered directed physical edges',
            global_start_reset_count=0,guaranteed_informative_reports=False,
            defects_or_truth_read=False,engineering_completion_claim=False)

    def plan(self,*,component_order=None,budget_s=None):
        if component_order is not None:
            component_order=tuple(component_order)
            need(len(component_order)==len(self.components) and set(component_order)==set(self.components),'complete component ordering required')
        if budget_s is not None:number(budget_s,'budget')
        covered=set();counts=Counter();poses=Counter();steps=[];node=self.start;elapsed=0.;reason=None
        while covered!=self.supported and len(steps)<self.profile.request_cap:
            missing=self.supported-covered
            active=None if component_order is None else next(cid for cid in component_order if missing&self.by_component[cid])
            tree=self.shortest_tree(node);distance,_=tree;candidates=[]
            for aid,a in self.actions.items():
                if active is not None and a['component_id']!=active:continue
                new=a['support']-covered
                if not new or a['node_id'] not in distance:continue
                if poses[a['pose_group_id']]>=self.profile.pose_cap:continue
                if any(counts[p]>=self.profile.report_cap for p in a['support']):continue
                cost=self.profile.fixed_cost_s+distance[a['node_id']]*self.profile.movement_seconds_per_m
                if budget_s is not None and cost>budget_s-elapsed+TOL:continue
                candidates.append((len(new)/cost,aid,cost,new))
            if not candidates:
                reason='no_affordable_new_support_in_current_order' if budget_s is not None else 'unreachable_or_capacity_blocked_new_support'
                break
            # Global action ID is the sole tie break; no labels/priors/outcomes.
            score,aid,cost,new=min(candidates,key=lambda x:(-x[0],x[1]))
            action=self.actions[aid];route,length=self.route(node,action['node_id'],tree)
            movement=length*self.profile.movement_seconds_per_m
            need(abs(cost-self.profile.fixed_cost_s-movement)<=TOL,'quote differs from executed public route')
            overlap=action['support']&covered
            step=dict(step_index=len(steps)+1,action_id=aid,component_id=action['component_id'],
                pose_group_id=action['pose_group_id'],from_node=node,to_node=action['node_id'],
                from_position_m=list(self.nodes[node]),to_position_m=list(self.nodes[action['node_id']]),
                route_edges=route,distance_m=length,movement_s=movement,fixed_phase_cost_s=self.profile.fixed_cost_s,
                nominal_action_cost_s=cost,cumulative_cost_s=elapsed+cost,
                newly_targeted_qualified_patch_ids=sorted(new),repeated_qualified_patch_ids=sorted(overlap),
                requested_component_qualified_support=sorted(action['support']),
                score_new_positions_per_second=score)
            steps.append(step);covered.update(action['support']);counts.update(action['support']);poses[action['pose_group_id']]+=1
            elapsed+=cost;node=action['node_id']
        reason=reason or ('full_supported_nominal_coverage' if covered==self.supported else 'request_cap_reached')
        summary=self._summary(steps,covered,counts,poses,node,elapsed,reason,component_order,budget_s)
        return dict(summary=summary,steps=steps)

    def prefix(self,plan,budget_s):
        number(budget_s,'prefix budget');steps=[];covered=set();counts=Counter();poses=Counter();node=self.start;elapsed=0.
        for step in plan['steps']:
            if step['cumulative_cost_s']>budget_s+TOL:break
            need(step['from_node']==node,'reference prefix teleported')
            steps.append(step);covered.update(step['requested_component_qualified_support'])
            counts.update(step['requested_component_qualified_support']);poses[step['pose_group_id']]+=1
            node=step['to_node'];elapsed=step['cumulative_cost_s']
        next_step=plan['steps'][len(steps)] if len(steps)<len(plan['steps']) else None
        summary=self._summary(steps,covered,counts,poses,node,elapsed,
            'next_script_action_exceeds_budget' if next_step else plan['summary']['end_reason'],
            plan['summary']['component_order'],budget_s)
        summary.update(next_script_action_id=None if next_step is None else next_step['action_id'],
            next_script_action_cost_s=None if next_step is None else next_step['nominal_action_cost_s'],
            prefix_is_not_a_maximum_budgeted_coverage_claim=True)
        return dict(summary=summary,action_ids=[s['action_id'] for s in steps])

    def lower_bounds(self):
        # Disconnected overlap components cannot be served by one action.
        # Within each, ceil(size/max-support) is a safe cardinality lower bound.
        parents={p:p for p in self.supported}
        def find(p):
            while parents[p]!=p:parents[p]=parents[parents[p]];p=parents[p]
            return p
        for a in self.actions.values():
            values=sorted(a['support'])
            for p in values[1:]:parents[find(p)]=find(values[0])
        groups=defaultdict(set)
        for p in sorted(self.supported):groups[find(p)].add(p)
        limits=[]
        for ids in sorted(groups.values(),key=lambda s:min(s)):
            maximum=max(len(a['support']) for a in self.actions.values() if a['support']&ids)
            need(all(a['support']<=ids for a in self.actions.values() if a['support']&ids),'invalid overlap component')
            limits.append(dict(patch_ids=sorted(ids),positions=len(ids),maximum_positions_per_action=maximum,
                               minimum_actions_lower_bound=math.ceil(len(ids)/maximum)))
        distances,_=self.shortest_tree(self.start);per_patch={}
        for p in sorted(self.supported):
            possible=[distances[a['node_id']] for a in self.actions.values() if p in a['support'] and a['node_id'] in distances]
            per_patch[p]=min(possible) if possible else None
        unreachable=[p for p,d in per_patch.items() if d is None]
        action_lb=sum(x['minimum_actions_lower_bound'] for x in limits)
        distance_lb=max((d for d in per_patch.values() if d is not None),default=0.)
        return dict(minimum_actions_lower_bound=action_lb,
            fixed_phase_cost_lower_bound_s=action_lb*self.profile.fixed_cost_s,
            minimum_travel_distance_lower_bound_m=None if unreachable else distance_lb,
            nominal_total_cost_lower_bound_s=None if unreachable else action_lb*self.profile.fixed_cost_s+distance_lb*self.profile.movement_seconds_per_m,
            unreachable_supported_patch_ids=unreachable,overlap_components=limits,
            proof='sum ceil(component_size/max_action_support) over disjoint support-overlap components; travel must reach a supporting action for every position',
            lower_bound_is_not_route_witness=True,route_optimality_claimed=False,
            stochastic_failures_and_report_outcomes_not_included=True)

    def diagnose(self,budget_s=1200.):
        need(len(self.components)==2,'the preregistered diagnostic uses exactly two columns')
        orders=[('global_new_position_cost',None),('column_order_forward',self.components),
                ('column_order_reverse',tuple(reversed(self.components)))]
        plans={}
        for name,order in orders:
            full=self.plan(component_order=order)
            plans[name]=dict(reference_full_nominal=full,
                reference_budget_prefix=self.prefix(full,budget_s),
                budgeted_replanning=self.plan(component_order=order,budget_s=budget_s))
        # Affordability filtering can change the route, not merely truncate it.
        # A complete budgeted construction is also a valid public witness and
        # must not be hidden by a longer unlimited-reference construction.
        complete=[(p[variant]['summary']['nominal_total_cost_s'],name,variant)
                  for name,p in plans.items()
                  for variant in ('reference_full_nominal','budgeted_replanning')
                  if p[variant]['summary']['full_supported_nominal_coverage']]
        best=min(complete) if complete else None
        bounds=self.lower_bounds()
        return dict(schema_version=VERSION,catalog_sha256=self.catalog_hash,geometry_canonical_sha256=self.geometry_hash,
            contract=dict(cost_profile=asdict(self.profile),budget_s=budget_s,
                selection='new quality-qualified position count / complete nominal action cost, then global action ID',
                phase_success_assumed=True,worlds_drawn=0,reports_generated=0,posteriors_computed=0,
                no_hidden_truth_or_old_missed_target_input=True,finite_three_public_construction_families=True,
                full_reference_ignores_time_budget_only=True,
                budgeted_replanning='same family with affordability filtering at each current node',
                scope_semantics='all registered positions retained; opportunity is not actual report or sufficient evidence'),
            scope=dict(components=list(self.components),full_positions=len(self.ids),supported_positions=len(self.supported),
                unsupported_positions=len(self.unsupported),supported_patch_ids=sorted(self.supported),
                unsupported_patch_ids=sorted(self.unsupported),qualified_actions=sum(bool(a['support']) for a in self.actions.values()),
                full_actions=len(self.actions),graph_nodes=len(self.nodes),directed_graph_edges=len(self.edges)),
            lower_bounds=bounds,plans=plans,
            shortest_constructed_full_nominal_plan=None if best is None else dict(plan_id=best[1],plan_variant=best[2],nominal_cost_s=best[0],
                within_budget=best[0]<=budget_s+TOL,selection_uses_only_public_cost=True),
            conclusions=dict(public_full_nominal_coverage_within_budget_demonstrated=bool(best is not None and best[0]<=budget_s+TOL),
                global_optimality_claimed=False,
                absence_of_within_budget_witness_is_not_infeasibility_proof=True,
                actual_information_or_damage_discovery_guaranteed=False,
                engineering_completion_claim=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--geometry',type=Path,required=True)
    parser.add_argument('--movement-seconds-per-m',type=float,required=True)
    parser.add_argument('--budget-s',type=float,default=1200.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();need(not args.output.exists(),'output must be new; preserve prior diagnostics')
    started=time.process_time()
    catalog=json.loads(args.catalog.read_text());geometry=json.loads(args.geometry.read_text())
    planner=PublicCoverage(catalog,geometry,CostProfile(args.movement_seconds_per_m))
    need(len(planner.ids)==288 and len(planner.supported)==264 and len(planner.unsupported)==24,'P2 frozen scope differs')
    result=planner.diagnose(args.budget_s)
    result['input_file_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.catalog,args.geometry)}
    result['cpu_s']=time.process_time()-started
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:f.write(canonical(result))
    print(json.dumps({'status':'PASS','supported_positions':len(planner.supported),
        'best_constructed':result['shortest_constructed_full_nominal_plan'],'cpu_s':result['cpu_s']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
