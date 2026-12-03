"""Platform-specific static nominal graphs and shortest legal paths.

Hidden obstacles are checked by execution, never by nominal graph construction.
Node-stop failure protocol does not pretend to integrate vehicle dynamics.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from forensics.sim.bridge_geometry import BridgeGeometry, Vec3
from forensics.sim.bridge_agents import AgentConfig
from forensics.sim.bridge_scope import BURIED_MOTION_REVISIONS,FULL_COLUMN_REVISIONS


@dataclass(frozen=True)
class Node:
    node_id: str
    position: Vec3
    layer: str


@dataclass(frozen=True)
class Edge:
    edge_id: str
    start: str
    end: str
    length_m: float
    time_s: float


@dataclass
class MotionGraph:
    nodes: dict[str,Node]
    edges: dict[str,Edge]
    start: str
    discretization: dict = field(default_factory=dict)

    def reachable(self) -> set[str]:
        adjacency={n:[] for n in self.nodes}
        for edge in self.edges.values():
            adjacency[edge.start].append(edge.end)
        seen={self.start}; stack=[self.start]
        while stack:
            for node in adjacency[stack.pop()]:
                if node not in seen:
                    seen.add(node); stack.append(node)
        return seen

    def shortest_path(self, start: str, goal: str, blocked=frozenset()) -> list[Edge] | None:
        if start not in self.nodes or goal not in self.nodes:
            raise ValueError('unknown graph node')
        queue=[(0.,start,())]; best={start:0.}
        adjacency={n:[] for n in self.nodes}
        for edge in self.edges.values():
            adjacency[edge.start].append(edge)
        while queue:
            cost,node,path=heapq.heappop(queue)
            if cost > best[node]:
                continue
            if node==goal:
                return [self.edges[e] for e in path]
            for e in adjacency[node]:
                if e.edge_id in blocked:
                    continue
                total=cost+e.time_s
                if total < best.get(e.end,float('inf')):
                    best[e.end]=total
                    heapq.heappush(queue,(total,e.end,path+(e.edge_id,)))
        return None


def edge_id(a: str,b: str) -> str:
    return a+'>'+b


def build_graph(geometry: BridgeGeometry, agent: AgentConfig, focus_x: float,
                *, scope='p2_mixed', max_step_m=4.) -> MotionGraph:
    nodes={}; edges={}; cfg=geometry.config
    reference=getattr(cfg,'prototype',None)=='four_box_reference_v1'
    revision=getattr(cfg,'geometry_revision',None)
    if agent.agent_id=='ground':
        # Chassis centre above pavement; camera workspace checked separately.
        xs=(focus_x-3.,focus_x-1.5,focus_x,focus_x+1.5,focus_x+3.)
        ys=(-3.7,0.,3.7); zs=(cfg.deck_top_m+cfg.pavement_m+.4,)
        layer='deck'
    else:
        # Both exterior corridors and bridge-underpass space; collision removes
        # forbidden nodes/edges without using any damage or hidden obstacle.
        xs=(focus_x-3.,focus_x-1.5,focus_x,focus_x+1.5,focus_x+3.)
        outside=cfg.width_m/2+1. if reference else 6.
        ys=(-outside,-4.,-2.5,0.,2.5,4.,outside)
        zs=(1.5,3.5,4.5,5.5,6.2,7.2,8.8,10.)
        layer='air'
        if reference and revision in BURIED_MOTION_REVISIONS:
            # The revised bridge can change clear-column height or ground datum.
            # Retain lower-column access and derive upper observing corridors
            # from public structural elevations rather than old absolute z's.
            height=cfg.column_top-cfg.column_bottom_m
            top_envelope=max(cfg.deck_elevation(y) for y in (-cfg.width_m/2,cfg.width_m/2))+cfg.railing_height_m
            zs=(cfg.ground_top_m+max(.7,agent.radius_m+.1),
                cfg.column_bottom_m+.35*height,cfg.column_bottom_m+.65*height,
                max(cfg.tie_beam_levels_m),cfg.column_top-.45,
                cfg.cap_top-.15,cfg.girder_bottom+.5*cfg.girder_depth_m,
                cfg.deck_elevation(0.)+.7,top_envelope+max(.5,agent.radius_m+.1))
        if reference and revision in FULL_COLUMN_REVISIONS:
            # A bearing-only line of sight is insufficient for relative offset
            # or gap. Add public geometric heights between each nominal asset
            # face and its reference face; ordinary collision checks below
            # still reject nodes/edges that violate the platform radius.
            measurement_heights=[]
            for surface in geometry.surfaces:
                if surface.task_kind=='known_asset' and surface.reference_surface:
                    ref=geometry.surface(surface.reference_surface)
                    target_z=surface.point(surface.width/2,surface.height/2)[2]
                    reference_z=ref.point(ref.width/2,ref.height/2)[2]
                    measurement_heights.append((target_z+reference_z)/2)
            zs=tuple(sorted(set(zs)|set(measurement_heights)))
    if scope=='whole_bridge':
        if not reference:
            raise ValueError('whole_bridge requires the drawing-constrained bridge')
        if not math.isfinite(max_step_m) or not .5<=max_step_m<=8.:
            raise ValueError('whole-bridge motion spacing must be between .5 and 8 m')
        # Public axis anchors preserve observing opportunities near every support;
        # a bounded grid connects them over the complete bridge length.
        length=sum(cfg.spans_m)
        lo,hi=(0.,length) if agent.agent_id=='ground' else (-3.,length+3.)
        count=math.ceil((hi-lo)/max_step_m)
        xs=tuple(sorted({lo+(hi-lo)*i/count for i in range(count+1)} |
                        {x+d for x in cfg.axes_x for d in (-3.,-1.5,0.,1.5,3.) if lo<=x+d<=hi}))
    grid={}
    for ix,x in enumerate(xs):
        for iy,y in enumerate(ys):
            for iz,z in enumerate(zs):
                # Geometry adaptation only: retain adjacency/resolution rules,
                # place ground chassis above the actual 2% sloping pavement.
                if reference and agent.agent_id=='ground':
                    z=cfg.deck_elevation(y)+.4
                p=(x,y,z)
                if geometry.blocked(p,p,margin=agent.radius_m,navigation=True):
                    continue
                nid=f'{agent.agent_id}:n{ix}_{iy}_{iz}'
                nodes[nid]=Node(nid,p,layer); grid[ix,iy,iz]=nid
    for ijk,nid in grid.items():
        for axis in range(3):
            other=list(ijk);other[axis]+=1
            dest=grid.get(tuple(other))
            if dest is None:
                continue
            a,b=nodes[nid].position,nodes[dest].position
            if geometry.blocked(a,b,margin=agent.radius_m,navigation=True):
                continue
            length=math.dist(a,b)
            for first,last in ((nid,dest),(dest,nid)):
                eid=edge_id(first,last)
                edges[eid]=Edge(eid,first,last,length,length/agent.speed_m_s*agent.time_multiplier)
    if not nodes:
        raise ValueError('no legal platform nodes')
    # Declare disconnected under-deck ground layer explicitly; no teleport link.
    if agent.agent_id=='ground':
        for index,x in enumerate((focus_x-3.,focus_x+3.)):
            nid=f'ground:under{index}'
            z=cfg.ground_top_m+.4 if reference and revision in BURIED_MOTION_REVISIONS else .4
            p=(x,-6.,z)
            if reference and revision in BURIED_MOTION_REVISIONS and geometry.blocked(p,p,margin=agent.radius_m,navigation=True):
                continue
            nodes[nid]=Node(nid,p,'under_bridge')
    start=min(grid.values())
    metadata=dict(scope=scope,axis_aligned=True,hidden_obstacles_used=False,
        x_coordinates_m=list(xs),y_coordinates_m=list(ys),z_coordinates_m=list(zs),
        max_longitudinal_spacing_m=max(b-a for a,b in zip(xs,xs[1:])),
        edge_failure_protocol='per_edge_synthetic',
        height_basis='public_ground_column_and_superstructure' if revision in BURIED_MOTION_REVISIONS else 'historical_absolute_layers',
        resolution_requires_sensitivity_analysis=True)
    return MotionGraph(nodes,edges,start,metadata)
