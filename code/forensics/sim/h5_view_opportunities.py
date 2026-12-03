"""Public camera rays, contact opportunities and route costs on the frozen bridge map."""
import hashlib
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from forensics.inference.h5_view_evidence import ray_recipe, US_RECIPE
from forensics.sim.bridge_agents import platforms
from forensics.sim.bridge_geometry import build_bridge
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.h5_sequential_env import _PublicGeometryQuality
from forensics.sim.h5_surface_geometry import SurfaceGeometry

def unit(v):
    v=np.asarray(v,dtype=float)
    size=np.linalg.norm(v)
    if not size:raise ValueError("zero direction")
    return v/size

def pose_id(camera,forward):
    key=tuple(round(float(x),8) for x in (*camera,*forward))
    return hashlib.sha256(str(key).encode()).hexdigest()[:24]

def feature_geometry(structure,task,patch):
    surface=structure.surface(task["surface_id"])
    uv=patch["uv_m"]
    normal=np.array(surface.normal(*uv))
    tangent=unit(np.cross((0.,0.,1.),normal))
    return surface,np.array(surface.point(*uv)),normal,tangent

class Access:
    def __init__(self,catalog,route,config,options=None):
        self.catalog=catalog;self.route=route;self.config=config
        self.actions=catalog["actions"];self.tasks=catalog["tasks"]
        self.structure=build_bridge(DrawingBridgeConfig())
        self.camera=_PublicGeometryQuality(self.structure);self.agent=platforms(("spatial",))[0]
        graph=catalog["nominal_graph"];self.start=graph["start"]
        self.nodes=[n["id"] for n in graph["nodes"]];self.ni={v:i for i,v in enumerate(self.nodes)}
        self.xyz=np.array([n["position_m"] for n in graph["nodes"]]);self.tree=cKDTree(self.xyz)
        a,b,w=zip(*[(self.ni[e["start"]],self.ni[e["end"]],e["length_m"]) for e in graph["edges"]])
        self.graph=csr_matrix((w,(a,b)),shape=(len(self.nodes),len(self.nodes)))
        difference=self.graph-self.graph.T
        if difference.nnz and np.max(np.abs(difference.data))>1e-10:
            raise ValueError("lookahead quotations require equal forward and reverse edge lengths")
        self.base_distance={(s["from_node"],s["to_node"]):s["distance_m"] for s in route}
        self.patches={};self.geometry={}
        for tid,task in self.tasks.items():
            if task["task_kind"]=="severe":
                for pid,row in task["patches"].items():
                    self.patches[pid]=row
                    self.geometry[pid]=feature_geometry(self.structure,task,row)
        self.ids=sorted(self.patches);self.patch_tree=cKDTree([self.geometry[k][1] for k in self.ids])
        components = config.get("surface_observation", {}).get("components", ())
        if not set(components).issubset(catalog["column_component_ids"]):
            raise ValueError("unknown surface-report component")
        self.surface_ids = frozenset(p for p in self.ids if self.patches[p]["component_id"] in components)
        self.surface_geometry = SurfaceGeometry(self) if self.surface_ids else None
        self.options={} if options is None else options
        if self.surface_ids and options:
            self.options = dict(options)
            for key, op in options.items():
                if op["pid"] in self.surface_ids and op["mode"] == "visual":
                    rec = self.surface_geometry.recipe(op["pid"], tuple(op["camera"]), tuple(op["forward"]))
                    self.options[key] = dict(op, recipe=rec)
        self.templates={pid:{} for pid in self.ids}
        for key,op in self.options.items():
            self.templates[op["pid"]][op["type"]]=key
        self.base_index={r["action_id"]:i for i,r in enumerate(route)}
        self.goal_cost_rate=catalog["execution_parameters"]["time_multiplier"]/catalog["execution_parameters"]["speed_m_s"]
        self.scaffold,self.mandatory=self._schedule()

    def build_options(self):
        extras={}
        for pid in self.ids:
            row=self.patches[pid];surf,target,normal,tangent=self.geometry[pid]
            choices=defaultdict(list)
            # Nodes are actual reachable points on the frozen collision-checked motion graph.
            for idx in self.tree.query_ball_point(target,1.8):
                pos=self.xyz[idx];diff=pos-target;distance=float(np.linalg.norm(diff))
                if not .27<=distance<=1.8:continue
                sight=diff/distance;cos=float(sight@normal);projected=float(sight@tangent)
                nominal_q=.9*cos/(1+(distance/5)**2)
                if nominal_q+1e-12<self.config["visual_q"]:continue
                deviation=math.degrees(math.acos(max(-1.,min(1.,cos))))
                az=math.degrees(math.atan2(projected,cos))
                if deviation<=1.0:
                    for label,desired in (("near",.5),("far",1.5)):
                        choices[label].append((abs(distance-desired),deviation,self.nodes[idx],idx))
                if abs(az)>=self.config["min_new_ray_deg"]:
                    label="left" if az<0 else "right"
                    choices[label].append((-abs(az),distance,self.nodes[idx],idx))
            for label, candidates in choices.items():
                for _,_,node,idx in sorted(candidates):
                    pos=self.xyz[idx];f=unit(target-pos)
                    status,q=self.camera.point_quality(tuple(pos),tuple(f),surf,*row["uv_m"],self.agent)
                    if status!="observed" or q is None or q+1e-12<self.config["visual_q"]:continue
                    op=dict(type=label,mode="visual",pid=pid,cid=row["component_id"],node=node,
                            camera=pos.tolist(),forward=f.tolist(),pose=pose_id(pos,f),
                            distance_m=float(np.linalg.norm(pos-target)),sight=unit(pos-target).tolist(),
                            recipe=self.visual_recipe(pid,tuple(pos),tuple(f),q))
                    key=pid+"@"+label;extras[key]=op;break
            near=extras.get(pid+"@near");far=extras.get(pid+"@far")
            if near and far:
                angle=float(np.dot(near["sight"],far["sight"]))
                if abs(far["distance_m"]-near["distance_m"])<.2 or angle<math.cos(math.radians(1)):
                    extras.pop(pid+"@far")
            height=row["uv_m"][1]
            if height<=self.config["contact_height_m"]:
                outer=tuple(target+.25*normal);inner=tuple(target+.01*normal)
                if self.structure.blocked(outer,inner):continue
                candidates=sorted((float(np.linalg.norm(self.xyz[i]-target)),self.nodes[i],i)
                                  for i in self.tree.query_ball_point(target,1.5) if (self.xyz[i]-target)@normal>.20)
                for _,node,i in candidates:
                    if self.structure.blocked(tuple(self.xyz[i]),outer):continue
                    extras[pid+"@us"]=dict(type="us",mode="us",pid=pid,cid=row["component_id"],node=node,
                        pose="external_contact:"+pid,contact_xyz=target.tolist(),executor="accompanying_external_assistant",
                        maximum_height_m=self.config["contact_height_m"],recipe=US_RECIPE)
                    break
        return extras

    def _schedule(self):
        mandatory={};kinds=self.tasks
        for step in self.route:
            aid=step["action_id"];a=self.actions[aid];tid=a["task_id"];task=kinds[tid]
            if task["task_kind"]=="severe":
                for p in a["qualified_patch_ids"]:
                    key=self.patches[p]["region_id"]
                    # Prefer a geometry-declared non-hotspot witness when the region contains one.
                    rank=(self.patches[p]["priority_overlap"],self.base_index[aid],p)
                    if key not in mandatory or rank<mandatory[key][0]:mandatory[key]=(rank,aid,p)
            else:
                key=step["unit"] if tid.startswith("inventory:RAIL") else tid
                mandatory.setdefault(key,((0,self.base_index[aid],""),aid,None))
        anchors={v[1] for v in mandatory.values()}
        ids=[r["action_id"] for r in self.route]
        return ([x for x in ids if x in anchors]+[x for x in ids if x not in anchors],
                {k:dict(action=v[1],witness=v[2]) for k,v in mandatory.items()})

    @lru_cache(maxsize=32)
    def shortest(self,node):
        return dijkstra(self.graph,directed=True,indices=self.ni[node],return_predecessors=True)

    @lru_cache(maxsize=120000)
    def distance(self,src,dst):
        if src==dst:return 0.
        if (src,dst) in self.base_distance:return self.base_distance[src,dst]
        return float(self.shortest(src)[0][self.ni[dst]])

    @lru_cache(maxsize=120000)
    def distance_to(self,src,dst):
        if src==dst:return 0.
        return float(self.shortest(dst)[0][self.ni[src]])

    @lru_cache(maxsize=12000)
    def polyline(self,src,dst):
        if src==dst:return (self.ni[src],)
        dist,prev=self.shortest(src);i=self.ni[dst];indices=[i]
        if not math.isfinite(float(dist[i])):return ()
        while i!=self.ni[src]:
            i=int(prev[i]);indices.append(i)
        return tuple(reversed(indices))

    @lru_cache(maxsize=10000)
    def frames(self,src,dst):
        """Fixed-distance frames within this move, facing along its realized graph segment."""
        pitch=self.config["passive_pitch_m"];total=self.distance(src,dst)
        if total+1e-9<pitch:return ()
        path=self.polyline(src,dst);distance=0.;at=pitch;out=[]
        for i,j in zip(path,path[1:]):
            p=self.xyz[i];v=self.xyz[j]-p;d=float(np.linalg.norm(v))
            if d<1e-12:continue
            forward=v/d
            while at<=distance+d+1e-8:
                position=p+min(d,max(0.,at-distance))*forward
                evidence=[]
                nearby = {self.ids[idx] for idx in self.patch_tree.query_ball_point(position,1.78)}
                for pid in sorted(nearby | self.surface_ids):
                    if pid in self.surface_ids:
                        recipe = self.surface_geometry.recipe(pid,tuple(position),tuple(forward))
                        if any(recipe[3]):
                            evidence.append((pid,recipe))
                        continue
                    surf,xyz,normal,tangent=self.geometry[pid];row=self.patches[pid]
                    status,q=self.camera.point_quality(tuple(position),tuple(forward),surf,*row["uv_m"],self.agent)
                    if status=="observed" and q is not None and q>=self.config["visual_q"]:
                        evidence.append((pid,ray_recipe(position,xyz,normal,tangent,q,self.config)))
                key=pose_id(position,forward)
                out.append((at,key,tuple(evidence)));at+=pitch
            distance+=d
        if abs(distance-total)>1e-7:raise ValueError("motion path and distance differ")
        return tuple(out)

    def details(self,aid):
        if aid in self.options:return self.options[aid]
        a=self.actions[aid]
        return dict(node=a["node_id"],mode="base",cid=a["component_id"],pose=pose_id(a["camera_position_m"],a["forward"]))

    def visual_recipe(self, pid, camera, forward, q):
        if pid in self.surface_ids:
            return self.surface_geometry.recipe(pid, tuple(camera), tuple(forward))
        _, target, normal, tangent = self.geometry[pid]
        return ray_recipe(camera, target, normal, tangent, q, self.config)

    @lru_cache(maxsize=6000)
    def base_recipes(self,aid):
        a=self.actions[aid];out=[]
        if a["component_id"] in self.config.get("surface_observation", {}).get("components", ()) and a["task_kind"] == "severe":
            addressed = {row["patch_id"] for row in a["support"]}
            for p in self.tasks[a["task_id"]]["patches"]:
                recipe = self.surface_geometry.recipe(p,tuple(a["camera_position_m"]),tuple(a["forward"]))
                if p in addressed or any(recipe[3]):
                    out.append((p,recipe))
            return tuple(out)
        for row in a["support"]:
            p=row["patch_id"]
            _,target,normal,tangent=self.geometry[p]
            out.append((p,ray_recipe(a["camera_position_m"],target,normal,tangent,row["quality"],self.config)))
        return tuple(out)
