"""Public ray geometry for separately registered concrete surface and bar witnesses."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from forensics.inference.h5_surface_evidence import VERSION
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_scope import full_column_partitions


@dataclass(frozen=True)
class Screen:
    """Opaque rectangle at a fixed normal distance in the target's tangent/vertical frame."""
    depth: float
    half_width: float
    half_height: float


def crossing(camera, point, depth):
    """Return tangent and vertical coordinates at the intersection of a finite segment with a plane."""
    denominator = camera[0] - point[0]
    if abs(denominator) < 1e-12:
        return None
    t = (depth-point[0]) / denominator
    if t <= 0 or t >= 1:
        return None
    return (point[1]+t*(camera[1]-point[1]), point[2]+t*(camera[2]-point[2]))


class SurfaceGeometry:
    def __init__(self, access):
        self.access = access
        self.parts = {}
        self.config = access.config

    @lru_cache(maxsize=1024)
    def witnesses(self, pid):
        row = self.access.patches[pid]
        surface, target, normal, tangent = self.access.geometry[pid]
        if surface.surface_id not in self.parts:
            self.parts[surface.surface_id] = full_column_partitions(surface, DrawingBridgeConfig())
        index = int(row["region_id"].rsplit(":r", 1)[1])
        u0, u1, v0, v1 = self.parts[surface.surface_id][index]
        du, dv = (u1-u0)/3, (v1-v0)/3
        u, v = row["uv_m"]
        if not np.isclose(du*dv, row["area_m2"], rtol=1e-12, atol=1e-14):
            raise ValueError("surface witness extent disagrees with the registered patch")
        # Centres of the 3x3 equal-area subcells of this published patch.
        surface_uv = [(u+i*du/3, v+j*dv/3) for j in (-1,0,1) for i in (-1,0,1)]
        bar_uv = [(u+x, v) for x in self.config["witness_offsets_m"]]
        axes = np.stack([normal, tangent, np.cross(normal, tangent)])
        return surface, target, axes, tuple(surface_uv), tuple(bar_uv)

    @lru_cache(maxsize=18000)
    def recipe(self, pid, camera, forward, screen=None):
        surface, target, axes, surface_uv, bar_uv = self.witnesses(pid)
        cam_local = axes @ (np.asarray(camera)-target)
        def masks_for(uvs):
            masks = [0,0,0]
            centre_q = 0.
            for index,(u,v) in enumerate(uvs):
                state,q = self.access.camera.point_quality(camera,forward,surface,u,v,self.access.agent)
                if state != "observed" or q is None or q+1e-12 < self.config["visual_q"]:
                    continue
                local = axes @ (np.asarray(surface.point(u,v))-target)
                if screen is not None:
                    xy = crossing(cam_local,local,screen.depth)
                    if xy is not None and abs(xy[0]) <= screen.half_width and abs(xy[1]) <= screen.half_height:
                        continue
                if index == len(uvs)//2:
                    centre_q = q
                bit = 1 << index
                masks[0] |= bit
                xy = crossing(cam_local, local, self.config["lip_depth_m"])
                for lip,sign in ((1,-1),(2,1)):
                    if xy is None or sign*xy[0] > self.config["lip_edge_m"]:
                        masks[lip] |= bit
            return tuple(masks), centre_q
        surfaces, _ = masks_for(surface_uv)
        bars, q = masks_for(bar_uv)
        return VERSION, round(q,8), bars, surfaces
