"""Metric nominal geometry; no damage, detector or policy dependencies.

Boxes are oriented solids; cylinders are finite solids. Segment tests use open
endpoints for visibility and closed endpoints plus a conservative spherical
envelope for navigation. A hollow girder is assembled from plates, never an
opaque whole-bridge bounding box. All dimensions are synthetic assumptions.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import cached_property

Vec3 = tuple[float, float, float]
IDENTITY = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


def add(a: Vec3, b: Vec3) -> Vec3:
    return tuple(x + y for x, y in zip(a, b))


def sub(a: Vec3, b: Vec3) -> Vec3:
    return tuple(x - y for x, y in zip(a, b))


def mul(a: Vec3, s: float) -> Vec3:
    return tuple(x * s for x in a)


def dot(a: Vec3, b: Vec3) -> float:
    return sum(x * y for x, y in zip(a, b))


def unit(a: Vec3) -> Vec3:
    length = math.sqrt(dot(a, a))
    if not math.isfinite(length) or length <= 0:
        raise ValueError('nonzero finite direction required')
    return mul(a, 1 / length)


def finite(values, *, positive=False) -> None:
    if not all(isinstance(v, (int, float)) and math.isfinite(v)
               and (not positive or v > 0) for v in values):
        raise ValueError('finite values with valid positive dimensions required')


@dataclass(frozen=True)
class Frame:
    origin: Vec3 = (0., 0., 0.)
    axes: tuple[Vec3, Vec3, Vec3] = IDENTITY  # columns: local axes in world

    def __post_init__(self):
        if len(self.origin) != 3 or len(self.axes) != 3 or any(len(a) != 3 for a in self.axes):
            raise ValueError('3D frame required')
        finite((*self.origin, *(v for a in self.axes for v in a)))
        for i in range(3):
            for j in range(3):
                if not math.isclose(dot(self.axes[i], self.axes[j]), float(i == j), abs_tol=1e-8):
                    raise ValueError('frame rotation must be orthonormal')
        a, b, c = self.axes
        cross = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
        if not math.isclose(dot(cross, c), 1., abs_tol=1e-8):
            raise ValueError('right handed frame required')

    def world(self, local: Vec3) -> Vec3:
        return add(self.origin, tuple(sum(local[j]*self.axes[j][i] for j in range(3)) for i in range(3)))

    def local(self, world: Vec3) -> Vec3:
        delta = sub(world, self.origin)
        return tuple(dot(delta, axis) for axis in self.axes)


@dataclass(frozen=True)
class Solid:
    solid_id: str
    component_id: str
    kind: str
    frame: Frame
    size: Vec3  # box full x,y,z; cylinder radius,radius,height
    section_yz: tuple[tuple[float,float], ...] = ()  # convex prism, extruded along local x

    def __post_init__(self):
        if not self.solid_id or not self.component_id or self.kind not in {'box', 'cylinder', 'prism'}:
            raise ValueError('invalid solid')
        if len(self.size)!=3:
            raise ValueError('solid size must have three dimensions')
        finite(self.size, positive=True)
        if self.kind == 'cylinder' and self.size[0] != self.size[1]:
            raise ValueError('cylinder radii disagree')
        if self.kind == 'prism':
            if len(self.section_yz)<3:
                raise ValueError('prism needs a convex counterclockwise section')
            for point in self.section_yz:
                if len(point)!=2:raise ValueError('section points are local y,z pairs')
                finite(point)
                if abs(point[0])>self.size[1]/2+1e-9 or abs(point[1])>self.size[2]/2+1e-9:
                    raise ValueError('prism section exceeds its declared bounding box')
            turns=[]
            for i,a in enumerate(self.section_yz):
                b=self.section_yz[(i+1)%len(self.section_yz)];c=self.section_yz[(i+2)%len(self.section_yz)]
                turns.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
            if min(turns)<-1e-10 or max(turns)<=0:
                raise ValueError('prism section must be convex and counterclockwise')

    @cached_property
    def _section_planes(self):
        planes=[]
        for i,a in enumerate(self.section_yz):
            b=self.section_yz[(i+1)%len(self.section_yz)]
            ny,nz=b[1]-a[1],a[0]-b[0];length=math.hypot(ny,nz)
            if length<=1e-12:raise ValueError('duplicate prism section vertices')
            ny,nz=ny/length,nz/length
            planes.append((ny,nz,ny*a[0]+nz*a[1]))
        return tuple(planes)

    def intersects(self, start: Vec3, end: Vec3, *, margin: float = 0., open_ends=True) -> bool:
        finite((*start, *end, margin))
        if margin < 0:
            raise ValueError('negative navigation envelope')
        a, b = self.frame.local(start), self.frame.local(end)
        d = sub(b, a)
        length = math.dist(a, b)
        eps = min(1e-5, 1e-7 / max(length, 1e-7)) if open_ends else 0.
        lo, hi = eps, 1 - eps
        axes = range(3) if self.kind in {'box','prism'} else (2,)
        for i in axes:
            half = self.size[i] / 2 + margin
            if abs(d[i]) < 1e-12:
                if abs(a[i]) > half:
                    return False
            else:
                t0, t1 = sorted(((-half-a[i])/d[i], (half-a[i])/d[i]))
                lo, hi = max(lo, t0), min(hi, t1)
                if hi < lo:
                    return False
        if self.kind == 'prism':
            for ny,nz,bound in self._section_planes:
                value=ny*a[1]+nz*a[2]-bound-margin
                speed=ny*d[1]+nz*d[2]
                if abs(speed)<1e-12:
                    if value>1e-10:return False
                elif speed>0:hi=min(hi,-value/speed)
                else:lo=max(lo,-value/speed)
                if hi<lo:return False
        elif self.kind == 'cylinder':
            radius = self.size[0] + margin
            aa = d[0]**2+d[1]**2
            bb = 2*(a[0]*d[0]+a[1]*d[1])
            cc = a[0]**2+a[1]**2-radius**2
            if aa < 1e-20:
                return cc <= 0 and hi >= lo
            disc = bb*bb-4*aa*cc
            if disc < 0:
                return False
            t0, t1 = (-bb-math.sqrt(disc))/(2*aa), (-bb+math.sqrt(disc))/(2*aa)
            lo, hi = max(lo, t0), min(hi, t1)
        return hi >= lo

    def mesh(self, cylinder_segments=32) -> dict:
        """Portable world vertices/faces for a renderer; collision remains analytic."""
        if self.kind=='cylinder':
            if cylinder_segments<8:raise ValueError('at least eight cylinder segments')
            n=cylinder_segments;r=self.size[0];h=self.size[2]/2
            local=[(r*math.cos(i*2*math.pi/n),r*math.sin(i*2*math.pi/n),z)
                   for z in (-h,h) for i in range(n)]
        else:
            if self.kind=='box':
                y,z=self.size[1]/2,self.size[2]/2
                section=((-y,-z),(y,-z),(y,z),(-y,z))
            else:section=self.section_yz
            n=len(section);local=[(x,y,z) for x in (-self.size[0]/2,self.size[0]/2) for y,z in section]
        faces=[list(reversed(range(n))),list(range(n,2*n))]
        faces.extend([i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n))
        return dict(vertices_world_m=[list(self.frame.world(p)) for p in local],faces=faces)


@dataclass(frozen=True)
class Surface:
    surface_id: str
    component_id: str
    kind: str
    frame: Frame
    width: float
    height: float
    categories: tuple[str, ...]
    radius: float = 0.
    task_kind: str = 'instances'
    reference_surface: str | None = None

    def __post_init__(self):
        finite((self.width, self.height), positive=True)
        if self.kind not in {'plane', 'cylinder'} or self.task_kind not in {'instances', 'known_asset'}:
            raise ValueError('invalid surface kind')
        if not self.categories or not self.surface_id or not self.component_id:
            raise ValueError('surface identity and categories required')
        if self.kind == 'cylinder' and (self.radius <= 0 or not math.isclose(self.width, 2*math.pi*self.radius)):
            raise ValueError('cylinder width must be circumference in metres')

    def point(self, u: float, v: float) -> Vec3:
        if self.kind == 'plane':
            return self.frame.world((u, v, 0.))
        angle = u / self.radius
        return self.frame.world((self.radius*math.cos(angle), self.radius*math.sin(angle), v))

    def normal(self, u: float, v: float) -> Vec3:
        if self.kind == 'plane':
            return self.frame.axes[2]
        angle = u/self.radius
        return add(mul(self.frame.axes[0], math.cos(angle)), mul(self.frame.axes[1], math.sin(angle)))

    def uv(self, world: Vec3) -> tuple[float, float]:
        p = self.frame.local(world)
        if self.kind == 'plane':
            return p[0], p[1]
        return (math.atan2(p[1], p[0]) % (2*math.pi))*self.radius, p[2]

    def distance_uv(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        du = abs(a[0]-b[0])
        if self.kind == 'cylinder':
            du %= self.width
            du = min(du, self.width-du)
        return math.hypot(du, a[1]-b[1])


@dataclass(frozen=True)
class BridgeConfig:
    spans_m: tuple[float, ...] = (20., 20., 20., 20.)
    width_m: float = 10.
    deck_top_m: float = 8.
    girder_depth_m: float = 1.4
    overhang_m: float = .6
    bearing_height_m: float = .25
    pedestal_height_m: float = .2
    cap_height_m: float = 1.2
    column_bottom_m: float = .2
    column_radius_m: float = .6
    column_y_m: float = 2.5
    cap_width_m: float = 7.
    cap_length_m: float = 2.
    pavement_m: float = .08
    railing_height_m: float = 1.1

    def __post_init__(self):
        if len(self.spans_m) != 4:
            raise ValueError('this prototype requires four spans')
        finite((*self.spans_m, *(v for k, v in asdict(self).items() if k != 'spans_m')), positive=True)
        if self.column_top <= self.column_bottom_m or self.width_m < 8.:
            raise ValueError('incompatible elevation chain or bridge width')
        if 2*(self.column_y_m+self.column_radius_m) > self.cap_width_m:
            raise ValueError('columns must lie under cap')

    @property
    def girder_bottom(self):
        return self.deck_top_m-self.girder_depth_m

    @property
    def cap_top(self):
        return self.girder_bottom-self.bearing_height_m-self.pedestal_height_m

    @property
    def column_top(self):
        return self.cap_top-self.cap_height_m

    @property
    def axes_x(self):
        return tuple(sum(self.spans_m[:i]) for i in range(5))


@dataclass(frozen=True)
class BridgeGeometry:
    config: BridgeConfig
    solids: tuple[Solid, ...]
    surfaces: tuple[Surface, ...]
    components: tuple[dict, ...]

    @cached_property
    def _surface_index(self):
        return {s.surface_id:s for s in self.surfaces}

    def surface(self, sid: str) -> Surface:
        try:
            return self._surface_index[sid]
        except KeyError:
            raise StopIteration from None

    @cached_property
    def _collision_index(self):
        # Conservative world AABBs around the same local bounds used by the
        # exact intersection routine. Rotated margins expand along local axes.
        # No render mesh approximation enters visibility or navigation.
        rows=[]
        for solid in self.solids:
            half=(solid.size[0],solid.size[1],solid.size[2]/2) if solid.kind=='cylinder' else tuple(v/2 for v in solid.size)
            extent=tuple(sum(abs(solid.frame.axes[j][i])*half[j] for j in range(3)) for i in range(3))
            expansion=tuple(sum(abs(solid.frame.axes[j][i]) for j in range(3)) for i in range(3))
            lower=tuple(solid.frame.origin[i]-extent[i] for i in range(3))
            upper=tuple(solid.frame.origin[i]+extent[i] for i in range(3))
            rows.append((solid,lower,upper,expansion))
        return tuple(rows)

    def blocked(self, a: Vec3, b: Vec3, *, margin=0., navigation=False) -> bool:
        finite((*a,*b,margin))
        if margin<0:raise ValueError('negative navigation envelope')
        low=tuple(min(x,y) for x,y in zip(a,b));high=tuple(max(x,y) for x,y in zip(a,b))
        for solid,lower,upper,expansion in self._collision_index:
            if any(high[i]<lower[i]-margin*expansion[i]-1e-9 or
                   low[i]>upper[i]+margin*expansion[i]+1e-9 for i in range(3)):
                continue
            if solid.intersects(a,b,margin=margin,open_ends=not navigation):
                return True
        return False


def build_bridge(cfg: BridgeConfig | None = None) -> BridgeGeometry:
    cfg = cfg or BridgeConfig()
    if getattr(cfg,'prototype',None)=='four_box_reference_v1':
        from forensics.sim.bridge_reference import build_drawing_bridge
        return build_drawing_bridge(cfg)
    solids, surfaces, components = [], [], []

    def box(cid, center, size, suffix='', axes=IDENTITY):
        solids.append(Solid(cid+suffix, cid, 'box', Frame(center, axes), size))

    def component(cid, kind, parent=None):
        components.append(dict(component_id=cid, kind=kind, parent_id=parent))

    length, center = sum(cfg.spans_m)+2*cfg.overhang_m, sum(cfg.spans_m)/2
    component('U01', 'continuous_single_cell_box')
    box('U01', (center, 0., cfg.deck_top_m-.125), (length, cfg.width_m, .25), ':top')
    box('U01', (center, 0., cfg.girder_bottom+.11), (length, 4.5, .22), ':bottom')
    # Sloping webs: finite oriented plates joining the bottom and top slabs.
    z0, z1 = cfg.girder_bottom+.11, cfg.deck_top_m-.125
    for sign in (-1, 1):
        y0, y1 = sign*2.075, sign*2.825
        dz, dy = z1-z0, y1-y0
        axis_z = unit((0., dy, dz))
        axis_y = (0., axis_z[2], -axis_z[1])
        box('U01', (center, (y0+y1)/2, (z0+z1)/2), (length, .35, math.hypot(dy,dz)),
            f':web{sign}', ((1.,0.,0.), axis_y, axis_z))
    component('DECK', 'asphalt_pavement', 'U01')
    box('DECK', (center, 0., cfg.deck_top_m+cfg.pavement_m/2), (length, cfg.width_m, cfg.pavement_m))
    surfaces.append(Surface('DECK:top', 'DECK', 'plane', Frame((-cfg.overhang_m,-cfg.width_m/2,cfg.deck_top_m+cfg.pavement_m)), length,cfg.width_m,('pavement_crack',)))
    surfaces.append(Surface('U01:soffit', 'U01', 'plane', Frame((-cfg.overhang_m,2.25,cfg.girder_bottom), ((1.,0.,0.),(0.,-1.,0.),(0.,0.,-1.))),length,4.5,('crack','spall')))
    for sign, side in ((-1,'L'),(1,'R')):
        cid=f'RAIL_{side}'
        component(cid,'railing','U01')
        y=sign*(cfg.width_m/2-.15)
        box(cid,(center,y,cfg.deck_top_m+cfg.pavement_m+cfg.railing_height_m/2),(length,.3,cfg.railing_height_m))
        # Inward-facing local frame. L uses -x so both frames are right handed.
        x0 = -cfg.overhang_m if sign == 1 else sum(cfg.spans_m)+cfg.overhang_m
        surfaces.append(Surface(cid+':inner',cid,'plane',Frame((x0,sign*(cfg.width_m/2-.3),cfg.deck_top_m+cfg.pavement_m),
            ((float(sign),0.,0.),(0.,0.,1.),(0.,float(-sign),0.))),length,cfg.railing_height_m,('crack','spall','rust')))
    for i,x in enumerate(cfg.axes_x):
        support=f'P{i}' if i in (1,2,3) else f'A{i}'
        component(support,'pier' if i in (1,2,3) else 'abutment')
        cap=support+'_CAP'
        component(cap,'cap',support)
        box(cap,(x,0.,(cfg.cap_top+cfg.column_top)/2),(cfg.cap_length_m,cfg.cap_width_m,cfg.cap_height_m))
        if i in (1,2,3):
            for j,sign in enumerate((-1,1),1):
                cid=f'{support}_C{j}'
                component(cid,'column',support)
                h=cfg.column_top-cfg.column_bottom_m
                solids.append(Solid(cid,cid,'cylinder',Frame((x,sign*cfg.column_y_m,(cfg.column_top+cfg.column_bottom_m)/2)),(cfg.column_radius_m,cfg.column_radius_m,h)))
                surfaces.append(Surface(cid+':shell',cid,'cylinder',Frame((x,sign*cfg.column_y_m,cfg.column_bottom_m)),2*math.pi*cfg.column_radius_m,h,('crack','spall','rust'),cfg.column_radius_m))
        else:
            box(support,(x,0.,cfg.column_top/2),(1.5,cfg.cap_width_m,cfg.column_top))
        for sign,side in ((-1,'L'),(1,'R')):
            cid=f'{support}_B_{side}'; ped=cid+'_PED'
            component(ped,'pedestal',support); component(cid,'generic_bearing',support)
            y=sign*cfg.column_y_m
            box(ped,(x,y,cfg.cap_top+cfg.pedestal_height_m/2),(.9,.9,cfg.pedestal_height_m))
            box(cid,(x,y,cfg.girder_bottom-cfg.bearing_height_m/2),(.65,.65,cfg.bearing_height_m))
            axes=((0.,-1.,0.),(0.,0.,1.),(-1.,0.,0.))
            ref=ped+':front'
            surfaces.append(Surface(ref,ped,'plane',Frame((x-.45,y+.45,cfg.cap_top),axes),.9,cfg.pedestal_height_m,('reference',),task_kind='known_asset'))
            surfaces.append(Surface(cid+':front',cid,'plane',Frame((x-.325,y+.325,cfg.girder_bottom-cfg.bearing_height_m),axes),.65,cfg.bearing_height_m,('bearing_anomaly',),task_kind='known_asset',reference_surface=ref))
    component('GROUND','ground')
    box('GROUND',(center,0.,-.15),(length+20.,30.,.3))
    for i,x in ((0,-3.),(4,sum(cfg.spans_m)+3.)):
        component(f'APPROACH_{i}','disconnected_level_approach')
        box(f'APPROACH_{i}',(x,0.,cfg.deck_top_m-.2),(4.,cfg.width_m,.4))
    return BridgeGeometry(cfg,tuple(solids),tuple(surfaces),tuple(components))
