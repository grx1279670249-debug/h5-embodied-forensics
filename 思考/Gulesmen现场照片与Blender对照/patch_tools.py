from scene_tools import *

def add_patch(name,boundary,depth,material,project,rng,step=10,grain=.003,edge_jitter=0.,thickness=.04):
    """Triangulated broken concrete surface from a traced boundary and a hypothesized depth field."""
    from mathutils.geometry import delaunay_2d_cdt
    from mathutils import Vector
    def inside(x,y,poly):
        c=False
        a,b=poly[-1]
        for px,py in poly:
            if (b>y)!=(py>y) and x < a+(px-a)*(y-b)/(py-b): c=not c
            a,b=px,py
        return c
    ring=[]
    for j,(x,y) in enumerate(boundary):
        bx,by=boundary[(j+1)%len(boundary)]
        dx,dy=bx-x,by-y
        ln=math.hypot(dx,dy)
        n=max(1,math.ceil(ln/step))
        for k in range(n):
            jitter=edge_jitter*rng.uniform(-1,1) if k else 0.
            ring.append((x+dx*k/n-dy*jitter/max(ln,.001),y+dy*k/n+dx*jitter/max(ln,.001)))
    pts=ring[:]
    lo_x,hi_x=min(x for x,y in ring),max(x for x,y in ring)
    lo_y,hi_y=min(y for x,y in ring),max(y for x,y in ring)
    for j in range(math.floor(lo_y/step),math.ceil(hi_y/step)):
        for k in range(math.floor(lo_x/step),math.ceil(hi_x/step)):
            x=(k+.5+rng.uniform(-.35,.35))*step
            y=(j+.5+rng.uniform(-.35,.35))*step
            if inside(x,y,ring):pts.append((x,y))
    edges=[(j,(j+1)%len(ring)) for j in range(len(ring))]
    ov,oe,tri,_,_,_=delaunay_2d_cdt([Vector(p) for p in pts],edges,[],0,.0001)
    dep=lambda x,y:depth(x,y) if callable(depth) else depth
    verts=[]
    for x,y in ov:
        shift=grain*(.60*math.sin(x*.089+y*.043)+.38*math.cos(x*.047-y*.081)+rng.uniform(-.56,.56))
        verts.append(project(x,y,dep(x,y)+shift))
    faces=[]
    for f in tri:
        cx=sum(ov[k].x for k in f)/len(f)
        cy=sum(ov[k].y for k in f)/len(f)
        if inside(cx,cy,ring):faces.append(tuple(reversed(f)))
    if thickness:
        offset=len(verts)
        for x,y in ring:verts.extend([project(x,y,dep(x,y)),project(x,y,dep(x,y)+thickness)])
        for i in range(len(ring)):
            a,b=offset+i*2, offset+((i+1)%len(ring))*2
            faces.append((a,b,b+1,a+1))
    return object_mesh(name,verts,faces,material)
