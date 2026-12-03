"""Peripheral geometry traced from published Figure 3.4. Depths are illustrative."""
import math

from scene_tools import object_mesh, round_bar
from patch_tools import add_patch


def extruded_face(name, outline, mat, prj, thickness):
    front = [prj(x, v, y) for x,v,y in outline]
    back = [prj(x,v,y+thickness) for x,v,y in outline]
    n = len(front)
    faces = [tuple(reversed(range(n))), tuple(range(n,2*n))]
    faces += [(i, (i+1)%n, n+(i+1)%n, n+i) for i in range(n)]
    return object_mesh(name, front+back, faces, mat)


def moulding(prj, material, return_material):
    # Level, left end, right end and assumed front depth of the stepped profile.
    profile = [
        (-80,85,425,.060), (0,84,425,.053), (13,83,426,.050),
        (23,79,431,.043), (31,72,435,.031), (35,58,440,.015),
        (40,54,444,.005), (45,52,447,-.005), (47,48,450,-.015),
        (49,48,451,-.025), (52,47,452,-.030), (53,49,450,-.024),
        (55,44,454,-.034), (58,42,457,-.045), (63,41,458,-.056),
        (74,41,459,-.065), (84,43,458,-.067), (90,45,455,-.063),
        (93,48,453,-.055), (96,49,451,-.044), (98,50,451,-.020),
        (101,53,448,.007), (103,54,446,.044)
    ]
    verts,faces=[],[]
    for v,left,right,depth in profile:
        # Shallow end returns give the extrusion thickness when seen from the side.
        verts.extend([prj(left,v+1,depth),prj(right,v-4,depth),
                      prj(right-9,v-5,.118),prj(left+10,v+2,.118)])
    for i in range(len(profile)-1):
        n=4*i
        for a in range(4):
            b=(a+1)%4
            faces.append((n+a,n+b,n+b+4,n+a+4))
    faces.extend([(3,2,1,0),tuple(range(len(verts)-4,len(verts)))])
    ob=object_mesh('Stepped plaster cornice with end returns',verts,faces,material)
    ob.data.materials.append(return_material)
    for i,poly in enumerate(ob.data.polygons):
        if i<4*(len(profile)-1) and i%4==0:
            poly.use_smooth=True
            if i//4 in (12,19,20): poly.material_index=1


def sheet_point(s, t):
    phase = 2*math.pi*s/50.4+.58
    corr = math.cos(phase)
    x = 342-65*t+s*(1+.36*t)
    v = 218+235*t+.032*s+(5.1+6.1*t)*corr+.7*math.sin(.04*s+2.4*t)
    depth = .009-.160*t+.0092*corr
    return x, v, depth


def corrugated_sheet(prj, material):
    # Flutes converge upwards on an inclined plane. Return a closed, thin section.
    nx,ny=110,12
    front,back=[],[]
    for j in range(ny+1):
        t=j/ny
        for i in range(nx+1):
            s=230*i/nx
            x,v,depth=sheet_point(s,t)
            front.append(prj(x,v,depth))
            back.append(prj(x,v+2.1,depth+.0025))
    faces=[]
    stride=nx+1
    count=len(front)
    for j in range(ny):
        for i in range(nx):
            a=j*stride+i
            f=(a,a+stride,a+stride+1,a+1)
            faces.extend([f,tuple(count+k for k in reversed(f))])
    edge=[*range(nx+1), *(j*stride+nx for j in range(1,ny+1)),
          *(ny*stride+i for i in range(nx-1,-1,-1)),*(j*stride for j in range(ny-1,0,-1))]
    for i,a in enumerate(edge):
        b=edge[(i+1)%len(edge)]
        faces.append((a,b,b+count,a+count))
    ob=object_mesh('Sloping corrugated grey panel',front+back,faces,material)
    for i,p in enumerate(ob.data.polygons):
        if i<2*nx*ny: p.use_smooth=True


def sheet_grit(prj,mats,rng):
    # Mortar dust collects along two channels; retain room for the board edges to show.
    vs, fs, mi = [], [], []
    def rock(s,t,rx,rz,h,m):
        n=rng.randrange(5,8)
        start=len(vs)
        angles=[2*math.pi*(i+rng.uniform(-.15,.15))/n for i in range(n)]
        offsets=[rng.uniform(.76,1.22) for _ in range(n)]
        cx,ct=rng.uniform(-.20,.20)*rx,rng.uniform(-.18,.18)*rz/235
        for layer in (0,1):
            for angle,amount in zip(angles,offsets):
                fac=amount*(.68 if layer else 1.0)
                x,v,y=sheet_point(s+cx*layer+rx*fac*math.cos(angle),
                                  t+ct*layer+rz*fac*math.sin(angle)/235)
                height = h*rng.uniform(.50,.88) if layer else .00045
                vs.append(prj(x,v,y-height))
        x,v,y=sheet_point(s+cx,t+ct)
        vs.append(prj(x,v,y-h))
        for i in range(n):
            j=(i+1)%n
            fs.append((start+i,start+j,start+n+j,start+n+i))
            fs.append((start+n+i,start+n+j,start+2*n))
            mi.extend((m,m))
    for channel,center in enumerate((68,134)):
        for k in range(1850):
            t=rng.uniform(.10,.94)
            spread=(1.2+2.9*(1-t))*(1.4 if channel==0 else .95)
            s=center+4.4*math.sin(t*5+channel)+rng.gauss(0,spread)
            d=rng.uniform(.16,.92)
            rock(s,t,d,d*rng.uniform(.5,1.0),rng.uniform(.0005,.0015),
                 rng.choices((0,1,2),(7,6,1))[0])
        for lo,hi,count,scale in ((.11,.28,38,.86),(.29,.51,73,1),(.51,.66,27,1),(.68,.92,20,.75)):
            if channel==1: count=int(count*.76)
            for _ in range(count):
                t=rng.uniform(lo,hi)
                s=center+4.4*math.sin(t*5+channel)+rng.gauss(0,3.3)
                d=rng.uniform(.52,2.6)*scale
                rock(s,t,d,d*rng.uniform(.45,1.6),rng.uniform(.0012,.004),
                     rng.choices((0,1,2),(6,5,1))[0])
    for s,t,rx,rz,h in [(88,.15,4.2,2.7,.006),(86,.20,6.4,3.5,.010),(79,.24,4.5,2.7,.008),
                         (65,.36,11,4,.012),(72,.33,5.5,2.6,.007),(71,.54,5.3,4,.011),
                         (71,.59,7.4,5.5,.014),(70,.63,4,3,.008),(134,.35,4.5,3,.007),
                         (133,.43,5.5,3,.009),(134,.46,5.4,2.7,.008),(136,.14,3.5,2,.005),
                         (66,.86,4.1,2.6,.006)]:
        rock(s,t,rx,rz,h,0)
    obj=object_mesh('Paired deposits of angular debris in panel channels',vs,fs,mats['rubble'])
    obj.data.materials.append(mats['concrete'])
    obj.data.materials.append(mats.get('shade',mats['concrete']))
    for p,index in zip(obj.data.polygons,mi): p.material_index=index


def add_surround(prj, mats, rng):
    # Back wall with a broad, recessed vertical moulding; leave the opening clear.
    xs=[(340,.125),(347,.118),(352,.109),(359,.102),(363,.117),(369,.138),
        (374,.144),(404,.143),(420,.137),(433,.125),(438,.105),
        (444,.102),(451,.113),(458,.120),(464,.104),(468,.098),(570,.108)]
    verts=[]
    for x,y in xs:
        verts.extend([prj(x+5,-90,y),prj(x-4,289,y)])
    faces=[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(xs)-1)]
    wall=object_mesh('Recessed pale plaster wall to right',verts,faces,mats.get('wallgrey',mats['plaster']))
    for poly in wall.data.polygons: poly.use_smooth=True
    # Subtle hairline on the wall, below the plaster moulding.
    trace=[(351,174,.106),(374,171,.141),(404,169,.142),(433,166,.125),
           (450,163,.111),(475,160,.103),(502,154,.103)]
    round_bar('Right wall hairline', [prj(x,v,y-.002) for x,v,y in trace], .00042,
              mats['concrete'], ribbed=False)
    moulding(prj,mats['plaster'],mats.get('wallgrey',mats['concrete']))
    corrugated_sheet(prj,mats['sheet'])
    # Avoid changing the random stream for the original broken concrete outlines.
    import random
    sheet_grit(prj,mats,random.Random(25379))
    add_patch('Upper left broken concrete return',
              [(-25,-32),(84,-32),(83,12),(80,23),(72,36),(56,40),
               (55,48),(40,55),(38,75),(42,94),(43,108),(18,114),(-25,109)],
              .010,mats['concrete'],prj,rng,step=7,grain=.0034,edge_jitter=1.5,thickness=.065)
    add_patch('Lower left remnant front face',
              [(-23,310),(1,311),(26,321),(46,337),(80,341),(92,349),(122,377),
               (118,397),(112,415),(109,431),(102,451),(102,501),(-24,501)],
              lambda x,v:-.06-(v-312)*.00019+x*.00008,mats['concrete'],prj,rng,
              step=9,grain=.0023,edge_jitter=1.4,thickness=.095)
    add_patch('Lower left remnant broken top',
              [(-12,302),(7,306),(27,316),(44,321),(58,326),(75,331),
               (90,335),(110,348),(128,360),(118,373),(95,360),(81,353),
               (65,350),(47,344),(22,337),(-12,332)],
              lambda x,v:-.072+x*.00016+(331-v)*.00125,mats['rubble'],prj,rng,
              step=8,grain=.0035,edge_jitter=1.6,thickness=.015)
    wire=[(25,-140,-.091),(29,-28,-.083),(31,1,-.081),(34,26,-.079),(38,53,-.078),
          (37,99,-.081),(36,146,-.083),(34,177,-.084),(31,218,-.087),
          (27,259,-.090),(21,300,-.094),(17,344,-.096),(13,389,-.098),
          (12,433,-.100),(13,484,-.103),(14,500,-.105),(12,605,-.109)]
    round_bar('Hanging yellow utility cord', [prj(x,v,y) for x,v,y in wire], .0037,
              mats['yellow'], ribbed=False)
