"""Small scene primitives for local reference-photo modeling; lengths are illustrative meters."""
import math, random
import bpy
from mathutils import Vector

def object_mesh(name,verts,faces,material):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    ob=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(ob)
    if material: ob.data.materials.append(material)
    return ob

def surface_material(name, colors, size, grain, relief, metal=0.0):
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*colors[1],1)
    m.use_nodes=True
    tree=m.node_tree
    shader=tree.nodes.get('Principled BSDF')
    shader.inputs['Metallic'].default_value=metal
    shader.inputs['Roughness'].default_value=.80 if metal<.1 else .67
    world=tree.nodes.new('ShaderNodeNewGeometry').outputs['Position']
    coarse=tree.nodes.new('ShaderNodeTexNoise')
    coarse.inputs['Scale'].default_value=size
    coarse.inputs['Detail'].default_value=4.5
    fine=tree.nodes.new('ShaderNodeTexNoise')
    fine.inputs['Scale'].default_value=grain
    fine.inputs['Detail'].default_value=2.5
    tree.links.new(world,coarse.inputs['Vector'])
    tree.links.new(world,fine.inputs['Vector'])
    mix=tree.nodes.new('ShaderNodeMixRGB')
    mix.inputs[0].default_value=.33
    tree.links.new(coarse.outputs['Fac'],mix.inputs[1])
    tree.links.new(fine.outputs['Fac'],mix.inputs[2])
    ramp=tree.nodes.new('ShaderNodeValToRGB')
    stops=ramp.color_ramp.elements
    stops[0].position,stops[0].color=.27,(*colors[0],1)
    stops[1].position,stops[1].color=.71,(*colors[2],1)
    stops.new(.50).color=(*colors[1],1)
    tree.links.new(mix.outputs[0],ramp.inputs[0])
    tree.links.new(ramp.outputs[0],shader.inputs['Base Color'])
    bump=tree.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=.62
    bump.inputs['Distance'].default_value=relief
    tree.links.new(fine.outputs['Fac'],bump.inputs['Height'])
    tree.links.new(bump.outputs['Normal'],shader.inputs['Normal'])
    return m

def space_path(nodes,smooth=True):
    anchors=[Vector(p) for p in nodes]
    dense=[anchors[0]]
    for i in range(len(anchors)-1):
        a,b=anchors[i:i+2]
        aa=anchors[max(0,i-1)]
        bb=anchors[min(len(anchors)-1,i+2)]
        seg=(a-b).length
        tangent_a=(b-aa).normalized()*min(seg, (a-aa).length or seg)
        tangent_b=(bb-a).normalized()*min(seg, (bb-b).length or seg)
        n=max(4,math.ceil(seg/.003))
        for j in range(1,n+1):
            t=j/n
            if smooth:
                p=(2*t**3-3*t*t+1)*a+(t**3-2*t*t+t)*tangent_a+(-2*t**3+3*t*t)*b+(t**3-t*t)*tangent_b
            else:
                p=a.lerp(b,t)
            dense.append(p)
    dist=[0.]
    for a,b in zip(dense,dense[1:]):dist.append(dist[-1]+(b-a).length)
    return dense,dist

def round_bar(name,anchor,radius,material,ribbed=True,smooth=True):
    dense,arc=space_path(anchor,smooth)
    steps=max(5,math.ceil(arc[-1]/max(.00065,radius*.20))) if ribbed else max(6,math.ceil(arc[-1]/max(.0015,radius*.65)))
    dirs,verts,faces=[],[],[]
    centers=[]
    k=0
    for j in range(steps+1):
        s=arc[-1]*j/steps
        while k<len(dense)-2 and arc[k+1]<s:k+=1
        frac=(s-arc[k])/max(1e-10,arc[k+1]-arc[k])
        centers.append(dense[k].lerp(dense[k+1],frac))
    sides=28 if ribbed else 16
    prev=None
    for i,p in enumerate(centers):
        tangent=(centers[min(steps,i+1)]-centers[max(0,i-1)]).normalized()
        if prev is None:
            ref=Vector((0,1,0)) if abs(tangent.y)<.86 else Vector((0,0,1))
            normal=tangent.cross(ref).normalized()
        else:
            normal=prev.rotation_difference(tangent)@normal
        bitan=tangent.cross(normal).normalized()
        for a in range(sides):
            phi=2*math.pi*a/sides
            protr=0.
            if ribbed:
                phase=(arc[-1]*(i/steps)/(radius*1.38)+.30*math.cos(phi))%1
                protr=.13*max(0.,1-abs(phase-.5)/.18)+.022*abs(math.cos(phi))**18
            verts.append(p+radius*(1+protr)*(math.cos(phi)*normal+math.sin(phi)*bitan))
            if i:
                old=(i-1)*sides+a
                nxt=(i-1)*sides+(a+1)%sides
                faces.append((old,nxt,nxt+sides,old+sides))
        prev=tangent
    faces.append(tuple(reversed(range(sides))))
    faces.append(tuple(steps*sides+j for j in range(sides)))
    obj=object_mesh(name,verts,faces,material)
    for f in obj.data.polygons: f.use_smooth=(len(f.vertices)==4)
    return obj

def area(name,where,look,watts,size,tint):
    dat=bpy.data.lights.new(name,'AREA')
    dat.energy=watts
    dat.shape='DISK'
    dat.size=size
    dat.color=tint
    ob=bpy.data.objects.new(name,dat)
    bpy.context.collection.objects.link(ob)
    ob.location=where
    ob.rotation_euler=(Vector(look)-ob.location).to_track_quat('-Z','Y').to_euler()
