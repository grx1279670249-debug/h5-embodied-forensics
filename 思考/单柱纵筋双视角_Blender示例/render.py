"""Build and render two local column specimens with Blender 4.5+ (Cycles CPU).
Run: blender -b -P render.py -- --output <folder>
Use --preview to render only the two distinct poses at reduced resolution.
"""
import argparse
import math
from pathlib import Path
import random
import sys

import bpy
from mathutils import Vector

opts = argparse.ArgumentParser()
opts.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
opts.add_argument('--preview', action='store_true')
args = opts.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
out = args.output.resolve()
images = out / 'images'
images.mkdir(parents=True, exist_ok=True)
TAU = 2 * math.pi


def mesh_object(name, vertices, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def textured(name, colors, scale, bump_scale, relief, metal=0, rough=.83):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*colors[1], 1)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    shader = nodes.get('Principled BSDF')
    shader.inputs['Metallic'].default_value = metal
    shader.inputs['Roughness'].default_value = rough
    position = nodes.new('ShaderNodeNewGeometry').outputs['Position']
    coarse = nodes.new('ShaderNodeTexNoise')
    coarse.inputs['Scale'].default_value = scale
    coarse.inputs['Detail'].default_value = 4
    fine = nodes.new('ShaderNodeTexNoise')
    fine.inputs['Scale'].default_value = bump_scale
    fine.inputs['Detail'].default_value = 2.5
    link(position, coarse.inputs['Vector'])
    link(position, fine.inputs['Vector'])
    mixed = nodes.new('ShaderNodeMixRGB')
    mixed.inputs[0].default_value = .36
    link(coarse.outputs['Fac'], mixed.inputs[1])
    link(fine.outputs['Fac'], mixed.inputs[2])
    ramp = nodes.new('ShaderNodeValToRGB')
    stops = ramp.color_ramp.elements
    stops[0].position, stops[0].color = .30, (*colors[0], 1)
    stops[1].position, stops[1].color = .70, (*colors[2], 1)
    stops.new(.50).color = (*colors[1], 1)
    link(mixed.outputs[0], ramp.inputs[0])
    link(ramp.outputs[0], shader.inputs['Base Color'])
    bump = nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .65
    bump.inputs['Distance'].default_value = relief
    link(fine.outputs['Fac'], bump.inputs['Height'])
    link(bump.outputs['Normal'], shader.inputs['Normal'])
    return material


def cavity_radius(x, z):
    angle = math.atan2(z / .186, x / .196)
    extent = (1 + .063 * math.sin(3 * angle + .7) + .043 * math.cos(7 * angle)
              + .029 * math.sin(13 * angle + .8) + .017 * math.cos(21 * angle))
    return math.hypot(x / .196, z / .186) / extent


def facade_y(x, z):
    r = cavity_radius(x, z)
    u = max(0., min(1., (1.04 - r) / .23))
    u = u * u * (3 - 2 * u)
    bedding = .006 * math.sin(111*x + 50*z) + .0038 * math.cos(89*z - 10*x)
    return -.044 + x*x / 1.22 + u * (.117 + bedding)


def cubature(materials):
    rng = random.Random(56381)
    verts, faces, indices = [], [], []
    nx, nz = 149, 92
    for j in range(nz):
        for i in range(nx):
            x = -.50 + 1.0*(i + rng.uniform(-.27,.27)) / (nx-1)
            z = -.31 + .62*(j + rng.uniform(-.27,.27)) / (nz-1)
            r = cavity_radius(x,z)
            rough = .00032 if r > 1.04 else .0028
            verts.append((x, facade_y(x,z) + rng.uniform(-rough,rough), z))
    for j in range(nz-1):
        for i in range(nx-1):
            a = j*nx+i
            cell = [(a,a+1,a+nx+1),(a,a+nx+1,a+nx)]
            if rng.random() < .5:
                cell = [(a,a+1,a+nx),(a+1,a+nx+1,a+nx)]
            for f in cell:
                x = sum(verts[k][0] for k in f)/3
                z = sum(verts[k][2] for k in f)/3
                r = cavity_radius(x,z)
                faces.append(f)
                indices.append(0 if r>1.012+rng.uniform(-.014,.014) else 1)
    wall = mesh_object('Pier surface and fractured cover',verts,faces,materials[0])
    wall.data.materials.append(materials[1])
    for poly,idx in zip(wall.data.polygons,indices):
        poly.material_index = idx
        poly.use_smooth = not idx
    # Small coarse aggregate exposures on the fractured surface.
    v, f, assign = [], [], []
    for _ in range(1650):
        x,z = rng.uniform(-.23,.23),rng.uniform(-.22,.22)
        if cavity_radius(x,z) > .93: continue
        y = facade_y(x,z) - .001
        rx = rng.uniform(.0015,.0065)
        rz = rx * rng.uniform(.55,1.4)
        n = rng.randint(5,8)
        base = len(v)
        v.append((x,y-rx*.48,z))
        for k in range(n):
            ang = TAU*(k+rng.uniform(-.18,.18))/n
            px,pz = x+rx*math.cos(ang),z+rz*math.sin(ang)
            v.append((px,facade_y(px,pz)+.0004,pz))
        mat_id = rng.choice([0,0,0,1,2])
        for k in range(n):
            f.append((base,base+1+k,base+1+(k+1)%n))
            assign.append(mat_id)
    obj = mesh_object('Fractured aggregate grains',v,f,materials[2])
    for m in materials[3:5]: obj.data.materials.append(m)
    for p,idx in zip(obj.data.polygons,assign): p.material_index = idx


def smooth_samples(points, spacing):
    dense = [Vector(p) for p in points]
    cumul = [0.]
    for a,b in zip(dense,dense[1:]): cumul.append(cumul[-1]+(b-a).length)
    count = max(3, math.ceil(cumul[-1] / spacing))
    k, result = 0, []
    for i in range(count+1):
        s = cumul[-1]*i/count
        while k < len(dense)-2 and cumul[k+1] < s: k += 1
        result.append((s,dense[k].lerp(dense[k+1], (s-cumul[k])/(cumul[k+1]-cumul[k]))))
    return result


def steel_bar(name, points, radius, iron, ribbed=True, paint=None):
    samples = smooth_samples(points, .00090 if ribbed else .0016)
    verts, faces, stripe = [], [], []
    n = 32
    last_t = None
    for i,(s,p) in enumerate(samples):
        t = (samples[min(i+1,len(samples)-1)][1]-samples[max(0,i-1)][1]).normalized()
        if last_t is None:
            normal = t.cross(Vector((0,1,0))).normalized()
        else:
            normal = last_t.rotation_difference(t) @ normal
        lateral = t.cross(normal).normalized()
        for k in range(n):
            th = TAU*k/n
            rib = 0.
            if ribbed:
                phase = (s/(radius*1.44) + .24*math.cos(th)) % 1.
                rib = .13 * max(0.,1-abs(phase-.5)/.18) + .038*abs(math.cos(th))**24
            v = p + radius*(1+rib)*(math.cos(th)*normal + math.sin(th)*lateral)
            verts.append(v)
            if i:
                a = (i-1)*n+k
                b = (i-1)*n+(k+1)%n
                faces.append((a,b,b+n,a+n))
                stripe.append(bool(paint and (abs(p.z-.113)<.0034 or abs(p.z+.113)<.0034)))
        last_t = t
    o = mesh_object(name,verts,faces,iron)
    if paint: o.data.materials.append(paint)
    for poly,mark in zip(o.data.polygons,stripe):
        poly.use_smooth = True
        poly.material_index = int(mark)
    return o


def path(func, lo, hi, count=180):
    return [func(lo+(hi-lo)*i/(count-1)) for i in range(count)]


def lobe(z, half_height):
    return .5 + .5*math.cos(math.pi*z/half_height) if abs(z)<half_height else 0.


def camera_and_lights(scene):
    def aim(obj, at):
        obj.rotation_euler = (Vector(at)-obj.location).to_track_quat('-Z','Y').to_euler()
    def area(name,loc,energy,size,color):
        dat = bpy.data.lights.new(name,'AREA')
        dat.energy,dat.shape,dat.size,dat.color = energy,'DISK',size,color
        obj = bpy.data.objects.new(name,dat)
        scene.collection.objects.link(obj)
        obj.location = loc
        aim(obj,(0,0,0))
    area('Fixed large field light',(-.42,-.55,.62),28,.42,(1,.90,.79))
    area('Fixed soft fill',(.45,-.40,.22),8,.52,(.77,.87,1))
    scene.world = bpy.data.worlds.new('Diffuse daylight')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.77,.82,.90,1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .21
    datum = bpy.data.cameras.new('75 mm inspection camera')
    camera = bpy.data.objects.new('Inspection camera',datum)
    scene.collection.objects.link(camera)
    scene.camera = camera
    datum.lens = 75
    datum.sensor_width = 36
    datum.clip_start = .02
    return camera, aim


def set_pose(camera,aim,angle):
    theta = math.radians(angle)
    camera.location = (1.02*math.sin(theta),-1.02*math.cos(theta),.008)
    aim(camera,(0,0,.008))


def build(case):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 5 if args.preview else 24
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 4
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 12
    scene.render.resolution_x,scene.render.resolution_y = 960,808
    scene.render.resolution_percentage = 50 if args.preview else 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.use_file_extension = True
    scene.view_settings.view_transform = 'AgX'

    surface = textured('Weathered cast concrete',[(.16,.15,.13),(.29,.27,.235),(.43,.41,.37)],38,760,.0014)
    fracture = textured('Broken mortar',[(.081,.074,.064),(.192,.178,.152),(.33,.31,.27)],51,540,.0025)
    pebble = textured('Grey aggregate',[(.09,.088,.078),(.17,.164,.145),(.26,.25,.235)],91,680,.0009)
    chalk = textured('Light aggregate',[(.16,.15,.127),(.27,.255,.218),(.35,.34,.31)],80,640,.001)
    dark = textured('Dark aggregate',[(.049,.047,.042),(.09,.088,.078),(.131,.12,.109)],69,720,.001)
    iron = textured('Oxidized deformed steel',[(.026,.020,.016),(.113,.063,.032),(.235,.107,.038)],124,1350,.0006,.42,.57)
    tie = textured('Corroded secondary steel',[(.027,.020,.016),(.093,.051,.028),(.17,.092,.049)],131,1350,.0006,.35,.61)
    mark = textured('Turquoise field marks',[(.033,.22,.19),(.072,.40,.33),(.144,.53,.44)],240,1150,.0003,.05,.63)
    cubature([surface,fracture,pebble,chalk,dark])

    def target(z):
        b = lobe(z, .104) if case=='a' else 0.
        return (.005*b, -.074*b, z)
    steel_bar('Target longitudinal bar',path(target,-.255,.255),.007,iron,paint=mark)
    for x in [-.111,.109]:
        steel_bar('Adjacent longitudinal bar',[(x,.012,-.25),(x,.012,.25)],.0072,iron)
    for z in [-.142,.147]:
        steel_bar('Transverse tie',path(lambda x:(x,-.012+.34*x*x+.0011*math.sin(24*x)+.02*(x/.24)**8,z+.013*x),-.25,.25),.0046,tie)
    # A bent secondary steel leg at another depth. Its ends return out of view.
    # It is present with identical geometry in both scenes.
    def secondary(z):
        d = lobe(z,.082)
        end = max(0.,(abs(z)-.066)/.033)
        return (.001+.010*d + .023*end**1.7, -.117 + .184*end**1.2, z)
    steel_bar('Bent secondary steel in projection',path(secondary,-.104,.104),.00465,tie,False)
    camera,aim = camera_and_lights(scene)
    shots = [('front',0,331),('repeat',0,1487),('side',30,1487)]
    scene.frame_start,scene.frame_end = 1,3
    for frame,(shot,angle,seed) in enumerate(shots,1):
        set_pose(camera,aim,angle)
        camera.keyframe_insert(data_path='location',frame=frame)
        camera.keyframe_insert(data_path='rotation_euler',frame=frame)
        scene.cycles.seed = seed
        scene.cycles.keyframe_insert(data_path='seed',frame=frame)
        scene.timeline_markers.new(shot,frame=frame)
    scene.frame_set(1)
    if not args.preview:
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type=='VIEW_3D':
                    area.spaces.active.region_3d.view_perspective = 'CAMERA'
        scene.render.filepath = '//images/replay_case_'+case+'_'
        bpy.ops.wm.save_as_mainfile(filepath=str(out / ('scene_'+case+'.blend')),compress=True)
    for frame,(shot,_angle,_seed) in enumerate(shots,1):
        if args.preview and shot=='repeat': continue
        scene.frame_set(frame)
        scene.render.filepath = str(images / f'case_{case}_{shot}.png')
        bpy.ops.render.render(write_still=True)

for key in ('a','b'):
    build(key)
