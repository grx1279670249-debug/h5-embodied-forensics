"""Photo-guided geometric hypothesis for Fig. 3.4. Run on the render server in this directory.
No photograph is used as a render texture. Image coordinates are in the embedded 499 x 477 image.
The assumed intrinsics, all depth values and scale are not measured from the site.
"""
import os, sys, random, math, json
from pathlib import Path
import bpy
from mathutils import Vector
here=Path.cwd()
sys.path.insert(0,str(here))
from scene_tools import object_mesh,round_bar,surface_material,area
from patch_tools import add_patch
from photo_surround import add_surround

preview='--preview' in sys.argv
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
bpy.context.preferences.filepaths.save_version=0
rng=random.Random(8304)
W,H=499,477
DIST=1.15
LENS=50.
F=W*LENS/36.
def prj(u,v,depth):
    d=DIST+depth
    return Vector(((u-W*.5)*d/F, depth,(H*.5-v)*d/F))

def mat(name, palette, shade_size, grain, relief, metallic=0.):
    return surface_material(name,palette,shade_size,grain,relief,metallic)
mats={
    'plaster':mat('Worn pale moulding',[(.43,.42,.405),(.69,.67,.645),(.85,.835,.81)],23,1050,.0009),
    'concrete':mat('Old gray taupe concrete',[(.097,.087,.082),(.246,.222,.204),(.38,.36,.34)],21,580,.0021),
    'rubble':mat('Light grey fractured concrete',[(.18,.165,.152),(.37,.354,.331),(.59,.579,.55)],45,690,.0027),
    'chalk':mat('Pale dust on shattered core',[(.23,.22,.204),(.46,.451,.421),(.65,.642,.606)],55,745,.0026),
    'dark':mat('Deep rough cavity',[(.037,.032,.031),(.118,.093,.077),(.21,.182,.158)],34,560,.0029),
    'stone':mat('Stone and cement fragments',[(.15,.135,.124),(.29,.271,.248),(.46,.438,.412)],39,690,.0022),
    'dust':mat('Powdered cement',[(.25,.23,.208),(.48,.47,.439),(.65,.643,.606)],43,750,.0016),
    'steel':mat('Dust grey deformed bar',[(.057,.053,.050),(.18,.174,.158),(.345,.331,.290)],128,1230,.0007,.26),
    'rusty':mat('Oxidized darker steel',[(.045,.038,.034),(.11,.094,.083),(.235,.205,.173)],92,1290,.00065,.24),
    'shade':mat('Brown dusty joint',[(.030,.027,.025),(.074,.065,.059),(.16,.143,.119)],73,780,.0016),
    'yellow':mat('Ochre sleeved wire',[(.43,.258,.025),(.66,.484,.059),(.79,.626,.09)],97,880,.0003),
    'sheet':mat('Dusty undulating sheet',[(.236,.227,.209),(.382,.367,.342),(.53,.511,.486)],43,930,.0011)
}
# Calibrate broad region tones to the reference without transferring photograph pixels.
def retone(material, factor):
    ramp=next(n for n in material.node_tree.nodes if n.type=='VALTORGB').color_ramp
    for stop in ramp.elements:
        red,green,blue,alpha=stop.color
        stop.color=(red*factor[0],green*factor[1],blue*factor[2],alpha)
mats['wallgrey']=mats['plaster'].copy()
mats['wallgrey'].name='Exterior grey-painted wall'
mats['leftface']=mats['concrete'].copy()
mats['leftface'].name='Recessed, stained original concrete'
mats['corroded']=mats['rusty'].copy()
mats['corroded'].name='Shadowed left steel'
retone(mats['wallgrey'],(.45,.45,.49))
retone(mats['leftface'],(.43,.38,.37))
retone(mats['sheet'],(.45,.44,.48))
retone(mats['steel'],(.60,.62,.65))
retone(mats['rusty'],(.74,.70,.69))
retone(mats['corroded'],(.40,.40,.42))
retone(mats['yellow'],(1.08,.96,.36))
retone(mats['dust'],(1.4,1.4,1.45))
retone(mats['shade'],(.68,.60,.61))

def grain_finish(material, frequency, strength):
    tree=material.node_tree
    ramp=next(n for n in tree.nodes if n.type=='VALTORGB')
    shader=tree.nodes.get('Principled BSDF')
    position=next(n for n in tree.nodes if n.type=='NEW_GEOMETRY').outputs['Position']
    grain=tree.nodes.new('ShaderNodeTexNoise')
    grain.inputs['Scale'].default_value=frequency
    grain.inputs['Detail'].default_value=1.8
    tree.links.new(position,grain.inputs['Vector'])
    grit=tree.nodes.new('ShaderNodeValToRGB')
    stops=grit.color_ramp.elements
    stops[0].position=.35
    stops[0].color=(.12,.115,.108,1)
    stops[1].position=.60
    stops[1].color=(1,1,1,1)
    tree.links.new(grain.outputs['Fac'],grit.inputs[0])
    mix=tree.nodes.new('ShaderNodeMixRGB')
    mix.blend_type='MULTIPLY'
    mix.inputs[0].default_value=strength
    tree.links.new(ramp.outputs[0],mix.inputs[1])
    tree.links.new(grit.outputs[0],mix.inputs[2])
    tree.links.new(mix.outputs[0],shader.inputs['Base Color'])
for key in ('concrete','stone','rubble','chalk','leftface','steel','wallgrey','dust','dark'):
    grain_finish(mats[key], rng.uniform(435,670),.48 if key!='dust' else .24)
def patch(name,outline,depth,material='concrete',step=8,noise=.004,jag=1.8,thickness=.04):
    return add_patch(name,outline,depth,mats[material],prj,rng,step=step,grain=noise,edge_jitter=jag,thickness=thickness)

# Three-dimensional recess and its uneven interior. Front projections follow the published image.
patch('Recess back and far surroundings',[(-350,-130),(822,-130),(822,660),(-350,660)],
      .33,'dark',19,.014,0.,.1)
patch('Deep brown and grey parent column', [(-75,61),(384,62),(349,349),(304,406),(82,430),(-65,352)],
      lambda x,v:.183+.013*math.sin(x*.048)+.021*math.cos(v*.028+x*.012),'concrete',7.4,.008,2.,.065)
patch('Left interior fracture plane',[(-48,100),(66,120),(95,145),(102,180),(96,206),(102,240),
 (100,278),(111,312),(97,321),(96,332),(65,328),(34,312),(-25,296)],
      lambda x,v:.148+(x-55)*.00023+(v-227)*.00015,'leftface',8,.006,2.5)
patch('Brown recessed pocket between separated bars',[(116,141),(174,135),(192,157),(164,174),
 (145,192),(159,218),(157,236),(135,249),(133,300),(119,318),(108,265)],
      .140,'dark',6,.007,2.4)
patch('Dark joint underneath upper member',[(-30,101),(351,95),(342,142),(306,137),(296,151),
 (232,147),(185,151),(142,148),(98,143),(60,136),(28,120),(-24,123)],
      .092,'shade',7,.005,1.4)
patch('Broken shallow lintel face',[(-19,98),(54,93),(96,101),(178,106),(249,110),
 (258,123),(237,138),(191,143),(155,137),(122,139),(94,132),(51,126),(-17,118)],
      lambda x,v:.022+.00019*(v-103),'concrete',5,.0035,1.35)
patch('Shadowed rear of right cavity',[(277,117),(341,107),(346,171),(337,229),(334,262),
 (327,302),(308,327),(282,321),(275,272),(299,241),(293,199)],
      .172,'dark',6,.005,2.)
patch('Upper right broken abutment',[(282,107),(344,101),(340,137),(329,144),
 (312,134),(303,127),(294,125)],.044,'concrete',5,.003,1.8)
patch('Ragged right vertical edge',[(318,134),(342,129),(342,180),(337,216),(332,235),(327,246),
 (311,248),(302,241),(306,218),(310,199),(305,171)],
      lambda x,v:.075+(x-321)*.00082,'stone',5,.0055,1.4)
patch('Back of central opening',[(168,150),(243,146),(253,163),(250,212),(249,243),
 (221,267),(190,258),(182,218),(169,199),(154,189)],
      lambda x,v:.13+.00021*(x-211),'stone',5,.008,2.)
patch('Left broken upright at base of core',[(161,207),(176,203),(192,207),(202,224),
 (209,244),(212,273),(215,302),(209,327),(183,344),(155,338),(148,315),
 (149,295),(150,267),(156,248)],lambda x,v:.063+.00018*(x-174),'rubble',6,.008,2.)
patch('Central pale toe and occluding fragment',[(216,228),(225,216),(239,218),
 (253,230),(262,241),(263,262),(273,276),(275,291),(270,308),(263,324),
 (261,344),(254,358),(247,377),(238,374),(229,362),(215,355),(207,344),
 (210,325),(215,312),(213,287),(217,265),(212,247)],
      lambda x,v:.029+(260-v)*.00055+.008*math.cos(x*.12),'chalk',5,.0075,1.5)
patch('Angular toe against foreground slab',[(269,298),(283,300),(300,314),(311,323),
 (303,340),(305,353),(292,356),(280,374),(267,377),(260,368),(264,344),(259,331)],
      lambda x,v:-.014+(330-v)*.00047,'rubble',5,.008,1.5)
patch('Exposed core partly covering upright left of cluster',[(134,190),(140,186),
 (146,192),(154,211),(149,230),(145,250),(145,271),(135,294),(132,312),
 (128,313),(128,283),(131,250),(126,239),(129,210)],.074,'stone',4.8,.004,1.4)

# World-scale, manually reconstructed axes. The visible strokes and rough image coordinates,
# rather than the ink bounding boxes, were used for placement. Hidden ends are illustrative.
bars=[
    ('L1 isolated left strand',[(117,90,.087),(117,117,.060),(117,123,.040),(117,130,.005),(116,171,-.004),
     (116,218,-.009),(117,255,-.012),(118,286,-.010),(117,312,-.008),(118,336,.035)],.0091,'corroded'),
    ('R1 left contour of cluster',[(241,100,.059),(242,132,.048),(244,154,.030),
     (247,180,.015),(249,211,.009),(249,239,.019),(249,271,.047),(247,299,.052),
     (240,333,.037),(237,376,.027)],.0065,'rusty'),
    ('R2 central ribbed visible strand',[(264,94,.019),(260,114,-.002),(257,139,-.016),
     (258,151,-.021),(262,168,-.033),(265,184,-.039),(267,204,-.039),
     (268,221,-.030),(266,241,-.007),(263,267,.021),(261,290,.030),
     (252,331,.050),(246,371,.061)],.0087,'steel'),
    ('R3 right foreground strand',[(269,91,-.011),(274,110,-.031),(278,123,-.050),
     (283,136,-.069),(284,146,-.078),(281,159,-.089),(280,177,-.100),
     (282,195,-.104),(285,214,-.102),(288,236,-.094),(289,252,-.084),
     (289,268,-.070),(286,282,-.049),(280,298,-.027),(274,322,.015)],
     .0066,'steel'),
    ('R4 shorter rear contour',[(291,120,.125),(293,148,.091),(296,161,.064),
     (295,181,.054),(294,200,.049),(292,217,.059),(290,234,.077),(287,249,.103)],.0049,'rusty')
]
for name,p,r,m in bars:
    obj=round_bar(name,[prj(u,v,y) for u,v,y in p],r,mats[m],True)
    obj['depth_status']='assumed; calibrated to one visible projection'

# Far horizontal steel and a few transverse fracture traces, partly buried.
round_bar('Visible dark horizontal tie below the trim',
          [prj(u,v,y) for u,v,y in [(90,142,.104),(120,143,.081),(158,144,.082),
           (194,145,.086),(228,150,.073),(250,150,.073),(275,150,.090)]],.0047,mats['rusty'])
for i,pts in enumerate([
 [(180,215),(174,232),(170,251),(163,262),(165,284),(161,296)],
 [(202,238),(207,259),(206,276),(204,306),(200,320)],
 [(239,321),(236,337),(236,354),(233,365)],
 [(266,325),(275,318),(283,315),(296,320)]]):
    depth=.049 if i<2 else -.018
    round_bar('Deep hairline fracture '+str(i+1),[prj(x,y,depth) for x,y in pts],.00085,mats['shade'],False)

def ground_depth(u,v):return .109-(v-314)*.00155+.009*math.sin(u*.044)
patch('Bottom bed of dust and debris',[(-200,308),(-18,299),(44,315),(96,322),
 (130,329),(169,332),(200,340),(233,358),(260,372),(296,356),(329,321),
 (388,334),(780,358),(780,659),(-200,659)],ground_depth,'dust',9,.0065,2.,.11)

def rock_cloud(name,rocks):
    verts,faces,indices=[],[],[]
    for u,v,rx,rv,depth,rel,mid in rocks:
        # An irregular, partly embedded 3D fragment with polygonal facets.
        start=len(verts); n=rng.randint(6,8)
        phase=rng.random()*6.28
        verts.append(prj(u+rng.uniform(-.16,.16)*rx,v+rng.uniform(-.16,.16)*rv,depth-rel))
        for layer in range(2):
            for j in range(n):
                th=phase+2*math.pi*j/n+.29*layer+rng.uniform(-.13,.13)
                mx=rng.uniform(.7,1.17)*(1 if layer==1 else .74)
                verts.append(prj(u+mx*rx*math.cos(th),v+mx*rv*math.sin(th),
                                 depth+rel*(.47 if layer==1 else -.43)*rng.uniform(.40,1.23)))
        for j in range(n):
            k=(j+1)%n
            for face in [(start,start+1+k,start+1+j),(start+1+j,start+1+k,start+1+n+k,start+1+n+j)]:
                faces.append(face);indices.append(mid)
    if not verts:return
    o=object_mesh(name,verts,faces,mats['stone'])
    for m in ('rubble','chalk','concrete','dark','dust'):o.data.materials.append(mats[m])
    for f,i in zip(o.data.polygons,indices):f.material_index=i

stones=[]
for u,v,rx,rv in [(128,349,14,10),(178,371,18,10),(202,394,22,13),(231,383,14,10),
 (254,404,17,7),(278,391,17,11),(305,371,10,8),(147,359,10,7),(185,349,9,6),
 (297,361,9,5),(126,331,7,6),(108,341,8,5),(215,374,9,6),(144,407,13,9)]:
    stones.append((u,v,rx,rv,ground_depth(u,v)-.009,rx*.0019,rng.choice((0,1,1,2,5))))
for j in range(1450):
    u=rng.uniform(-65,618); v=rng.uniform(315,535)
    if 112<u<310 and v<330+.0009*(u-125)**2:continue
    if 324<u and v<342:continue
    r=1.0+rng.random()**4*8.3
    stones.append((u,v,r,r*rng.uniform(.4,.92),ground_depth(u,v)-.002,r*.0017,
                   rng.choice((0,1,1,2,3,4,5,5))))
rock_cloud('Loose stones on spalled ledge',stones)
# Angular exposed inclusions, principally near fractured vertical edges.
chips=[]
for lo,hi,top,bottom,depth in [(130,165,152,325,.107),(305,336,150,310,.071),
                              (220,255,230,351,.04),(171,199,158,215,.12)]:
    for j in range(int((hi-lo)*(bottom-top)/30)):
        u=rng.uniform(lo,hi);v=rng.uniform(top,bottom)
        if lo==220: depth0=.035+(260-v)*.00055
        else:depth0=depth
        size=rng.uniform(.65,3.5)
        chips.append((u,v,size,size*rng.uniform(.65,1.2),depth0,size*.0014,rng.choice((0,1,2,3,4))))
rock_cloud('Aggregate around the open core',chips)
# Recessed broken planes under the main upright fragments fill natural crevices.
patch('Fracture behind left side of core',[(118,172),(137,153),(162,151),(173,169),
 (167,193),(176,208),(167,239),(155,259),(149,286),(142,300),(132,321),
 (121,323),(125,292),(122,258),(127,229),(124,208)],.129,'stone',5,.0075,2.1)
patch('Wedge-shaped exposed interior',[(129,263),(147,244),(154,219),(166,217),
 (175,237),(166,262),(158,281),(156,318),(151,334),(132,338),(125,310)],
 lambda u,v:.092+.00050*(u-145),'rubble',6,.006,2.)
patch('Lower left bed in front of bar end',[(34,308),(60,316),(89,316),(110,324),
 (130,322),(141,331),(150,337),(140,349),(132,352),(114,347),(95,341),(67,335)],
 lambda u,v:-.018+.0008*(v-328),'dust',6,.006,2.0)
patch('Debris at foot of foreground strand',[(273,296),(282,297),(288,302),
 (297,307),(306,314),(308,322),(304,327),(297,318),(285,311),(280,306),(274,305)],
 lambda u,v:-.043+.0009*(v-296),'rubble',4,.004,.8)
add_surround(prj,mats,rng)

# Fixed illumination for both poses. The comparison always uses the same meshes and materials.
area('Outdoor softbox above left',(-.65,-.78,1.09),(0,.04,0),47,.90,(1.,.956,.90))
area('Diffuse sky fill',(.65,-.48,.20),(0,.04,-.01),18,.87,(.88,.93,1.))
scene.world=bpy.data.worlds.new('Sky diffuse')
scene.world.use_nodes=True
background=scene.world.node_tree.nodes['Background']
background.inputs['Color'].default_value=(.83,.86,.91,1.)
background.inputs['Strength'].default_value=.36
scene.render.engine='CYCLES'
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX';prefs.refresh_devices()
enabled=[]
for dev in prefs.devices:
    dev.use=dev.type=='OPTIX'
    if dev.use:enabled.append(dev.name)
if not enabled:raise RuntimeError('No OptiX GPU available on render host')
scene.cycles.device='GPU'
scene.cycles.samples=14 if preview else 64
scene.cycles.use_denoising=True
scene.cycles.use_adaptive_sampling=False
scene.cycles.seed=207
scene.cycles.max_bounces=6
scene.render.resolution_x=W*2
scene.render.resolution_y=H*2
scene.render.resolution_percentage=50 if preview else 100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.view_settings.view_transform='AgX'
cam_data=bpy.data.cameras.new('Assumed 50 mm camera')
camera=bpy.data.objects.new('Orbit camera around cavity',cam_data)
scene.collection.objects.link(camera)
cam_data.lens=LENS
cam_data.sensor_width=36.;cam_data.sensor_fit='HORIZONTAL';cam_data.clip_start=.02
scene.camera=camera
scene.frame_start,scene.frame_end=1,2
for frame,(name,deg) in enumerate([('Matched to Fig 3.4',0),('Hypothetical view +30 degrees',30)],1):
    a=math.radians(deg)
    camera.location=(DIST*math.sin(a),-DIST*math.cos(a),0)
    camera.rotation_euler=(-camera.location).to_track_quat('-Z','Y').to_euler()
    camera.keyframe_insert(data_path='location',frame=frame)
    camera.keyframe_insert(data_path='rotation_euler',frame=frame)
    scene.timeline_markers.new(name,frame=frame)
scene.frame_set(1)
scene['source']='Bahadir Güleşmen, 2025, Fig. 3.4, ITU (PDF p.42).'
scene['interpretation']='Visible strokes guide the matched projection. Absolute pose, hidden geometry and depths are assumed. No real second camera view established.'
scene['camera_model']='nominal 50 mm, 36 mm sensor, nominal 1.15 m orbit radius; no calibrated EXIF or physical dimensions'
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type=='VIEW_3D':a.spaces.active.region_3d.view_perspective='CAMERA'
scene.render.filepath='//inspection_frame_'
if not preview:
    bpy.ops.wm.save_as_mainfile(filepath=str(here/'figure_3_4.blend'),compress=True)
run={'blender':bpy.app.version_string,'backend':enabled,'render_resolution':[scene.render.resolution_x*scene.render.resolution_percentage//100,scene.render.resolution_y*scene.render.resolution_percentage//100],'frames':{}}
for frame,tag in enumerate(['matched','side'],1):
    scene.frame_set(frame)
    run['frames'][tag]=[round(float(x),6) for x in camera.location]
    scene.render.filepath=str(here/(('draft_' if preview else '')+tag+'.png'))
    result=bpy.ops.render.render(write_still=True)
    if result!={'FINISHED'}:raise RuntimeError(str(result))
if not preview:(here/'render_info.json').write_text(json.dumps(run,indent=2)+'\n')
