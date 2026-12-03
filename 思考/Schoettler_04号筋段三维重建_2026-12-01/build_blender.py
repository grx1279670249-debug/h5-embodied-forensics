"""Build and render the editable, self-contained survey model in Blender 4.5."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"work/scene_input"
OUT=ROOT/"renders"
OUT.mkdir(exist_ok=True)
PART_NAMES=("Spall and surrounding visible surfaces","04 Upper fractured end","04 Lower fractured end",
            "Upper paired hoops","Lower paired hoops")


def collection(name):
    c=bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def material(rec):
    name="Neutral surface" if rec is None else "Photo "+str(rec["view"])
    mat=bpy.data.materials.new(name);mat.use_nodes=True
    bs=mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value=.88
    bs.inputs["Specular IOR Level"].default_value=.18
    if rec is None:
        bs.inputs["Base Color"].default_value=(.22,.21,.20,1)
        return mat
    node=mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image=bpy.data.images.load(str(INPUT/rec["file"]),check_existing=True)
    node.image.name="Archive surface "+str(rec["view"])
    node.image.pack()
    node.image.filepath="//packed/view_"+str(rec["view"])+".jpg"
    node.extension="EXTEND"
    mat.node_tree.nodes.active=node
    mat.node_tree.links.new(node.outputs["Color"],bs.inputs["Base Color"])
    mat.node_tree.links.new(node.outputs["Color"],bs.inputs["Emission Color"])
    bs.inputs["Emission Strength"].default_value=.18
    return mat


def build_parts(cfg, coll):
    with np.load(INPUT/"mesh.npz") as data:
        v,f,label,tex,uv=(data[k] for k in ("vertices","faces","label","tex","uv"))
    fallback=material(None)
    materials=[material(r) if r is not None else fallback for r in cfg["textures"]]+[fallback]
    objects=[]
    for i,name in enumerate(PART_NAMES):
        selected=np.flatnonzero(label==i)
        used,indices=np.unique(f[selected].ravel(),return_inverse=True)
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata(v[used].tolist(),[],indices.reshape(-1,3).tolist(),shade_flat=False)
        for mat in materials: mesh.materials.append(mat)
        indices=tex[selected].copy();indices[indices<0]=len(materials)-1
        mesh.polygons.foreach_set("material_index",np.ascontiguousarray(indices,dtype=np.int32))
        field=mesh.uv_layers.new(name="Registered photo coordinates")
        field.data.foreach_set("uv",np.ascontiguousarray(uv[selected],dtype=np.float32).ravel())
        mesh.update()
        obj=bpy.data.objects.new(name,mesh)
        coll.objects.link(obj)
        obj["case_id"]="04";obj["geometry"]="Open multi-view surface; unobserved material not completed"
        obj["role"]=cfg["parts"][i]
        objects.append(obj)
    return objects


def fixed_camera(cfg,coll):
    cd=bpy.data.cameras.new(cfg["name"]); cam=bpy.data.objects.new(cfg["name"],cd);coll.objects.link(cam)
    cd.type="PERSP";cd.sensor_fit="HORIZONTAL";cd.sensor_width=36;cd.lens=36*cfg["f"]/cfg["width"]
    cd.shift_x=(cfg["width"]/2-cfg["cx"])/cfg["width"]
    cd.shift_y=(cfg["cy"]-cfg["height"]/2)/cfg["width"]
    cd.clip_start=.001;cd.clip_end=30;cd.display_size=.04
    t=np.eye(4);t[:3,:3]=cfg["cam_to_local"];t[:3,3]=cfg["center_local"]
    cam.matrix_world=Matrix(t.tolist())
    return cam


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene.name="Schoettler EQ10 case 04"
    cfg=json.loads((INPUT/"scene.json").read_text())
    objects=build_parts(cfg,collection("01 | Reconstructed surfaces"))
    cams=collection("02 | Calibrated views and orbit")
    camera_list=[fixed_camera(c,cams) for c in cfg["cameras"]]
    cd=bpy.data.cameras.new("Free inspection view")
    orbit=bpy.data.objects.new("Independent orbit view",cd);cams.objects.link(orbit)
    orbit.location=(.16,-.52,.115)
    center=Vector((0,.026,.013))
    orbit.rotation_euler=(center-orbit.location).to_track_quat("-Z","Y").to_euler()
    cd.lens=48;cd.sensor_fit="HORIZONTAL";cd.sensor_width=36;cd.clip_start=.001;cd.clip_end=30;cd.display_size=.04
    lights=collection("03 | Fixed neutral lighting")
    light=bpy.data.lights.new("Fixed neutral softbox","AREA");light.energy=.85;light.shape="DISK";light.size=.55
    lo=bpy.data.objects.new(light.name,light);lights.objects.link(lo)
    lo.location=(-.22,-.3,.43);lo.rotation_euler=(center-lo.location).to_track_quat("-Z","Y").to_euler()
    scene.world=bpy.data.worlds.new("Constant diffuse environment");scene.world.use_nodes=True
    bg=scene.world.node_tree.nodes["Background"];bg.inputs["Color"].default_value=(1.,1.,1.,1.);bg.inputs["Strength"].default_value=.73
    scene.unit_settings.system="METRIC";scene.unit_settings.scale_length=1.
    scene.render.engine="CYCLES";prefs=bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type="OPTIX";prefs.refresh_devices()
    for dev in prefs.devices: dev.use=dev.type=="OPTIX"
    if not any(d.use for d in prefs.devices): raise RuntimeError("No OptiX render device")
    scene.cycles.device="GPU";scene.cycles.samples=24;scene.cycles.use_denoising=True
    scene.render.threads_mode="FIXED";scene.render.threads=6
    scene.view_settings.view_transform="Standard";scene.view_settings.exposure=0;scene.view_settings.gamma=1.
    scene.render.resolution_x=840;scene.render.resolution_y=840;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format="PNG";scene.render.image_settings.color_mode="RGBA"
    scene.render.film_transparent=True;scene.camera=camera_list[0]
    scene.render.filepath="//renders/case04_"
    scene["source"]="PEER Lifelines Program • NEES-2010-0987 • DOI 10.7277/JMFV-Y580 • CC BY-NC-SA 4.0"
    scene["case"]="Post-EQ10 east fracture under brass fitting. NE1 identification inferred from grid and adjacent bars."
    scene["held_view"]="IMG_3332 provided its camera pose only; original texture from reconstruction views."
    for screen in bpy.data.screens:
        for ar in screen.areas:
            if ar.type=="VIEW_3D":
                space=ar.spaces.active;space.region_3d.view_perspective="CAMERA"
                space.region_3d.view_distance=.47;space.region_3d.view_location=center
                space.region_3d.view_rotation=scene.camera.matrix_world.to_quaternion()
                space.clip_start=.0005;space.clip_end=40
                space.shading.color_type="TEXTURE";space.overlay.show_floor=False;space.overlay.show_extras=False
    text=bpy.data.texts.new("Read me | Case 04")
    text.write("Schoettler EQ10, east side, case 04. The upper and lower fragments, upper and lower hoop strips and surrounding surfaces are separate editable mesh objects. Three square 840 px cameras; IMG_3329 is the default, IMG_3332 is the resected check view. Use a neutral background in the image editor to inspect the transparent edges. Open edges record lost or unobserved material. Original colors include the photographed lighting. Scale is approximate, based on the 35.8 mm nominal longitudinal bar diameter. Not a measured point cloud or a full circumference model.\n\nSource photographs: PEER Lifelines Program, DOI 10.7277/JMFV-Y580. Based on NEES-2010-0987 / Experiment-1 / Trial-20 / Post-EQ10 photos. Derived mesh, photographic textures and panels CC BY-NC-SA 4.0. https://creativecommons.org/licenses/by-nc-sa/4.0/\n")
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/"Schoettler_E04.blend"),compress=True)
    for cam,filename in zip([*camera_list,orbit],("fit_3329","reserved_3332","orbit")):
        scene.camera=cam;scene.render.filepath=str(OUT/(filename+".png"))
        bpy.ops.render.render(write_still=True)
    # Visible object identity, for the pre-drawn reserved-view silhouettes only.
    diagnostic=bpy.data.materials.new("Visibility audit");diagnostic.use_nodes=True
    tree=diagnostic.node_tree;tree.nodes.clear()
    ob=tree.nodes.new("ShaderNodeObjectInfo");em=tree.nodes.new("ShaderNodeEmission");out=tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(ob.outputs["Color"],em.inputs["Color"]);tree.links.new(em.outputs["Emission"],out.inputs["Surface"])
    for i,obj in enumerate(objects):
        obj.color=(1,0,0,1) if i==1 else (0,1,0,1) if i==2 else (0,0,0,1)
    scene.view_layers[0].material_override=diagnostic
    scene.cycles.use_denoising=False;scene.cycles.samples=4
    scene.camera=camera_list[1];scene.render.filepath=str(OUT/"held_object_ids.png")
    bpy.ops.render.render(write_still=True)
    print("BLENDER_SCENE_OK",len(objects),sum(len(o.data.polygons) for o in objects),flush=True)


if __name__=="__main__": main()
