"""Check the saved artifact after factory startup and audit Blender's camera projection."""
import json
from pathlib import Path
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

root=Path(__file__).resolve().parent
scene=bpy.context.scene
cfg=json.loads((root/"work/scene_input/scene.json").read_text())
meshes=[o for o in scene.objects if o.type=="MESH"]
photos=[i for i in bpy.data.images if i.name.startswith("Archive surface ")]
assert len(meshes)==5 and len(photos)>=3 and all(i.packed_file and i.size[0]>2 and i.size[1]>2 for i in photos)
assert not any(o.type=="VOLUME" for o in scene.objects)
assert not any(m.use_nodes and any(n.type.startswith("VOLUME") for n in m.node_tree.nodes) for m in bpy.data.materials)
assert len([x for x in scene.objects if x.type=="LIGHT"])==1 and scene.camera.name=="IMG_3329"
sample=np.array([v.co[:] for mesh in meshes for v in list(mesh.data.vertices)[::max(1,len(mesh.data.vertices)//50)]])
errors={}
for c in cfg["cameras"]:
    R=np.array(c["cam_to_local"]);C=np.array(c["center_local"])
    orig=(sample-C)@R@np.diag([1.,-1.,-1.])
    expected=orig[:,:2]/orig[:,2,None]*c["f"]+[c["cx"],c["cy"]]
    cam=scene.objects[c["name"]]
    uv=np.array([world_to_camera_view(scene,cam,Vector(v))[:] for v in sample])
    actual=np.column_stack([uv[:,0]*c["width"],(1-uv[:,1])*c["height"]])
    errors[c["name"]]=np.linalg.norm(expected-actual,axis=1).max().item()
assert max(errors.values())<.04
record=dict(blender=bpy.app.version_string,mesh_objects=len(meshes),triangles=sum(len(o.data.polygons) for o in meshes),
            packed_textures=len(photos),camera_projection_max_px=errors,fixed_light_count=1,volume_objects=0)
(root/"evidence/blender_reopen.json").write_text(json.dumps(record,indent=2)+"\n")
print("REOPEN_OK",record)
