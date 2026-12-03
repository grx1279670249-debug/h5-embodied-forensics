"""Camera geometry, independent scale checks and an open TSDF reconstruction of the local surfaces."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pycolmap as pc
from scipy import ndimage
from scipy.optimize import least_squares
from skimage.measure import marching_cubes
import trimesh

from reconstruct import ROOT, DENSE, AUDIT, name, write

PREVIEW=ROOT/"work"
MARKS=json.loads((ROOT/"source_marks.json").read_text())
VOXEL=.00115
TRUNC=.0046
BOUNDS=np.array([[-.140,-.082,-.112],[.160,.142,.153]])


def read_depth(path):
    with path.open("rb") as f:
        header=b""
        while header.count(b"&")<3: header+=f.read(1)
        w,h,c=map(int,header[:-1].split(b"&"))
        arr=np.fromfile(f,np.float32).reshape((w,h,c),order="F").transpose(1,0,2)
        return np.ascontiguousarray(arr[:,:,0])


class Camera:
    def __init__(self, image, raw, ud):
        self.tag=image.name
        self.i=int(image.name[4:8])
        self.raw=raw
        self.R=image.cam_from_world().rotation.matrix()
        self.t=image.cam_from_world().translation
        self.center=-self.R.T@self.t
        self.K=ud.calibration_matrix()
        self.size=(ud.width,ud.height)
        self.preview_width=800 if raw.width>raw.height else 400
        self.z=read_depth(DENSE/"stereo/depth_maps"/(image.name+".geometric.bin"))
        self.rgb=cv2.imread(str(DENSE/"images"/image.name))[:,:,::-1].copy()
        if self.z.shape!=self.rgb.shape[:2]:
            raise RuntimeError("Inconsistent depth and color calibration")
        self.scale_px=raw.width/self.preview_width

    def raw_uv(self, X):
        cam=X@self.R.T+self.t
        return self.raw.img_from_cam(cam),cam[:,2]

    def pixels(self,X):
        cam=X@self.R.T+self.t
        xy=cam[:,:2]/np.maximum(cam[:,2,None],.0001)
        return xy*np.array([self.K[0,0],self.K[1,1]])+self.K[:2,2],cam[:,2]

    def normalized(self,p):
        return self.raw.cam_from_img(np.atleast_2d(p)*self.scale_px)

    def depth_at(self, p):
        n=self.normalized(p)[0]
        uv=n*np.array([self.K[0,0],self.K[1,1]])+self.K[:2,2]
        x,y=np.rint(uv-.5).astype(int)
        for k in (2,4,8,12):
            z=self.z[y-k:y+k+1,x-k:x+k+1]
            ok=z>0
            if ok.sum()>=3:
                return np.median(z[ok]).item()
        return None


def cameras():
    raw=pc.Reconstruction(json.loads((AUDIT/"sparse.json").read_text())["path"])
    ud=pc.Reconstruction(DENSE/"sparse")
    by_name={i.name:i for i in raw.images.values()}
    return {int(i.name[4:8]):Camera(i, raw.cameras[by_name[i.name].camera_id],ud.cameras[i.camera_id])
            for i in ud.images.values()}


def pose_uv(pose,X):
    R,t,f,k=map(np.asarray,(pose["R"],pose["t"],pose["f"],pose["k1"]))
    v=X@R.T+t
    v=v[:,:2]/v[:,2,None]
    wh=np.array([pose["raw"]["width"],pose["raw"]["height"]])
    return (f*v*(1+k*(v*v).sum(axis=1,keepdims=True))+wh/2)/(wh[0]/400)


def tape_scale():
    if not all((AUDIT/f"pose_{i}.json").exists() for i in (3460,3461)):
        return None
    poses=[json.loads((AUDIT/f"pose_{i}.json").read_text()) for i in (3460,3461)]
    pp=[np.asarray(MARKS["ruler"][str(i)]) for i in (3460,3461)]
    ticks=np.asarray(MARKS["ruler"]["digits"],float)-5.
    proj=[np.column_stack((r["R"],r["t"])) for r in poses]
    norm=[]
    for p,marks in zip(poses,pp):
        d=p["raw"]; K=np.array([[p["f"],0,d["width"]/2],[0,p["f"],d["height"]/2],[0,0,1.]])
        norm.append(cv2.undistortPoints((marks*(d["width"]/400)).reshape(-1,1,2),K,np.array([p["k1"],0.,0.,0.])).reshape(-1,2))
    initial=cv2.triangulatePoints(*proj,norm[0].T,norm[1].T)
    coords=(initial[:3]/initial[3]).T
    B,A=np.polyfit(ticks,coords,1)
    def points(x): return x[:3]+ticks[:,None]*x[3:]
    def residual(x): return np.concatenate([(pose_uv(p,points(x))-u).ravel() for p,u in zip(poses,pp)])
    sol=least_squares(residual,np.r_[A,B],loss="soft_l1",f_scale=.7)
    A,B=sol.x[:3],sol.x[3:]
    rays=np.array([A-np.array(p["center"]) for p in poses]);rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    return dict(m_per_unit=.0254/np.linalg.norm(B), angle_deg=np.degrees(np.arccos(np.clip(rays[0]@rays[1],-1,1))),
                rms_preview_px=float(np.sqrt(np.mean(np.sum(residual(sol.x).reshape(-1,2)**2,axis=1)))),
                tick_ids=MARKS["ruler"]["digits"],center_world=A.tolist(),unit_step=B.tolist())


def frame(cams):
    dims=[]
    for tag,item in MARKS["fit"].items():
        cam=cams[int(tag)]
        for y,l,r in item["width_checks"]:
            z=cam.depth_at(((l+r)/2,y))
            if z is None: continue
            # Strip width normal to the shaft axis; nominal diameter includes a central-depth correction.
            xy=cam.normalized([[l,y],[r,y]])
            angular=np.linalg.norm(xy[1]-xy[0])/np.sqrt(1+item["slope"]**2)
            scale=(.0358/angular-.0358/2)/z
            dims.append(dict(view=int(tag),row=y,m_per_unit=float(scale)))
    scales=[v["m_per_unit"] for v in dims]
    if len(scales)<4: raise RuntimeError("Missing usable bar-width sections")
    bar=float(np.median(scales)); tape=tape_scale()
    good=tape and tape["angle_deg"]>=2 and tape["rms_preview_px"]<1.5 and abs(tape["m_per_unit"]/bar-1)<.15
    scale=float(tape["m_per_unit"] if good else bar)
    cam=cams[3329]
    # Origin at the visible lower fracture face; front-camera roll defines local upright.
    p=(388,343);z=cam.depth_at(p)
    if z is None: raise RuntimeError("Fracture face missing from front depth")
    origin=(np.r_[cam.normalized(p)[0],1.]*z-cam.t)@cam.R
    axes=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])@cam.R
    write(AUDIT/"metric_frame.json",dict(m_per_unit=scale,reference="tape stereo" if good else "nominal longitudinal diameter",
          nominal_bar_m=.0358,bar_scale_estimates=dims,bar_median=bar,tape=tape,origin=origin.tolist(),axes=axes.tolist(),
          scale_note="As-built nominal diameter or registered tape; not survey ground truth.",bounds_m=BOUNDS.tolist(),voxel_m=VOXEL))
    print("FRAME",scale,"bar",bar,"tape",tape,flush=True)
    return origin,axes,scale


def to_world(local, origin,axes,scale):
    return local@axes/scale+origin


def sample(camera,X):
    uv,z=camera.pixels(X)
    x,y=np.rint(uv-.5).astype(int).T
    w,h=camera.size
    mask=(x>=0)&(x<w)&(y>=0)&(y<h)&(z>0)
    x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
    d=camera.z[y,x]
    return uv,z,d,mask&(d>0)


def reconstruct():
    cams=cameras()
    origin,axes,scale=frame(cams)
    low,hi=BOUNDS
    x,y,z=[np.arange(lo,up+VOXEL*.25,VOXEL,dtype=np.float32) for lo,up in zip(low,hi)]
    shape=(len(x),len(y),len(z))
    field=np.ones(shape,np.float32)
    witnessed=np.zeros(shape,np.uint8)
    for start in range(0,len(x),6):
        sx=x[start:start+6]
        grid=np.stack(np.meshgrid(sx,y,z,indexing="ij"),axis=-1)
        X=to_world(grid.reshape(-1,3),origin,axes,scale)
        sums=np.zeros(len(X),np.float32);weights=np.zeros_like(sums)
        counts=np.zeros(len(X),np.uint8)
        for cam in cams.values():
            uv,zc,d,ok=sample(cam,X)
            dist=(d-zc)*scale
            valid=ok & (dist>=-TRUNC)
            # Retain free-space evidence, at lower weight than actual near-surface samples.
            weight=np.where(dist>TRUNC, .32, 1.)*valid
            sums+=np.clip(dist/TRUNC,-1.,1.)*weight
            weights+=weight
            counts+=ok & (np.abs(dist)<=TRUNC*1.5)
        field[start:start+len(sx)]=np.divide(sums,weights,out=np.ones_like(sums),where=weights>0).reshape(grid.shape[:-1])
        witnessed[start:start+len(sx)]=counts.reshape(grid.shape[:-1])
    mask=witnessed>=2
    verts,faces,_,_=marching_cubes(field,0.,spacing=(VOXEL,)*3,mask=mask,allow_degenerate=False)
    verts+=low
    mesh=trimesh.Trimesh(verts,faces,process=False)
    parts=trimesh.graph.connected_components(mesh.edges_unique,nodes=np.arange(len(verts)),min_len=28)
    kept=np.zeros(len(verts),bool)
    for p in parts: kept[p]=True
    mesh.update_faces(kept[faces].all(axis=1))
    mesh.remove_unreferenced_vertices()
    verts=np.asarray(mesh.vertices).astype(np.float32)
    faces=np.asarray(mesh.faces).astype(np.int32)
    # Orient triangles toward their surface-supporting cameras (the TSDF is positive in free air).
    centers=verts[faces].mean(axis=1)
    X=to_world(centers,origin,axes,scale)
    n=np.cross(verts[faces[:,1]]-verts[faces[:,0]],verts[faces[:,2]]-verts[faces[:,0]])
    votes=np.zeros(len(faces),np.float32)
    for cam in cams.values():
        uv,zc,d,ok=sample(cam,X)
        cpos=(cam.center-origin)@axes.T*scale
        rng=cpos-centers
        rng/=np.linalg.norm(rng,axis=1,keepdims=True)
        votes+=np.einsum("ij,ij->i",n,rng)*(ok&(np.abs(d-zc)*scale<TRUNC*1.5))
    if np.median(votes[votes!=0])<0: faces=faces[:,[0,2,1]]
    np.savez_compressed(PREVIEW/"surface.npz",vertices=verts,faces=faces)
    write(AUDIT/"surface.json",dict(vertices=len(verts),faces=len(faces),sample_spacing_m=VOXEL,truncation_m=TRUNC,
          min_geometric_depth_views=2,world_bounds_m=BOUNDS.tolist(),input_depths=len(cams)))
    print("SURFACE_OK",len(verts),len(faces),flush=True)


if __name__=="__main__":
    reconstruct()
