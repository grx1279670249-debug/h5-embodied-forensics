"""Assign image-supported surface parts, pack photo UVs, and export matched camera crops."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
import trimesh

from reconstruct import ROOT,ORIGINALS,AUDIT,name,write
from surface import cameras,sample,to_world,MARKS

PRESENT=ROOT/"work/scene_input"
PARTS=("context","upper","lower","top","bottom")
POSE_CROPS={3329:([244,177,506,439],840),3332:([22,66,382,426],840)}
TEXTURE_VIEWS=(3330,3329,3319,3326,3310,3320,3328,3312,3311,3324,3333,3318,3334,3331,3327,3336,3313,3335)


def photo_camera(ident,raw_params,mat,t,origin,axes,scale):
    R=np.asarray(mat);t=np.asarray(t)
    w,h,F,k=raw_params
    Wp=800 if w>h else 400
    box,ow=POSE_CROPS[ident]
    x0,y0,x1,y1=np.asarray(box)*w/Wp
    oh=round(ow*(y1-y0)/(x1-x0))
    f=F*ow/(x1-x0); cx=(w/2-x0)*ow/(x1-x0); cy=(h/2-y0)*ow/(x1-x0)
    # The output viewport and Blender share a square pixel, zero-skew pinhole camera.
    yy,xx=np.indices((oh,ow),dtype=float)
    a,b=(xx+.5-cx)/f,(yy+.5-cy)/f
    mag=1+k*(a*a+b*b)
    u=F*a*mag+w/2;v=F*b*mag+h/2
    img=cv2.imread(str(ORIGINALS/name(ident)))
    ref=cv2.remap(img,(u-.5).astype(np.float32),(v-.5).astype(np.float32),cv2.INTER_LINEAR)
    cv2.imwrite(str(PRESENT/f"photo_{ident}.jpg"),ref,[cv2.IMWRITE_JPEG_QUALITY,96])
    if ident==3332:
        for part in ("upper","lower"):
            manual=np.zeros((600,400),np.uint8)
            cv2.fillPoly(manual,[np.array(MARKS["held_3332"][part],np.int32)],255)
            mask=cv2.remap(manual,(u/(w/Wp)-.5).astype(np.float32),(v/(w/Wp)-.5).astype(np.float32),cv2.INTER_NEAREST)
            cv2.imwrite(str(PRESENT/f"check_{part}.png"),mask)
    return dict(name=f"IMG_{ident}",width=ow,height=oh,f=f,cx=cx,cy=cy,source_crop_preview=box,
            center_local=((-R.T@t-origin)@axes.T*scale).tolist(),
            cam_to_local=(axes@R.T@np.diag([1.,-1.,-1.])).tolist())


def main():
    cv2.setNumThreads(4)
    PRESENT.mkdir(exist_ok=True)
    tex=PRESENT/"textures"; tex.mkdir(exist_ok=True)
    cams=cameras()
    frame=json.loads((AUDIT/"metric_frame.json").read_text())
    origin,axes,scale=np.array(frame["origin"]),np.array(frame["axes"]),frame["m_per_unit"]
    with np.load(ROOT/"work/surface.npz") as src:
        V,F=src["vertices"],src["faces"]
    geo=trimesh.Trimesh(V,F,process=False)
    adj=geo.face_adjacency
    src=np.r_[adj[:,0],adj[:,1]]; dst=np.r_[adj[:,1],adj[:,0]]
    A=sparse.coo_matrix((np.ones(len(src),np.float32),(src,dst)),shape=(len(F),len(F))).tocsr()
    A=sparse.diags(1/np.maximum(1,np.asarray(A.sum(axis=1)).ravel()))@A
    centers=V[F].mean(axis=1)
    X=to_world(centers,origin,axes,scale)
    n=np.asarray(geo.face_normals,dtype=np.float32)
    views=[i for i in TEXTURE_VIEWS if i in cams]
    scores=np.zeros((len(F),len(views)),np.float32)
    assigned_support=np.zeros((len(F),len(PARTS)-1),np.float32)
    label_den=np.zeros_like(assigned_support)
    color_samples={}
    for j,i in enumerate(views):
        cam=cams[i]; uv,zc,d,ok=sample(cam,X)
        ortho=cam.center-X
        orient=ortho@axes.T
        orient/=np.maximum(.0001,np.linalg.norm(orient,axis=1,keepdims=True))
        facing=np.maximum(0,np.einsum("ij,ij->i",n,orient))
        residual=np.abs(d-zc)*scale
        w,h=cam.size
        border=np.minimum.reduce([uv[:,0],uv[:,1],w-uv[:,0],h-uv[:,1]])
        valid=ok&(residual<.009)&(border>3)
        quality=(.27+.73*facing)*np.sqrt(cam.K[0,0]/np.maximum(.001,zc*scale))*(1-.45*np.minimum(1,residual/.009))
        scores[:,j]=np.where(valid,quality,0)
        # Downsample corresponding surface points to match exposures between photo textures.
        pos=np.clip(np.rint(uv[::17]-.5).astype(int),[0,0],[w-1,h-1])
        color_samples[i]=(cam.rgb[pos[:,1],pos[:,0]].astype(float),valid[::17])
        if str(i) in MARKS["fit"]:
            annotation=MARKS["fit"][str(i)]
            xy,_=cam.raw_uv(X)
            rawpx=np.rint(xy/cam.scale_px-.5).astype(int)
            H=round(cam.raw.height/cam.scale_px); W=cam.preview_width
            okraw=(rawpx[:,0]>=0)&(rawpx[:,1]>=0)&(rawpx[:,0]<W)&(rawpx[:,1]<H)
            pix=np.clip(rawpx,[0,0],[W-1,H-1])
            weight=valid*okraw*(.40+.60*facing)
            for idx,p in enumerate(PARTS[1:]):
                if p not in annotation: continue
                polygon=np.zeros((H,W),np.uint8)
                cv2.fillPoly(polygon,[np.array(annotation[p],np.int32)],1)
                polygon=cv2.dilate(polygon,np.ones((3,3),np.uint8))
                assigned_support[:,idx]+=weight*polygon[pix[:,1],pix[:,0]]
                label_den[:,idx]+=weight
    ratios=assigned_support/np.maximum(label_den,.001)
    ratios=.66*ratios+.34*(A@ratios)
    label=np.zeros(len(F),np.int16)
    for idx in (3,2,1,0):
        label[(ratios[:,idx]>=.48)&(assigned_support[:,idx]>.15)]=idx+1
    # Prefer coherent incident views for adjacent triangles while requiring a valid depth.
    shared=(A@scores)
    total=np.where(scores>0,.42*scores+.39*shared+.19*(A@shared),-1.)
    choice=total.argmax(axis=1)
    choice[total.max(axis=1)<0]=-1
    face_uv=np.zeros((len(F),3,2),np.float32)
    vx=to_world(V,origin,axes,scale)
    textures=[]
    refs,ref_ok=color_samples[3329]
    for j,i in enumerate(views):
        ids=np.flatnonzero(choice==j)
        if not len(ids):
            textures.append(None);continue
        cam=cams[i]; uv,_=cam.pixels(vx)
        uv=uv[F[ids]]
        w,h=cam.size
        left,top=np.clip(np.floor(uv.min(axis=(0,1))).astype(int)-3,[0,0],[w-1,h-1])
        right,bottom=np.clip(np.ceil(uv.max(axis=(0,1))).astype(int)+3,[left+1,top+1],[w,h])
        cropped=cam.rgb[top:bottom,left:right].astype(float)
        clr,ok=color_samples[i]
        good=ok&ref_ok&(refs.min(axis=1)>20)&(clr.min(axis=1)>20)&(refs.max(axis=1)<245)&(clr.max(axis=1)<245)
        gain=np.clip(np.median(refs[good]/clr[good],axis=0),.82,1.20) if good.sum()>=50 else np.ones(3)
        corrected=np.uint8(np.clip(cropped*gain,0,255))
        f=tex/f"view_{i}.jpg"
        cv2.imwrite(str(f),np.ascontiguousarray(corrected[:,:,::-1]),[cv2.IMWRITE_JPEG_QUALITY,94])
        face_uv[ids,:,0]=(uv[:,:,0]-left)/(right-left)
        face_uv[ids,:,1]=1-(uv[:,:,1]-top)/(bottom-top)
        textures.append(dict(view=i,file="textures/"+f.name,gain=gain.tolist(),faces=len(ids)))
    ref=cams[3329]
    raw=ref.raw
    aligned=[photo_camera(3329,[raw.width,raw.height,raw.params[0],raw.params[3]],ref.R,ref.t,origin,axes,scale)]
    c=json.loads((AUDIT/"pose_3332.json").read_text())
    aligned.append(photo_camera(3332,[c["raw"]["width"],c["raw"]["height"],c["f"],c["k1"]],c["R"],c["t"],origin,axes,scale))
    np.savez_compressed(PRESENT/"mesh.npz",vertices=V,faces=F,label=label,tex=choice,uv=face_uv)
    write(PRESENT/"scene.json",dict(textures=textures,parts=PARTS,cameras=aligned))
    counts={p:int((label==j).sum()) for j,p in enumerate(PARTS)}
    write(AUDIT/"appearance.json",dict(faces_by_part=counts,faces_without_texture=int((choice<0).sum()),
          texture_views=[int(s["view"]) for s in textures if s],holdout_used_for_texture=False,
          baked_source_exposure=True,short_range_exterior_surface=True))
    print("APPEARANCE",counts,"untextured",int((choice<0).sum()),flush=True)


if __name__=="__main__": main()
