"""Register new photographs to the frozen sparse map using exterior features only."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sqlite3
import shutil

import cv2
import numpy as np
import pycolmap as pc
from scipy.optimize import least_squares
from PIL import Image, ImageDraw

from reconstruct import ROOT, ORIGINALS, AUDIT, DB, name, info, write

QUERIES={3332:(88,140,259,413),3460:(221,0,277,600),3461:(236,0,302,600)}


def feature_table(conn,table,image_id,dtype):
    h,w,data=conn.execute(f"SELECT rows,cols,data FROM {table} WHERE image_id=?",(image_id,)).fetchone()
    return np.frombuffer(data,dtype=dtype).reshape(h,w)


def k_matrix(f,w,h):
    return np.array([[f,0.,w/2],[0.,f,h/2],[0.,0.,1.]],dtype=float)


def projections(theta,xyz,w,h):
    R=cv2.Rodrigues(theta[:3])[0]
    cam=xyz@R.T+theta[3:6]
    xy=cam[:,:2]/cam[:,2,None]
    radial=1+theta[7]*np.sum(xy*xy,axis=1)
    return np.exp(theta[6])*xy*radial[:,None]+np.array([w/2,h/2])


def execute():
    cv2.setNumThreads(3)
    cv2.setRNGSeed(2504)
    fit=pc.Reconstruction(json.loads((AUDIT/"sparse.json").read_text())["path"])
    qdir=ROOT/"work/pose_matches"
    qdir.mkdir(exist_ok=True)
    qb=ROOT/"work/pose_matches.db"
    maskdir=ROOT/"work/pose_exclusions"
    maskdir.mkdir(exist_ok=True)
    if not qb.exists():
        shutil.copyfile(DB,qb)
    for im in fit.images.values():
        f=qdir/im.name
        if not f.exists(): f.symlink_to(ORIGINALS/im.name)
    for i in QUERIES:
        f=qdir/name(i)
        if not f.exists(): f.symlink_to(ORIGINALS/name(i))
        dep=info(f)
        w=dep["width"]
        mask=Image.new("L",(w,dep["height"]),255)
        ImageDraw.Draw(mask).rectangle(tuple(round(z*w/400) for z in QUERIES[i]), fill=0)
        mask.save(maskdir/(name(i)+".png"))
    ext=pc.FeatureExtractionOptions()
    ext.max_image_size=2100
    ext.num_threads=5
    ext.sift.max_num_features=12500
    reader=pc.ImageReaderOptions()
    reader.mask_path=maskdir
    pc.extract_features(qb,qdir,image_names=[name(k) for k in QUERIES],camera_mode=pc.CameraMode.PER_IMAGE,
                        reader_options=reader,extraction_options=ext,device=pc.Device.cuda)
    options=pc.FeatureMatchingOptions()
    options.guided_matching=True
    options.num_threads=6
    pc.match_exhaustive(qb,matching_options=options,device=pc.Device.cuda)
    with sqlite3.connect(qb) as qc, sqlite3.connect(DB) as fc:
        references=[]
        for im in fit.images.values():
            ids=np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D],dtype=np.int64)
            references.append((im.image_id,ids))
        for ident,box in QUERIES.items():
            tag=name(ident); query_id=qc.execute("select image_id from images where name=?",(tag,)).fetchone()[0]
            dep=info(qdir/tag); w,h=dep["width"],dep["height"]
            xy=feature_table(qc,"keypoints",query_id,np.float32)[:,:2]
            prw=800 if w>h else 400
            raw=xy/(w/prw)
            outside=~((raw[:,0]>=box[0])&(raw[:,0]<=box[2])&(raw[:,1]>=box[1])&(raw[:,1]<=box[3]))
            votes=defaultdict(list)
            for refid,ids in references:
                pairid=min(refid,query_id)*2147483647+max(refid,query_id)
                pair=qc.execute("SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=?",(pairid,)).fetchone()
                if not pair or pair[0]==0: continue
                matches=np.frombuffer(pair[2],np.uint32).reshape(pair[0],pair[1])
                if refid>query_id: matches=matches[:,::-1]
                for refkey,qkey in matches:
                    if ids[refkey]>=0 and outside[qkey]:
                        votes[int(qkey)].append(int(ids[refkey]))
            pairs=[]
            for idx,items in votes.items():
                counts=Counter(items)
                win,n=counts.most_common(1)[0]
                pairs.append((-n,idx,win))
            used=set(); out=[]
            for _,i,pid in sorted(pairs):
                if pid in used: continue
                used.add(pid);out.append((i,pid))
            ids=np.array([t[1] for t in out])
            X=np.array([fit.points3D[v].xyz for v in ids])
            u=np.array([xy[t[0]] for t in out],dtype=float)
            validation=(ids%5)==0
            X0,u0 = X[~validation],u[~validation]
            f=dep["f_prior_px"]
            K=k_matrix(f,w,h)
            success,rv,tv,inliers=cv2.solvePnPRansac(X0,u0,K,None,iterationsCount=6000,
                reprojectionError=7.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if not success or len(inliers)<30: raise RuntimeError(f"Could not resect {tag}")
            theta=np.r_[rv.ravel(),tv.ravel(),np.log(f),0.]
            keep=np.zeros(len(X0),bool);keep[inliers.ravel()]=True
            def solve(initial,mask):
                def fun(p):
                    return np.r_[(projections(p,X0[mask],w,h)-u0[mask]).ravel(),(p[6]-np.log(f))/.15,p[7]/.3]
                return least_squares(fun,initial,loss="soft_l1",f_scale=1.5,max_nfev=110).x
            for limit in (5.,3.5,3.0):
                theta=solve(theta,keep)
                keep=np.linalg.norm(projections(theta,X0,w,h)-u0,axis=1)<limit
            theta=solve(theta,keep)
            e=np.linalg.norm(projections(theta,X,w,h)-u,axis=1)
            val=e[validation]
            R=cv2.Rodrigues(theta[:3])[0]; t=theta[3:6]
            data=dict(name=tag,raw=dep,R=R.tolist(),t=t.tolist(),f=float(np.exp(theta[6])),
                      k1=float(theta[7]),exclusion_box_preview=box,preview_width=prw,
                      fit_correspondences=len(X0),fit_inliers=int(keep.sum()),fit_median=float(np.median(e[~validation][keep])),
                      unused_match_count=len(val),unused_under_3px=int(np.sum(val<3)),
                      unused_all_median_px=float(np.median(val)),unused_all_p90_px=float(np.percentile(val,90)),
                      center=(-R.T@t).tolist())
            assert len(val)>25 and np.sum(val<3)>15
            write(AUDIT/f"pose_{ident}.json",data)
            print("POSE_ONLY_OK",tag,data["fit_inliers"],len(val),data["unused_all_median_px"],flush=True)


if __name__=="__main__":
    execute()
