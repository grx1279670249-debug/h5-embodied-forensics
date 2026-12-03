"""Find repeatable local image features around a nominated bar; not a bar classifier."""
import csv
import math
import sys
from pathlib import Path
import cv2
import numpy as np

root=Path(sys.argv[1])
out=Path(sys.argv[2])
ref=sys.argv[3]
xy=np.array([float(sys.argv[4]),float(sys.argv[5])])
sift=cv2.SIFT_create(nfeatures=2200)
matcher=cv2.BFMatcher(cv2.NORM_L2)
cv2.setNumThreads(1)
def describe(path):
    image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None,None
    kp,des=sift.detectAndCompute(image,None)
    return np.array([k.pt for k in kp],dtype=np.float32),des

def compare(p1,d1,path):
    p,d=describe(path)
    if d is None or len(d)<3: return
    good=[m for m,n in matcher.knnMatch(d1,d,k=2) if m.distance < .72*n.distance]
    if len(good)<12: return
    a=np.array([p1[m.queryIdx] for m in good]);b=np.array([p[m.trainIdx] for m in good])
    H,inlier=cv2.findHomography(a,b,cv2.RANSAC,3.)
    if H is None:return
    h=inlier.ravel().astype(bool)
    if h.sum()<12:return
    local=(np.linalg.norm(a-xy,axis=1)<78)
    if (local&h).sum()<3:return
    loc3=np.r_[xy,1.];proj=H @ loc3
    if abs(proj[2])<1e-9:return
    dx,dy=proj[:2]/proj[2]
    src=np.array(list(zip(a[local&h].tolist(),b[local&h].tolist())))
    return (path.name,len(good),int(h.sum()),int((local&h).sum()),round(dx,1),round(dy,1),
            round(float(np.median(np.linalg.norm(src[:,0,:]-xy,axis=1))),1))

p1,d1=describe(root/ref)
found=[]
for path in sorted(root.glob("*.jpg")):
    if path.name==ref:continue
    row=compare(p1,d1,path)
    if row is not None:found.append(row)
with out.open("w") as f:
    w=csv.writer(f);w.writerow(("candidate","matched","planar_model_inliers","local_inliers",
                                "approx_x","approx_y","median_local_distance_px"))
    w.writerows(sorted(found,key=lambda row:-row[3]))
