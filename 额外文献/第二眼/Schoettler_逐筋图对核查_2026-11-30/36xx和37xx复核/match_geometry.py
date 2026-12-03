"""Measure changes of framing and local image registration across real archived originals."""
import itertools, json
from pathlib import Path
import cv2
import numpy as np

base=Path(__file__).parent
raw=base/'raw' if (base/'raw').is_dir() else base.parent/'原始选片'/'EQ10'
preview_dir=base/'preview' if (base/'preview').is_dir() else base.parent/'EQ10_官方预览'
cv2.setRNGSeed(382734)
detector=cv2.SIFT_create(10000)
features={}
def get(n):
    if n not in features:
        img=cv2.imread(str(raw/f'IMG_{n}.jpg'),cv2.IMREAD_GRAYSCALE)
        preview=cv2.imread(str(preview_dir/f'IMG_{n}.jpg'),cv2.IMREAD_GRAYSCALE)
        assert img is not None and preview is not None
        img=cv2.resize(img,None,fx=.7,fy=.7,interpolation=cv2.INTER_AREA)
        k,fd=detector.detectAndCompute(img,None)
        # Express keypoints in the display coordinate system of the official preview.
        xy=np.float32([t.pt for t in k])*[preview.shape[1]/img.shape[1],preview.shape[0]/img.shape[0]]
        features[n]=xy,fd,preview.shape
    return features[n]

def compare(a,b):
    xa,fa,sa=get(a);xb,fb,sb=get(b)
    bf=cv2.BFMatcher(cv2.NORM_L2)
    def matches(x,y):
        return {u.queryIdx:u.trainIdx for u,v in bf.knnMatch(x,y,k=2) if u.distance<.72*v.distance}
    ab=matches(fa,fb);ba=matches(fb,fa)
    ii=np.int32([[i,j] for i,j in ab.items() if ba.get(j)==i])
    A=xa[ii[:,0]].astype('float32');B=xb[ii[:,1]].astype('float32')
    F,mask=cv2.findFundamentalMat(A,B,cv2.FM_RANSAC,1.2,.999,10000)
    H,m=cv2.findHomography(A,B,cv2.RANSAC,2.0,maxIters=10000)
    repro=cv2.perspectiveTransform(A[:,None,:],H)[:,0,:]
    resid=np.linalg.norm(B-repro,axis=1)
    if F is None or mask is None: return {}
    ep=mask.ravel().astype(bool)
    rows=np.c_[A[ep],B[ep],resid[ep]]
    return dict(a=a,b=b,shape=[sa,sb],mutual=len(A),H_inliers=int(m.sum()),F_inliers=int(ep.sum()),
        H_residual_quantiles_on_F_inliers=np.round(np.quantile(resid[ep],[0,.25,.5,.75,.95,1]),2).tolist(),
        matched_pts_and_H_error=np.round(rows,2).tolist())

results=[compare(a,b) for trip in [(3702,3703,3704),(3730,3732,3733)] for a,b in itertools.combinations(trip,2)]
(base/'registration.json').write_text(json.dumps(results))
for r in results:
    print({k:v for k,v in r.items() if k!='matched_pts_and_H_error'})
