"""Look for repeat-like real photographs with changed camera exposure or flash."""
import csv
import datetime
import functools
import math
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image


def photo(path):
    with Image.open(path) as im:
        ex=im.getexif().get_ifd(34665)
        t=ex.get(36867)
        if not t or not all(ex.get(k) for k in (33434,33437,34855,37386)):return
        return dict(file=path.name, time=datetime.datetime.strptime(t,"%Y:%m:%d %H:%M:%S"),
                    t=float(ex[33434]),f=float(ex[33437]),iso=int(ex[34855]),
                    fl=float(ex[37386]), flash=int(ex[37385])&1 if 37385 in ex else None)


def main():
    raw,display,out=map(Path,sys.argv[1:])
    original = sorted(raw.glob("IMG_*.jpg"))
    cv2.setNumThreads(1)
    sift=cv2.SIFT_create(nfeatures=1400)
    match=cv2.BFMatcher(cv2.NORM_L2)
    @functools.lru_cache(32)
    def features(f):
        g=cv2.imread(str(display/f),cv2.IMREAD_GRAYSCALE)
        kp,d=sift.detectAndCompute(g,None)
        return g,np.array([k.pt for k in kp],dtype=np.float32),d
    ins=[r for p in original if (r:=photo(p))]
    rows=[]
    for i,a in enumerate(ins):
        for b in ins[i+1:i+5]:
            delta=(b["time"]-a["time"]).total_seconds()
            if not 0<=delta<=30 or abs(math.log(b["fl"]/a["fl"]))>.12:continue
            gain=lambda p:p["t"]*p["iso"]/p["f"]**2
            ev=math.log2(gain(b)/gain(a))
            if a["flash"]==b["flash"] and abs(ev)<.65: continue
            g,ka,da=features(a["file"]);h,kb,db=features(b["file"])
            if da is None or db is None or g.shape!=h.shape: continue
            pairs=[m for m,n in match.knnMatch(da,db,k=2) if m.distance<.72*n.distance]
            if len(pairs)<20: continue
            x=np.array([ka[m.queryIdx] for m in pairs]);y=np.array([kb[m.trainIdx] for m in pairs])
            H,v=cv2.findHomography(x,y,cv2.RANSAC,2.)
            if H is None or v is None:continue
            v=v.ravel().astype(bool)
            if sum(v)<20: continue
            aligned=cv2.warpPerspective(g,H,(h.shape[1],h.shape[0]))
            valid=cv2.warpPerspective(np.ones_like(g),H,(h.shape[1],h.shape[0]))>0
            drift=np.median(np.linalg.norm(x[v]-y[v],axis=1))
            def cv(k): return float(np.median(k[valid]))
            rows.append([a["file"],b["file"],delta,a["fl"],b["fl"],a["flash"],b["flash"],
                         round(ev,2),len(pairs),int(v.sum()),round(v.mean(),3),round(float(drift),1),
                         round(float(valid.mean()),3),cv(aligned),cv(h)])
    with out.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["first","second","seconds","focal1_mm","focal2_mm","flash1",
        "flash2","log2_camera_exposure_ratio","matches","inliers_2px","inlier_fraction",
        "median_image_displacement_px","warped_overlap_fraction","common_gray_first","common_gray_second"])
        w.writerows(sorted(rows,key=lambda r:(-r[10],r[11])))


if __name__=="__main__":
    main()
