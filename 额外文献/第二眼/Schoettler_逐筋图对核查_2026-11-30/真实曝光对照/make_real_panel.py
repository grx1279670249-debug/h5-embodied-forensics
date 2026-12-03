"""Visualize the same approximate patch under two photographed exposure settings."""
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont


root,out=map(Path,sys.argv[1:])
files=["IMG_3314.jpg","IMG_3315.jpg"]
imgs=[Image.open(root/name).convert("RGB") for name in files]
gray=[cv2.cvtColor(np.array(im),cv2.COLOR_RGB2GRAY) for im in imgs]
sift=cv2.SIFT_create(nfeatures=1400)
keys=[sift.detectAndCompute(im,None) for im in gray]
good=[m for m,n in cv2.BFMatcher().knnMatch(keys[0][1],keys[1][1],k=2) if m.distance<.72*n.distance]
x=np.array([keys[0][0][m.queryIdx].pt for m in good],np.float32)
y=np.array([keys[1][0][m.trainIdx].pt for m in good],np.float32)
H,ok=cv2.findHomography(x,y,cv2.RANSAC,2.)
assert len(good)>400 and ok.sum()>400 and imgs[0].size==imgs[1].size==(400,600)
roi=np.float32([(105,350),(195,350),(195,516),(105,516)])
polys=[roi,cv2.perspectiveTransform(roi.reshape(-1,1,2),H).reshape(-1,2)]
out.parent.mkdir(exist_ok=True)
plate=Image.new("RGB",(800,688),"white")
draw=ImageDraw.Draw(plate);f=ImageFont.truetype("DejaVuSans.ttf",16)
for k,(img,g,poly) in enumerate(zip(imgs,gray,polys)):
    m=np.zeros_like(g)
    cv2.fillConvexPoly(m,np.rint(poly).astype(np.int32),1)
    median=float(np.median(g[m>0]))
    imgdraw=ImageDraw.Draw(img); pts=[tuple(x) for x in poly.tolist()]
    imgdraw.line(pts+[pts[0]],width=2,fill="cyan")
    plate.paste(img,(k*400,33))
    draw.text((5+k*400,8),f'{files[k]} | flash {"on" if k else "off"} | ROI median {median:.0f}',font=f,fill="black")
    print(files[k],median)
draw.text((5,641),"Common region estimated by feature registration; viewpoint and exposure both changed.",font=f,fill="black")
draw.text((5,664),"PEER Lifelines Program / NEES-2010-0987, CC BY-NC-SA 4.0. Regions added.",font=f,fill="black")
plate.save(out,quality=91)
