"""Compare the reserved photograph to the rendered material outlines, and make a paired plate."""
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage

ROOT=Path(__file__).resolve().parent
INP=ROOT/"work/scene_input"
OUT=ROOT/"renders"
EV=ROOT/"evidence"


def font(sz):
    for fn in (ROOT/"work/panel_zh.otf",Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if fn.exists(): return ImageFont.truetype(str(fn),sz,index=2 if fn.suffix==".ttc" else 0)
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",sz)


def composite(p):
    rgba=Image.open(p).convert("RGBA")
    base=Image.new("RGBA",rgba.size,(52,57,60,255))
    return Image.alpha_composite(base,rgba).convert("RGB")


def boundary(mask):
    return mask & ~ndimage.binary_erosion(mask)


def main():
    ids=np.array(Image.open(OUT/"held_object_ids.png").convert("RGBA"))
    photo=np.array(Image.open(INP/"photo_3332.jpg").convert("RGB"))
    diagnostic=photo.copy()
    values={}
    manual_masks=[]; rendered_masks=[]
    for k,part in enumerate(("upper","lower")):
        manual=np.array(Image.open(INP/f"check_{part}.png"))>127
        measured=(ids[:,:,k]>120)&(ids[:,:,1-k]<50)&(ids[:,:,3]>100)
        inter=(manual&measured).sum(); union=(manual|measured).sum()
        bm,bp=boundary(manual),boundary(measured)
        bm_err=ndimage.distance_transform_edt(~bp)[bm]
        bp_err=ndimage.distance_transform_edt(~bm)[bp]
        centroid=np.array(ndimage.center_of_mass(manual))-np.array(ndimage.center_of_mass(measured))
        values[part]=dict(iou=float(inter/union),manual_coverage=float(inter/manual.sum()),
                model_precision=float(inter/measured.sum()),centroid_offset_px=float(np.linalg.norm(centroid)),
                symmetric_boundary_median_px=float(np.median(np.r_[bm_err,bp_err])),
                symmetric_boundary_p90_px=float(np.percentile(np.r_[bm_err,bp_err],90)),
                manual_pixels=int(manual.sum()),rendered_pixels=int(measured.sum()))
        for mask,col in ((manual,(42,231,222)),(measured,(255,146,45))):
            contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(diagnostic,[max(contours,key=cv2.contourArea)],-1,col,2,cv2.LINE_AA)
        manual_masks.append(manual);rendered_masks.append(measured)
    def largest(mask):
        labels,n=ndimage.label(mask)
        counts=np.bincount(labels.ravel());counts[0]=0
        return labels==counts.argmax()
    def gaps(pair,cols):
        up,lo=map(largest,pair);v=[]
        for x in cols:
            a=np.flatnonzero(up[:,x]);b=np.flatnonzero(lo[:,x])
            if len(a) and len(b): v.append(b.min()-a.max()-1)
        return float(np.median(v)),len(v)
    common=np.flatnonzero(manual_masks[0].any(axis=0)&manual_masks[1].any(axis=0))
    cols=common[len(common)//4:3*len(common)//4]
    values["central_projected_clearance"]=dict(manual=gaps(manual_masks,cols),model=gaps(rendered_masks,cols),
            note="Median image-vertical clearance between largest upper/lower components, central half of common annotated columns; pixels on the 840x840 crop.")
    def nearest(pair):
        upper,lower=map(largest,pair)
        dist=ndimage.distance_transform_edt(~upper)
        return float(dist[lower].min())
    values["nearest_outline_spacing"]=dict(manual_px=nearest(manual_masks),model_px=nearest(rendered_masks),
        note="Descriptive supplement: shortest Euclidean distance between the two largest visible material components. Not a physical separation in mm.")
    values["frame_px"]=[840,840]
    (EV/"reserved_view_check.json").write_text(json.dumps(values,indent=2)+"\n")
    Image.fromarray(diagnostic).save(OUT/"held_outline.jpg",quality=94)
    margin=36; side=475; sep=22
    sheet=Image.new("RGB",(2*margin+2*side+sep,1180),(248,247,244))
    draw=ImageDraw.Draw(sheet)
    draw.text((margin,12),"Schoettler 04　东侧纵筋断口",font=font(32),fill="#18272e")
    for x,label in ((margin,"现场原照片"),(margin+side+sep,"三维模型回投")):
        draw.text((x,73),label,font=font(20),fill="#31434c")
    for line,(i,file,desc) in enumerate([(3329,"fit_3329.png","IMG 3329　参与重建的正面机位"),(3332,"reserved_3332.png","IMG 3332　保留检查的斜侧机位")]):
        y=107+line*521
        left=Image.open(INP/f"photo_{i}.jpg").convert("RGB")
        for x,val in ((margin,left),(margin+side+sep,composite(OUT/file))):
            sheet.paste(val.resize((side,side),Image.Resampling.LANCZOS),(x,y))
        draw.text((margin,y+side+4),desc,font=font(17),fill="#334750")
    draw.text((margin,1139),"深灰区域为模型缺面或裁切边界。原图与派生模型：PEER Lifelines Program，CC BY-NC-SA 4.0。",font=font(15),fill="#4d6068")
    sheet.save(ROOT/"原照与模型对照.jpg",quality=91,optimize=True)
    print("HELD_MASK_SCORE",json.dumps(values),flush=True)


if __name__=="__main__": main()
