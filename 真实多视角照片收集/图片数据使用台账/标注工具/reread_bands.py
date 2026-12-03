"""在服务器复读所有有候选几何的可见带。输入仅含当前图；保持实际像素和原回执。"""
import hashlib
import json
import math
from pathlib import Path
from PIL import Image,ImageDraw
from run_blind import PLATE_ROOT,fit_into,image_digest,predict

ROOT=Path("/root/autodl-tmp/final_embodied_AI/photo_annotation_20261203")
WEIGHTS=Path("/root/autodl-tmp/forensics-models/photo-prelabel-qwen25vl3b")
PROMPT="""Observe just the highlighted area of this concrete specimen. Left shows its location on the original image. The uncolored pixels on the right are exactly that area, enlarged. Evaluate what is VISIBLE in those pixels, not what might exist inside the concrete. Is the area on the column shaft? Identify the cues one at a time: visible crack, missing cover (spall), fraction of visible concrete with missing cover, bare longitudinal steel, identifiable bending of that steel, visible broken steel. A bolt, test cable, paint mark, formwork, or exposed connector alone is not a longitudinal bar. If no relevant steel is visible, its bending and fracture are unknown. Return JSON with named keys: on_target (yes/no/uncertain), readability (full/part/u), crack (y/n/u), spall (y/n/u), spall_extent (0/lt25/25to50/gt50/u), exposed_long (y/n/u), buckled (y/n/u), fractured (y/n/u), cue (short phrase naming the actual visual feature). For the concrete surface, an intact inspected area can be n even if the interior steel is unknown. Do not generalize beyond the visible crop."""
VERSION="single-band-current-pixels-v1-20261203"


def sample(image,geom,index):
    w,h=image.size
    def pt(k):return (geom[k][0]*w/1000,geom[k][1]*h/1000)
    base,up,left,right=(pt(k) for k in ("base","up","left","right"))
    d=math.dist(left,right)
    ax,ay=up[0]-base[0],up[1]-base[1]
    scale=math.hypot(ax,ay);ax/=scale;ay/=scale
    limit=max(((x-base[0])*ax+(y-base[1])*ay)/d for x in (0,w) for y in (0,h))
    low=(0,.5,1,2)[index]
    high=min((.5,1,2,limit)[index],limit)
    if high<=low:return None,None
    def pos(height,side):
        return base[0]+d*(height*ax-side*ay),base[1]+d*(height*ay+side*ax)
    points=[pos(low,-.43),pos(low,.43),pos(high,.43),pos(high,-.43)]
    mask=Image.new("L",image.size);ImageDraw.Draw(mask).polygon(points,fill=255)
    bbox=mask.getbbox()
    if not bbox or min(bbox[2]-bbox[0],bbox[3]-bbox[1])<12 or mask.histogram()[255]<350:
        return None,points
    cut=Image.composite(image,Image.new("RGB",image.size,"#dddddd"),mask).crop(bbox)
    ov=image.copy();ImageDraw.Draw(ov).line(points+[points[0]],fill="#ec8d00",width=max(2,round(min(w,h)/170)))
    ov=fit_into(ov,(380,440))
    # 细节仅等比几何放大，不锐化、填补或生成像素内容。
    factor=min(455/cut.width,440/cut.height,3)
    cut=cut.resize((max(1,round(cut.width*factor)),max(1,round(cut.height*factor))),Image.Resampling.LANCZOS)
    board=Image.new("RGB",(850,460),"white");board.paste(ov,(2,(460-ov.height)//2))
    board.paste(cut,(390+(455-cut.width)//2,(460-cut.height)//2))
    return board,points


def main():
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Qwen25VLChatHandler
    jobs=[json.loads(x) for x in (ROOT/"盲标作业.jsonl").read_text().splitlines()]
    out=ROOT/"band_reread"
    out.mkdir(exist_ok=True)
    handler=Qwen25VLChatHandler(str(WEIGHTS/"mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"),verbose=False)
    llm=Llama(model_path=str(WEIGHTS/"Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"),chat_handler=handler,
              n_gpu_layers=-1,n_threads=3,n_ctx=4096,n_batch=512,seed=20261203,verbose=False)
    for j in jobs:
        if j["kind"]!="P1":continue
        old=json.loads((ROOT/"out_p1_json"/(j["id"]+".json")).read_text())
        if "reading" not in old or j["unit"]=="地震工程_PN3E1":continue
        src=PLATE_ROOT/j["rel_path"];assert image_digest(src)==j["sha256"]
        with Image.open(src) as raw:im=raw.convert("RGB")
        geom=old["geometry"]["parsed"]
        for i in range(4):
            key=f"{j['id']}_H{i+1}";dst=out/(key+".json")
            if dst.exists():continue
            board,points=sample(im,geom,i)
            record=dict(file_id=j["id"],sha256=j["sha256"],band=f"H{i+1}",prompt_version=VERSION,
                        polygon_px=points,encoding="局部遮罩、等比缩放3倍以内、原图概览、JPEG 93",
                        status="crop" if board is not None else "insufficient_or_offframe")
            if board is not None:
                jpg=out/(key+".jpg");board.save(jpg,quality=93)
                record["derivative_sha256"]=image_digest(jpg)
                record["reading"]=predict(llm,PROMPT,board,210)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(record,ensure_ascii=False));tmp.replace(dst)
            print(key,record["status"],flush=True)


if __name__=="__main__":
    main()
