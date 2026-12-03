"""项目服务器逐图运行预标注。每次清空会话，模型不接收路径、组号、报告或后续阶段。"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

from PIL import Image, ImageDraw


P1_GEOMETRY = """This is one inspection photograph of an RC test column. No other observation is available. The column axis may be horizontal in this image. Locate ONLY geometry in the original photograph. Coordinates are integers 0..1000 relative to the frame, x right, y down. Return one JSON object with keys base, up, left, right, quality, reason. base is a point on the actual column-footing interface near the axis. up is a point clearly farther along the shaft from the footing. left and right are opposite OUTER SILHOUETTE edges of the full nominal shaft across its width near the base at the same axial station. Never use the frame edges, steel fuse neck, foreground threaded rods, or footing width for the scale. If the base, full reference width, or column axis cannot actually be located, return quality "absent" and null points. A credible but projected 2-D width is "approx", not metrology. A clearly visible in-plane calibrated scale could be "clear". Each point is [x,y], or null. Give a short reason. No disease labels."""
P1_READ = """Read one inspection photograph with candidate height bands H1, H2, H3, H4 from the FIRST visible base along the column, cut at 0.5, 1 and 2 nominal column widths. The colored lines and numbers were added to a copy and are approximate. If line positions, target location or perspective are unusable, leave the relevant band unknown. Do not use facts about tests, damage progression, or other images. Never infer unseen subsurface condition. Painted writing, cables, gauges, bolts, loose hoops and threaded fixture rods do not establish damage of the target. In some test columns a fuse or neck was exposed by design; do not confuse it with damage to a longitudinal bar. Inspect only the actual visible surface in each band. Return JSON with four keys H1,H2,H3,H4. Each value is an array of exactly seven codes in this order: [readability, crack, spall, spall_fraction, exposed_longitudinal_bar, visible_bent_longitudinal_bar, fractured_longitudinal_or_hoop]. Readability is full or part or u. Damage fields are y/n/u. Spall_fraction is 0, lt25, 25to50, gt50, or u. Use n only if you can inspect the relevant object. If no longitudinal bar/contour is visible its bending is u. If no actual steel continuity can be assessed then fracture is u. If a band is out of frame all seven fields are u. Check each band separately. Return only JSON."""
P3_READ = """Inspect these two observations A and B of a concrete bridge surface. The top row is context, the bottom row is a crop of the respective candidate region. The boxes are navigation aids. Decide only if the same physical damage PATCH can be established using stable landmarks across the views. Similar coloration or both being labeled candidates is insufficient. A clearly different neighboring patch can be no. If detail is small, repetitive or lacks matching geometry answer uncertain. State one or two specific matched or conflicting visible landmarks, preferably in Chinese. Count distinct longitudinal bars in B only if distinguishable and demonstrably longitudinal; otherwise null. Return one JSON object: {"same":"yes|no|uncertain","landmarks":"...","bars":null or integer}. Do not infer buckling or any earthquake diagnosis."""
P1_VIEW = """There is no reliable registration to a column height band in this image. Read ONLY the visible concrete surface in the whole image. Use y/n/u for visible crack, cover spalling, exposure of a longitudinal bar, bending of an identifiable longitudinal bar, and steel fracture. Use u for unseen or unclear steel, not n. Do not call cables, bolts, test fixtures or projecting designed connectors buckled reinforcement. Do not infer depth or loading history. Return only JSON: {"crack":"y/n/u","spall":"y/n/u","exposed_long":"y/n/u","buckled":"y/n/u","fractured":"y/n/u","note":"brief visual basis"}. These are whole-image triage suggestions only."""
VERSION="geom-band-id-v2-20261203"
COLORS=("#0b5cc2","#ab2490","#d46000","#157a43")
PLATE_ROOT=Path("/root/autodl-tmp/real_multiview_20261202/nied/delivery")
# 首阶段开发试件两幅图的独立候选坐标。固定于接触后续阶段前；均需人工核对透视尺度。
PILOT_POINTS={
    "F-4bc8294272d9":dict(base=[135,476],up=[820,520],left=[248,233],right=[248,712],quality="approx"),
    "F-79029bc99e2d":dict(base=[121,558],up=[800,585],left=[373,320],right=[373,821],quality="approx"),
}


def image_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def fit_into(image,size):
    copy=image.copy()
    copy.thumbnail(size,Image.Resampling.LANCZOS)
    return copy


def review_panel(job, source, out):
    overview_size=(432,260)
    detail_size=(432,352)
    board=Image.new("RGB",(884,654),"white")
    draw=ImageDraw.Draw(board)
    for i,key in enumerate(("ref","view")):
        v=job[key]
        p=source/v["rel_path"]
        if image_digest(p)!=v["sha256"]:
            raise ValueError(f"源片 SHA 不符：{v['file_id']}")
        with Image.open(p) as original:
            im=original.convert("RGB")
        w,h=im.size
        x0,y0,x1,y1=[n*s for n,s in zip(v["box"],(w,h,w,h))]
        cx,cy=(x0+x1)/2,(y0+y1)/2
        span=max(190,2.45*max(x1-x0,y1-y0))
        detail=im.crop((max(0,int(cx-span/2)),max(0,int(cy-span/2)),
                        min(w,math.ceil(cx+span/2)),min(h,math.ceil(cy+span/2))))
        ov=fit_into(im,overview_size)
        small=ImageDraw.Draw(ov)
        pts=[n*s for n,s in zip(v["box"],(ov.width,ov.height,ov.width,ov.height))]
        small.rectangle(pts,outline="#f7af31",width=2)
        left=4+i*444
        draw.text((left+3,3),"A" if i==0 else "B",fill="black")
        board.paste(ov,(left,25))
        detail=fit_into(detail,detail_size)
        board.paste(detail,(left+(432-detail.width)//2,292))
    board.save(out,quality=93)
    return board


def public_image(image):
    im=fit_into(image,(980,980))
    buf=io.BytesIO()
    im.save(buf,format="JPEG",quality=93)
    return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def predict(llm,prompt,im,limit):
    res=llm.create_chat_completion(messages=[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":public_image(im)}},{"type":"text","text":prompt}]}],
        temperature=0,max_tokens=limit)
    raw=res["choices"][0]["message"]["content"]
    try:
        parsed=json.JSONDecoder().raw_decode(raw[raw.index("{"):])[0]
    except (TypeError,ValueError,AttributeError):
        parsed=None
    return {"parsed":parsed,"raw":raw,"finish_reason":res["choices"][0]["finish_reason"]}


def ready_pairs(jobs, source, out):
    """发布方取件与复核可并行。只有两个原文件均已原子落盘的图对才进入模型。"""
    pending=[j for j in jobs if not (out/(j["id"]+".json")).is_file()]
    last=time.monotonic()
    while pending:
        ready=[j for j in pending if all((source/j[k]["rel_path"]).is_file() for k in ("ref","view"))]
        if not ready:
            if time.monotonic()-last>1200:
                raise TimeoutError(f"仍缺 {len(pending)} 个图对的完整原片")
            time.sleep(5)
            continue
        for j in ready:
            yield j
            pending.remove(j)
            last=time.monotonic()


def band_overlay(image,geometry):
    """投影宽度代理只用作辅助。不同于已标定的三维高度。"""
    if not isinstance(geometry,dict) or geometry.get("quality") not in {"clear","approx"}:
        return None
    w,h=image.size
    points=[]
    for field in ("base","up","left","right"):
        point=geometry.get(field)
        if not isinstance(point,list) or len(point)!=2 or not all(type(v) in (int,float) and 0<=v<=1000 for v in point):
            return None
        points.append((point[0]*w/1000,point[1]*h/1000))
    base,up,left,right=points
    dx,dy=up[0]-base[0],up[1]-base[1]
    axis=math.hypot(dx,dy)
    if axis<0.10*min(w,h):
        return None
    dx,dy=dx/axis,dy/axis
    sx,sy=right[0]-left[0],right[1]-left[1]
    length=math.hypot(sx,sy)
    if length<0.06*min(w,h) or abs(sx*dx+sy*dy)>0.40*length:
        return None
    target=image.copy()
    draw=ImageDraw.Draw(target)
    draw.line([left,right],fill="#47dedd",width=3)
    for step,q in enumerate((0,.5,1,2)):
        x,y=base[0]+dx*length*q,base[1]+dy*length*q
        cx,cy=-dy*length*.57,dx*length*.57
        draw.line([(x-cx,y-cy),(x+cx,y+cy)],fill=COLORS[step],width=3)
        tx,ty=x+.3*cx+dx*length*.08,y+.3*cy+dy*length*.08
        if 0<=tx<w-22 and 0<=ty<h-14:
            draw.rectangle((tx,ty,tx+21,ty+14),fill="white")
            draw.text((tx+1,ty),f"H{step+1}",fill=COLORS[step])
    return target


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--input-root",type=Path,required=True);ap.add_argument("--model-dir",type=Path,required=True)
    ap.add_argument("--kind",choices=["P1","P3"],required=True)
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--partition",type=int,choices=[0,1],default=None,
                    help="两个顺序队列按整件试件分配，同一试件不跨队列。")
    args=ap.parse_args()
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Qwen25VLChatHandler
    jobs=[json.loads(l) for l in args.jobs.read_text().splitlines() if l]
    jobs=[j for j in jobs if j["kind"]==args.kind]
    if args.partition is not None:
        if args.kind!="P1":
            raise ValueError("只对 P1 整件分队列")
        from collections import Counter
        counts=Counter(j["unit"] for j in jobs)
        partitions=[set(),set()]
        loads=[0,0]
        for unit in sorted(counts,key=lambda u:(-counts[u],u)):
            idx=0 if loads[0]<=loads[1] else 1
            partitions[idx].add(unit);loads[idx]+=counts[unit]
        jobs=[j for j in jobs if j["unit"] in partitions[args.partition]]
    if args.limit:jobs=jobs[:args.limit]
    args.out.mkdir(parents=True,exist_ok=True)
    previews=args.out/(args.kind+"定位副本")
    previews.mkdir(exist_ok=True)
    handler=Qwen25VLChatHandler(str(args.model_dir/"mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"),verbose=False)
    llm=Llama(model_path=str(args.model_dir/"Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"),n_gpu_layers=-1,
              n_ctx=4096,n_batch=512,n_threads=3,seed=20261203,chat_handler=handler,verbose=False)
    queue=ready_pairs(jobs,args.input_root,args.out) if args.kind=="P3" else jobs
    for job in queue:
        output=args.out/(job["id"]+".json")
        if output.exists():
            continue
        rec={"id":job["id"],"kind":args.kind,"prompt_version":VERSION,"start":time.time(),
             "serialization":"unconstrained-json-v1"}
        if args.kind=="P3":
            im=review_panel(job,args.input_root,previews/(job["id"]+".jpg"))
            rec["source_sha256"]=[job["ref"]["sha256"],job["view"]["sha256"]]
            rec["reading"]=predict(llm,P3_READ,im,180)
        else:
            path=PLATE_ROOT/job["rel_path"]
            if image_digest(path)!=job["sha256"]:
                raise ValueError(f"源片 SHA 不符：{job['id']}")
            with Image.open(path) as raw:
                im=raw.convert("RGB")
            rec["source_sha256"]=job["sha256"]
            if job["id"] in PILOT_POINTS:
                rec["geometry"]={"parsed":PILOT_POINTS[job["id"]],"source":"Codex GPT-6 visual pilot, original pixels, geometry draft only"}
            else:
                rec["geometry"]=predict(llm,P1_GEOMETRY,im,240)
            overlay=band_overlay(im,rec["geometry"]["parsed"])
            if overlay is not None:
                overlay.save(previews/(job["id"]+".png"))
                rec["reading"]=predict(llm,P1_READ,overlay,240)
            else:
                rec["whole_view_only"]=predict(llm,P1_VIEW,im,140)
        rec["finished"]=time.time()
        temp=output.with_suffix(".tmp")
        temp.write_text(json.dumps(rec,ensure_ascii=False),encoding="utf-8")
        os.replace(temp,output)
        print(job["id"],round(rec["finished"]-rec["start"],2),flush=True)


if __name__=="__main__":
    main()
