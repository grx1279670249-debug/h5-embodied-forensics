"""Make inspection sheets and optional labelled comparison crops from original photographs."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only",nargs="*")
    parser.add_argument("--scale",type=int,default=1000)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    source=list(args.source.glob("*.jpg"))
    if args.only:
        source=[p for p in source if p.name in args.only]
    source.sort()
    meta=[]
    tiles=[]
    for f in source:
        with Image.open(f) as im:
            info=im.getexif()
            detailed=info.get_ifd(34665) if 34665 in info else {}
            view=ImageOps.exif_transpose(im).convert("RGB")
            rec={"name":f.name, "raw":list(im.size), "upright":list(view.size),
                 "orientation":info.get(274,1),
                 "time":detailed.get(36867,info.get(306)), "focal_mm":str(detailed.get(37386,""))}
            meta.append(rec)
            view.thumbnail((args.scale,args.scale))
            view.save(args.output/f.name,quality=90)
            view.thumbnail((255,190))
            tiles.append((rec,view))
    for start in range(0,len(tiles),24):
        batch=tiles[start:start+24]; sheet=Image.new("RGB",(1024,220*((len(batch)+3)//4)),"white")
        pen=ImageDraw.Draw(sheet)
        for j,(rec,view) in enumerate(batch):
            x,y=j%4*256,j//4*220
            sheet.paste(view,(x,y));pen.text((x+3,y+193),rec["name"],fill="black")
        sheet.save(args.output/f"sheet_{start//24:02}.jpg",quality=88)
    (args.output/"inspected_views.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
