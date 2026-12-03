"""Grids on source-image copies for manually locating the documented fracture boundaries."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json

root=Path(__file__).resolve().parent
photos=Path("/root/autodl-tmp/schoettler_h5_v1/originals")
selections={3329:(250,170,485,427),3330:(0,0,249,530),3319:(165,85,346,417),
            3326:(70,25,308,562),3332:(70,40,322,455),3460:(177,31,285,501),3461:(202,9,308,540)}
dest=root/"work/grids"
dest.mkdir(exist_ok=True,parents=True)
for ident,box in selections.items():
    with Image.open(photos/f"IMG_{ident}.jpg") as im:
        width=800 if im.width>im.height else 400
        h=round(im.height*width/im.width)
        scaled=im.convert("RGB").resize((width,h),Image.Resampling.LANCZOS)
    patch=scaled.crop(box).resize((2*(box[2]-box[0]),2*(box[3]-box[1])))
    canvas=Image.new("RGB",(patch.width+40,patch.height+23),"white")
    canvas.paste(patch,(40,23))
    over=Image.new("RGBA",canvas.size,(0,0,0,0)); d=ImageDraw.Draw(over)
    for x in range((box[0]+9)//10*10,box[2],10):
        pos=(x-box[0])*2+40
        d.line((pos,23,pos,canvas.height),fill=(50,222,255,78 if x%20==0 else 38),width=1)
        if x%20==0: d.text((pos-8,5),str(x),fill=(25,38,50,255))
    for y in range((box[1]+9)//10*10,box[3],10):
        pos=(y-box[1])*2+23
        d.line((40,pos,canvas.width,pos),fill=(255,213,70,85 if y%20==0 else 41),width=1)
        if y%20==0: d.text((3,pos-6),str(y),fill=(25,38,50,255))
    canvas=Image.alpha_composite(canvas.convert("RGBA"),over).convert("RGB")
    canvas.save(dest/f"grid_{ident}.jpg",quality=90)
