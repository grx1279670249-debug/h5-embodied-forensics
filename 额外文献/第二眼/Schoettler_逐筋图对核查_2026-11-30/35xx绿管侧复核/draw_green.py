"""Create a visual audit key from archived previews; preserve originals for blinded reading."""
from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw, ImageFont


key, previews, out=map(Path,sys.argv[1:])
data=json.loads(key.read_text())
colors=["#de2646","#087dd1","#078744"]
canvas=Image.new("RGB",(1000,760),"white")
d=ImageDraw.Draw(canvas)
font=ImageFont.truetype("DejaVuSans.ttf",17)
small=ImageFont.truetype("DejaVuSans.ttf",13)
for order,view in enumerate(data["views"][:3]):
    im=Image.open(previews/view["file"]).convert("RGB")
    assert im.size==(view["width"],view["height"])
    dr=ImageDraw.Draw(im)
    for j,pt in enumerate(view["points"]):
        if pt is None:continue
        x,y=pt
        dr.ellipse((x-13,y-13,x+13,y+13),outline=colors[j],width=4)
        dr.rectangle((x+12,y-25,x+46,y-5),fill="white")
        dr.text((x+14,y-24),f"E{j+1}",font=font,fill=colors[j])
    x=0 if order==0 else 500
    y=0 if order<2 else 374
    d.text((x+8,y+10),view["file"]+" | "+view["time"],font=font,fill="black")
    canvas.paste(im.resize((500,333),Image.Resampling.LANCZOS),(x,y+38))
d.text((10,430),"Same site and date, East face, after EQ10",font=font,fill="black")
d.text((10,469),"E1 / E2: adjacent bar ends beside green rods",font=font,fill="black")
d.text((10,506),"E3: bar end at the foot, below the hoop pair",font=font,fill="black")
d.text((10,552),"Colors identify locations across views.",font=font,fill="black")
d.text((10,582),"Reference key for adjudication; hide in a blind test.",font=small,fill="black")
d.text((10,730),"Source: PEER Lifelines Program / NEES-2010-0987, CC BY-NC-SA 4.0. Annotations added.",font=small,fill="black")
canvas.save(out,quality=92)
