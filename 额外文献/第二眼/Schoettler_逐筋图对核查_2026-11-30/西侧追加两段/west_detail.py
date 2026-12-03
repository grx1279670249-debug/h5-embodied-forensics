"""Export legible west-face reference areas from the original photos to inspect grid and bars."""
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

indir,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True)
font=ImageFont.truetype("DejaVuSans.ttf",14)
pieces=[(3367, (65,245,280,440), 2.8),(3368,(15,300,350,470),2.5),
        (3368,(0,18,399,115),2.0),(3543,(110,220,255,410),2.6),
        (3542,(125,195,272,420),2.6),(3350,(140,90,650,420),1.25)]
for ix,(item,box,zoom) in enumerate(pieces):
    im=Image.open(indir/f"IMG_{item}.jpg")
    base_w=400 if im.height>im.width else 800
    base_h=600 if im.height>im.width else 533
    x0,y0,x1,y1=box
    rect=(round(x0*im.width/base_w),round(y0*im.height/base_h),round(x1*im.width/base_w),round(y1*im.height/base_h))
    thumb=im.crop(rect).resize((round((x1-x0)*zoom),round((y1-y0)*zoom)),Image.Resampling.LANCZOS)
    plate=Image.new("RGB",(thumb.width+35,thumb.height+29),"white")
    plate.paste(thumb,(35,29));pen=ImageDraw.Draw(plate)
    for xx in range(((x0+24)//25)*25,x1,25):
        px=35+round((xx-x0)*zoom)
        pen.text((px-10,3),str(xx),font=font,fill="black")
        pen.line((px,19,px,29),fill="black")
    for yy in range(((y0+24)//25)*25,y1,25):
        py=29+round((yy-y0)*zoom)
        pen.text((0,py-8),str(yy),font=font,fill="black")
        pen.line((25,py,35,py),fill="black")
    plate.save(out/f"inspection_{ix}_{item}.jpg",quality=92)
