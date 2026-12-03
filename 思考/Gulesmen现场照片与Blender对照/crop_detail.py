"""Crop the same central group in each panel. Coordinates refer to original-photo pixels."""
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont
from math import floor
root=Path(__file__).resolve().parent
targets=[
 ('Published photograph', 'reference.png', (198,105,322,332)),
 ('Matched camera', 'matched.png', (198,105,322,332)),
 ('Camera +30 degrees', 'side.png', (183,105,307,332))]
scale=2.0
w,h=round(124*scale),round(227*scale)
header,gutter,margin=48,12,12
im=Image.new('RGB',(w*3+2*gutter+2*margin, h+header+margin),'#f2f1ec')
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
draw=ImageDraw.Draw(im)
for i,(label,filename,box) in enumerate(targets):
    src=Image.open(root/filename).convert('RGB')
    k=src.width/499.
    crop=src.crop(tuple(round(c*k) for c in box))
    x=margin+i*(w+gutter)
    draw.text((x,header*.5),label,font=font,anchor='lm',fill='#263941')
    im.paste(crop.resize((w,h),Image.Resampling.LANCZOS),(x,header))
im.save(root/'detail.jpg',quality=95,subsampling=0)
