"""Display one preselected 14 mm geometry from each obstruction level, for audit only."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 320, 269


def main():
    cases = json.loads((ROOT/"sensor/evaluation/truth.json").read_text())["cases"]
    reference = [c for c in cases if c["amplitude_mm"]==14 and c["replicate"]==1]
    order = {"low":0,"mid":1,"high":2}
    cases = sorted(reference,key=lambda c:order[c["occlusion"]])
    assert len(cases)==3
    # All depth tiles use axial depth and exactly the same display range.
    canvas = Image.new("RGB",(3*WIDTH, 45+3*(HEIGHT+30)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf",16)
    for col,label in enumerate(("First image / 0 deg","Second image / 30 deg","30 deg / high-noise depth")):
        draw.text((10+col*WIDTH,10),label,font=font,fill="black")
    for row,c in enumerate(cases):
        y = 45+row*(HEIGHT+30)
        loc = ROOT/"sensor/public"/c["case_id"]
        for col,shot in enumerate(("front","side")):
            with Image.open(loc/f"{shot}.png") as original:
                canvas.paste(original.convert("RGB").resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS),(col*WIDTH,y+29))
            frac = c["visibility"][shot]["core_visible_fraction"]
            draw.text((10+col*WIDTH,y+2),f"{c['occlusion']} cover | {frac:.0%} target core visible",font=font,fill="black")
        with np.load(ROOT/"front/noisy"/c["case_id"]/"side_high.npz") as packet:
            z = packet["depth_z_m"]
        valid=np.isfinite(z)
        gray=np.zeros_like(z,dtype=np.uint8)
        gray[valid]=np.rint(255*np.clip((1.16-z[valid])/.32,0,1))
        rgb=np.repeat(gray[:,:,None],3,axis=2)
        rgb[~valid]=[48,67,91]
        canvas.paste(Image.fromarray(rgb).resize((WIDTH,HEIGHT),Image.Resampling.NEAREST),(2*WIDTH,y+29))
        draw.text((10+2*WIDTH,y+2),"0.84-1.16 m | blue = missing",font=font,fill="black")
    out=ROOT/"evaluation"
    out.mkdir(exist_ok=True)
    canvas.save(out/"14mm_three_occlusions.jpg",quality=90,subsampling=0)


if __name__=="__main__":
    main()
