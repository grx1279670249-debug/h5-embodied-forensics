"""Show identical camera setups and the fixed noisy range measurement under three light levels."""
from pathlib import Path
import sys
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    trial=Path(__file__).resolve().parent
    base=Path(sys.argv[1])
    spec=next(c for c in json.loads((base/"sensor/evaluation/truth.json").read_text())["cases"]
              if (c["amplitude_mm"],c["occlusion"],c["replicate"])==(14,"mid",1))
    case=spec["case_id"]
    with np.load(base/"front/noisy"/case/"side_low.npz") as raw:
        z=raw["depth_z_m"]
    valid=np.isfinite(z)
    gray=np.zeros_like(z,dtype=np.uint8)
    gray[valid]=np.rint(255*np.clip((1.16-z[valid])/.32,0,1))
    depth_rgb=np.repeat(gray[:,:,None],3,axis=2)
    depth_rgb[~valid]=[48,67,91]
    tile=(276,232)
    canvas=Image.new("RGB",(3*tile[0],3*(tile[1]+30)+30),"white")
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype("DejaVuSans.ttf",15)
    for col,title in enumerate(("Front RGB","30 deg side RGB","Side depth, shared across light")):
        draw.text((col*tile[0]+5,5),title,font=font,fill="black")
    for row,(label,source) in enumerate((("Reference",base/"sensor/public"),
                    ("1/4 light",trial/"ev_minus2/public"),("1/16 light",trial/"ev_minus4/public"))):
        y=30+row*(tile[1]+30)
        draw.text((5,y+5),label,font=font,fill="black")
        for col,shot in enumerate(("front","side")):
            with Image.open(source/case/f"{shot}.png") as rgb:
                canvas.paste(rgb.convert("RGB").resize(tile,Image.Resampling.LANCZOS),(col*tile[0],y+30))
        canvas.paste(Image.fromarray(depth_rgb).resize(tile,Image.Resampling.NEAREST),(2*tile[0],y+30))
    out=trial/"evaluation"
    out.mkdir(exist_ok=True)
    canvas.save(out/"同一筋段三档照明.jpg",quality=91,subsampling=0)


if __name__=="__main__":
    main()
