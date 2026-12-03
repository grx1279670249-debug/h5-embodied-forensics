"""Verify camera/range provenance, distinguish geometric visibility from dust, and export an example."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps

from plume import LIGHTS, NOISE, SHOTS, TRANSMIT, bounds, digest, source_depth, source_rgb, write_json


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as dest:
        w = csv.DictWriter(dest,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ply(path, rgb, z, K, c2w):
    ys, xs = np.indices(z.shape)
    valid = np.isfinite(z) & (xs % 2 == 0) & (ys % 2 == 0)
    zs = z[valid]
    pc = np.stack(((xs[valid]-K[0,2])*zs/K[0,0],(ys[valid]-K[1,2])*zs/K[1,1],zs),axis=-1)
    world = pc @ c2w[:3,:3].T + c2w[:3,3]
    points = np.empty(len(zs),dtype=[("x","<f4"),("y","<f4"),("z","<f4"),("red","u1"),("green","u1"),("blue","u1")])
    for i,key in enumerate(("x","y","z")):
        points[key] = world[:,i]
    for i,key in enumerate(("red","green","blue")):
        points[key] = rgb[:,:,i][valid]
    title = "ply\nformat binary_little_endian 1.0\ncomment world XYZ, metres; unlabelled sensor observations\n"
    fields = "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
    with path.open("wb") as out:
        out.write((title+f"element vertex {len(points)}\n"+fields+"end_header\n").encode("ascii"))
        points.tofile(out)
    return len(points)


def draw_example(base, lighting, root, cid):
    output = root/"evaluation"
    fontpath="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        font, small= (ImageFont.truetype(fontpath,s) for s in (25,19))
    except OSError:
        font=small=ImageFont.load_default()
    width, height = 312, 263
    margin, top = 175, 60
    panel = Image.new("RGB",(margin+3*width+16,top+4*(height+8)+67),"white")
    draw = ImageDraw.Draw(panel)
    for i,dust in enumerate(("none","light","heavy")):
        draw.text((margin+i*width+8,15),{"none":"Clear","light":"Light dust","heavy":"Heavy dust"}[dust],font=font,fill="#151e23")
    cm = colormaps["viridis"]
    examples = {}
    for j,shot in enumerate(("repeat","side")):
        for band in (0,1):
            y = top+(j*2+band)*(height+8)
            draw.text((8,y+40),"Same position" if shot=="repeat" else "Side +30 deg",font=small,fill="#273947")
            draw.text((8,y+70),"RGB, 1/4 light" if not band else "Measured depth",font=small,fill="#273947")
        for i,dust in enumerate(("none","light","heavy")):
            with Image.open(source_rgb(base,lighting,root,"ev_minus2",dust)/cid/(shot+".png")) as im:
                rgb=np.asarray(im.convert("RGB"))
            with np.load(source_depth(base,root,dust)/cid/f"{shot}_low.npz") as f:
                z,K=f["depth_z_m"],f["K"]
            clean = base/"sensor/public"/cid/(shot+".npz")
            with np.load(clean) as c:
                c2w=c["c2w"]
            colors=(cm(np.clip((np.nan_to_num(z,nan=.3)-.3)/.95,0,1))[:,:,:3]*255).astype(np.uint8)
            colors[~np.isfinite(z)]=[9,12,16]
            for k,val in enumerate((rgb,colors)):
                thumb=Image.fromarray(val).resize((width,height),resample=Image.Resampling.LANCZOS if k==0 else Image.Resampling.NEAREST)
                panel.paste(thumb,(margin+i*width,top+(2*j+k)*(height+8)))
            if dust=="heavy":
                filename = "dust_"+shot+"_world.ply"
                examples[filename]=ply(output/filename,rgb,z,K,c2w)
    y=panel.height-46
    grad=np.tile(np.linspace(0,1,260),(16,1))
    panel.paste(Image.fromarray((cm(grad)[:,:,:3]*255).astype(np.uint8)),(margin+64,y))
    draw.text((margin,y-3),"0.30 m",font=small,fill="#273947")
    draw.text((margin+334,y-3),"1.25 m       Black = missing return",font=small,fill="#273947")
    panel.save(output/"同一筋段的光照扬尘对照.jpg",quality=91)
    return examples


def verify(base,lighting,root):
    out=root/"evaluation"
    out.mkdir(exist_ok=True)
    truth=json.loads((base/"sensor/evaluation/truth.json").read_text())["cases"]
    ref=json.loads((root/"render_manifest.json").read_text())
    assert ref["new_rgb"]==648 and ref["example_sha256"]==digest(root/"dust_example.blend")
    ranges=json.loads((root/"range_manifest.json").read_text())["records"]
    index={(r["case"],r["shot"],r["dust"],r["mode"]):r for r in ranges}
    assert len(index)==len(ranges)==432
    cams={}
    summaries=[]
    files=[]
    total=0
    for entry in truth:
        cid=entry["case_id"]
        receipt=json.loads((root/"render_receipts"/(cid+".json")).read_text())
        signed={f["file"]:f["sha256"] for f in receipt["frames"]}
        assert len(signed)==18 and np.array_equal(receipt["bounds_m"],bounds(entry["replicate"]))
        assert receipt["camera_match"] and receipt["geometry_match"]
        for shot in SHOTS:
            with np.load(base/"sensor/public"/cid/(shot+".npz")) as cam:
                values={"K":cam["K"].tolist(),"c2w":cam["c2w"].tolist(),"shape":list(cam["depth_z_m"].shape)}
            if shot in cams:
                assert cams[shot]==values
            cams[shot]=values
            with np.load(base/"sensor/evaluation"/cid/(shot+"_mask.npz")) as pm:
                target=pm["visible_segment"]
            for dust in TRANSMIT:
                contrast={}
                for light in LIGHTS:
                    f=source_rgb(base,lighting,root,light,dust)/cid/(shot+".png")
                    h=digest(f)
                    if dust!="none":
                        assert signed[str(f.relative_to(root))]==h
                        total+=1
                    with Image.open(f) as im:
                        assert im.size==(480,404)
                        lum=np.asarray(im.convert("L"))
                    roi=lum[60:343,144:336]
                    lo,mid,hi=np.percentile(roi,[10,50,90])
                    contrast[light]=float(hi-lo)
                    files.append(dict(case=cid,shot=shot,dust=dust,light=light,sha256=h,gray_median=float(mid),gray_p90_minus_p10=float(hi-lo)))
                for mode in NOISE:
                    if dust=="none":
                        with np.load(base/"front/noisy"/cid/f"{shot}_{mode}.npz") as clear:
                            types=np.isfinite(clear["depth_z_m"]).astype(np.uint8)
                        trans=1.
                    else:
                        rec=index[cid,shot,dust,mode]
                        for key,checksum in (("file","sha256"),("provenance","provenance_sha256")):
                            assert digest(root/rec[key])==rec[checksum]
                        with np.load(root/rec["provenance"]) as f:
                            types=f["source_type"]
                        assert np.count_nonzero(types==2)==rec["dust_returns"]
                        trans=rec["center_T"]
                    denominator=int(target.sum())
                    fraction=lambda k: float((types[target]==k).mean()) if denominator else None
                    summaries.append(dict(case=cid,shot=shot,dust=dust,mode=mode,placement=entry["replicate"],
                                     target_visible_pixels=denominator,target_solid=fraction(1),target_dust=fraction(2),
                                     target_missing=fraction(0),center_T=trans,**contrast))
    assert total==648 and len(files)==972
    assert np.allclose(cams["front"]["c2w"],cams["repeat"]["c2w"]) and not np.allclose(cams["front"]["c2w"],cams["side"]["c2w"])
    for cid,shot in {(r["case"],r["shot"]) for r in summaries}:
        a=index[cid,shot,"light","low"]; b=index[cid,shot,"heavy","low"]
        assert b["mean_T"] <= a["mean_T"] and b["center_T"] <= a["center_T"]
    transmission={}
    for r in summaries:
        if r["dust"]=="heavy" and r["mode"]=="low" and r["shot"]!="repeat":
            transmission[str(r["placement"])+"/"+r["shot"]]=r["center_T"]
    assert transmission["1/front"]<.4 and transmission["1/side"]>transmission["1/front"]
    assert max(transmission["2/front"],transmission["2/side"])<.4
    assert transmission["3/front"]>transmission["3/side"] and transmission["3/side"]<.4
    save_rows(out/"图像来源与对比度.csv",files)
    save_rows(out/"目标投影内的回波来源.csv",summaries)
    write_json(root/"camera_calibrations.json",dict(note="OpenCV axial z in metres; homogeneous camera-to-world; integer pixel centers",shots=cams))
    matches=[r["case_id"] for r in truth if (r["amplitude_mm"],r["occlusion"],r["replicate"])==(14,"mid",2)]
    assert len(matches)==1
    examples=draw_example(base,lighting,root,matches[0])
    write_json(out/"传感核验.json",dict(stored_new_rgb=total,unique_rgb_conditions_checked=len(files),new_range_files=len(index),
              private_source_files_checked=len(index),clear_raw_replays_checked_separately=True,
              heavy_center_transmission=transmission,display_case=matches[0],ply_world_vertices=examples))
    print("SENSOR_AUDIT_OK",total,len(index),transmission,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("base","lighting","root"):
        p.add_argument(key,type=lambda a:Path(a).resolve())
    a=p.parse_args()
    verify(a.base,a.lighting,a.root)
