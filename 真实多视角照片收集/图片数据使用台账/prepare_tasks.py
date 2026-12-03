"""按已确认的物理单位拆分建立标注座次。新目录可复算；不覆盖人工读数。"""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from build_t0 import HERE, PHOTO, read_table, table_text


SEED = 20261203
P1_FIELDS = ("zone_id unit_id state state_order face band file_ids source_sha256s readability crack spall spall_extent "
             "exposed_long buckled fractured prelabel_model prompt_version annotator verifier verified notes").split()
AUDIT_FIELDS = ("region_id bridge_id reference_file_id view_file_id reference_sha256 view_sha256 same_region landmarks n_bars_visible "
                "prelabel_model prompt_version annotator verifier verified notes").split()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def zones(manifest):
    groups=defaultdict(list)
    digests={r["file_id"]:r["sha256"] for r in manifest}
    excluded=[]
    for r in manifest:
        if r["pool"]!="P1":
            continue
        if not r["state_order"] or r["face_or_view"]=="不明" or "人工剥除或拆检" in r["stage_role"] or "清理后" in r["stage_role"]:
            excluded.append(dict(file_id=r["file_id"], sha256=r["sha256"], unit_id=r["unit_id"],
                                 state=r["state"], reason="时序／物理面未定位或人为改变表面",
                                 use="留在P1作单幅资料或独立参照，不开放至先前阶段的图像判读"))
            continue
        view=r["face_or_view"]
        if r["source"]=="E-Defense":
            view=re.sub(r"^[a-f]-|-[12a-d]$","",view)
        groups[(r["unit_id"],int(r["state_order"]),r["state"],view)].append(r["file_id"])
    tasks=[]
    for (unit,order,state,face),images in sorted(groups.items()):
        for k in range(1,5):
            key=f"{unit}_{state}_{face}_H{k}"
            row=dict.fromkeys(P1_FIELDS,"")
            row.update(zone_id=key,unit_id=unit,state=state,state_order=order,face=face,
                       band=f"H{k}",file_ids="|".join(sorted(images)),
                       source_sha256s="|".join(digests[i] for i in sorted(images)),verified=0)
            tasks.append(row)
    return tasks,excluded


def ubid(manifest,splits):
    lookup={r["sha256"]:r for r in manifest if r["pool"]=="P3"}
    root=PHOTO/"测绘数据"
    group_sources=read_table(root/"五桥_人工多视角组_病害像素定位与相机.csv")
    demo_hashes={s["image_sha256"] for s in read_table(root/"已选组_原图及定位.csv")}
    by_position={(r["image_sha256"],int(r["label_line_1based"])):r for r in group_sources}
    groups=defaultdict(list)
    polygons=[]
    for dg,m in lookup.items():
        bridge=m["unit_id"].removeprefix("UBID-")
        raw_path=root/"原始标注"/bridge/(Path(m["rel_path"]).stem+".txt")
        raw=raw_path.read_bytes()
        for line_no,line in enumerate(raw.splitlines(keepends=True),1):
            original=line.decode("utf-8").strip()
            if not original:
                continue
            tokens=original.split()
            if tokens[0]!="0" or len(tokens)<7 or len(tokens)%2!=1:
                raise ValueError(f"需核对轮廓类别或顶点数：{raw_path}:{line_no}")
            xs=list(map(float,tokens[1::2]))
            ys=list(map(float,tokens[2::2]))
            if min(xs+ys)<0 or max(xs+ys)>1:
                raise ValueError(f"轮廓越图：{raw_path}:{line_no}")
            ref=by_position.get((dg,line_no))
            gid=""
            if ref:
                if not (sha(line)==ref["source_line_sha256"] and original==ref["official_yolo_polygon_normalized"]):
                    raise ValueError(f"作者轮廓字节与实体索引不一致：{raw_path}:{line_no}")
                gid=ref["group_id"]
                groups[(bridge,gid)].append(dict(region_id=gid,bridge_id=bridge,file_id=m["file_id"],
                                                sha256=dg,line_1based=line_no,source_line_sha256=sha(line),
                                                box=[min(xs),min(ys),max(xs),max(ys)],rel_path=m["rel_path"]))
            polygons.append(dict(bridge_id=bridge,split=splits[m["group_for_split"]],file_id=m["file_id"],
                                 sha256=dg,label_file=str(raw_path.relative_to(PHOTO)),label_file_sha256=sha(raw),
                                 line_1based=line_no,source_line_sha256=sha(line),class_id=0,
                                 class_name="露筋",region_id_if_indexed=gid,author_yolo_line=original))
    if len(groups)!=288 or sum(map(len,groups.values()))!=685:
        raise ValueError("UBID 组数或区域—视图基数不一致")
    eligible=defaultdict(list)
    exposures=[]
    for (b,g),views in sorted(groups.items()):
        if splits["UBID-"+b]!="评测":
            continue
        common=sorted(x["file_id"] for x in views if x["sha256"] in demo_hashes)
        if common:
            exposures.append(dict(bridge_id=b,region_id=g,files_already_shown="|".join(common),reason="与前期优选组共用原始照片"))
        else:
            eligible[b].append(g)
    counts={b:len(vals) for b,vals in eligible.items()}
    if counts!={"BR-02":56,"BR-04":23}:
        raise ValueError(f"已展示样例交集改变：{counts}")
    rng=random.Random(SEED)
    audit=[]
    selected_views=[]
    ballots=[]
    for bridge,quota in [("BR-02",43),("BR-04",17)]:
        for gid in sorted(rng.sample(sorted(eligible[bridge]),quota)):
            # 最早登记的文件名作参照，不根据清晰度、损伤形状或作者分数择优。
            views=sorted(groups[(bridge,gid)],key=lambda x:x["rel_path"])
            ref=views[0]
            for j,v in enumerate(views):
                selected_views.append(dict(bridge_id=bridge,region_id=gid,file_id=v["file_id"],sha256=v["sha256"],
                                           source_line_sha256=v["source_line_sha256"],line_1based=v["line_1based"],
                                           role="参照图" if j==0 else "比对图"))
                if j==0:
                    continue
                row=dict.fromkeys(AUDIT_FIELDS,"")
                row.update(region_id=gid,bridge_id=bridge,reference_file_id=ref["file_id"],view_file_id=v["file_id"],
                           reference_sha256=ref["sha256"],view_sha256=v["sha256"],verified=0)
                audit.append(row)
                ballots.append(dict(ref=ref,view=v))
    return polygons,audit,selected_views,exposures,ballots


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    m=read_table(HERE/"manifest.tsv")
    splits={r["group_for_split"]:r["split"] for r in read_table(HERE/"splits.tsv")}
    task,exc=zones(m)
    polys,audit,selected,exposure,ballots=ubid(m,splits)
    p2=read_table(HERE/"p2_subset.tsv")
    angles={"N":0,"NE":45,"E":90,"SE":135,"S":180,"SW":225,"W":270,"NW":315}
    geometry=[dict(file_id=r["file_id"],sha256=r["sha256"],face=r["face_or_view"],
                   nominal_camera_azimuth_deg=angles[r["face_or_view"]],support=r["source_detail"],
                   frame="北0°、顺时针；按柱面图注推定",status="用户确认名义方位；无逐帧外参") for r in p2]
    tables={
        "labels_p1_zone.tsv":(task,P1_FIELDS),"p1_scope_exceptions.tsv":(exc,None),
        "ubid_detection.tsv":(polys,None),"ubid_identity_audit.tsv":(audit,AUDIT_FIELDS),
        "ubid_selected_views.tsv":(selected,None),"ubid_audit_exposures.tsv":(exposure,None),
        "p2_nominal_azimuth.tsv":(geometry,None),
        "labels_p1_report.tsv":([],("zone_id source_sha256s report_buckle report_fracture report_source annotator verifier verified notes").split()),
        "labels_p2_bar_view.tsv":([],("bar_id file_id sha256 camera_azimuth_deg bar_azimuth_deg alpha_deg visible reading "
                                      "report_state annotator verifier verified notes").split()),
    }
    for name,(records,fields) in tables.items():
        data=table_text(records,fields or list(records[0])).encode()
        dest=out/name
        if dest.exists() and dest.read_bytes()!=data:
            raise FileExistsError(f"保留已有工作。请使用新目录：{dest}")
        if not dest.exists():
            dest.write_bytes(data)
    print("盲审图对",len(ballots),"选中区域—视图",len(selected),"排除已展病区",len(exposure),
          "全部人工轮廓",len(polys),"候选测区",len(task),"单列图像",len(exc))
    ballot_file=out/"ubid_ballots.json"
    if not ballot_file.exists():
        ballot_file.write_text(json.dumps(ballots,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
