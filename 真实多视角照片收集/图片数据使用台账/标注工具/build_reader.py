"""将核对界面与当前工作表绑定。浏览器按当前任务取图，人工填写与预标注分开。"""
from pathlib import Path
import csv
import json
import random
from collections import defaultdict

BASE=Path(__file__).resolve().parents[1]


def rows(name):
    with (BASE/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def main():
    pictures={r["file_id"]:r for r in rows("manifest.tsv") if r["pool"] in {"P1","P3"}}
    embargo={r["file_id"] for r in pictures.values() if r["unit_id"]=="地震工程_PN3E1"
             and r["view_id"].split("-")[0] in {"e","f","g","h"}}
    labs=rows("labels_p1_zone.tsv")
    identity=rows("ubid_identity_audit.tsv")
    groups={}
    for row in labs:
        key=(row["unit_id"],int(row["state_order"]),row["state"],row["face"],row["file_ids"])
        groups.setdefault(key,[]).append(row["zone_id"])
    p1=[]
    def display_order(item):
        (unit,order,state,face,ids),_ = item
        priority=0 if unit.startswith("SDSU") else 1 if unit.startswith("NIED") else 2
        return priority,unit,order,face,ids
    for (unit,order,state,face,ids),zones in sorted(groups.items(),key=display_order):
        released=[fid for fid in ids.split("|") if fid not in embargo]
        if released:
            p1.append(dict(unit=unit,stage=state,order=order,face=face,zones=zones,files=released))
    ballots=json.loads((BASE/"ubid_ballots.json").read_text())
    p3=[]
    for pair,row in zip(ballots,identity,strict=True):
        assert row["view_file_id"]==pair["view"]["file_id"]
        p3.append(dict(unit=row["bridge_id"],key=row["region_id"],files=[row["reference_file_id"],row["view_file_id"]],
                       box=[pair["ref"]["box"],pair["view"]["box"]]))
    boxes={}
    for r in rows("ubid_detection.tsv"):
        coords=list(map(float,r["author_yolo_line"].split()[1:]))
        xs,ys=coords[::2],coords[1::2]
        boxes[r["file_id"],r["line_1based"]]=[min(xs),min(ys),max(xs),max(ys)]
    split=[]
    for r in rows("ubid_split_candidates.tsv"):
        fid=r["common_file_id"];a,b=r["group_a"],r["group_b"]
        split.append(dict(unit=r["bridge_id"],key="邻组 "+a+" / "+b,a=a,b=b,files=[fid,fid],
                          box=[boxes[fid,r["line_a"]],boxes[fid,r["line_b"]]]))
    needed={fid for t in p1+p3+split for fid in t["files"]}
    sources={k:{"path":"../"+p["rel_path"],"hash":p["sha256"]} for k,p in pictures.items() if k in needed}
    template=(BASE/"标注工具/reader_template.html").read_text()
    payload=json.dumps(dict(p1=p1,p3=p3,p3split=split,images=sources),ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    (BASE/"人工盲核.html").write_text(template.replace("__PAYLOAD__",payload),encoding="utf-8")
    # 按试件和修复状态比例分配，最大余数法使总数恰好为20%舍入值。
    strata=defaultdict(list)
    for r in labs:
        strata[(r["unit_id"],r["state"].startswith("R-"))].append(r["zone_id"])
    quotas={k:len(v)//5 for k,v in strata.items()}
    left=round(len(labs)*.2)-sum(quotas.values())
    for k in sorted(strata,key=lambda k:(-(len(strata[k])%5),k))[:left]:
        quotas[k]+=1
    rng=random.Random(20261204)
    sample={z for k in sorted(strata) for z in rng.sample(sorted(strata[k]),quotas[k])}
    directory=BASE/"复标管理"
    directory.mkdir(exist_ok=True)
    second=[]
    for t in p1:
        zs=[z for z in t["zones"] if z in sample]
        if zs:
            second.append(dict(t,zones=zs))
    with (directory/"抽样测区.tsv").open("w",encoding="utf-8",newline="") as f:
        wr=csv.writer(f,delimiter="\t",lineterminator="\n")
        wr.writerow(["zone_id","unit_id","state","file_ids","seed","blind_release"])
        wr.writerows((r["zone_id"],r["unit_id"],r["state"],r["file_ids"],20261204,
                      "待无提示副本" if set(r["file_ids"].split("|"))<=embargo else "可领取")
                     for r in labs if r["zone_id"] in sample)
    second_sources={fid:dict(sources[fid],path="../"+sources[fid]["path"]) for t in second for fid in t["files"]}
    second_data=json.dumps(dict(p1=second,p3=[],p3split=[],images=second_sources),ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    html=(template.replace("__PAYLOAD__",second_data)
          .replace('forensics-photo-review-20261203-v1','forensics-photo-reread-20261203-v1')
          .replace('<option value="p3">P3 跨视角身份</option>','')
          .replace('<option value="p3split">P3 跨组误拆线索</option>','')
          .replace("原图盲核","独立复标").replace("_人工核对.tsv","_独立复标.tsv"))
    (directory/"独立复标.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    main()
