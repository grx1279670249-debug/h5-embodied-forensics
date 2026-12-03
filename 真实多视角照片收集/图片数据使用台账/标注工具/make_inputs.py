"""建立无报告答案的逐次预标注输入索引。原图像仅在服务器上解码、制图。"""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]


def table(name):
    with (BASE/name).open(encoding="utf-8",newline="") as h:
        return list(csv.DictReader(h,delimiter="\t"))


def main():
    pictures={r["file_id"]:r for r in table("manifest.tsv") if r["pool"]=="P1"}
    zones=table("labels_p1_zone.tsv")
    keys=defaultdict(list)
    for r in zones:
        for fid in r["file_ids"].split("|"):
            keys[fid].append(r["zone_id"])
    jobs=[]
    for fid in sorted(keys,key=lambda k:(pictures[k]["unit_id"],int(pictures[k]["state_order"]),k)):
        r=pictures[fid]
        # 已烧入损伤高度提示的下排裁图，保留在管理表，盲判不提供它们。
        if r["unit_id"]=="地震工程_PN3E1" and r["view_id"].split("-")[0] in {"e","f","g","h"}:
            continue
        jobs.append(dict(kind="P1",id=fid,sha256=r["sha256"],rel_path=r["rel_path"].split("/",1)[1],
                         unit=r["unit_id"],state_order=int(r["state_order"]),zones=keys[fid]))
    ubid=json.loads((BASE/"ubid_ballots.json").read_text())
    for pair in ubid:
        rid=pair["view"]["region_id"]
        token=hashlib.sha256((rid+"|"+pair["view"]["file_id"]).encode()).hexdigest()[:16]
        jobs.append(dict(kind="P3",id="U-"+token,**pair))
    dst=BASE/"标注工具/盲标作业.jsonl"
    dst.write_text("".join(json.dumps(j,ensure_ascii=False)+"\n" for j in jobs),encoding="utf-8")
    print(len(keys),"P1 图像有测区索引；机器输入",sum(j["kind"]=="P1" for j in jobs),"P1 和",len(ubid),"P3")


if __name__=="__main__":
    main()
