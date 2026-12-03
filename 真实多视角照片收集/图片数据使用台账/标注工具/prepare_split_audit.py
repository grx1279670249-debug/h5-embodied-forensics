"""为误拆人工核对列出不同作者组之间的候选。同一图上的邻近本身不构成身份标签。"""
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
with (BASE/"ubid_selected_views.tsv").open() as s:
    selected={r["region_id"] for r in csv.DictReader(s,delimiter="\t")}
with (BASE/"ubid_audit_exposures.tsv").open() as s:
    shown={r["region_id"] for r in csv.DictReader(s,delimiter="\t")}
by_image=defaultdict(list)
with (BASE/"ubid_detection.tsv").open() as s:
    for r in csv.DictReader(s,delimiter="\t"):
        gid=r["region_id_if_indexed"]
        if r["split"]!="评测" or not gid or gid in shown:continue
        coords=list(map(float,r["author_yolo_line"].split()[1:]))
        xs,ys=coords[::2],coords[1::2]
        by_image[(r["bridge_id"],r["file_id"],r["sha256"])].append((gid,int(r["line_1based"]),
            (min(xs)+max(xs))/2,(min(ys)+max(ys))/2))
possible={}
for (bridge,fid,digest),items in by_image.items():
    if len(items)<2:continue
    for g,ln,x,y in items:
        if g not in selected:continue
        choices=[(math.hypot(x-a,y-b),h,n) for h,n,a,b in items if g!=h]
        if not choices:continue
        distance,h,other=min(choices)
        a,b=sorted((g,h))
        n1,n2=(ln,other) if g==a else (other,ln)
        key=(bridge,a,b)
        evidence=(distance,fid,digest,n1,n2)
        if key not in possible or evidence<possible[key]:possible[key]=evidence
dest=BASE/"ubid_split_candidates.tsv"
if not dest.exists():
    with dest.open("w",newline="") as s:
        w=csv.writer(s,delimiter="\t",lineterminator="\n")
        w.writerow("bridge_id group_a group_b common_file_id sha256 line_a line_b center_distance_normalized same_physical_region landmarks annotator verifier verified".split())
        for (bridge,a,b),(distance,fid,digest,n1,n2) in sorted(possible.items()):
            w.writerow([bridge,a,b,fid,digest,n1,n2,round(distance,5),"","","","",0])
print("候选无序组对",len(possible))
