"""服务器 P1 来源 SHA 复核及同试件近重复候选；只提候选，不合并采集。"""
import csv
import hashlib
import itertools
import sys
from pathlib import Path
from PIL import Image

root=Path("/root/autodl-tmp/real_multiview_20261202/nied/delivery")
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
with (root/"逐图来源.tsv").open(encoding="utf-8-sig") as s:
    rows=list(csv.DictReader(s,delimiter="\t"))
assert len(rows)==389
fingerprints=[]
for row in rows:
    path=root/row["文件"]
    with path.open("rb") as s:
        digest=hashlib.file_digest(s,"sha256").hexdigest()
    assert digest==row["SHA256"],row["文件"]
    with Image.open(path) as im:
        gray=im.convert("L")
        tiny=gray.resize((9,8),Image.Resampling.LANCZOS)
        h=sum((tiny.getpixel((x,y))<tiny.getpixel((x+1,y)))<<(8*y+x) for y in range(8) for x in range(8))
        block=gray.resize((32,32),Image.Resampling.LANCZOS).tobytes()
    fingerprints.append((row["试件或来源"].removesuffix("-R"),digest,h,block))
with (out/"p1_capture_candidates.tsv").open("w",encoding="utf-8",newline="") as s:
    w=csv.writer(s,delimiter="\t",lineterminator="\n")
    w.writerow(["unit_id","file_id_a","file_id_b","dhash_distance","mean_abs_32px","same_capture","verified"])
    for a,b in itertools.combinations(fingerprints,2):
        if a[0]!=b[0] or (distance:=(a[2]^b[2]).bit_count())>3:
            continue
        mad=sum(abs(x-y) for x,y in zip(a[3],b[3]))/1024
        if mad<=3.0:
            w.writerow([a[0],"F-"+a[1][:12],"F-"+b[1][:12],distance,round(mad,3),"待人工核对",0])
with (out/"p1_source_integrity.tsv").open("w",encoding="utf-8",newline="") as s:
    w=csv.writer(s,delimiter="\t",lineterminator="\n");w.writerow(["file_id","server_sha256","source_sha256_match"])
    w.writerows([("F-"+f[1][:12],f[1],1) for f in fingerprints])
