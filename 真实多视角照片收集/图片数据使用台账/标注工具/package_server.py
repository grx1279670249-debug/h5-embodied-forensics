"""在服务器封装完整一轮。仅导出指定的 P1/P3 预标注、定位副本及核对记录。"""
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path
from PIL import Image


ROOT=Path("/root/autodl-tmp/final_embodied_AI/photo_annotation_20261203")
WEIGHTS=Path("/root/autodl-tmp/forensics-models/photo-prelabel-qwen25vl3b/weights.json")


def digest(path):
    with path.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()


def main():
    jobs=[json.loads(l) for l in (ROOT/"盲标作业.jsonl").read_text().splitlines()]
    dest=ROOT/"transfer_final"
    dest.mkdir(exist_ok=True)
    name="实拍机器预标注_20261203.tar.gz"
    records=[]
    derivatives=[]
    with tarfile.open(dest/(name+".tmp"),"w:gz",compresslevel=2) as archive:
        def put(rel,data):
            info=tarfile.TarInfo(rel)
            info.size=len(data)
            archive.addfile(info,io.BytesIO(data))
        for j in jobs:
            p1=j["kind"]=="P1"
            run=ROOT/("out_p1_json" if p1 else "out_p3_json")
            result=json.loads((run/(j["id"]+".json")).read_text())
            sources=j["sha256"] if p1 else [j["ref"]["sha256"],j["view"]["sha256"]]
            assert result["id"]==j["id"] and result["source_sha256"]==sources
            assert result["serialization"]=="unconstrained-json-v1"
            records.append(result)
            if p1 and "reading" not in result:continue
            folder=j["kind"]+"定位副本"
            image=run/folder/(j["id"]+(".png" if p1 else ".jpg"))
            relative=f"{folder}/{j['id']}.jpg"
            if p1:
                buf=io.BytesIO()
                with Image.open(image) as im:im.save(buf,format="JPEG",quality=94)
                data=buf.getvalue()
                desc="原坐标的柱底、0.5/1/2个候选宽度线与截面参照；JPEG 94。二维投影待人工校准。"
            else:
                data=image.read_bytes()
                desc="两份原片各取上下文及同一候选定位框周围裁幅；等比缩放、左右排版，JPEG 93。"
            put(relative,data)
            derivatives.append([j["id"],relative,sources if p1 else "|".join(sources),
                                hashlib.sha256(data).hexdigest(),len(data),desc])
        assert len(records)==440 and sum(r["kind"]=="P3" for r in records)==73
        put("模型原始回执.jsonl","".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records).encode())
        text=io.StringIO();w=csv.writer(text,delimiter="\t",lineterminator="\n")
        w.writerow(["job_id","derivative_path","source_sha256","sha256","bytes","processing"])
        w.writerows(derivatives);put("派生文件来源.tsv",text.getvalue().encode())
        put("模型权重清单.json",WEIGHTS.read_bytes())
        for n in ("p1_source_integrity.tsv","p1_capture_candidates.tsv"):
            put(n,(ROOT/"checks"/n).read_bytes())
        receipt=dict(jobs=len(records),p1=367,p3=73,derivatives=len(derivatives),
                input_job_sha256=digest(ROOT/"盲标作业.jsonl"),
                script_sha256=digest(ROOT/"run_blind.py"),
                runtime="llama-cpp-python 0.3.16 / CUDA 12.4 / temperature 0 / seed 20261203",
                technical_preliminary=dict(constrained_p1=len(list((ROOT/"out_v2").glob("F-*.json"))),
                                           constrained_p3=len(list((ROOT/"out_v2").glob("U-*.json"))),
                                           reason="native JSON grammar sampler abort; excluded; complete free JSON rerun"),
                verified_human=0)
        put("服务器运行核对.json",(json.dumps(receipt,indent=2,ensure_ascii=False)+"\n").encode())
    (dest/(name+".tmp")).replace(dest/name)
    (dest/"SHA256SUMS").write_text(digest(dest/name)+"  "+name+"\n")
    print(receipt)


if __name__=="__main__":
    main()
