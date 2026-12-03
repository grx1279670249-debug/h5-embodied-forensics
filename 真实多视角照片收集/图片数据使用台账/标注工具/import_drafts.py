"""将已封存原始回执整理为机器草稿；只按合法字段解码，不写 verified=1。"""
import csv
import hashlib
import io
import json
import os
from collections import Counter,defaultdict
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
PACK=BASE/"预标注记录"
MODEL="Qwen2.5-VL-3B-Instruct Q4_K_M + F16视觉投影 / llama-cpp-python 0.3.16"
VER="geom-band-id-v2-20261203"
FIELDS="readability crack spall spall_extent exposed_long buckled fractured".split()
YN={"y":"是","yes":"是","n":"否","no":"否","u":"不可判","unknown":"不可判","是":"是","否":"否","不可判":"不可判"}
READ={"full":"可判","part":"部分","partial":"部分","u":"不可判","unknown":"不可判","可判":"可判","部分":"部分","不可判":"不可判"}
AREA={"0":"0","lt25":"<25%","<25%":"<25%","25to50":"25–50%","25-50%":"25–50%","25–50%":"25–50%","gt50":">50%",">50%":">50%","u":"不可判","unknown":"不可判","不可判":"不可判"}


def rows(p):
    with p.open(encoding="utf-8",newline="") as h:return list(csv.DictReader(h,delimiter="\t"))


def write(dest,records):
    output=io.StringIO()
    w=csv.DictWriter(output,records[0].keys(),delimiter="\t",lineterminator="\n")
    w.writeheader();w.writerows(records)
    tmp=dest.with_suffix(".tsv.tmp")
    tmp.write_text(output.getvalue(),encoding="utf-8")
    os.replace(tmp,dest)


def band_codes(obj,band):
    if not isinstance(obj,dict):return {}
    val=obj.get(band)
    while isinstance(val,list) and len(val)==1 and isinstance(val[0],list):
        val=val[0]
    if isinstance(val,dict):
        alt={"spall_extent":"spall_fraction","exposed_long":"exposed_longitudinal_bar",
             "buckled":"visible_bent_longitudinal_bar","fractured":"fractured_longitudinal_or_hoop"}
        val=[val.get(k,val.get(alt.get(k,""))) for k in FIELDS]
    if not isinstance(val,list) or len(val)!=7:return {}
    return {k:(READ if k=="readability" else AREA if k=="spall_extent" else YN).get(str(v).lower().strip(),"")
            for k,v in zip(FIELDS,val)}


def format_detail(value):
    if isinstance(value,list):return "；".join(map(str,value))
    return str(value or "")


def main():
    raw_list=[json.loads(l) for l in (PACK/"模型原始回执.jsonl").read_text().splitlines()]
    raw={r["id"]:r for r in raw_list}
    jobs=[json.loads(l) for l in (BASE/"标注工具/盲标作业.jsonl").read_text().splitlines()]
    assert len(raw)==len(jobs)==440 and set(raw)=={j["id"] for j in jobs}
    manifest={r["file_id"]:r for r in rows(BASE/"manifest.tsv")}
    locators={r["job_id"]:r for r in rows(PACK/"派生文件来源.tsv")}
    zone=rows(BASE/"labels_p1_zone.tsv")
    identity=rows(BASE/"ubid_identity_audit.tsv")
    per_zone=defaultdict(list)
    image_summ=[]
    band_log=[]
    issues=[]
    pair_map={(r["region_id"],r["view_file_id"]):r for r in identity}
    corrections=(BASE/"标注工具/格式失败图对复读.tsv")
    fallback={r["job_id"]:r for r in rows(corrections)} if corrections.is_file() else {}
    for j in jobs:
        key=j["id"];rec=raw[key]
        if j["kind"]=="P3":
            assert rec["source_sha256"]==[j[k]["sha256"] for k in ("ref","view")]
            row=pair_map[j["view"]["region_id"],j["view"]["file_id"]]
            if row["verified"]=="1":continue
            obj=rec["reading"].get("parsed")
            obj=obj if isinstance(obj,dict) else {}
            row["same_region"]={"yes":"是","no":"否","uncertain":"不确定"}.get(str(obj.get("same","")).lower(),"")
            row["landmarks"]=format_detail(obj.get("landmarks"))
            nb=obj.get("bars")
            row["n_bars_visible"]=str(nb) if type(nb) is int and nb>=0 else "不可判" if "bars" in obj and nb in (None,"u","unknown") else ""
            row.update(prelabel_model=MODEL,prompt_version=VER,annotator="机器草稿",verifier="",verified=0,
                       notes=f"模型作业 {key}；同一性须逐对核原图，参照图不自配。")
            if not row["same_region"]:
                issues.append(dict(file_id=j["view"]["file_id"],file=key,field="机器图对输出无有效同一性",known="见服务器原始回执",
                                   suggested_action="独立看固定图对补读；不得将解析失败作为否。",status="待人工"))
                if key in fallback:
                    x=fallback[key]
                    row.update(same_region=x["same_region"],landmarks=x["landmarks"],n_bars_visible=x["n_bars_visible"],
                               prelabel_model=x["model"],prompt_version=x["prompt_version"],notes=row["notes"]+" 原输出无有效判定，独立图对补读。")
            continue
        assert manifest[key]["pool"]=="P1" and rec["source_sha256"]==manifest[key]["sha256"]
        geom=rec["geometry"].get("parsed")
        geom=geom if isinstance(geom,dict) else {}
        whole=rec.get("whole_view_only",{}).get("parsed")
        whole=whole if isinstance(whole,dict) else {}
        summary=dict(file_id=key,sha256=rec["source_sha256"],unit_id=j["unit"],
                     geometry_source=rec["geometry"].get("source","Qwen2.5-VL-3B"),geometry_self_rating=geom.get("quality",""),
                     points_norm1000=json.dumps({k:geom[k] for k in ("base","up","left","right") if k in geom}),
                     marked_copy=locators.get(key,{}).get("derivative_path",""),image_level_only=int("whole_view_only" in rec),
                     crack=YN.get(str(whole.get("crack")).lower(),""),spall=YN.get(str(whole.get("spall")).lower(),""),
                     exposed_long=YN.get(str(whole.get("exposed_long")).lower(),""),buckled=YN.get(str(whole.get("buckled")).lower(),""),
                     fractured=YN.get(str(whole.get("fractured")).lower(),""),visual_note=format_detail(whole.get("note")),
                     geometry_note=format_detail(geom.get("reason")),model=MODEL,prompt_version=VER,verified=0)
        image_summ.append(summary)
        # 矩形试件的物理面与400/600 mm仍待对应，只交付逐图草稿。
        if "reading" in rec and j["unit"]!="地震工程_PN3E1":
            for z in j["zones"]:
                band=z.rsplit("_",1)[1]
                values=band_codes(rec["reading"].get("parsed"),band)
                retry=PACK/"逐带复读"/f"{key}_{band}.json"
                if retry.is_file():
                    probe=json.loads(retry.read_text())
                    assert probe["sha256"]==manifest[key]["sha256"] and probe["band"]==band
                    v=probe.get("reading",{}).get("parsed")
                    v=v if isinstance(v,dict) else {}
                    cue=format_detail(v.get("cue"))
                    use=str(v.get("on_target","")).lower()=="yes"
                    new=band_codes({band:v},band) if use else {}
                    reason="按当前可见像素读数，位置与尺度仍待人工核对"
                    if new and new["exposed_long"]!="是":
                        if new["buckled"] in ("是","否"):
                            new["buckled"]="不可判"
                            reason+="；未识出纵筋，不能评价该筋弯曲"
                        if new["fractured"] in ("是","否") and not any(w in cue.lower() for w in ("hoop","stirrup","箍筋")):
                            new["fractured"]="不可判"
                            reason+="；未定位可供核查连续性的钢筋"
                    if any(new.values()):
                        values=new
                    band_log.append(dict(file_id=key,sha256=probe["sha256"],band=band,zone_id=z,
                        status=probe["status"],on_target=v.get("on_target",""),cue=cue,
                        raw_fields=json.dumps(v,ensure_ascii=False),admitted_fields=json.dumps(new,ensure_ascii=False),
                        crop_sha256=probe.get("derivative_sha256",""),notes=reason if use else "无有效目标区读数",
                        prelabel_model=MODEL,prompt_version=probe["prompt_version"],verified=0))
                if any(values.values()):per_zone[z].append(values)
        if not (summary["marked_copy"] or any(summary[k] for k in ("crack","spall","exposed_long","buckled","fractured"))):
            issues.append(dict(file_id=key,file=manifest[key]["rel_path"],field="机器输出无有效尺度或图级字段",
                known="回执保留",suggested_action="复核原图身份、尺度与可读性后独立填写。",status="待人工"))
    for row in zone:
        if row["verified"]=="1":continue
        marks=per_zone.get(row["zone_id"],[])
        for k in FIELDS:
            explicit={r[k] for r in marks if r.get(k)}
            known=explicit-{"不可判"}
            row[k]=next(iter(known)) if len(known)==1 else "不可判" if explicit else ""
        row.update(verified=0,verifier="",prelabel_model=MODEL if marks else "",prompt_version=VER if marks else "",
                   annotator="机器草稿" if marks else "",
                   notes="按原图核柱底和尺度；同字段多图实质冲突暂记不可判。" if marks else "无可定位的分带读数；全图初筛与空白分开保存。")
    supplemented={r["zone_id"] for r in band_log if r["admitted_fields"]!="{}"}
    for r in zone:
        if r["zone_id"] in supplemented and str(r["verified"])!="1":
            r["prompt_version"]=VER+" / single-band-current-pixels-v1"
            r["notes"]+=" 有单带定位副本及复读回执；模型常重复相同输出，不能据此认定阴性。"
    if band_log:
        write(BASE/"p1_band_prelabels.tsv",band_log)
    write(BASE/"p1_image_prelabels.tsv",image_summ)
    write(BASE/"labels_p1_zone.tsv",zone)
    write(BASE/"ubid_identity_audit.tsv",identity)
    if issues:
        write(PACK/"机器输出待核事项.tsv",issues)
    print("图级来源",len(image_summ),"有合法分带草稿",sum(any(r[k] for k in FIELDS) for r in zone),
          "有合法同一性草稿",sum(bool(r["same_region"]) for r in identity),"机器技术问题",len(issues))


if __name__=="__main__":
    main()
