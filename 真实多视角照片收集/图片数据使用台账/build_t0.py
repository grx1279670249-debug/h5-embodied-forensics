"""从来源索引重建 T0 管理表。仅检查文件、元数据和容器头，不作图像判读。

用法：python build_t0.py --out <新的输出目录>
远端 SHA 回执随封存管理目录保存。输出变化时要求使用新的目录，以保留人工修改。
"""

import argparse
import csv
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


HERE = Path(__file__).resolve().parent
PHOTO = HERE.parent
PROJECT = PHOTO.parent
CASE = PROJECT / "额外文献/第二眼/Schoettler_逐筋图对核查_2026-11-30"
MODEL = PROJECT / "思考/Schoettler_04号筋段三维重建_2026-12-01/evidence"
REMOTE = Path("/root/autodl-tmp/schoettler_h5_v1/originals")
UNKNOWN = "不明"
FIELDS = (
    "file_id sha256 rel_path source unit_id state state_order face_or_view "
    "capture_type same_capture_group pool subset license notes bytes local_rel_path "
    "view_id capture_time stage_role source_ref source_detail group_for_split width height"
).split()


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ","))


def table_text(records, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()


def by_hash(path, column="SHA256"):
    rows = read_table(path)
    index = {r[column]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"来源清单中 SHA 重复：{path}")
    return index


def file_key(digest):
    return "F-" + digest[:12]


def check_header(path, size):
    if path.stat().st_size != size:
        raise ValueError(f"本地字节数不符：{path}")
    with Image.open(path) as image:
        width, height = image.size
        if not image.format or width <= 0 or height <= 0:
            raise ValueError(f"图像容器头不可读：{path}")
        return width, height


def sdsu_orders(plates):
    """用原、修复分支及图序登记采样顺序；单图内的推拉单独编号。"""
    stages = defaultdict(dict)
    for r in plates:
        name = r["试件或来源"]
        if not name.startswith("SDSU_"):
            continue
        unit = name.removesuffix("-R")
        state = r["时态"]
        repaired = name.endswith("-R")
        # PF-R 最后两组图的 first pull / second push 与图序的关系待核。
        if name == "SDSU_RPH-PF-R" and "9.0%" in state:
            continue
        figure = int(r["图号"].rsplit("-", 1)[1])
        stages[unit][(name, state)] = (repaired, figure, "Pull" in state)
    orders = {}
    for states in stages.values():
        for rank, key in enumerate(sorted(states, key=states.get), 1):
            orders[key] = rank
    return orders


NIED_STAGES = {
    "NIED_C1-1": ["第一次激振后", "第二次激振后"],
    "NIED_C1-2": ["C1-2激振后"],
    "NIED_C1-5": ["C1-5(1)-1后", "C1-5(1)-2后", "C1-5(2)后",
                  "C1-5(2)后，已剥除松脱保护层", "C1-5(3)-1后", "C1-5(3)-2后", "全部激振结束后"],
    "NIED_C1-6": ["1-100%(1)峰值", "2-100%峰值", "2-125%(3)峰值", "末次激振后，开口前",
                  "已揭开保护层，外箍仍在", "已进一步移除外箍"],
}


def plate_metadata(row, r, orders):
    unit, state, view = (r[k] for k in ("试件或来源", "时态", "视向或子图"))
    row.update(pool="P1", unit_id=unit, state=state, face_or_view=view, view_id=view,
               capture_type="拼版裁图" if "裁出" in r["版本"] else "报告嵌入",
               stage_role="表面观察", source_ref=r["原报告"],
               source_detail=f'{r["图号"]} / {view} / PDF页{r["PDF物理页"]} / 对象{r["PDF对象"]}',
               license="逐图待核", notes=r["覆盖和参照"])
    if unit.startswith("SDSU_"):
        repaired = unit.endswith("-R")
        row.update(source="SDSU", unit_id=unit.removesuffix("-R"),
                   state_order=orders.get((unit, state), ""),
                   state=("R-" if repaired else "") + state,
                   stage_role="修复重试" if repaired else "加载观察")
        row["face_or_view"] = re.sub(r"-\d+$", "", view)
        if unit=="SDSU_RPH-PF-R" and r["图号"]=="Fig4-182":
            row["notes"]+="；同页两图的图注方位相异而像素近似，同次采集待核，暂不作独立双视角。"
    elif unit.startswith("NIED_"):
        order = NIED_STAGES[unit]
        row.update(source="E-Defense", state_order=order.index(state) + 1 if state in order else "")
        if unit == "NIED_C1-5" and state == "全部激振结束后":
            row["subset"] = "P2"
        if unit == "NIED_C1-6" and "峰值" in state:
            row["capture_type"] = "录像帧"
        if "已剥除" in state or (unit == "NIED_C1-6" and r["图号"] == "Photo6-6"):
            row["stage_role"] = "人工剥除或拆检；与自然表面观察隔离"
    elif unit == "PEER_CT7":
        row.update(source="Brown CT7", stage_role="加载步未给", face_or_view="不明", view_id=view)
    elif unit == "地震工程_PN3E1":
        row.update(source="国内试验·PN3E1", state_order=1, face_or_view=view.split("-")[-1],
                   stage_role="单一终态")
    elif unit == "工程力学_套筒搭接桥墩":
        row.update(source="国内试验·套筒桥墩", state_order=1, face_or_view=UNKNOWN,
                   stage_role="终态清理后", notes="以原报告图12的同一试件归组；a–d 为子图号。")
    else:
        raise ValueError(f"未识别的试验图版：{unit}")


FIELD_UNITS = {
    "01": "Nurdağı高架桥", "02": "Asi桥", "03": "Asi桥", "04": "Asi桥", "05": "Asi桥",
    "06": UNKNOWN, "07": UNKNOWN, "08": "绵阳机场高架桥", "09": UNKNOWN, "10": UNKNOWN,
    "11": "Nurdağı公寓楼角·Harvard图组",
}


def field_metadata(row, meta):
    group = meta["组名"][:2]
    name = meta["文件"]
    event = {"06": "1999年土耳其震后调查", "07": "1999年土耳其震后调查",
             "08": "汶川地震后调查", "09": "1994年Northridge震后调查",
             "10": "1994年Northridge震后调查"}.get(group, "2023年土耳其震后调查")
    row.update(source="现场", unit_id=FIELD_UNITS[group], state=event, view_id=meta["图号/定位"],
               face_or_view=meta["视图性质"], license=meta["使用条件"],
               source_detail=meta["作者或来源"] + " / " + meta["图号/定位"],
               source_ref=meta["获取/定位URL"], notes=meta["组名"], stage_role="定性现场")
    if group in {"06","07"}:
        row["group_for_split"] = "Adapazarı图组06–07·建筑身份待核并锁"
    elif group in {"09","10"}:
        row["group_for_split"] = "Northridge停车楼图组09–10·楼栋待核并锁"
    if name.startswith(("EERI_", "NILIM_", "场景_", "柱身_", "西柱_")):
        row["capture_type"] = "报告嵌入"
    elif group == "11":
        row.update(capture_type="相机原片", state="震后调查 2023-02-20", state_order=1)
    else:
        row["capture_type"] = "网页实拍"


def nonsealed_rows():
    plates = by_hash(PHOTO / "桥柱试验图版/逐图来源.tsv")
    orders = sdsu_orders(plates.values())
    field = by_hash(PHOTO / "现场记录/逐图来源与核查.tsv")
    qew = by_hash(PHOTO / "尼亚加拉QEW桥/逐图来源与许可.csv","sha256")
    rows = []
    for src in read_table(PHOTO / "逐图总索引.tsv"):
        path = Path(src["本地文件（相对本目录）"])
        unit = src["试件桥梁或现场组"]
        digest, size = src["SHA256"], int(src["字节"])
        locator = src["归档标识或视图条件"]
        width, height = check_header(PHOTO / path, size)
        row = dict.fromkeys(FIELDS, "")
        row.update(file_id=file_key(digest), sha256=digest, bytes=size, rel_path=path.as_posix(),
                   local_rel_path=path.as_posix(), unit_id=unit, state=UNKNOWN, face_or_view=UNKNOWN,
                   source_ref=src["原始来源"], source_detail=locator, pool="P4",
                   width=width, height=height, license="逐图待核", view_id=path.stem)
        if digest in plates:
            plate_metadata(row, plates[digest], orders)
        elif path.parts[0] == "测绘数据":
            stamp = re.fullmatch(r"DJI_(\d{8})(\d{6})_\d+_V", path.stem)
            if not stamp:
                raise ValueError(path)
            day, hour = stamp.groups()
            row.update(source="UBID", unit_id="UBID-" + unit, pool="P3", state="服役桥采集 " + day,
                       state_order=1, capture_time=f"{day} {hour}（原相机文件名）",
                       license="CC BY-NC-SA 4.0", capture_type="相机原片", stage_role="服役桥测绘",
                       notes="无屈曲真值。作者人工露筋区域，跨图组号为待审核候选。")
        elif digest in field:
            field_metadata(row, field[digest])
        elif digest in qew:
            meta = qew[digest]
            row.update(source="QEW", capture_type="网页实拍", license=meta["license"],
                       source_ref=meta["page"], source_detail="Achim Hering / " + meta["number"],
                       stage_role="定性现场", notes="取作者首发文件；首传日期与拍摄日期分开。")
            row["face_or_view"] = {"33":"斜仰含构件边缘","34":"接近正对病区"}.get(meta["number"],UNKNOWN)
        elif path.parts[0] == "集集地震桥梁":
            row.update(source="集集", unit_id=unit.replace("炎峰桥","炎峰橋"), state="集集地震后调查",
                       capture_type="报告嵌入" if "THB_" in path.name else "网页实拍",
                       stage_role="定性现场", notes="同桥跨来源归组；各照片确切调查时刻与墩面另核。")
        elif unit in {"TUC", "TUD"}:
            step = re.search(r"/LS(\d+)/", locator)
            if not step and "post_testing" not in locator:
                raise ValueError(locator)
            row.update(source="EPFL", unit_id="EPFL-" + unit, state="LS"+step[1] if step else "TUD试后",
                       state_order=int(step[1]) if step else 81, capture_type="相机原片", license="CC0",
                       stage_role="加载观察" if step else "试后", notes="墙试件；阶段内的精确时态另核。")
            row["face_or_view"] = {"IMG_4825":"斜视", "IMG_4826":"近正视", "IMG_4827":"含转角"}.get(path.stem,UNKNOWN)
        elif unit in {"DS-1","DS-2"}:
            state = {"image177":"循环试验后室内","image178":"循环试验后室外",
                     "image179":"试后柱桩整体","image184":"试后多面拼版","image185":"柱拔起后"}[path.stem]
            row.update(source="FHWA", unit_id="FHWA-" + unit, state=state,
                       capture_type="报告嵌入", stage_role="试后与人为改变分别登记",
                       notes="图95为作者整幅拼版。" if path.stem=="image184" else "按来源图号追溯。")
        else:
            raise ValueError(f"未识别的新来源：{path}")
        row["group_for_split"] = row["group_for_split"] or row["unit_id"]
        rows.append(row)
    return rows


def sealed_rows():
    remote = {}
    receipt = HERE / "封存管理/服务器454原档_实算.sha256"
    for line in receipt.read_text().splitlines():
        digest, name = line.split("  ./", 1)
        if name in remote:
            raise ValueError(f"远端重名：{name}")
        remote[name] = digest
    local = {}
    for directory in ("原始选片/EQ10","西侧追加两段/西立面方位原图"):
        for p in (CASE/directory).glob("*.jpg"):
            if p.name in local:
                raise ValueError(p)
            local[p.name] = p
    pairs = defaultdict(list)
    blind = read_table(CASE / "复看材料/观察输入.csv")
    for pair in blind:
        for key in ("第一眼原片","第二眼原片"):
            pairs[Path(pair[key]).name].append(pair["任务号"])
    model = json.loads((MODEL / "source_images.json").read_text())
    fitted = set(json.loads((MODEL / "sparse.json").read_text())["registered"])
    rows, integrity = [], []
    for m in read_table(CASE / "下载核查/EQ10预览与原片_元数据及校验.csv"):
        name, size, digest = m["name"], int(m["original_bytes"]), m["original_sha256"]
        if remote.get(name) != digest or size != int(m["original_bytes_registered"]):
            raise ValueError(f"封存原件与来源或回执不一致：{name}")
        path = local.get(name)
        width, height = map(int,m["original_pixels"].lower().split("x"))
        if path and check_header(path, size) != (width, height):
            raise ValueError(path)
        preview = CASE / "EQ10_官方预览" / name
        if preview.stat().st_size != int(m["display_bytes"]):
            raise ValueError(preview)
        identifiers = sorted(set(pairs.get(name, [])))
        # 仅摘录既有目录的东西侧分组。评分键与拆筋答案均不读入。
        side = UNKNOWN
        if identifiers:
            side = "东侧" if set(identifiers) <= {"04","25","36","59","78"} else "西侧"
        elif path and "西立面方位原图" in path.parts:
            side = "西侧"
        row = dict.fromkeys(FIELDS, "")
        row.update(file_id=file_key(digest), sha256=digest, bytes=size, rel_path=str(REMOTE/name),
                   local_rel_path=os.path.relpath(path,PHOTO) if path else "", source="Schoettler",
                   unit_id="Schoettler-NEES-2010-0987-E1", state="末次激振EQ10后", state_order=1,
                   capture_time=m["original_DateTimeOriginal"], face_or_view=side, view_id=Path(name).stem,
                   capture_type="相机原片", pool="P5", stage_role="单柱封存病例", license="CC BY-NC-SA 4.0",
                   source_ref=m["source_path"], source_detail="DesignSafe Experiment-1 / Trial-20",
                   width=width,height=height,notes="整柱及其派生物封存。")
        row["group_for_split"] = row["unit_id"]
        rows.append(row)
        if name in model and model[name]["sha256"] != digest:
            raise ValueError(f"建模来源不符：{name}")
        matched = re.fullmatch(r"(DSC_008[47])( copy)?\.jpg", name)
        integrity.append(dict(file_id=row["file_id"],file=name,registered_sha256=digest,
                              server_sha256=remote[name],server_match=1,bytes=size,
                              local_rel_path=row["local_rel_path"],
                              preview_rel_path=os.path.relpath(preview,PHOTO),preview_registered_sha256=m["display_sha256"],
                              blind_pairs="|".join(identifiers),model_candidate=int(name in model),model_registered=int(name in fitted),
                              held_view_check=int(name=="IMG_3332.jpg"),
                              same_capture_candidate=matched[1] if matched else "",
                              status="封存；仅完整性"))
    if set(remote)!={x["file"] for x in integrity} or set(local)-set(remote):
        raise ValueError("封存根目录存在未登记或缺失项")
    if len(blind)!=10 or len(pairs)!=16 or len(model)!=25 or len(fitted)!=23:
        raise ValueError("病例或重建清单规模变化")
    return rows, integrity


def unit_splits(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_for_split"]].append(row)
    result = []
    for group, members in sorted(groups.items()):
        pool = members[0]["pool"]
        if len({m["pool"] for m in members})!=1:
            raise ValueError(f"同一分组跨主池：{group}")
        if pool=="P1":
            if group in {"NIED_C1-5","SDSU_RPH-PF"}:
                split = "评测"
            elif group in {"NIED_C1-1","NIED_C1-6","SDSU_CIP","SDSU_RPH-PC","SDSU_RPH-NP"}:
                split = "开发"
            else:
                split = "单阶段参照"
        elif pool=="P3":
            split = "评测" if group in {"UBID-BR-02","UBID-BR-04"} else "开发"
        else:
            split = "仅编目" if pool=="P4" else "整柱封存"
        result.append(dict(unit_id=members[0]["unit_id"], group_for_split=group, pool=pool,
                           files=len(members),p2_subset=sum(m["subset"]=="P2" for m in members),
                           repaired_files=sum(m["state"].startswith("R-") for m in members),
                           split=split, confirmation="2026-12-03 用户确认整件分池与五桥划分"))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    public=nonsealed_rows()
    sealed, integrity=sealed_rows()
    rows=public+sealed
    if Counter(r["pool"] for r in rows)!=dict(P1=389,P3=378,P4=251,P5=454):
        raise ValueError("主池分母与清单不符")
    if len({r["file_id"] for r in rows})!=1472 or len({r["sha256"] for r in rows})!=1472:
        raise ValueError("哈希或文件编号冲突")
    if sum(r["bytes"] for r in rows)!=5_106_878_851 or sum(bool(r["local_rel_path"]) for r in rows)!=1094:
        raise ValueError("字节数或本地原件数不符")
    p2=[r for r in public if r["subset"]=="P2"]
    if len(p2)!=8 or {r["face_or_view"] for r in p2}!=set("N NW W SW S SE E NE".split()):
        raise ValueError("环拍子集不完整")
    issues=[]
    def issue(row, field, known, action):
        issues.append(dict(file_id=row["file_id"],sha256=row["sha256"] if row["pool"]!="P5" else "",
                           file=row["rel_path"],field=field,
                           known=known,suggested_action=action,status="待核"))
    for row in rows:
        if row["face_or_view"]==UNKNOWN:
            issue(row,"拍摄面或方位不明",row["source_detail"],"保留原视图编号。能从试件坐标或同部位地标核实后再填方位。")
        if row["state"]==UNKNOWN or not row["state_order"]:
            issue(row,"阶段或先后顺序待核",row["state"],"原件日期、调查或加载阶段分别核对；不能排时序的资料不入首次/下一阶段分析。")
        if row["unit_id"]==UNKNOWN:
            issue(row,"楼栋身份待核",row["notes"],"同区域先锁在一个划分组，核对原始调查的建筑标识。")
        if Path(row["rel_path"]).name in {"DSC_0084 copy.jpg","DSC_0087 copy.jpg",
                                          "DSC_0084.jpg","DSC_0087.jpg","THB_Photo2.jpeg","THB_Photo3.jpeg"}:
            issue(row,"同一次采集候选",row["view_id"],"按同名／原报告线索人工核对裁幅和曝光；确认前不赋 same_capture_group。")
        if "同页两图的图注方位相异" in row["notes"]:
            issue(row,"图4-182 两个标称视向疑似同次采集",row["source_detail"],
                  "两幅同试件图版 dHash 距离0，32像素灰度平均绝对差0.159/255；保留原图注，人工核实前不作独立复看。")
    outputs={"manifest.tsv":(rows,FIELDS),"splits.tsv":(unit_splits(rows),None),
             "p2_subset.tsv":([{k:r[k] for k in ("file_id","sha256","unit_id","state","face_or_view","source_detail","rel_path")} for r in p2],None),
             "schoettler_integrity.tsv":(integrity,None),"issues.tsv":(issues,None)}
    encoded={}
    for name,(records,fields) in outputs.items():
        encoded[name]=table_text(records,fields or list(records[0])).encode("utf-8")
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in encoded.items():
        dest=args.out/name
        if dest.exists() and dest.read_bytes()!=data:
            raise FileExistsError(f"已存在不同版本，请新建输出目录：{dest}")
    for name,data in encoded.items():
        dest=args.out/name
        if not dest.exists():
            with dest.open("xb") as output:
                output.write(data)
    print(f"{len(rows)} files, {len(p2)} P2 views, {len(integrity)} live P5 hashes, {len(issues)} issue rows")


if __name__=="__main__":
    main()
