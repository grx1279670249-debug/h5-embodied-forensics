"""将范围、遮挡、尺度和技术失败写回同一份管理问题表。重复运行不重复登记。"""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def main():
    m={r["file_id"]:r for r in read("manifest.tsv")}
    issues=read("issues.tsv")
    seen={(r["file_id"],r["field"]) for r in issues}
    def add(key,field,known,action,status="待核"):
        if (key,field) in seen:return
        row=m.get(key,{})
        issues.append(dict(file_id=key,sha256=row.get("sha256",""),file=row.get("rel_path",""),
                           field=field,known=known,suggested_action=action,status=status))
        seen.add((key,field))
    for r in read("p1_scope_exceptions.tsv"):
        add(r["file_id"],"P1 时序或外观范围单列",r["reason"],"核原报告中的视向、加载步或拆检先后；此前仅限已有参照。")
    for r in m.values():
        if r["unit_id"]=="地震工程_PN3E1" and r["view_id"][:2] in {"e-","f-","g-","h-"}:
            add(r["file_id"],"图中烧入破坏高度提示","PN3E1 图7下排","有不泄漏判据的原照或可审核遮盖副本后，才释放给盲判者。")
    for r in read("p1_image_prelabels.tsv"):
        if r["image_level_only"]=="1":
            add(r["file_id"],"机器未取得可用的高度尺度","保留图级回执","在原图标出柱底与有依据的尺度后再落测区。")
    for r in read("预标注记录/机器输出待核事项.tsv"):
        add(r["file_id"],r["field"],r["known"],r["suggested_action"])
    for r in read("p2_subset.tsv"):
        add(r["file_id"],"逐筋参照未闭合",r["source_detail"],"名义方位已确认；取得可定位筋号、方位及独立末态后再计算 O1。","名义方位已确认；O1暂缺")
    add("P3-口径","UBID 独立剥落标签缺失","作者全部原始标签均为类别0（露筋）","只评有对应标签的类别；另行独立标注后才可追加剥落性能。","范围已确定")
    add("人工复核","分析尚无人工输入","合格人工读数与独立成对复标尚未回收","使用盲核、独立复标入口。人名、时间、原图和来源可核实后才进入分析。")
    with (ROOT/"issues.tsv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,issues[0].keys(),delimiter="\t",lineterminator="\n")
        writer.writeheader();writer.writerows(issues)
    print(len(issues),"项逐文件／方法问题与已限定用途")


if __name__=="__main__":main()
