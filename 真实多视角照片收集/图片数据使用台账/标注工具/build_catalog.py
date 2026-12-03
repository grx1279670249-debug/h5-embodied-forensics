"""根据已经登记的来源、图号、版本与权利资料编目，不按判读结果选图。"""
import csv
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
PHOTO=BASE.parent


def read(path,sep="\t"):
    with path.open(encoding="utf-8-sig",newline="") as h:return list(csv.DictReader(h,delimiter=sep))


def main():
    field={r["SHA256"]:r for r in read(PHOTO/"现场记录/逐图来源与核查.tsv")}
    qew={r["sha256"]:r for r in read(PHOTO/"尼亚加拉QEW桥/逐图来源与许可.csv",",")}
    table=[]
    for r in read(BASE/"manifest.tsv"):
        p=Path(r["rel_path"]);src=r["source"];spec=r["unit_id"];dg=r["sha256"]
        if r["pool"]!="P4" and not(r["subset"]=="P2" and r["face_or_view"] in {"W","SW"}):continue
        high=False
        rights="否"
        version="未加工；沿用所登记的发布版"
        use="第5章，试件／现场背景与遮挡示例"
        if src=="EPFL":
            credit="Raluca Constantin、Katrin Beyer；EPFL U形墙公开试验，"+r["source_detail"]
            caption=f'{spec} 墙试件，{r["state"]}，原片 {p.name}。'
            if p.stem in {"IMG_4825","IMG_4826"}:
                high=True;caption+=f'试后同一剥落带的{r["face_or_view"]}，可对照浅色残片、保护层断口及其后方的遮挡。'
            rights="是"
            use="第5章视角与遮挡；墙试件定性材料"
            usage="CC0，保留作者和试验论文引用 https://doi.org/10.1016/j.engstruct.2015.10.018"
        elif src=="QEW":
            srcrow=qew[dg];number=int(srcrow["number"])
            credit=srcrow["photographer"]+"，Commons 首发版 "+str(number)
            caption=f"{spec}，Achim Hering 实拍系列第 {number} 幅。"
            if number in (33,34):
                high=True;caption+=f'同一盖梁端底面的{r["face_or_view"]}，保留折角、露筋和邻近锈痕。'
            usage=srcrow["license_url"]+"；署名并说明裁切、标线或拼版"
            rights="是" if srcrow["license"]=="CC BY 3.0" and srcrow["photographer"] else "否"
        elif src=="现场":
            v=field[dg];credit=v["作者或来源"]+"，"+v["图号/定位"]
            caption=v["组名"].split("_",1)[-1]+"，"+v["视图性质"]+"。"
            if p.name in {"EERI_Fig5-08.jpg","EERI_Fig5-09.jpg","EERI_Fig5-10.jpg"}:
                high=True
                caption+=("对侧柱面用于说明额外覆盖。" if "10" in p.name else "可与同组另一张照片对照同一柱铰区。")
            if p.name.startswith("NILIM_"):
                version="保留作者三联图；归档时转存PNG"
            elif p.name.startswith("Frontiers_"):
                version="保留发表版内已有框线，本次无新增处理"
            usage=v["使用条件"]+"；入稿时对所选图的第三方署名与原图权利再核。"
        elif src=="集集":
            rep=p.name.startswith("THB")
            credit=("公路主管部门炎峰桥震损调查" if rep else "台湾国家地震工程研究中心震害图录")+"，"+spec+" 图"+r["source_detail"]
            caption=spec+"，集集地震震害调查，图"+r["source_detail"]+"。"
            if p.name=="石圍橋_04.jpg":
                high=True;caption+="图录定位北上 P1，可说明该墩挠剪裂纹的位置；无逐筋双视角参照。"
            usage="公开图录或报告；单幅再发表许可待核"
        elif src=="FHWA":
            credit="FHWA 柱—桩连接试验附录，图"+r["source_detail"]
            caption=f'{spec} 试件，{r["state"]}，图 {r["source_detail"]}。'
            if "184" in p.stem:version="作者原拼版，保留整张"
            usage="该报告页面未列本图开放再发表许可"
        else:
            credit="NIED 技术资料第369号，PDF第66页，"+r["source_detail"].split(" / ")[0]
            caption=f'C1-5 全部激振后，自名义{r["face_or_view"]}面拍摄。相邻方向只提供单柱终态可见性案例。'
            high=True
            use="第5章，足尺柱环拍的可见范围"
            usage="内部编目；引用图号，使用出版图版前逐图核权"
        table.append(dict(file_id=r["file_id"],sha256=dg,rel_path=r["rel_path"],intended_use=use,
                          caption_draft=caption,credit=credit,source_ref=r["source_ref"],license=r["license"],
                          modified=version,rights_checked=rights,rights_basis=usage,
                          priority="优先核看" if high else "普通",selection="分析后定稿"))
    dest=BASE/"figures_catalog.tsv"
    if dest.exists():raise FileExistsError("已有目录，如需修订请保留原版。")
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,table[0],delimiter="\t",lineterminator="\n");w.writeheader();w.writerows(table)
    print(len(table),"条候选；优先",sum(r["priority"]=="优先核看" for r in table))


if __name__=="__main__":
    main()
