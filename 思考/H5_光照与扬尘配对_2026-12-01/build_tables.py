"""Independently re-count the CSV cases and write human-readable cross-condition tables."""
import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

from plume import write_json

DUST = {"none":"无尘","light":"轻尘","heavy":"重尘"}
LIGHT = {"ev0":"参考","ev_minus2":"1/4","ev_minus4":"1/16"}
MODES = ("rgb","low","high")
SHOTS = ("repeat","side")


def records(path):
    with path.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def main(root):
    out=root/"evaluation"
    cases=records(out/"逐例读数与H5.csv")
    pairs=records(out/"配对转移.csv")
    by={}
    for r in cases:
        key=tuple(r[k] for k in ("method","dust","light","shot","mode"))
        assert r["case"] not in by.setdefault(key,{})
        by[key][r["case"]]=r
    assert len(by)==12*9 and all(len(items)==36 for items in by.values())
    ids=set(next(iter(by.values())))
    assert all(set(items)==ids for items in by.values())
    paired={}
    examples={}
    for r in pairs:
        key=tuple(r[k] for k in ("method","dust","light","shot","mode"))
        method,dust,light,shot,mode=key
        cmp=r["contrast"]
        old={"add_depth":(method,dust,light,shot,"rgb"),"first_rgb_to_second":(method,dust,light,"front","rgb"),
             "repeat_to_side":(method,dust,light,"repeat",mode),"clear_to_dust":(method,"none",light,shot,mode)}[cmp]
        counts=Counter((by[old][c]["grade"],by[key][c]["grade"]) for c in ids)
        for a,b in itertools.product(("right","wrong","unknown","off_target","range_unsupported"), repeat=2):
            assert counts[a,b]==int(r[f"{a}_to_{b}"])
        assert sum(counts.values())==36 and sum(int(r[f]) for f in ("right","wrong","needs_review"))==36
        assert int(r["new_wrong"])==sum(v for (a,b),v in counts.items() if b=="wrong" and a!="wrong")
        assert int(r["corrected_wrong"])==counts["wrong","right"]
        assert int(r["h5_undetermined"])==sum(by[key][c]["h5"]=="undetermined" for c in ids)
        paired[(*key,cmp)]=r
        if cmp=="add_depth":
            def details(c):
                x=by[key][c]
                return dict(id=c,amplitude_mm=int(x["amplitude_mm"]),occlusion=x["occlusion"],placement=int(x["placement"]),
                            old=by[old][c]["grade"],new=x["grade"])
            examples["/".join(key)]=[details(c) for c in sorted(ids) if by[old][c]["grade"]!=by[key][c]["grade"]]
    def shape_cell(method,dust,light,shot,mode):
        r=paired[method,dust,light,shot,mode,"add_depth"]
        return " / ".join(r[k] for k in ("corrected_wrong","new_wrong","needs_review"))
    lines=["# 36 个配对几何在各条件下的计数","",
           "表内每格分母均为 36。同一批几何反复使用，其中有 9 个遮挡与扰动构型；跨格相加不是独立试件数。","",
           "## 第二眼追加点云","",
           "每格依次为 **原来判错后改对 / 新引入有同筋支撑的形态错误 / 加点云后仍需保留未定**。最后一项含判读器已报未定、明确输出但未通过同筋或回波核对的情况。同筋已核但客观上判错的读数计入错误。原错转未定列在第四张表。","",
           "| 光强 | 尘况 | 原位·低噪 | 侧移·低噪 | 原位·高噪 | 侧移·高噪 |","|---|---|---:|---:|---:|---:|"]
    order=[("repeat","low"),("side","low"),("repeat","high"),("side","high")]
    for light,dust in itertools.product(LIGHT,DUST):
        lines.append("| "+" | ".join([LIGHT[light],DUST[dust]]+[shape_cell("primary",dust,light,s,m) for s,m in order])+" |")
    lines.extend(["","## 无尘和含尘条件下的读数构成","","每个单元格写作 **正确 / 判错 / 判读器未定 / 明确输出但身份或回波来源未核实**。表内各列评的都是当眼的形态。","",
                  "| 光强 | 尘况 | 原位 RGB | 原位 RGB＋低 | 原位 RGB＋高 | 侧拍 RGB | 侧拍 RGB＋低 | 侧拍 RGB＋高 |","|---|---|---:|---:|---:|---:|---:|---:|"])
    for light,dust in itertools.product(LIGHT,DUST):
        vals=[]
        for shot,mode in itertools.product(SHOTS,MODES):
            cnt=Counter(a["grade"] for a in by["primary",dust,light,shot,mode].values())
            vals.append(" / ".join(str(v) for v in (cnt["right"],cnt["wrong"],cnt["unknown"],cnt["off_target"]+cnt["range_unsupported"])))
        lines.append("| "+" | ".join([LIGHT[light],DUST[dust],*vals])+" |")
    lines.extend(["","## 首眼相同，原位第二眼改为侧拍","","每格依次为 **新增正确 / 丢失原有正确 / 新引入有同筋支撑的错误**。同一个病例可以出现在两个指标中，例如原本正确变成错误。","",
                  "| 光强 | 尘况 | RGB | RGB＋低噪 | RGB＋高噪 |","|---|---|---:|---:|---:|"])
    for light,dust in itertools.product(LIGHT,DUST):
        vals=[]
        for mode in MODES:
            r=paired["primary",dust,light,"side",mode,"repeat_to_side"]
            vals.append(" / ".join(r[k] for k in ("gained_right","lost_right","new_wrong")))
        lines.append("| "+" | ".join([LIGHT[light],DUST[dust],*vals])+" |")
    lines.extend(["","## RGB 已判错，追加深度后是什么结果","","每格依次为 **改对 / 改为未定或失去来源支撑 / 仍明确判错**。三数之和等于该机位纯 RGB 的有同筋支撑错误数。","",
                  "| 光强 | 尘况 | 原位·低噪 | 侧移·低噪 | 原位·高噪 | 侧移·高噪 |","|---|---|---:|---:|---:|---:|"])
    for light,dust in itertools.product(LIGHT,DUST):
        vals=[]
        for shot,mode in order:
            r=paired["primary",dust,light,shot,mode,"add_depth"]
            vals.append(f"{r['corrected_wrong']} / {int(r['wrong_to_unknown'])+int(r['wrong_to_unsupported'])} / {r['retained_wrong']}")
        lines.append("| "+" | ".join([LIGHT[light],DUST[dust],*vals])+" |")
    lines.extend(["","## 最暗档的补充判读","","用原暗光照片定位两道标记，再从当眼深度寻找筋体边缘。使用上轮已固定的判读器。每格依次为 **正确 / 判错 / 需保留未定**。","",
                  "| 尘况 | 原位·低噪 | 侧移·低噪 | 原位·高噪 | 侧移·高噪 |","|---|---:|---:|---:|---:|"])
    for dust in DUST:
        vals=[]
        for shot,mode in order:
            r=paired["depth_first",dust,"ev_minus4",shot,mode,"add_depth"]
            vals.append(" / ".join(r[k] for k in ("right","wrong","needs_review")))
        lines.append("| "+" | ".join([DUST[dust],*vals])+" |")
    lines.extend(["","逐例输入、判读、来源比例和 H5 概率见[逐例表](逐例读数与H5.csv)。所有转移，包括原来未定后得到正确、错误和新增无身份支撑，见[配对转移](配对转移.csv)。点击[条件计数](条件计数.csv)可查看每个组的正式确认与正式未定。",""])
    (out/"完整对照表.md").write_text("\n".join(lines))
    write_json(out/"判读改变的具体病例.json",examples)
    print("RECOUNT_OK",len(cases),len(pairs),len(ids))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
