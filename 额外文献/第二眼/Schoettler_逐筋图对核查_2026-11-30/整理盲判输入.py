"""Keep first-view target cues separate from second-view keys and specimen references."""
import csv
import json
from pathlib import Path
from PIL import Image


ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"原始选片/EQ10"


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def from_display(name,x,y,w,h):
    with Image.open(SOURCE/name) as im:
        return [round(x*im.width/w),round(y*im.height/h)]


def main():
    entries={}
    for row in read_csv(ROOT/"逐筋参照/东侧逐根实拍比对/点位与EXIF.csv"):
        name=row["source"]
        assert (SOURCE/name).is_file()
        entries.setdefault(row["group"],[]).append((name,[int(row["x"]),int(row["y"])]))
    for row in read_csv(ROOT/"36xx和37xx复核/marks.csv"):
        if row["key"]!="1":
            continue
        name=row["image"]
        xy=from_display(name,int(row["x_px"]),int(row["y_px"]),int(row["width"]),int(row["height"]))
        entries.setdefault("R-"+row["pair"],[]).append((name,xy))
    g=json.loads((ROOT/"35xx绿管侧复核/东侧三处位置.json").read_text())
    entries["E-lower"]=[]
    for view in g["views"][:2]:
        name=view["file"]; x,y=view["points"][2]
        entries["E-lower"].append((name,from_display(name,x,y,view["width"],view["height"])))
    for row in read_csv(ROOT/"西侧追加两段/坐标.csv"):
        name = row["file"]
        xy = from_display(name, int(row["x"]), int(row["y"]),
                          int(row["width"]), int(row["height"]))
        if xy != [int(row["raw_x"]), int(row["raw_y"])]:
            raise ValueError(f"Original-image coordinate mismatch: {name}")
        entries.setdefault(row["group"], []).append((name, xy))
    # Identifiers contain no answer or azimuth. Registration places are task prompts only.
    jobs={"04":"E-A1","17":"R-A3","25":"E-lower","36":"E-A4",
          "43":"R-A1","51":"W4","59":"E-A2","62":"R-A2","74":"W5","78":"E-A3"}
    if set(jobs.values()) != set(entries) or len(set(jobs.values())) != len(jobs):
        raise ValueError("Each adjudicated segment must appear exactly once")
    out=ROOT/"复看材料"
    out.mkdir(exist_ok=True)
    with (out/"观察输入.csv").open("w",encoding="utf-8-sig",newline="") as readers, (out/"位置评分键.csv").open("w",encoding="utf-8-sig",newline="") as keys:
        rw=csv.writer(readers); kw=csv.writer(keys)
        rw.writerow(["任务号","第一眼原片","第一眼目标x","第一眼目标y","第二眼原片"])
        kw.writerow(["任务号","核对组","第二眼附近x","第二眼附近y","坐标说明"])
        for job,group in jobs.items():
            (a,ax),(b,bx)=entries[group]
            rw.writerow([job,"../原始选片/EQ10/"+a,*ax,"../原始选片/EQ10/"+b])
            kw.writerow([job,group,*bx,"原归档照片上左上为原点，手工近似位置；不是精密三维点或屈曲标签"])


if __name__=="__main__":
    main()
