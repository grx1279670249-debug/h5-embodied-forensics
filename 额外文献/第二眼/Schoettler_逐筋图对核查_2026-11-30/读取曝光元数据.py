"""Read camera settings from selected originals without modifying the research images."""
import csv
from pathlib import Path
from PIL import Image


def main():
    root=Path(__file__).resolve().parent
    pairs=(("东侧相邻断口1",3329,3332),("东侧相邻断口2",3329,3333),
           ("东侧当日绿管",3562,3567),("外弓筋参考组",3713,3715),
           ("外弓筋同ISO/闪光额外观察",3712,3715),
           ("外弓筋近连续、曝光相同",3714,3715),
           ("圆管旁断口",3720,3727),("剥落槽内筋",3730,3732),
           ("斜面痕迹段",3720,3728),("浅色绑线段",3720,3724),
           ("近似视区的自然曝光对照",3314,3315))
    fields=("pair","order","file","width","height","DateTimeOriginal","camera","focal_mm","exposure_s","f_number",
            "iso","flash_raw","flash_fired","exposure_bias_ev")
    path=root/"下载核查/入选原件曝光参数.csv"
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields)
        for name,first,second in pairs:
            for order,i in enumerate((first,second),1):
                source=root/"原始选片/EQ10"/f"IMG_{i}.jpg"
                with Image.open(source) as image:
                    top=image.getexif()
                    ex=top.get_ifd(34665)
                    flash=ex.get(37385)
                    w.writerow((name,order,source.name,*image.size,ex.get(36867),top.get(272),ex.get(37386),
                                ex.get(33434),ex.get(33437),ex.get(34855),flash,
                                None if flash is None else int(flash)&1,ex.get(37380)))


if __name__=="__main__":
    main()
