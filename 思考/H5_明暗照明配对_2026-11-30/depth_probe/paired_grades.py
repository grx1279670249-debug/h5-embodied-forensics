"""Compare each route and noise arm to the frozen dark-light method by case ID."""
from collections import Counter
import csv
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return {(r["case"],r["mode"],r["branch"]):r for r in csv.DictReader(stream)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    current = rows(root/"evaluation/逐例结果.csv")
    reference = rows(root.parent/"evaluation/ev_minus4/逐例结果.csv")
    assert current.keys()==reference.keys() and len(reference)==324
    result={}
    for modality in ("low","high"):
        for branch in ("first","repeat","side"):
            subset={k:r for k,r in current.items() if k[1:] == (modality,branch)}
            old=[reference[k] for k in subset]
            new=list(subset.values())
            rgb=[reference[(k[0],"rgb",k[2])] for k in subset]
            assert all(a["grade"]==b["grade"] and a["shape"]==b["shape"] for a,b in zip(old,rgb))
            result[f"{modality}_{branch}"] = dict(n=len(new),
                original_dark_grade=dict(Counter(a["grade"] for a in old)),
                depth_probe_grade=dict(Counter(a["grade"] for a in new)),
                grade_transition=dict(Counter(a["grade"]+"_to_"+b["grade"] for a,b in zip(old,new))),
                probe_H5=dict(Counter(a["outcome"] for a in new)),
                qualified_three_of_three=sum(a["anchors_on_target"]=="3" for a in new),
                off_target_geometry=dict(Counter(a["occlusion"] for a in new if a["grade"]=="off_target")),
                wrong_geometry=dict(Counter(a["occlusion"] for a in new if a["grade"]=="wrong")),
                by_occlusion={level:dict(Counter(a["grade"] for a in new if a["occlusion"]==level))
                              for level in ("low","mid","high")})
    (root/"evaluation/dark_paired_grades.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=1))
