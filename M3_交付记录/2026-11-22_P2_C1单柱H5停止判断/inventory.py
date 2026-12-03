"""Hash all deliverables, verify registered sources and compare the server inventory locally."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def members():
    reg=json.loads((HERE/"freeze.json").read_text())
    for name,h in reg.items():
        if sha(HERE/name)!=h:raise ValueError("registered source or input changed: "+name)
    for n in ("historical","calibration","holdout"):
        assert json.loads((HERE/"results"/(n+"_status.json")).read_text())["status"]=="FINISHED"
    assert json.loads((HERE/"job_state.json").read_text())["stage"]=="FINISHED"
    for name in ("results/independent_audit.json","results/source_isolation.json","results/live_check.json",
                 "results/specimen_stress.json","results/declaration_cases.json","逐工单停止决定.csv","实施结果与验收.md","本地独立复算.json"):
        assert (HERE/name).is_file(),name
    paths=[p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py",".json",".gz",".csv",".log",".md")
           and p.name not in ("服务器交付哈希.json","本地回收核对.json") and "__pycache__" not in p.parts]
    paths.extend(ROOT / p for p in ("code/forensics/policies/h5_column_stop.py","code/forensics/policies/h5_stopped_inspection.py",
                                    "code/forensics/tests/test_h5_column_stop.py"))
    files={os.path.relpath(p,HERE):sha(p) for p in sorted(set(paths))}
    return dict(count=len(files),registered=len(reg),files=files)


if __name__=="__main__":
    manifest=HERE/"服务器交付哈希.json";current=members()
    if sys.argv[1:]==["--record"]:
        manifest.write_text(json.dumps(current,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    else:
        expected=json.loads(manifest.read_text())
        if expected!=current:
            fs=expected["files"];obs=current["files"]
            raise ValueError(dict(missing=sorted(fs.keys()-obs.keys()),extra=sorted(obs.keys()-fs.keys()),
                                  different=[n for n in fs.keys()&obs.keys() if fs[n]!=obs[n]]))
    print(current["count"],"deliverables;",current["registered"],"frozen inputs;",sha(manifest))
