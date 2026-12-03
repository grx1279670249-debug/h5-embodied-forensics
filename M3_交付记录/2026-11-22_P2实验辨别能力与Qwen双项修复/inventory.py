"""Compare scientific outputs and public entry points with the frozen server delivery."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def inventory():
    sources={}
    for name in ("A_freeze.json","B_freeze.json","B2_freeze.json","dispatch_freeze.json"):
        for member,expected in json.loads((HERE/name).read_text()).items():
            assert sha(HERE/member)==expected,member
            sources[member]=expected
    members=[p for p in (HERE/"results").rglob("*") if p.is_file()]
    members.extend(HERE.glob("*_status.json"))
    members.extend(HERE.glob("*.log"))
    members.extend(HERE.glob("*.py"))
    members.extend(HERE.glob("*freeze.json"))
    members.extend([HERE/name for name in ("protocol.json","B_首次启动收据.json","实施结果与验收.md","本地回归.json",
        "独立复算_A.json","独立复算_B.json","独立复算_工单.json","独立复算_公开状态.json")])
    members.append(HERE.parents[1]/"code/forensics/tests/test_qwen_p2_grounding.py")
    science={os.path.relpath(p,HERE):sha(p) for p in sorted(set(members))}
    return dict(members=len(science),frozen_dependencies=len(sources),files=science)


if __name__=="__main__":
    result=inventory()
    target=HERE/"服务器交付哈希.json"
    if sys.argv[1:] == ["--record"]:
        target.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    else:
        source=json.loads(target.read_text())
        assert source==result,"local/remote delivery mismatch"
        print("Identical files",result["members"],"frozen dependencies",result["frozen_dependencies"])
