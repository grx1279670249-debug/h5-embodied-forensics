"""Reproduce the existing delivery in a disposable tree; never write into the source delivery."""
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "M3_交付记录"
STUDY = BASE / "2026-11-20_P2_C1表面与露筋报告修复"
SCI_PY = Path("/home/gu/miniconda3/envs/open3d_test/bin/python")
PUBLIC_PY = Path("/usr/bin/python3")
PROJECT_PY = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
PURE = ROOT / "code/forensics/.venv/lib/python3.12/site-packages"
TECH = HERE / "复现收据.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    target = json.loads((STUDY / "server_manifest.json").read_text())["files"]
    mismatched = [n for n,(size,h) in target.items() if (STUDY/n).stat().st_size!=size or sha(STUDY/n)!=h]
    remote = json.loads((HERE / "远端只读快照.json").read_text())
    receipt = dict(date="2026-11-20", local_platform=platform.platform(), delivery_members=len(target),
                   local_manifest_mismatches=mismatched, remote_members=remote["remote_member_count"],
                   remote_member_mismatches=remote["failed_members"],
                   remote_manifest_matches=remote["server_manifest_sha"]==sha(STUDY/"server_manifest.json"),
                   remote_live_mismatches=[k for k,v in remote["live_code"].items() if sha(ROOT/k)!=v], commands=[])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    def cmd(label,args,cwd,extra=None,timeout=240):
        start=time.monotonic()
        try:
            p=subprocess.run([str(a) for a in args],env={**env,**(extra or {})},cwd=cwd,capture_output=True,text=True,timeout=timeout)
            code=p.returncode; log=(p.stdout+"\n"+p.stderr).strip()
        except subprocess.TimeoutExpired as exc:
            code=124;log="Timed out: "+str(exc)
        receipt["commands"].append(dict(label=label,program=str(args[0]),arguments=[str(a) for a in args[1:]],
                                        returncode=code,wall_s=round(time.monotonic()-start,3),last_output=log[-6500:]))
        TECH.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
        print(label,code,log[-150:],flush=True)
        return code
    with tempfile.TemporaryDirectory(prefix="whole-model-review-") as temporary:
        tmp=Path(temporary);cat=tmp/"M3_交付记录";cat.mkdir();fresh=tmp/"fresh";leaf=cat/STUDY.name
        shutil.copytree(STUDY,leaf)
        for name in ("2026-11-18_视角相关取证与超声分配","2026-11-07_全桥基础环境与范围合同","2026-11-08_全桥预算档位与参考策略"):
            (cat/name).symlink_to(BASE/name,target_is_directory=True)
        pure=tmp/"pure";pure.mkdir()
        for name in ("_pytest","pytest","pluggy","iniconfig","packaging","pygments","mpmath","py.py"):
            (pure/name).symlink_to(PURE/name)
        (pure/"tomli").symlink_to(PURE/"pip/_vendor/tomli")
        testdir=ROOT/"code/forensics/tests"
        modern=("surface_reports","view_modalities","h5_ultrasound_quotas","evidence_schema","structural_prior","prior_protocol","h5_mixed_state")
        numeric=("h5_model_a","h5_prior_mismatch","h5_decision_interface","h5_bridge_evaluation","h5_inventory_evaluation_v2",
                 "h5_bearing_x","h5_feedback_trial","h5_column_location_policy","h5_inventory_review","h5_task_state","task_contract")
        for label,py,names,path in (("public-contract-tests",PUBLIC_PY,modern,str(ROOT/"code")),
                                     ("inference-and-task-tests",SCI_PY,numeric,str(pure)+os.pathsep+str(ROOT/"code"))):
            cmd(label,[py,"-B","-m","pytest","-q","-p","no:cacheprovider",*[testdir/("test_"+n+".py") for n in names]],tmp,{"PYTHONPATH":path})
        if cmd("archive-independent-audit",[SCI_PY,"-B",leaf/"audit.py"],tmp)==0:
            receipt["rerun_scalar_audit"]=json.loads((leaf/"独立核验.json").read_text())
        stages=("prepare","fixtures","predict","score","integration")
        for stage in stages:
            if cmd("fresh-"+stage,[SCI_PY,"-B",leaf/"experiment.py",stage],tmp,{"SURFACE_STUDY_OUTPUT":str(fresh)})!=0:
                break
        rawfiles=["public_pairs.csv.gz","private_samples.csv.gz","report_counts.csv","geometry.json"]
        receipt["fresh_content_matches"]={}
        for name in rawfiles:
            if (fresh/name).is_file():
                def raw(p):
                    return gzip.decompress(p.read_bytes()) if name.endswith(".gz") else p.read_bytes()
                receipt["fresh_content_matches"][name]=raw(fresh/name)==raw(STUDY/"results"/name)
        def table(path):
            opened=gzip.open(path,"rt") if path.suffix==".gz" else path.open()
            with opened as f:
                yield from csv.DictReader(f)
        tables={}
        for name in ("predictions.csv.gz","sample_scores.csv.gz","scores_by_condition.csv"):
            if not (fresh/name).exists(): continue
            n=0;mx=0.;diffids=0
            for old,new in zip(table(STUDY/"results"/name),table(fresh/name),strict=True):
                n+=1
                for k,orig in old.items():
                    if orig==new[k]: continue
                    try: diff=abs(float(orig)-float(new[k]))
                    except ValueError: diffids+=1
                    else: mx=max(mx,diff) if math.isfinite(diff) else float("inf")
            tables[name]=dict(rows=n,max_abs_difference=mx,non_numeric_mismatches=diffids)
        receipt["fresh_numeric_tables"]=tables
        if (fresh/"bridge_summary.json").exists():
            a=json.loads((fresh/"bridge_summary.json").read_text());b=json.loads((STUDY/"results/bridge_summary.json").read_text())
            receipt["fresh_bridge"]=dict(actions=a["compared_actions"],same_target_counts=a["P2_C1_counts"]==b["P2_C1_counts"],
                    same_ledger=a["summary"]["surface_observation"]==b["summary"]["surface_observation"],
                    time_difference=a["summary"]["time_s"]-b["summary"]["time_s"])
    receipt["original_delivery_unchanged"]=all((STUDY/n).stat().st_size==size and sha(STUDY/n)==h for n,(size,h) in target.items())
    TECH.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")


def compatible_contracts():
    # Use installed, ABI-compatible Shapely/NumPy/SciPy and a clean pytest cache.
    names=("surface_reports","view_modalities","h5_ultrasound_quotas","evidence_schema","structural_prior",
           "prior_protocol","h5_mixed_state","bridge_surface","task_entry_boundary","h5_mixed_evaluation",
           "h5_bridge_reference_policies","h5_column_inventory_priority")
    env=dict(os.environ,PYTHONPATH=str(ROOT/"code")+os.pathsep+str(PURE),PYTHONDONTWRITEBYTECODE="1",
             PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    if hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    args=[str(PROJECT_PY),"-B","-m","pytest","-q","-p","no:cacheprovider",
          *[str(ROOT/"code/forensics/tests"/("test_"+n+".py")) for n in names]]
    with tempfile.TemporaryDirectory(prefix="model-audit-py312-") as work:
        t=time.monotonic()
        p=subprocess.run(args,cwd=work,env=env,capture_output=True,text=True,timeout=180)
        result=dict(command=args,packages=str(PURE),returncode=p.returncode,wall_s=time.monotonic()-t,
                    tests=names,output=p.stdout+p.stderr)
    (HERE/"兼容环境回归.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(result["returncode"],result["output"][-750:])
    return p.returncode


def geometry_diff():
    def compare(a,b,path,differences):
        if isinstance(a,dict):
            assert a.keys()==b.keys(),path
            for k in a:compare(a[k],b[k],path+"."+k,differences)
        elif isinstance(a,list):
            assert len(a)==len(b),path
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,f"{path}[{i}]",differences)
        elif a!=b:
            differences.append([path,a,b,abs(a-b) if isinstance(a,(int,float)) and isinstance(b,(int,float)) else None])
    result=[]
    for name,py,pythonpath in (("cross-env",SCI_PY,""),("project-libs",PROJECT_PY,str(PURE))):
        with tempfile.TemporaryDirectory(prefix="geometry-compare-") as tmp:
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",SURFACE_STUDY_OUTPUT=tmp,PYTHONPATH=pythonpath,
                     OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            p=subprocess.run([str(py),"-B",str(STUDY/"experiment.py"),"prepare"],env=env,cwd=tmp,
                             capture_output=True,text=True,timeout=60,check=True)
            orig=STUDY/"results/geometry.json";fresh=Path(tmp)/"geometry.json"
            diff=[];compare(json.loads(orig.read_text()),json.loads(fresh.read_text()),"geometry",diff)
            result.append(dict(environment=name,bitwise_equal=sha(orig)==sha(fresh),changed_leaves=len(diff),
                               maximum_abs_difference=max([d[3] or 0 for d in diff]+[0]),details=diff))
    (HERE/"几何跨环境复核.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print([(x["environment"],x["changed_leaves"],x["maximum_abs_difference"]) for x in result])


if __name__=="__main__":
    if sys.argv[1:] == ["--contract-tests"]:
        raise SystemExit(compatible_contracts())
    if sys.argv[1:] == ["--geometry-diff"]:
        geometry_diff()
    else:
        main()
