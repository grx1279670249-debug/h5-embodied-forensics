"""Reproduce archived numerical jobs and replay real, immutable Qwen responses in a temporary project copy."""
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=ROOT/"M3_交付记录/2026-11-21_P2主动选点与Qwen决策"
ENV={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1",
     "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
     "PYTHONPATH":str(ROOT/"code")+os.pathsep+str(ROOT/"code/forensics/.venv/lib/python3.12/site-packages")}


def read(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf-8") as f:return json.load(f)


def sha(path):
    with path.open("rb") as fd:return hashlib.file_digest(fd,"sha256").hexdigest()


def difference(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return max((difference(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((difference(x,y) for x,y in zip(a,b)),default=0.)
    if isinstance(a,float) or isinstance(b,float):return abs(a-b)
    assert a==b,(a,b)
    return 0.


def run(cmd,cwd,extra):
    t=time.perf_counter()
    r=subprocess.run([sys.executable,"-B",*cmd],cwd=cwd,env={**ENV,**extra},
                     capture_output=True,text=True,timeout=160)
    return dict(command=cmd,exit=r.returncode,wall_s=time.perf_counter()-t,stdout=r.stdout[-2400:],stderr=r.stderr[-3200:])


def main():
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
    record=dict(local_python=sys.version.split()[0],original=str(P),new_llm_calls=0)
    with tempfile.TemporaryDirectory(prefix="p2-accept-") as tmp:
        project=Path(tmp)/"project";pkg=project/"M3_交付记录"/P.name
        shutil.copytree(P,pkg,ignore=shutil.ignore_patterns("__pycache__","*.lock"))
        for s in ("2026-11-21_H5同历史先验纠偏","2026-11-18_视角相关取证与超声分配","2026-11-07_全桥基础环境与范围合同","2026-11-08_全桥预算档位与参考策略"):
            (pkg.parent/s).symlink_to(P.parent/s,target_is_directory=True)
        art=pkg/"artifacts";probe=Path(tmp)/"probe";finite=Path(tmp)/"finite"
        base={"P2_RUN_DIR":str(art),"P2_AUDIT_PACKAGE":str(pkg)}
        tests=["code/forensics/tests/"+n+".py" for n in ("test_h5_prior_trust","test_view_work_order","test_surface_reports",
               "test_view_modalities","test_task_contract","test_h5_decision_interface","test_h5_mixed_state","test_h5_ultrasound_quotas")]
        record["commands"]={}
        def once(name,cmd,cwd,extra):
            r=run(cmd,cwd,extra);record["commands"][name]=r
            return r["exit"]==0
        # The score and original validator read the same result set, so they run in order.
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(once,*spec) for spec in [
                ("scorer",["score.py"],pkg,base),("probe",["run_a.py","probe"],pkg,{**base,"P2_RUN_DIR":str(probe)}),
                ("finite",["finite.py"],pkg,{**base,"P2_RUN_DIR":str(finite)}),
                ("normal_tests",["-m","pytest","-p","no:cacheprovider","-q",*tests],ROOT,base)]]
            [f.result() for f in futures]
        orig=P/"artifacts"
        if record["commands"]["scorer"]["exit"]==0:
            paths=("results.json","paired_contrasts.json","evaluation/new_rows.json.gz","evaluation/development_rows.json.gz")
            record["score_reproduction"]={k:dict(byte_equal=sha(art/k)==sha(orig/k),max_abs_diff=difference(read(art/k),read(orig/k))) for k in paths}
        if record["commands"]["probe"]["exit"]==0:
            fields=("capture","patch","action","success","report","src","dst","fees","physical_s","offered_ids")
            actions=0;err=0;clock_err=0;cases=0
            for f in sorted((orig/"development/W01").glob("*/*.json.gz")):
                if f.parent.name=="private":continue
                a,b=read(f),read(probe/f.relative_to(orig));assert len(a["events"])==len(b["events"])
                for x,y in zip(a["events"],b["events"]):
                    err=max(err,difference({k:x[k] for k in fields},{k:y[k] for k in fields}))
                    clock_err=max(clock_err,abs(x["effective_s"]-y["effective_s"]));actions+=1
                for k in ("120","240"):
                    assert a["checkpoints"][k]["steps"]==b["checkpoints"][k]["steps"]
                    err=max(err,difference(a["checkpoints"][k]["belief"],b["checkpoints"][k]["belief"]))
                cases+=1
            record["fresh_probe"]=dict(episodes=cases,actions=actions,max_physical_or_probability_difference=err,
                                       max_measured_clock_difference_s=clock_err)
        if record["commands"]["finite"]["exit"]==0:
            record["two_step_reproduction_max_abs_diff"]=difference(read(finite/"finite_reference.json"),read(orig/"finite_reference.json"))
        # Separate projected B output folders for the deterministic fixture and recorded-model replay.
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(once,*spec) for spec in [
                ("original_validator",["verify_a.py"],pkg,base),
                ("receipt_replay",[str(HERE/"反馈重放.py")],pkg,base),
                ("offline_control",["offline_contract.py"],pkg,base)]]
            [f.result() for f in futures]
        for key,path in (("validator",pkg/"A独立核对.json"),("replayed_model",pkg/"audit_receipt_replay.json"),("deterministic_fixture",pkg/"offline_contract/verification.json")):
            command={"validator":"original_validator","replayed_model":"receipt_replay","deterministic_fixture":"offline_control"}[key]
            if record["commands"][command]["exit"]==0:record[key]=read(path)
    record["all_commands_passed"]=all(r["exit"]==0 for r in record["commands"].values())
    (HERE/"隔离复跑结果.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
    for name,v in record["commands"].items():
        print(name,v["exit"],round(v["wall_s"],2),(v["stderr"][-600:] if v["exit"] else ""))
    if not record["all_commands_passed"]:raise SystemExit(1)


if __name__=="__main__":main()
