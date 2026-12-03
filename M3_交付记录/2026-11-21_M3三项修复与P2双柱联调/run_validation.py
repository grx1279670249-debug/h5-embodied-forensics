"""Single-core, resumable by named attempts. Failed attempts are retained and counted in the site budget."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def cpu():
    r=resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime+r.ru_stime


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("site",choices=["local","autodl"]);ap.add_argument("attempt")
    ap.add_argument("stages",nargs="*",default=["unit","worlds","paired","offline","legacy","twin"])
    args=ap.parse_args()
    if not args.attempt.isalnum():raise ValueError("alphanumeric attempt name")
    site=HERE/("run_"+args.site);site.mkdir(exist_ok=True)
    lock=(site/".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spent=0.
    for prev in site.glob("*/receipt.json"):
        v=json.loads(prev.read_text())
        spent+=v["cpu_s"] if v["status"]!="RUNNING" else v["reserved_s"]
    remaining=int(3000-spent-5)
    if remaining<1:raise RuntimeError("site CPU limit exhausted")
    out=site/args.attempt;out.mkdir()
    os.environ["M3_VALIDATION_OUT"]=str(out)
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[k]="1"
    os.environ["PYTHONDONTWRITEBYTECODE"]="1";sys.dont_write_bytecode=True
    affin=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{affin[0]})
    resource.setrlimit(resource.RLIMIT_CPU,(remaining,remaining+1))
    code=HERE/"source/code" if (HERE/"source/code").is_dir() else ROOT/"code"
    sys.path.insert(0,str(code))
    receipt=dict(status="RUNNING",site=args.site,python=sys.version.split()[0],core=affin[0],affinity_available=len(affin),
                 reserved_s=remaining,site_previous_cpu_s=spent,cpu_s=0,stages={})
    start=time.monotonic()
    def save():
        receipt.update(cpu_s=cpu(),wall_s=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        tmp=out/"receipt.tmp";tmp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n");tmp.replace(out/"receipt.json")
    save()
    try:
        import numpy,scipy
        import study,validate_history,validate_bridge
        receipt.update(numpy=numpy.__version__,scipy=scipy.__version__)
        def unit():
            names=["test_surface_reports","test_view_modalities","test_h5_ultrasound_quotas","test_view_work_order"]
            suite=unittest.defaultTestLoader.loadTestsFromNames(["forensics.tests."+s for s in names])
            result=unittest.TextTestRunner(verbosity=1).run(suite)
            if not result.wasSuccessful():raise ValueError("unit regression")
            return dict(passed=result.testsRun)
        stages=dict(unit=unit,worlds=validate_history.worlds,paired=validate_history.paired,
                    offline=validate_history.offline_translation,legacy=validate_bridge.legacy,twin=validate_bridge.twin)
        for name in args.stages:
            t=cpu();print(name,"started",flush=True)
            value=stages[name]()
            study.write(name+".json",value)
            receipt["stages"][name]=dict(status="PASS",cpu_s=cpu()-t);save()
            print(name,"PASS",round(cpu()-t,2),flush=True)
        modules={}
        for mod in list(sys.modules.values()):
            path=getattr(mod,"__file__",None)
            if path and getattr(mod,"__name__","").split(".")[0]=="forensics" and Path(path).is_relative_to(code):
                p=Path(path);modules[p.relative_to(code).as_posix()]=study.file_sha(p)
        study.write("source_hashes.json",modules)
        # Use logical names so provenance comparisons work across the two archive directory layouts.
        study.write("input_hashes.json",{str(p.relative_to(ROOT)):h for p,h in study.INPUTS.items()})
        receipt["status"]="PASS"
    except BaseException:
        receipt["status"]="FAIL";receipt["error"]=traceback.format_exc();raise
    finally:save()


if __name__=="__main__":
    main()
