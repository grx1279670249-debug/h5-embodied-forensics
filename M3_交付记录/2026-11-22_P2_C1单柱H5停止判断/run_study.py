"""Separated acquisition, public prediction, private scoring and cutoff sealing."""
import argparse
import fcntl
import multiprocessing
import os
import platform
import resource
from time import time,process_time
import traceback

from stop_common import (COLUMN,HERE,OUT,PRE,PRO,VARIANTS,check,digest,historic,load,make_experiment,new_world,
                         public_forecasts,public_inputs,sha,world_folder,write)
from acquire import Collector
from score_stop import summarize

EXP=None
INPUTS=None


def verify_freeze():
    reg=load(HERE/"freeze.json")
    for name,h in reg.items():
        check(sha(HERE/name)==h,"changed registered item: "+name)
    return sha(HERE/"freeze.json")


def lock_workpoints():
    summary=load(OUT/"calibration/summary.json")
    lock=dict(cutoffs=summary["cutoffs"],calibration_n=summary["worlds"],
              calibrated_summary_sha=sha(OUT/"calibration/summary.json"),freeze=verify_freeze(),
              decisions_sha=sha(OUT/"calibration/decisions.json.gz"),utc=time())
    path=OUT/"cutoffs.lock.json"
    if path.exists():
        old=load(path)
        check(all(old[k]==v for k,v in lock.items() if k!="utc"),"existing cutoff lock differs")
        return old
    write(path,lock)
    return lock


def required_lock():
    path=OUT/"cutoffs.lock.json"
    lock=load(path)
    check(lock["freeze"]==sha(HERE/"freeze.json") and lock["calibration_n"]==256 and
          lock["calibrated_summary_sha"]==sha(OUT/"calibration/summary.json") and
          lock["decisions_sha"]==sha(OUT/"calibration/decisions.json.gz"),"invalid calibration lock")
    return lock


def write_world(arg):
    split,i,signature=arg
    start=process_time()
    folder=world_folder(split,i)
    if (folder/"complete.json").exists():
        record=load(folder/"complete.json")
        check(record["signature"]==signature and all(sha(folder/f)==h for f,h in record["files"].items()),
              "previous output mismatch")
        return record["cpu_s"]
    panel,priors,channel=INPUTS
    if split=="historical":
        tape,truth_path=historic(i,panel)
        variants=("declared",)
    else:
        seed=PRO[split]["first_seed"]+i
        w,world=new_world(EXP,seed)
        collector=Collector(EXP,w)
        tape=collector.full_tape()
        variants=VARIANTS
    write(folder/"public.json.gz",tape)
    forecasts=public_forecasts(tape,panel,priors,channel,variants)
    write(folder/"prefixes.json.gz",forecasts)
    # Labels are retained by the simulator and joined by the evaluator only after public predictions are committed.
    if split=="historical":
        world=load(truth_path)
    truth=dict(seed=world["seed"],identity=world["identity"],
               cells={p:c for p,c in world["cells"].items() if p.startswith(COLUMN+":")})
    check(len(truth["cells"])==PRO["scope_sites"],"incomplete column truth")
    write(folder/"private.json.gz",truth)
    files={name:sha(folder/name) for name in ("public.json.gz","prefixes.json.gz","private.json.gz")}
    cpu=process_time()-start
    write(folder/"complete.json",dict(signature=signature,files=files,cpu_s=cpu))
    return cpu


def register_seeds():
    old=set()
    for split in ("development","holdout"):
        for f in (PRE/"results"/split).glob("world_*/private.json.gz"):
            old.add(load(f)["seed"])
    from stop_common import study
    old.update(load(PRE.parent/"2026-11-21_P2主动选点与Qwen决策/protocol.json")["new_world_seeds"])
    old.update(load(p)["environment_seed"] for p in (study.OLD/"prepared/private").glob("W*.json.gz"))
    new={}
    for split in ("calibration","holdout"):
        spec=PRO[split];new[split]=list(range(spec["first_seed"],spec["first_seed"]+spec["count"]))
    check(not (set(new["calibration"]) & set(new["holdout"]) or old & set(new["calibration"]+new["holdout"])),
          "seed overlap")
    write(OUT/"seeds.json",dict(**new,prior_checked=sorted(old),online_holdout_indices=list(range(1,9))))


def main(split,workers):
    global EXP,INPUTS
    OUT.mkdir(exist_ok=True)
    gate=(OUT/("."+split+".lock")).open("a")
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signature=verify_freeze()
    if split=="holdout":
        lock=required_lock()
        signature=digest((signature,sha(OUT/"cutoffs.lock.json")))
    else:lock=None
    status=OUT/(split+"_status.json")
    start=time();cpu=process_time()
    if status.exists() and load(status)["status"]=="FINISHED":
        raise RuntimeError("stage already finished; use independent verify")
    rec=dict(status="RUNNING",started=start,workers=workers,pid=os.getpid(),host=platform.node(),signature=signature)
    write(status,rec)
    try:
        INPUTS=public_inputs()
        n=PRO["historical_worlds"] if split=="historical" else PRO[split]["count"]
        if split!="historical":
            EXP,_,_=make_experiment()
            check(digest(EXP.panel)==digest(INPUTS[0]),"regenerated public panel differs")
        else:
            register_seeds()
        args=[(split,i,signature) for i in range(n)]
        if workers==1:
            counts=list(map(write_world,args))
        else:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                counts=list(pool.imap_unordered(write_world,args,chunksize=2))
        result=summarize(split,INPUTS[0],lock=lock)
        if split=="calibration":lock_workpoints()
        rec.update(status="FINISHED",worlds=n,summary_sha=sha(OUT/split/"summary.json"),
                   working_points=result["cutoffs"],sum_world_cpu_s=sum(counts))
    except BaseException:
        rec.update(status="FAILED",error=traceback.format_exc());raise
    finally:
        child=resource.getrusage(resource.RUSAGE_CHILDREN)
        rec.update(ended=time(),wall_s=time()-start,cpu_s=process_time()-cpu+child.ru_utime+child.ru_stime)
        write(status,rec)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("historical","calibration","holdout"))
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    main(args.split,args.workers)
