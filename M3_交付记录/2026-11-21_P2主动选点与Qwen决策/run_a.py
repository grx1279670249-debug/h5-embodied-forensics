"""Run the five paired policies on the same signed candidate panel and independently generated worlds."""
import argparse
import fcntl
import resource
import time
from study import *
from environment import geometry, world_for, PairedSensor
from episode import Experiment, Episode


def run(split,limit=None):
    exp=Experiment(geometry());g=exp.g
    public=dict(registered_targets={c:sorted(exp.targets[c]) for c in COLS},actions=exp.panel,start=g.start,
                move_seconds={s:{d:v for (src,d),v in exp.distance.items() if src==s} for s in {src for src,_ in exp.distance}})
    panel_file=OUT/"public/panel.json.gz"
    if panel_file.exists():check(digest(load(panel_file))==digest(public),"panel drift")
    else:write(panel_file,public)
    ids=PRO["development_worlds"] if split=="development" else [f"N{i:02d}" for i in range(1,25)]
    for label in ids[:limit]:
        complete=OUT/split/label/"complete.json"
        if complete.exists():
            old=load(complete)
            check(old["freeze"]==sha(HERE/"freeze.json") and all(sha(complete.parent/k)==v for k,v in old["files"].items()),"checkpoint integrity")
            continue
        w,tape,branches=world_for(label,exp.priors,exp.conf)
        private=dict(branch=branches,seed=w["environment_seed"],identity=w["private_state_id"],
                     cells={p:list(cell) for p,cell in w["cells"].items() if p.split(":")[0] in COLS})
        write(complete.parent/"private/world.json.gz",private)
        artifacts=["private/world.json.gz"]
        for variant in PRO["map_variants"]:
            for arm in PRO["arms"]:
                sensor=PairedSensor(w,tape,exp.conf)
                began=time.perf_counter();ep=Episode(exp,sensor,variant,arm)
                init=time.perf_counter()-began
                ep.timing["prepare_s"]+=init
                data=ep.finish();data.update(arm=arm,map_variant=variant,initialization_s=init,
                    host_episode_wall_s=time.perf_counter()-began,panel_sha=digest(exp.panel))
                name=variant+"/"+arm+".json.gz";write(complete.parent/name,data);artifacts.append(name)
        write(complete,dict(freeze=sha(HERE/"freeze.json"),files={k:sha(complete.parent/k) for k in artifacts}))
        print(split,label,"10 episodes",flush=True)


def guarded(stage,func):
    OUT.mkdir(exist_ok=True,parents=True)
    lock=(OUT/("."+stage+".lock")).open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    allowance={"development":550,"new":1300,"probe":90,"score":120,"finite":240,"brain":1650,"verify":400}[stage]
    prior=[]
    for p in OUT.glob(f"receipts/{stage}_*.json"):
        r=load(p);prior.append(r["cpu_s"] if r["status"]!="RUNNING" else r["reserved_s"])
    left=int(allowance-sum(prior))
    check(left>5,"stage CPU allocation exhausted")
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-1]})
    resource.setrlimit(resource.RLIMIT_CPU,(left,left+1))
    start=time.perf_counter();p=OUT/f"receipts/{stage}_{time.time_ns()}.json"
    rec=dict(status="RUNNING",stage=stage,reserved_s=left,utc_start=time.time(),python=sys.version.split()[0],
             cpu_s=0,core=list(os.sched_getaffinity(0)),freeze=sha(HERE/"freeze.json"));write(p,rec)
    try:
        for name,h in load(HERE/"freeze.json").items():check(sha(HERE/name)==h,"frozen source/input changed: "+name)
        func();rec["status"]="PASS"
    except BaseException as exc:
        rec.update(status="FAIL",error=repr(exc));raise
    finally:
        children=resource.getrusage(resource.RUSAGE_CHILDREN)
        rec.update(cpu_s=time.process_time()+children.ru_utime+children.ru_stime,wall_s=time.perf_counter()-start,
                   utc_end=time.time(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write(p,rec)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("probe","development","new"))
    args=parser.parse_args()
    guarded(args.stage,lambda:run("development" if args.stage=="probe" else args.stage,1 if args.stage=="probe" else None))
