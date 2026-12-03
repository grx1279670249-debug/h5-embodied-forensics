"""Bounded two-core development run. Existing receipts include failed preparation and earlier probes."""
import fcntl
import math
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from io_study import CONF,OLD,OUT,PKG,PREP,load,save,check

def total():
    return sum((v["cpu_s"]+v["wrapper_cpu_s"]) for p in (PKG/"receipts").glob("*.json") for v in [load(p)])

def run(label,script,args,cap):
    f=PKG/"receipts"/(label+".json")
    if f.exists():
        v=load(f);check(v["status"]=="PASS","old failed run requires a named technical retry");return v
    rc=subprocess.call([sys.executable,"-B",str(OLD/"scripts/bounded_job.py"),"--receipt",str(f),"--cpu",str(cap),
        "--memory-gib","8","--label",label,"--",sys.executable,"-B",str(PKG/"scripts"/script),*args],stdout=subprocess.DEVNULL)
    check(rc==0, label+" failed; see "+str(f.with_suffix(".log")))
    return load(f)

def main():
    conf=load(CONF);worlds=load(PREP/"receipt.json")["worlds"];bound=conf["cpu_cap_s"]
    check(load(OUT/"single_column.json")["status"]=="PASS","single column required")
    reserve=1500; check(total()+900+reserve<bound,"probe CPU cap")
    probe=run("registered_world_01","matrix.py",worlds[:1],900)
    projected=total()+1.8*probe["cpu_s"]*(len(worlds)-1)+reserve
    save(OUT/"budget_gate.json",dict(status="PASS" if projected<=bound else "HOLD",probe_world=worlds[0],
        grouped_probe_arms=36,probe_cpu_s=probe["cpu_s"],conservative_projected_cpu_s=projected,
        previous_attempts_included=True,cap_cpu_s=bound))
    check(projected<=bound,"external resource approval needed")
    groups=[worlds[1:7],worlds[7:]]
    caps=[max(300,math.ceil(3*probe["cpu_s"]*len(g)+100)) for g in groups]
    check(total()+sum(caps)+reserve<=bound,"hard reservation cap")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run,"group_"+str(i),"matrix.py",g,cap) for i,(g,cap) in enumerate(zip(groups,caps))]
        for future in futures:future.result()
    receipts=[load(OUT/"world_receipts"/(w+".json")) for w in worlds]
    n=sum(r["registered"] for r in receipts)
    check(len({r["code_hash"] for r in receipts})==1 and n==432,"matrix coverage and source identity")
    save(OUT/"matrix_status.json",dict(status="PASS",worlds=12,main=384,passive=48,registered=n,
        code_hash=receipts[0]["code_hash"],worker_cpu_so_far=total()))
    print("PASS",n,"runs",flush=True)

if __name__=="__main__":
    with (PKG/"run.lock").open("a") as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
