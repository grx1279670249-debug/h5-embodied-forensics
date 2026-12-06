"""Run registered sequential policies after binding every learned checkpoint."""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from forensics.policies.wp1b_ppo import load_policy
from forensics.sim.wp1b_episode import Episode,EpisodeFactory,SETTINGS
from forensics.scripts.run_progression_study import PANEL

FACTORY = POLICIES = SETTINGS_ARGS = None


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def verify_seeds(p):
    intervals=[]
    def span(name,first,count):
        intervals.append((first,first+count,name))
    for i,key in enumerate(SETTINGS):
        span(key,p["first_seed"]+i*p["stride"],p["per_world"])
        span(key+" smoke",p["smoke_first"]+i*p["stride"],p["smoke_count"])
    for i in range(3):
        for tag,seed,n in (("old development",202612050100,192),("old formal",202612100000,1000),
                           ("old smoke",202612200000,2)):
            span(tag,seed+i*10000,n)
    span("development",p["dev_first"],p["dev_count"])
    for i in range(2*p["train_seeds"]):
        span(f"training stream {i}",p["train_first"]+i*p["train_stride"],p["train_stride"])
    ordered=sorted(intervals)
    if any(a[1]>b[0] for a,b in zip(ordered,ordered[1:])):
        raise ValueError("registered seed intervals collide")
    return ordered


def register(pack,p,hash_p):
    result={"protocol_sha256":hash_p,"policies":{}}
    for arm,source in (("RL","agent"),("RL-gen","generator")):
        entries=[]
        for i in range(p["train_seeds"]):
            folder=pack/"training"/source/str(i)
            receipt=json.loads((folder/"receipt.json").read_text())
            entry=receipt["registration"]
            checkpoint=folder/"final.npz"
            if (receipt["transitions"]!=p["proposed_steps_per_seed"] or entry["seed_index"]!=i
                    or entry["source"]!=source or entry["protocol_sha256"]!=hash_p
                    or entry["selection_sha256"]!=p["development_selection_sha256"]
                    or digest(checkpoint)!=receipt["checkpoint_sha256"]):
                raise ValueError("incomplete training provenance: "+str(folder))
            entries.append(dict(seed_index=i,path=str(checkpoint.relative_to(pack)),sha256=digest(checkpoint),
                                receipt_sha256=digest(folder/"receipt.json")))
        result["policies"][arm]=entries
    file=pack/"checkpoints.json"
    if file.exists() and json.loads(file.read_text())!=result:
        raise ValueError("checkpoints differ from the registered version")
    write_json(file,result)


def load_policies(pack,hash_p):
    file=pack/"checkpoints.json"
    obj=json.loads(file.read_text())
    if obj["protocol_sha256"]!=hash_p or set(obj["policies"])!={"RL","RL-gen"}:
        raise ValueError("checkpoint registry protocol mismatch")
    output={}
    for method,entries in obj["policies"].items():
        if [x["seed_index"] for x in entries]!=list(range(5)):
            raise ValueError("missing frozen policy")
        for e in entries:
            source=pack/e["path"]
            if digest(source)!=e["sha256"]:
                raise ValueError("checkpoint validation failed")
        output[method]=[load_policy(pack/e["path"]) for e in entries]
    return output


def seed_episode(seed):
    setting,arms,path,hash_p,reg_hash=SETTINGS_ARGS
    file=path/setting/f"{seed}.json.gz"
    if file.exists():
        with gzip.open(file,"rt") as f:
            prior=json.load(f)
        if (prior["seed"]!=seed or prior["protocol_sha256"]!=hash_p or prior["registry_sha256"]!=reg_hash
                or prior["setting"]!=setting or set(prior["arms"])!=set(arms)):
            raise ValueError("existing trajectory belongs to another run")
        return seed
    w=FACTORY.world(setting,seed)
    all_rows, unique_far, near={}, {}, {}
    for name in arms:
        base=name.split("/")[0]
        w_f=float(name.split("/wF")[1]) if "/wF" in name else .2
        rows=[]
        for policy in POLICIES.get(name,[None]):
            e=Episode(FACTORY,w,base,fallback=w_f)
            outcome=e.evaluate(policy)
            outcome["initial_order"]=e.frozen_order
            far=outcome.pop("far")
            signature=hashlib.sha256(json.dumps(far,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            unique_far.setdefault(signature,far)
            outcome["far_ref"]=signature
            visits=[]
            for site,report in outcome.pop("near"):
                key=str(site)
                if near.setdefault(key,report)!=report:
                    raise ValueError("paired camera changed its readout")
                visits.append(site)
            outcome["visits"]=visits
            rows.append(outcome)
        all_rows[name]=rows
    record=dict(seed=seed,setting=setting,protocol_sha256=hash_p,registry_sha256=reg_hash,
                truth=w.private_snapshot(),near=near,far=unique_far,arms=all_rows)
    payload=json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    temp=file.with_suffix(".partial")
    with temp.open("wb") as raw:
        with gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=2) as gz:
            gz.write(payload)
    os.replace(temp,file)
    return seed


def main():
    global FACTORY,POLICIES,SETTINGS_ARGS
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("register","eval","smoke"))
    ap.add_argument("--protocol",type=Path,required=True)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--workers",type=int,default=12)
    a=ap.parse_args()
    p=json.loads(a.protocol.read_text())
    verify_seeds(p)
    pack=a.protocol.resolve().parent
    hash_p=digest(a.protocol)
    if a.mode!="smoke":
        if (pack/"protocol.sha256").read_text().split()[0]!=hash_p:
            raise ValueError("unregistered protocol")
    if a.mode=="register":
        return register(pack,p,hash_p)
    if a.output is None:
        ap.error("--output required")
    smoke=a.mode=="smoke"
    POLICIES={} if smoke else load_policies(pack,hash_p)
    reg_hash=None if smoke else digest(pack/"checkpoints.json")
    a.output.mkdir(parents=True,exist_ok=True)
    FACTORY=EpisodeFactory()
    arms=[n for n in p["groups"]+p["sensitivity_groups"] if not smoke or n not in ("RL","RL-gen")]
    receipt=dict(protocol_sha256=hash_p,registry_sha256=reg_hash,smoke=smoke,public_catalog=digest(PANEL),
                 patch_ids=FACTORY.ids,actions=[(r["id"],r["fixed_s"]) for r in FACTORY.actions],settings={})
    for i,key in enumerate(p["worlds"]):
        start=(p["smoke_first"] if smoke else p["first_seed"])+i*p["stride"]
        n=p["smoke_count"] if smoke else p["per_world"]
        (a.output/"private"/key).mkdir(parents=True,exist_ok=True)
        SETTINGS_ARGS=key,arms,a.output/"private",hash_p,reg_hash
        with mp.get_context("fork").Pool(a.workers) as pool:
            completed=pool.map(seed_episode,range(start,start+n),chunksize=1)
        if completed!=list(range(start,start+n)):
            raise ValueError("setting incomplete")
        receipt["settings"][key]=dict(first_seed=start,count=n,arms=arms)
        print(key,n,flush=True)
    write_json(a.output/"execution.json",receipt)


if __name__=="__main__":
    main()
