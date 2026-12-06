"""Detached WP1b job chain and a read-only, one-shot progress query."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock

from forensics.scripts.run_wp1b_evaluation import digest,verify_seeds,write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text())


def train_status(pack):
    answer=[]
    for source in ("agent","generator"):
        for i in range(5):
            d=pack/"training"/source/str(i)
            where=d/"status.json"
            raw=read_json(where) if where.exists() else {}
            answer.append(dict(source=source,seed=i,state=raw.get("stage","waiting"),steps=raw.get("steps",0),
                               updates=raw.get("updates",0),checkpoint=(d/"progress.npz").is_file(),
                               speed=raw.get("transitions_per_s"),eta_s=raw.get("eta_s")))
    return answer


def status(pack):
    sfile=pack/"job"/"state.json"
    if not sfile.is_file():
        return dict(stage="not_started")
    meta=read_json(sfile)
    data=train_status(pack)
    live=False
    proc=Path(f"/proc/{meta['pid']}/cmdline")
    try:
        live=b"forensics.scripts.wp1b_job" in proc.read_bytes()
    except (FileNotFoundError,ProcessLookupError,PermissionError):
        pass
    return dict(**meta,controller_alive=live,query_utc=now(),steps=sum(x["steps"] for x in data),
                target_steps=50_000_000,lanes=data)


def file_manifest(path,root):
    for line in path.read_text().splitlines():
        expected,relative=line.split("  ",1)
        if digest(root/relative)!=expected:
            raise ValueError("frozen source or input changed: "+relative)


def pipeline(pack,commit,workers):
    source=Path(__file__).resolve().parents[3]
    job=pack/"job"
    job.mkdir(exist_ok=True)
    guard=(job/"controller.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    py=sys.executable
    proto=pack/"protocol.json"
    checksum=(pack/"protocol.sha256").read_text().split()[0]
    protocol=read_json(proto)
    selection=pack/"development"/"selection.json"
    selection_sha=digest(selection)
    if digest(proto)!=checksum or protocol["development_selection_sha256"]!=selection_sha:
        raise ValueError("unregistered training or study rules")
    verify_seeds(protocol)
    def verify_release():
        frozen_pack=source/"M3_交付记录"/pack.name
        for rel in ("protocol.json","protocol.sha256","frozen_inputs.sha256","development/selection.json"):
            if digest(pack/rel)!=digest(frozen_pack/rel):
                raise ValueError("working registration differs from the archived commit: "+rel)
        file_manifest(pack/"frozen_inputs.sha256",source)
    verify_release()
    state_file=job/"state.json"
    previous=read_json(state_file) if state_file.exists() else {}
    if previous and (previous["protocol_sha256"]!=checksum or previous["freeze_commit"]!=commit):
        raise ValueError("refusing to resume a different registration")
    if previous.get("stage")=="complete":
        return
    state=dict(stage="training",pid=os.getpid(),start_utc=previous.get("start_utc",now()),
               resume_utc=now(),freeze_commit=commit,protocol_sha256=checksum,
               source_directory=str(source),errors=[])
    mutex=Lock()
    def save(stage=None):
        with mutex:
            if stage:
                state["stage"]=stage
            state["updated_utc"]=now()
            write_json(state_file,state)
    def run(label,module,*arguments):
        with (job/(label+".log")).open("a") as log:
            print(now(),module,*arguments,file=log,flush=True)
            subprocess.run([py,"-B","-m",module,*map(str,arguments)],cwd=source,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    def lane(s,i):
        d=pack/"training"/s/str(i)
        args=("forensics.scripts.train_wp1b_ppo","train","--source",s,"--seed-index",i,"--selection",selection,
              "--selection-sha256",selection_sha,"--protocol",proto,"--protocol-sha256",checksum,"--output",d,"--workers","1")
        try:
            run(f"train-{s}-{i}",*args)
        except subprocess.CalledProcessError as error:
            if not (d/"progress.npz").is_file() or (d/"retry.json").exists():
                raise
            write_json(d/"retry.json",dict(failed_utc=now(),exit_code=error.returncode,checkpoint=digest(d/"progress.npz")))
            verify_release()
            run(f"train-{s}-{i}",*args)
    save()
    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            tasks={pool.submit(lane,s,i):(s,i) for s in ("agent","generator") for i in range(5)}
            for future in as_completed(tasks):
                try:
                    future.result()
                except Exception as exc:
                    state["errors"].append(dict(lane=tasks[future],error=str(exc),time=now()))
                    save("training_with_failed_lane")
        if state["errors"]:
            raise RuntimeError("at least one training lane failed; retained logs and recoverable checkpoints")
        verify_release()
        save("registering_checkpoints")
        run("register","forensics.scripts.run_wp1b_evaluation","register","--protocol",proto)
        registry=pack/"checkpoints.json"
        state["checkpoint_registry_sha256"]=digest(registry)
        for name in ("A","B"):
            verify_release()
            save("evaluation_"+name)
            out=pack/"runs"/name
            run("eval-"+name,"forensics.scripts.run_wp1b_evaluation","eval","--protocol",proto,
                "--output",out,"--workers",workers)
            run("summary-"+name,"forensics.scripts.summarize_wp1b","--protocol",proto,"--run",out)
        save("independent_audit")
        a,b=[pack/"runs"/k for k in ("A","B")]
        checks=pack/"checks"
        checks.mkdir(exist_ok=True)
        run("audit","forensics.scripts.audit_wp1b","--protocol",proto,"--run",a,"--study",a/"study.json",
            "--output",checks/"evaluation_audit.json","--workers",workers)
        if read_json(checks/"evaluation_audit.json").get("passed") is not True:
            raise ValueError("independent evaluation audit did not pass")
        public=("study.json","execution.json","primary.tsv","secondary.tsv","groups.tsv","一页结论.md")
        combined=hashlib.sha256()
        files=sorted(p.relative_to(a) for p in (a/"private").glob("*/*.json.gz"))
        if len(files)!=len(protocol["worlds"])*protocol["per_world"]:
            raise ValueError("wrong reproducibility denominator")
        for rel in (*public,*files):
            sig=digest(a/rel)
            if digest(b/rel)!=sig:
                raise ValueError(f"A/B disagree: {rel}")
            combined.update(f"{rel} {sig}\n".encode())
        results=pack/"results"
        results.mkdir(exist_ok=True)
        for rel in public:
            shutil.copy2(a/rel,results/rel)
        write_json(checks/"reproduction.json",dict(passed=True,worlds=len(files),
                   protocol_sha256=checksum,registry_sha256=digest(registry),study_sha256=digest(a/"study.json"),
                   all_compared_sha256=combined.hexdigest()))
        save("complete")
    except BaseException as exc:
        state["errors"].append(dict(stage=state["stage"],error=str(exc),time=now()))
        save("failed")
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("run","status"))
    ap.add_argument("--pack",type=Path,required=True)
    ap.add_argument("--commit")
    ap.add_argument("--workers",type=int,default=12)
    args=ap.parse_args()
    pack=args.pack.resolve()
    if args.mode=="status":
        print(json.dumps(status(pack),ensure_ascii=False,indent=2))
    else:
        if not args.commit or len(args.commit)!=40:
            ap.error("full preregistration commit required")
        pipeline(pack,args.commit,args.workers)


if __name__=="__main__":
    main()
