"""Bounded one-shot comparison parent: wait for exit, never poll/retry jobs."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import subprocess
import sys
import time


def save(path, value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    temp.replace(path)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    args=p.parse_args()
    run=args.run_dir.resolve();run.mkdir(exist_ok=False)
    bundle=args.bundle.resolve()
    hashes=json.loads((bundle/'run_source_hashes.json').read_text())
    for name,expected in hashes.items():
        assert hashlib.sha256((bundle/name).read_bytes()).hexdigest()==expected,name
    # The child receives its own higher finite limit; the parent blocks in wait4.
    resource.setrlimit(resource.RLIMIT_CPU,(180,resource.RLIM_INFINITY))
    env=dict(os.environ,PYTHONPATH=str(bundle/'code'),PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    cmd=[sys.executable,'-B','-m','forensics.scripts.h5_fixed_history_comparison',
         '--archive',str(args.archive.resolve()),'--output',str(run/'comparison')]
    record={'status':'STARTING','started_at':now(),'scientific_scope':'frozen-history development comparison',
            'command':cmd,'source_hashes':hashes,'child_cpu_cap_s':3000,'child_address_space_cap_bytes':4*1024**3,
            'parent_cpu_soft_limit_s':180,'new_batch_conservative_cpu_cap_s':3600,
            'threads':1,'polling':False,'automatic_retry':False,'old_experiment_restarted':False}
    save(run/'receipt.json',record)
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(3000,3000))
        resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    start=time.monotonic()
    with (run/'comparison.log').open('xb') as log:
        child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                               cwd=bundle,env=env,preexec_fn=limits)
        record.update(status='RUNNING',child_pid=child.pid)
        save(run/'receipt.json',record)
        _,status,usage=os.wait4(child.pid,0)  # Blocking wait, no periodic status checks.
        child.returncode=os.waitstatus_to_exitcode(status)
    record.update(status='PROCESS_COMPLETED_PENDING_RESULT_REVIEW' if child.returncode==0 else 'FAILED',
                  finished_at=now(),exit_code=child.returncode,wall_s=time.monotonic()-start,
                  child_cpu_s=usage.ru_utime+usage.ru_stime,peak_rss_kib=usage.ru_maxrss,
                  parent_cpu_s=time.process_time())
    completion=run/'comparison/completion.json'
    record['completion_file_present']=completion.is_file()
    if completion.is_file():
        record['completion_sha256']=hashlib.sha256(completion.read_bytes()).hexdigest()
        record['reported_result_status']=json.loads(completion.read_text()).get('status')
    save(run/'receipt.json',record)
    raise SystemExit(child.returncode)


if __name__=='__main__':main()
