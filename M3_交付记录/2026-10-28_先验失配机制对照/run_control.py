"""Three bounded calculation workers plus one blocking parent, no polling."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import signal
import shutil
import subprocess
import sys
import time
import traceback


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    temporary.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(args):
    run=args.run_dir.resolve()
    plan=load(run/'runtime_plan.json')
    assignment=plan['assignments'][str(args.worker_id)]
    record={'worker_id':args.worker_id,'pid':os.getpid(),'started_at':now(),
            'cell_ids':assignment,'completed_cell_ids':[],'status':'RUNNING'}
    path=run/f'worker_{args.worker_id}.json';save(path,record)
    try:
        from forensics.scripts.h5_prior_mismatch import run_cell
        for cid in assignment:
            run_cell(run/'comparison',cid)
            record['completed_cell_ids'].append(cid)
            save(path,record)
        record.update(status='PASS',finished_at=now(),cpu_snapshot_s=time.process_time())
        save(path,record)
    except BaseException as exc:
        record.update(status='FAIL',finished_at=now(),cpu_snapshot_s=time.process_time(),
                      error=repr(exc),traceback=traceback.format_exc())
        save(path,record)
        raise


def supervisor(args):
    resource.setrlimit(resource.RLIMIT_CPU,(120,resource.RLIM_INFINITY))
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    bundle=args.bundle.resolve();run=args.run_dir.resolve()
    run.mkdir(exist_ok=False)
    started=time.monotonic()
    hashes=load(bundle/'run_source_hashes.json')
    for relative,expected in hashes.items():
        assert sha(bundle/relative)==expected,relative
    shutil.copytree(bundle/'frozen_inputs',run/'comparison')
    (run/'comparison/cells').mkdir(exist_ok=True)
    manifest=load(run/'comparison/manifest.json')
    assert manifest['counts']['cells']==18
    assignments={str(i):[] for i in range(3)};loads=[0,0,0]
    for cell in sorted(manifest['cells'],key=lambda c:(-len(c['histories']),c['cell_id'])):
        lane=min(range(3),key=lambda i:(loads[i],i))
        assignments[str(lane)].append(cell['cell_id'])
        loads[lane]+=len(cell['histories'])
    for cells in assignments.values():cells.sort()
    assert sorted(cid for cells in assignments.values() for cid in cells)==list(range(18))
    caps=dict(workers=3,worker_cpu_s=2100,worker_memory_bytes=4*1024**3,
              parent_cpu_soft_s=120,finalizer_cpu_s=180,validation_reserved_s=300,
              auxiliary_local_transfer_and_audit_reserved_s=300,total_cpu_s=7200)
    assert caps['workers']*caps['worker_cpu_s']+sum(caps[k] for k in
        ('parent_cpu_soft_s','finalizer_cpu_s','validation_reserved_s','auxiliary_local_transfer_and_audit_reserved_s'))==caps['total_cpu_s']
    plan={'scope':'approved 18-cell prior-mismatch mathematical comparison',
          'assignments':assignments,'history_combinations_per_worker':loads,'caps':caps,
          'maximum_simultaneous_processes':4,'threads_per_worker':1,
          'polling':False,'automatic_retry':False,'negative_results_are_valid':True}
    save(run/'runtime_plan.json',plan)
    receipt={'status':'STARTING','started_at':now(),'parent_pid':os.getpid(),
             'source_hashes':hashes,'source_files_verified':len(hashes),
             'plan':plan,'workers':[],'completed_processes':[]}
    save(run/'receipt.json',receipt)
    env=dict(os.environ,PYTHONPATH=str(bundle/'code'),PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    children={}
    def spawn(name,command,cap):
        log=(run/(name+'.log')).open('xb')
        def limits():
            resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
            resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
        process=subprocess.Popen(command,cwd=bundle,env=env,stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits)
        children[process.pid]=(name,process,log,cap)
        return process.pid
    try:
        for i in range(3):
            command=[sys.executable,'-B',str(Path(__file__).resolve()),'--mode','worker',
                     '--bundle',str(bundle),'--run-dir',str(run),'--worker-id',str(i)]
            pid=spawn(f'worker_{i}',command,2100)
            receipt['workers'].append({'worker_id':i,'pid':pid,'cell_ids':assignments[str(i)]})
    except BaseException:
        receipt.update(status='STARTUP_FAILED',error=traceback.format_exc())
        for pid in children:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        for pid,(name,process,log,cap) in list(children.items()):
            _,status,usage=os.wait4(pid,0)
            process.returncode=os.waitstatus_to_exitcode(status);log.close()
            receipt['completed_processes'].append(dict(name=name,pid=pid,exit_code=process.returncode,
                cpu_s=usage.ru_utime+usage.ru_stime,cpu_limit_s=cap))
        save(run/'receipt.json',receipt)
        raise
    receipt['status']='RUNNING';save(run/'receipt.json',receipt)
    def reap_one():
        pid,status,usage=os.wait4(-1,0)  # Blocking exit notification; no status polling.
        name,process,log,cap=children.pop(pid)
        process.returncode=os.waitstatus_to_exitcode(status);log.close()
        row={'name':name,'pid':pid,'exit_code':process.returncode,
             'cpu_s':usage.ru_utime+usage.ru_stime,'peak_rss_kib':usage.ru_maxrss,'cpu_limit_s':cap}
        receipt['completed_processes'].append(row)
        save(run/'receipt.json',receipt)
        return row
    while children:reap_one()
    if all(r['exit_code']==0 for r in receipt['completed_processes']):
        receipt['status']='SUMMARIZING';save(run/'receipt.json',receipt)
        command=[sys.executable,'-B','-m','forensics.scripts.h5_prior_mismatch',
                 'summarize','--output',str(run/'comparison')]
        spawn('summarize',command,180);reap_one()
    all_ok=all(r['exit_code']==0 for r in receipt['completed_processes'])
    completion=run/'comparison/summary/completion.json'
    complete=all_ok and completion.is_file() and load(completion).get('status')=='PASS'
    receipt.update(status='PROCESS_COMPLETED_PENDING_RESULT_REVIEW' if complete else 'PARTIAL_OR_FAILED',
        finished_at=now(),exit_code=0 if complete else 1,wall_s=time.monotonic()-started,
        child_cpu_s=sum(r['cpu_s'] for r in receipt['completed_processes']),
        parent_cpu_s=time.process_time(),completion_file_present=completion.is_file(),
        completion_sha256=sha(completion) if completion.is_file() else None,
        reported_result_status=load(completion).get('status') if completion.is_file() else None)
    save(run/'receipt.json',receipt)
    raise SystemExit(receipt['exit_code'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['supervisor','worker'],default='supervisor')
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--worker-id',type=int,choices=range(3))
    args=p.parse_args()
    if args.mode=='worker':
        assert args.worker_id is not None
        worker(args)
    else:supervisor(args)


if __name__=='__main__':main()
