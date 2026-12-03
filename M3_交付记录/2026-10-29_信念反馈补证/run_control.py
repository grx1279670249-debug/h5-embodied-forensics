"""Three bounded feedback workers, one blocking parent, and a finalizer."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    temp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(args):
    run=args.run_dir.resolve();plan=load(run/'runtime_plan.json')
    record={'worker_id':args.worker_id,'pid':os.getpid(),'started_at':now(),
        'assigned_worlds':plan['assignments'][str(args.worker_id)],'completed_main_worlds':[],
        'completed_replica_worlds':[],'status':'RUNNING','current_world':None,'current_phase':None}
    path=run/f'worker_{args.worker_id}.json';save(path,record)
    try:
        from forensics.scripts.h5_feedback_trial import run_world
        for index in record['assigned_worlds']:
            record.update(current_world=index,current_phase='main');save(path,record)
            run_world(run/'trial',index)
            record['completed_main_worlds'].append(index);save(path,record)
            if index<4:
                record['current_phase']='replica';save(path,record)
                run_world(run/'trial',index,replica=True)
                record['completed_replica_worlds'].append(index);save(path,record)
        record.update(status='PASS',finished_at=now(),cpu_snapshot_s=time.process_time(),
                      current_world=None,current_phase=None)
        save(path,record)
    except BaseException as exc:
        record.update(status='FAIL',finished_at=now(),cpu_snapshot_s=time.process_time(),
                      error=repr(exc),traceback=traceback.format_exc())
        save(path,record)
        raise


def supervisor(args):
    resource.setrlimit(resource.RLIMIT_CPU,(120,resource.RLIM_INFINITY))
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    bundle=args.bundle.resolve();run=args.run_dir.resolve();run.mkdir(exist_ok=False)
    started=time.monotonic();hashes=load(bundle/'run_source_hashes.json')
    for rel,expected in hashes.items():assert sha(bundle/rel)==expected,rel
    budget=load(bundle/'validation_budget.json')
    assert 0<=budget['completed_validation_cpu_s']<=300
    shutil.copytree(bundle/'frozen_inputs',run/'trial')
    manifest=load(run/'trial/manifest.json');assert manifest['worlds']==200 and manifest['episodes']==1200
    assignments={str(i):[] for i in range(3)};loads=[0,0,0]
    for index in range(200):
        lane=min(range(3),key=lambda i:(loads[i],i))
        assignments[str(lane)].append(index);loads[lane]+=1+(index<4)
    assert sorted(i for row in assignments.values() for i in row)==list(range(200))
    caps=dict(worker_count=3,worker_cpu_s=2100,worker_memory_bytes=4*1024**3,
        parent_cpu_soft_s=120,finalizer_cpu_s=240,validation_total_reserved_s=300,
        auxiliary_local_transfer_and_review_reserved_s=240,total_cpu_s=7200)
    assert 3*2100+120+240+300+240==7200
    plan=dict(scope='200 worlds x 2 lights x 3 policies plus 24 verification episodes',
        assignments=assignments,main_plus_replica_world_equivalents=loads,caps=caps,
        completed_validation_cpu_s=budget['completed_validation_cpu_s'],
        maximum_simultaneous_calculation_control_processes=4,threads_per_worker=1,
        polling=False,automatic_retry=False)
    save(run/'runtime_plan.json',plan)
    receipt=dict(status='STARTING',started_at=now(),parent_pid=os.getpid(),plan=plan,
        source_files_verified=len(hashes),source_hashes=hashes,workers=[],completed_processes=[])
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
    def reap():
        pid,status,usage=os.wait4(-1,0)
        name,process,log,cap=children.pop(pid)
        process.returncode=os.waitstatus_to_exitcode(status);log.close()
        receipt['completed_processes'].append(dict(name=name,pid=pid,exit_code=process.returncode,
            cpu_s=usage.ru_utime+usage.ru_stime,peak_rss_kib=usage.ru_maxrss,cpu_limit_s=cap))
        save(run/'receipt.json',receipt)
    try:
        for i in range(3):
            command=[sys.executable,'-B',str(Path(__file__).resolve()),'--mode','worker',
                     '--bundle',str(bundle),'--run-dir',str(run),'--worker-id',str(i)]
            pid=spawn(f'worker_{i}',command,2100)
            receipt['workers'].append(dict(worker_id=i,pid=pid,assigned_worlds=assignments[str(i)]))
    except BaseException:
        receipt.update(status='STARTUP_FAILED',error=traceback.format_exc())
        for pid in children:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        while children:reap()
        save(run/'receipt.json',receipt)
        raise
    receipt['status']='RUNNING';save(run/'receipt.json',receipt)
    while children:reap()  # blocking process-exit notifications, never status polling
    if all(r['exit_code']==0 for r in receipt['completed_processes']):
        receipt['status']='SUMMARIZING';save(run/'receipt.json',receipt)
        spawn('summarize',[sys.executable,'-B','-m','forensics.scripts.h5_feedback_trial',
              'summarize','--output',str(run/'trial')],240)
        reap()
    completion=run/'trial/summary/completion.json'
    ok=all(r['exit_code']==0 for r in receipt['completed_processes']) and completion.is_file() and load(completion).get('status')=='PASS'
    receipt.update(status='PROCESS_COMPLETED_PENDING_RESULT_REVIEW' if ok else 'PARTIAL_OR_FAILED',
        exit_code=0 if ok else 1,finished_at=now(),wall_s=time.monotonic()-started,
        child_cpu_s=sum(r['cpu_s'] for r in receipt['completed_processes']),parent_cpu_s=time.process_time(),
        completion_file_present=completion.is_file(),completion_sha256=sha(completion) if completion.is_file() else None,
        reported_result_status=load(completion).get('status') if completion.is_file() else None)
    save(run/'receipt.json',receipt)
    raise SystemExit(receipt['exit_code'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['supervisor','worker'],default='supervisor')
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--worker-id',type=int,choices=range(3));args=p.parse_args()
    if args.mode=='worker':
        assert args.worker_id is not None
        worker(args)
    else:supervisor(args)


if __name__=='__main__':main()
