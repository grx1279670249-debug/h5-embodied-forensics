"""One launch, four bounded shards, blocking waits only; no progress monitor."""
import argparse,datetime,fcntl,hashlib,json,math,os,resource,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
import xml.etree.ElementTree as ET
import run_bounded as budget

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def need(value,message):
    if not value:raise ValueError(message)

def read(path):return json.loads(path.read_text())
def file_hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value):return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def save(path,value):
    data=canonical(value);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('xb') as f:f.write(data)
    temp.replace(path)

def supervisor_soft_limits(child_cpu_limit_s=2129,child_memory_mib=4096):
    """Keep child hard-limit headroom through fork; limit this process softly."""
    cpu=max(30,child_cpu_limit_s);memory=max(1024**3,child_memory_mib*1024**2)
    old_cpu=resource.getrlimit(resource.RLIMIT_CPU)[1];old_memory=resource.getrlimit(resource.RLIMIT_AS)[1]
    need(old_cpu==resource.RLIM_INFINITY or old_cpu>=cpu,'inherited supervisor CPU hard limit cannot admit child')
    need(old_memory==resource.RLIM_INFINITY or old_memory>=memory,'inherited supervisor memory hard limit cannot admit child')
    resource.setrlimit(resource.RLIMIT_CPU,(20,cpu));resource.setrlimit(resource.RLIMIT_AS,(1024**3,memory))

def lock_supervisor_limits():
    resource.setrlimit(resource.RLIMIT_CPU,(20,20));resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))

def prerequisites(prepared,preflight,tests,preflight_wrapper,preflight_audit):
    manifest=read(prepared/'manifest.json')
    need(digest(manifest)==(prepared/'manifest.sha256').read_text().strip(),'prepared manifest changed')
    for name,expected in manifest['source_hashes'].items():
        need(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,'frozen input changed: '+name)
    plan=read(HERE/'experiment_plan.json')
    need(plan==manifest['experiment_plan'],'registered matrix changed')
    resources=plan['resource_plan']
    need(resources['total_cpu_s']==10800 and resources['main_shards']==4 and resources['per_shard_charged_cpu_s']==2160,
         'resource partition changed')
    need(resources['worker_memory_mib']==4096 and resources['threads_per_worker']==1,'worker resource envelope changed')
    need(len(plan['episodes'])==40 and all(sum(e['shard']==i for e in plan['episodes'])==10 for i in range(4)),
         'expected four immutable ten-episode shards')
    completion=read(preflight/'completion.json');rows=read(preflight/'completed_rows.json');summary=read(preflight/'summary.json')
    need(completion['status']=='PASS' and len(rows)==2 and all(r['status']=='PASS' for r in rows),'complete two-policy preflight required')
    need(completion.get('mode')=='preflight' and completion.get('episodes')==2 and completion.get('shard') is None
         and completion.get('manifest_sha256')==digest(manifest) and completion.get('summary_sha256')==digest(summary),
         'preflight completion is bound to another run/manifest')
    for row,spec in zip(rows,plan['preflight']):
        need(all(row.get(k)==spec[k] for k in ('episode_id','world_index','policy_id','role')),'preflight row identity changed')
    need({r['policy_id'] for r in rows}=={'coverage_count_cost','first_pass_risk'},'new-policy preflight omitted')
    wrapper=read(preflight_wrapper/'receipt.json')
    need(wrapper['status']=='PASS' and wrapper['memory_address_space_limit_bytes']==4096*1024**2,'preflight memory/runtime receipt missing')
    # Include all archive CPU and 25% development-case margin; never silently
    # shrink the preregistered matrix or simulated budget to fit resources.
    estimate=10*max(float(r['episode_cpu_including_archive_s']) for r in rows)*1.25+10
    need(estimate<=2129,'preflight estimate does not fit each immutable CPU shard')
    reviewed=read(preflight_audit)
    need(reviewed.get('status')=='PASS' and reviewed.get('manifest_sha256')==digest(manifest),
         'independent preflight audit is missing or bound to another manifest')
    for key,filename in [('preflight_completion_sha256','completion.json'),('preflight_rows_sha256','completed_rows.json'),
                         ('preflight_summary_sha256','summary.json')]:
        need(reviewed.get(key)==file_hash(preflight/filename),'audited preflight content was replaced: '+filename)
    root=ET.parse(tests/'junit.xml').getroot()
    need(len(list(root.iter('testcase')))>=230 and not any(list(root.iter(k)) for k in ('failure','error','skipped')),
         'joint checks incomplete')
    tested=read(tests/'source_hashes.json')
    need(tested.get('status')=='PASS' and tested.get('sources')==manifest['source_hashes']
         and tested.get('junit_sha256')==file_hash(tests/'junit.xml'),'joint tests are stale or bound to different source')
    need(shutil.disk_usage(HERE).free>=30*1024**3,'four capped outputs plus 10GiB reserve require 30GiB free')
    return manifest,plan,estimate

def reserve_supervisor(ledger_path):
    reservation=ledger_path.parent/'orchestration_reserve.json'
    need(not reservation.exists(),'this package has already launched; preserve all shard ledgers, no automatic retry')
    with ledger_path.with_name(ledger_path.name+'.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=read(ledger_path);totals,_=budget.validate_ledger(ledger)
        need(1200-totals['preparation']>=30,'supervisor reserve does not fit preparation allocation')
        with reservation.open('xb') as f:
            f.write(canonical(dict(kind='prepaid_orchestration_cpu_upper_bound',charged_cpu_s=30,
                supervisor_hard_cpu_s=20,allocation='preparation',not_an_observed_worker_measurement=True,
                supervisor_pid=os.getpid(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
    return reservation

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--preflight',type=Path,required=True)
    parser.add_argument('--preflight-wrapper',type=Path,required=True)
    parser.add_argument('--preflight-audit',type=Path,required=True)
    parser.add_argument('--tests',type=Path,required=True)
    parser.add_argument('--control-ledger',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();started=time.monotonic()
    supervisor_soft_limits()
    output=a.output.resolve();need(not output.exists(),'main output must be fresh')
    output.mkdir(parents=True);reservation=reserve_supervisor(a.control_ledger.resolve())
    try:
        manifest,plan,estimate=prerequisites(a.prepared.resolve(),a.preflight.resolve(),a.tests.resolve(),a.preflight_wrapper.resolve(),a.preflight_audit.resolve())
    except BaseException as exc:
        lock_supervisor_limits()
        save(output/'completion.json',dict(status='PRELAUNCH_FAILED',new_workers_started=0,
            supervisor_reserved_cpu_s=30,supervisor_actual_cpu_s=time.process_time(),error_type=type(exc).__name__,
            message=str(exc),traceback=traceback.format_exc(),no_automatic_retry=True))
        return 1
    processes=[];streams=[];failure=None
    launch=dict(status='STARTING',manifest_sha256=digest(manifest),supervisor_pid=os.getpid(),
        estimate_cpu_per_shard_s=estimate,max_parallel_workers=4,worker_memory_mib=4096,
        startup_confirmation_only=True,progress_polling=False,new_worlds=8,seen_worlds=2,episodes=40,
        workers=[],orchestration_reservation=str(reservation),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(output/'launch.json',launch)
    cancelled={'signal':None}
    def terminate_children():
        for process in processes:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    def stop(signum,frame):
        cancelled['signal']=signum
        terminate_children()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        for i in range(4):
            if cancelled['signal'] is not None:raise InterruptedError('launch interrupted before all shards started')
            wrapper=output/f'wrapper_shard_{i}';ledger=output/f'resource_shard_{i}.json';destination=output/f'shard_{i}'
            command=[sys.executable,'-B',str(HERE/'run_shard_bounded.py'),'--phase','main','--output-dir',str(wrapper),
                '--ledger',str(ledger),'--cpu-limit-s','2129','--memory-limit-mib','4096','--',
                sys.executable,'-B',str(HERE/'omission_runner.py'),'--mode','shard','--shard',str(i),
                '--prepared',str(a.prepared.resolve()),'--output',str(destination)]
            stream=(output/f'launcher_shard_{i}.log').open('xb');streams.append(stream)
            process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append(process);launch['workers'].append(dict(shard=i,wrapper_pid=process.pid,command=command,
                ledger=str(ledger),wrapper_output=str(wrapper),episode_output=str(destination)))
            if cancelled['signal'] is not None:raise InterruptedError('launch interrupted while spawning a shard')
        lock_supervisor_limits()
        launch['status']='LAUNCHED';save(output/'launch.json',launch)
        print(json.dumps({'status':'LAUNCHED','supervisor_pid':os.getpid(),'wrapper_pids':[p.pid for p in processes]},ensure_ascii=False),flush=True)
        # Blocking process waits are orchestration, not progress queries.
        codes=[p.wait() for p in processes]
    except BaseException as exc:
        lock_supervisor_limits()
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc());terminate_children()
        codes=[p.wait() for p in processes]
    finally:
        for stream in streams:stream.close()
    charges=[];completed=[];unresolved=[]
    for i in range(4):
        path=output/f'wrapper_shard_{i}'/'receipt.json'
        if path.exists():
            receipt=read(path);charges.append(receipt['charged_cpu_s'])
            need(math.isfinite(receipt['charged_cpu_s']) and 30<=receipt['charged_cpu_s']<=2160+1e-6,'shard CPU allocation exceeded')
        else:
            # A missing wrapper receipt cannot release an unknown child's CPU.
            charges.append(2160)
            unresolved.append(dict(shard=i,reserved_cpu_s=2160,reason='missing wrapper receipt; actual usage unresolved'))
        path=output/f'shard_{i}'/'completion.json'
        completed.append(read(path) if path.exists() else {'status':'MISSING'})
    control=read(a.control_ledger);groups,total=budget.validate_ledger(control)
    charged=total+30+math.fsum(charges)
    need(charged<=10800+1e-6 and groups['preparation']+30<=1200+1e-6,'combined CPU allocation exceeded')
    passed=len(codes)==4 and all(c==0 for c in codes) and not unresolved and all(c['status']=='PASS' for c in completed) and failure is None and cancelled['signal'] is None
    result=dict(status='COMPUTE_COMPLETE_PENDING_INDEPENDENT_AUDIT' if passed else 'FAIL',exit_codes=codes,
        error=failure,shard_completions=completed,main_charged_cpu_s=math.fsum(charges),control_charged_cpu_s=total,
        unresolved_shard_resource_charges=unresolved,cancellation_signal=cancelled['signal'],
        supervisor_reserved_cpu_s=30,aggregate_charged_cpu_s=charged,total_cpu_limit_s=10800,
        supervisor_actual_cpu_s=time.process_time(),wall_s=time.monotonic()-started,
        no_automatic_retry=True,scientific_acceptance_complete=False)
    save(output/'completion.json',result)
    return 0 if passed else 1

if __name__=='__main__':raise SystemExit(main())
