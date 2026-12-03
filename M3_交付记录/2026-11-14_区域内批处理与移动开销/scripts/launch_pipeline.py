"""One authorized background launch: short probes, full probe, main and audits."""
import argparse,fcntl,json,os,resource,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve()
def now():return datetime.now(timezone.utc).isoformat()
def save(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',type=Path,required=True);ap.add_argument('--package-root',type=Path,required=True)
    ap.add_argument('--preparation-base-cpu-s',type=float,required=True);a=ap.parse_args()
    package=a.package_root.resolve();freeze=a.freeze.resolve();scripts=HERE.parent
    lock=(package/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record=package/'pipeline_launch.json'
    if record.exists():raise FileExistsError('existing launch retained; explicit audited recovery required')
    hard=resource.getrlimit(resource.RLIMIT_CPU)[1];resource.setrlimit(resource.RLIMIT_CPU,(60,hard))
    receipt=dict(status='RUNNING',started_utc=now(),pid=os.getpid(),stages=[],main_worlds_generated_at_launch=0,new_independent_worlds=0,baseline_runs_reused=36,total_comparison_records=72)
    globals()['_launch_context']=(record,receipt)
    save(record,receipt)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',**{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')})
    env.pop('PYTHONPATH',None)
    short=package/'short_probes_v1';workflow=package/'workflow_v1'
    stages=[('short_probes',[sys.executable,'-B',str(scripts/'short_probe_batch.py'),'--freeze',str(freeze),'--output',str(short)]),
            ('workflow',[sys.executable,'-B',str(scripts/'workflow_controller.py'),'--output',str(workflow),
                '--source-manifest',str(freeze/'source_manifest.json'),'--short-probes',str(short),
                '--evidence',str(scripts.parent/'preparation_evidence'),'--preparation-base-cpu-s',str(a.preparation_base_cpu_s),
                '--package-root',str(package)])]
    for label,cmd in stages:
        logfile=package/(label+'.launch.log');t=time.monotonic()
        with logfile.open('x') as log:
            child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            receipt.update(active_stage=label,active_pid=child.pid);save(record,receipt)
            _,st,ru=os.wait4(child.pid,0);code=os.waitstatus_to_exitcode(st);child.returncode=code
        row=dict(stage=label,exit_code=code,subtree_cpu_s=ru.ru_utime+ru.ru_stime,wall_s=time.monotonic()-t,
            peak_rss_kib=ru.ru_maxrss,finished_utc=now(),log=str(logfile))
        receipt['stages'].append(row)
        if code:
            receipt.update(status='FAIL',finished_utc=now(),accounting='subtree totals are diagnostic; retain short summary/workflow ledger, never add the same child CPU twice')
            save(record,receipt);return code if code>0 else 1
        if label=='short_probes':
            data=json.loads((short/'resource_summary.json').read_text());assert data['status']=='PASS' and len(data['entries'])==3
        save(record,receipt)
    completion=json.loads((workflow/'workflow_completion.json').read_text())
    receipt.update(status=completion['status'],finished_utc=now(),launcher_cpu_s=time.process_time(),
        accounting='launcher overhead is within preparation base; subtree totals are diagnostic and not added to the authoritative workflow ledger')
    save(record,receipt);return 0 if receipt['status']=='PASS' else 2
if __name__=='__main__':
    try:code=main()
    except BaseException:
        if '_launch_context' in globals():
            path,state=globals()['_launch_context'];state.update(status='FAIL',finished_utc=now(),error=traceback.format_exc())
            save(path,state)
        raise
    raise SystemExit(code)
