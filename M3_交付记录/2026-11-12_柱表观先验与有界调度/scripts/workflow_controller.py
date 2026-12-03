"""Authorized bounded probe -> gate -> 24 main episodes -> audits -> report.

Fail closed on scientific failures, missing receipts or resource gates. No
automatic seed replacement/retry. Approved technical retries require a logged
diagnosis and a separate fresh attempt; this launcher never hides failures.
"""
from __future__ import annotations
import argparse,fcntl,hashlib,json,math,os,resource,secrets,shutil,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve();ROOT=HERE.parents[3];PKG=HERE.parents[1]
CAP=288000.;PREP_CAP=21600.;AUX_RESERVE=7200.;STORAGE_CAP=12*1024**3

def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)
def size(path):return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
def limits(cpu,memory):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu));n=int(memory*1024**3);resource.setrlimit(resource.RLIMIT_AS,(n,n));os.setsid()
    return apply
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',**{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')})
ENV.pop('PYTHONPATH',None)

class Workflow:
    def __init__(self,a):
        self.a=a;self.out=a.output.resolve();self.out.mkdir(parents=True,exist_ok=False)
        for d in ('logs','episodes','audits','analysis','readiness'):(self.out/d).mkdir()
        self.proposal=load(PKG/'proposal.json');auth=load(PKG/'授权记录.json')
        assert auth['status']=='AUTHORIZED' and auth['approved_proposal_sha256']==sha(PKG/'proposal.json')
        self.manifest=load(a.source_manifest)
        for rel,h in self.manifest['files'].items():assert sha(ROOT/rel)==h,'execution source changed: '+rel
        assert self.proposal['resources']['new_cpu_cap_s']==CAP
        short=load(a.short_probes/'resource_summary.json')
        assert short['status']=='PASS' and len(short['entries'])==4 and all(x['status']=='PASS' for x in short['entries'])
        assert short['seed']==2026110702 and short['condition']=='uniform' and short['main_worlds_generated']==0
        # Preparation resumes only immutable producer modules, not mutable worktrees.
        critical=[r for r in self.manifest['files'] if r.startswith('code/forensics/') and r.endswith('.py') and '/tests/' not in r]
        for e in short['entries']:
            binding=load(a.short_probes/e['arm']/'source_binding.json')
            for rel in critical:
                assert rel in binding['files'] and binding['files'][rel]==self.manifest['files'][rel],rel
        self.short=short
        for name in ('x_summary.json','baseline_protection.json','preparation_checks.json','seed_collision_check.json'):
            shutil.copyfile(a.evidence/name,self.out/'readiness'/name)
        x=load(self.out/'readiness/x_summary.json');base=load(self.out/'readiness/baseline_protection.json')
        prep=load(self.out/'readiness/preparation_checks.json');collision=load(self.out/'readiness/seed_collision_check.json')
        assert x['status']==base['status']==prep['status']==collision['status']=='PASS'
        assert x['fixed_current_properties']==60 and x['ideal_x_only'] is True and x['main_seeds_used']==[]
        assert x['yz_compatibility']['status']=='PASS' and x['source_changes']==[]
        ready=dict(status='PASS',x_result=dict(path='readiness/x_summary.json',sha256=sha(self.out/'readiness/x_summary.json')),
            baseline_protection=dict(path='readiness/baseline_protection.json',sha256=sha(self.out/'readiness/baseline_protection.json')),
            preparation_checks=dict(path='readiness/preparation_checks.json',sha256=sha(self.out/'readiness/preparation_checks.json')))
        save(self.out/'readiness_evidence.json',ready)
        prep_base=a.preparation_base_cpu_s+short['total_cpu_s']
        assert prep_base+9000+3600+600<=PREP_CAP,'remaining preparation envelope cannot fund full probe and verification'
        self.ledger=dict(schema='h5.column_prior_workflow_ledger.v1',status='RUNNING',phase='full_resource_probe',
            started_utc=now(),controller_pid=os.getpid(),cap_cpu_s=CAP,preparation_cap_cpu_s=PREP_CAP,
            preparation_charged_cpu_s=prep_base,charged_cpu_s=prep_base+AUX_RESERVE,
            preparation_base_cpu_s=a.preparation_base_cpu_s,short_probe_cpu_s=short['total_cpu_s'],
            postprocessing_reserve_s=AUX_RESERVE,finalizer_cpu_limit_s=600,controller_cpu_limit_s=300,
            entries=[],preparation_entries=[],concurrency=6,technical_retries_used=prep.get('technical_retries_used',0),
            old_package_accounting_separate=True,main_worlds_completed_successfully=0,main_episodes_launched=0,main_world_seeds_attempted=[],queued=0,running=0)
        save(self.out/'ledger.json',self.ledger)
        save(self.out/'source_manifest.json',self.manifest)

    def command(self,script,*args):return [sys.executable,'-B',str(HERE.parent/script),*map(str,args)]
    def run_one(self,label,cmd,cpu,memory,result_path,expected_key='status'):
        assert self.ledger['preparation_charged_cpu_s']+cpu<=PREP_CAP,'preparation hard reservation exceeds cap'
        logpath=self.out/'logs'/(label+'.log');t=time.monotonic()
        with logpath.open('x') as log:
            child=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits(cpu,memory))
            save(self.out/'active_preparation.json',dict(label=label,pid=child.pid,started_utc=now(),cpu_limit_s=cpu))
            pid,st,ru=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(st)
        result_error=None
        try:result=load(result_path) if result_path.exists() else {}
        except Exception as exc:result={};result_error=repr(exc)
        ok=child.returncode==0 and result.get(expected_key)=='PASS'
        row=dict(label=label,status='PASS' if ok else 'FAIL',exit_code=child.returncode,cpu_s=ru.ru_utime+ru.ru_stime,
            peak_rss_kib=ru.ru_maxrss,wall_s=time.monotonic()-t,output=str(result_path),log=str(logpath),result_read_error=result_error,finished_utc=now())
        self.ledger['preparation_entries'].append(row);self.ledger['charged_cpu_s']+=row['cpu_s'];self.ledger['preparation_charged_cpu_s']+=row['cpu_s'];save(self.out/'ledger.json',self.ledger)
        if not ok:raise RuntimeError('preparation check failed: '+label)
        return row,result

    def prepare(self):
        worst=max(self.short['entries'],key=lambda e:(e['cpu_s']/e['simulated_s'],e['actions'],e['arm']))['arm']
        probe=self.out/'full_probe';eid='ep_'+secrets.token_hex(12)
        cmd=self.command('episode_runner.py','--output',probe,'--arm',worst,'--private-condition','uniform','--seed',2026110702,
            '--episode-id',eid,'--execution-role','probe','--source-manifest',self.a.source_manifest)
        m,scientific=self.run_one('full_probe',cmd,9000,8,probe/'result.json')
        aud=self.out/'probe_audit.json';a,audit=self.run_one('full_probe_audit',self.command('audit_prior_episode.py','--episode',probe,'--output',aud,
            '--cpu-limit-s',3600,'--memory-gib',6),3600,6,aud)
        ana=self.out/'probe_analysis.json';n,analysis=self.run_one('full_probe_analysis',self.command('analyze_prior_episode.py','--episode',probe,'--output',ana),600,6,ana)
        assert scientific['time_budget_s']==6332 and scientific['max_actions']==2263 and scientific['simulated_s']>0 and scientific['actions']>12
        assert any(k.startswith('inventory:P') and v>0 for k,v in scientific['task_action_counts'].items()),'full probe never searched columns'
        assert audit['numerical']['all_prefix_views']>6,'full probe missed severe updating'
        fmain=24*m['cpu_s']*1.25;faudit=24*(a['cpu_s']+n['cpu_s'])*1.25
        forecast=PREP_CAP+AUX_RESERVE+fmain+faudit
        new_base=size(self.a.package_root)
        forecast_storage=new_base+math.ceil(24*scientific['output_bytes']*1.25)+1024**3
        disk_free=shutil.disk_usage(self.a.package_root).free
        concurrency=min(6,len(os.sched_getaffinity(0)))
        max_rss=max(m['peak_rss_kib'],a['peak_rss_kib'],n['peak_rss_kib'])
        gate=dict(status='PASS',main_authorized=True,proposal_sha256=sha(PKG/'proposal.json'),selected_probe_arm=worst,
            selection_basis='maximum short-probe CPU per executed simulated second, never outcome quality',
            forecast_main_cpu_s=fmain,forecast_audit_analysis_cpu_s=faudit,forecast_total_cpu_s=forecast,
            preparation_reserve_s=PREP_CAP,postprocessing_reserve_s=AUX_RESERVE,cap_cpu_s=CAP,
            forecast_storage_bytes=forecast_storage,storage_cap_bytes=STORAGE_CAP,disk_free_bytes=disk_free,
            actual_preparation_cpu_s=self.ledger['preparation_charged_cpu_s'],probe_main_cpu_s=m['cpu_s'],
            probe_audit_cpu_s=a['cpu_s'],probe_analysis_cpu_s=n['cpu_s'],probe_peak_rss_kib=max_rss,concurrency=concurrency,
            source_manifest_sha256=sha(self.a.source_manifest),probe_receipts_sha256={p.name:sha(p) for p in (probe/'result.json',aud,ana)})
        if forecast>CAP or fmain+faudit>72*3600 or forecast_storage>STORAGE_CAP or forecast_storage-new_base>disk_free or max_rss>8*1024**2:
            gate.update(status='FAIL',main_authorized=False)
        # Account for the actual current cgroup instead of assuming host capacity.
        cpu=Path('/sys/fs/cgroup/cpu.max').read_text().split();mem=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        available=int(mem)-int(Path('/sys/fs/cgroup/memory.current').read_text()) if mem!='max' else 2**63
        quota=float('inf') if cpu[0]=='max' else int(cpu[0])/int(cpu[1])
        concurrency=min(concurrency,max(1,int(quota)),max(0,(available-2*1024**3)//(8*1024**3)))
        gate.update(cpu_quota=quota if math.isfinite(quota) else 'unlimited',available_memory_bytes=available,concurrency=concurrency)
        if concurrency<1:gate.update(status='FAIL',main_authorized=False)
        save(self.out/'main_gate.json',gate)
        if gate['status']!='PASS':raise RuntimeError('resource gate failed; main worlds not generated')
        existing=[p for p in self.a.package_root.rglob('registered_matrix.json') if p.parent!=self.out]
        assert not existing,'another main matrix is already registered; explicit audited resume required'
        main_cap=54*3600;audit_cap=18*3600
        if fmain>main_cap:main_cap=math.ceil(fmain);audit_cap=72*3600-main_cap
        if faudit>audit_cap:audit_cap=math.ceil(faudit);main_cap=72*3600-audit_cap
        assert fmain<=main_cap and faudit<=audit_cap
        self.ledger.update(main_phase_cap_cpu_s=main_cap,audit_phase_cap_cpu_s=audit_cap,main_phase_cpu_s=0.,audit_phase_cpu_s=0.,concurrency=int(concurrency),phase='main_and_audit')
        self.main_bytes=min(1024**3,max(256*1024**2,math.ceil(2*scientific['output_bytes'])))
        assert self.main_bytes>scientific['output_bytes']
        rows=[]
        for i,r in enumerate(self.proposal['runs']):rows.append(dict(r,index=i,episode_id='ep_'+secrets.token_hex(12)))
        save(self.out/'registered_matrix.json',dict(status='REGISTERED_BEFORE_MAIN_WORLD_GENERATION',runs=rows,worlds=6,episodes=24,proposal_sha256=sha(PKG/'proposal.json'),gate_sha256=sha(self.out/'main_gate.json')))
        save(self.out/'ledger.json',self.ledger);return rows

    def batch(self,rows):
        queue=[dict(kind='main',row=r) for r in rows];running={};failed=False;startup=False
        committed_storage=size(self.a.package_root)
        self.ledger['main_episodes_completed']=0
        def budget_for(kind):return (9000,8,self.main_bytes+16*1024**2) if kind=='main' else (3600,6,64*1024**2) if kind=='audit' else (600,6,64*1024**2)
        while queue or running:
            while queue and len(running)<self.ledger['concurrency']:
                job=queue[0];kind=job['kind'];r=job['row'];limit,memory,bytes_limit=budget_for(kind)
                if failed and kind=='main':break
                phase='main' if kind=='main' else 'audit'
                reserved=sum(v['limit'] for v in running.values())
                phase_reserved=sum(v['limit'] for v in running.values() if ('main' if v['kind']=='main' else 'audit')==phase)
                if self.ledger['charged_cpu_s']+reserved+limit>CAP:break
                if self.ledger[phase+'_phase_cpu_s']+phase_reserved+limit>self.ledger[phase+'_phase_cap_cpu_s']:break
                if committed_storage+sum(v['bytes_limit'] for v in running.values())+bytes_limit>STORAGE_CAP:break
                queue.pop(0);eid=r['episode_id'];directory=self.out/'episodes'/eid
                if kind=='main':
                    output=directory/'result.json'
                    cmd=self.command('episode_runner.py','--output',directory,'--arm',r['arm'],'--private-condition',r['private_condition'],
                        '--seed',r['seed'],'--episode-id',eid,'--execution-role','main','--source-manifest',self.a.source_manifest,
                        '--gate',self.out/'main_gate.json','--output-limit-bytes',self.main_bytes)
                elif kind=='audit':
                    output=self.out/'audits'/(eid+'.json');cmd=self.command('audit_prior_episode.py','--episode',directory,'--output',output,'--cpu-limit-s',limit,'--memory-gib',memory)
                else:
                    output=self.out/'analysis'/(eid+'.json');cmd=self.command('analyze_prior_episode.py','--episode',directory,'--output',output)
                logpath=self.out/'logs'/(kind+'_'+eid+'.log');log=logpath.open('x')
                child=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits(limit,memory))
                if kind=='main':
                    self.ledger['main_episodes_launched']+=1
                    self.ledger['main_world_seeds_attempted']=sorted(set(self.ledger['main_world_seeds_attempted'])|{r['seed']})
                running[child.pid]=dict(kind=kind,row=r,limit=limit,bytes_limit=bytes_limit,output=output,log=log,logpath=logpath,process=child,t=time.monotonic(),started_utc=now())
                self.ledger.update(queued=len(queue),running=len(running));save(self.out/'ledger.json',self.ledger)
            if not startup and running:
                alive={str(pid):Path('/proc',str(pid)).exists() for pid in running}
                save(self.out/'single_start_confirmation.json',dict(utc=now(),worker_pids=alive,all_present=all(alive.values()),no_continuous_operator_polling=True))
                startup=True
            if not running:break
            pid,st,ru=os.wait4(-1,0);v=running.pop(pid);v['log'].close();code=os.waitstatus_to_exitcode(st);v['process'].returncode=code
            try:result=load(v['output']) if v['output'].exists() else {}
            except Exception:result={}
            ok=code==0 and result.get('status')=='PASS'
            if v['kind']=='audit':
                ok=ok and result.get('scoring',{}).get('status')=='PASS' and result.get('policy',{}).get('status')=='PASS'
                ok=ok and result.get('audit_script_sha256')==self.manifest['files'][str((HERE.parent/'audit_prior_episode.py').relative_to(ROOT))]
            used=ru.ru_utime+ru.ru_stime;phase='main' if v['kind']=='main' else 'audit'
            entry=dict(kind=v['kind'],episode=v['row']['episode_id'],index=v['row']['index'],status='PASS' if ok else 'FAIL',exit_code=code,
                cpu_s=used,peak_rss_kib=ru.ru_maxrss,started_utc=v['started_utc'],finished_utc=now(),wall_s=time.monotonic()-v['t'],result_path=str(v['output']))
            self.ledger['entries'].append(entry);self.ledger['charged_cpu_s']+=used;self.ledger[phase+'_phase_cpu_s']+=used
            committed_storage+=(size(v['output'].parent) if v['kind']=='main' and v['output'].parent.exists() else v['output'].stat().st_size if v['output'].exists() else 0)+v['logpath'].stat().st_size
            self.ledger['committed_storage_bytes']=committed_storage
            if not ok:failed=True
            elif v['kind']=='main':
                self.ledger['main_episodes_completed']+=1
                self.ledger['main_worlds_completed_successfully']=len({rows[e['index']]['seed'] for e in self.ledger['entries'] if e['kind']=='main' and e['status']=='PASS'})
                queue.insert(0,dict(kind='analysis',row=v['row']));queue.insert(0,dict(kind='audit',row=v['row']))
            self.ledger.update(queued=len(queue),running=len(running));save(self.out/'ledger.json',self.ledger)
        self.ledger['unlaunched']=[dict(kind=j['kind'],index=j['row']['index'],episode=j['row']['episode_id']) for j in queue]
        self.ledger['status']='PASS' if len(self.ledger['entries'])==72 and all(e['status']=='PASS' for e in self.ledger['entries']) and not queue else 'FAIL'
        self.ledger['phase']='main_and_audit_finished';self.ledger['finished_utc']=now();save(self.out/'ledger.json',self.ledger)

    def finish(self):
        changed=[];missing=[]
        for rel,h in self.manifest['files'].items():
            p=ROOT/rel
            if not p.exists():missing.append(rel)
            elif sha(p)!=h:changed.append(rel)
        for rel,h in self.proposal['old_source_protection'].items():
            # Also protect the authoritative original worktree producer files.
            p=self.a.package_root.parents[1]/rel
            if not p.exists():missing.append('original:'+rel)
            elif sha(p)!=h:changed.append('original:'+rel)
        save(self.out/'source_protection_after.json',dict(status='PASS' if not changed and not missing else 'FAIL',checked_files=len(self.manifest['files']),changed=changed,missing=missing))
        if changed or missing:self.ledger['status']='FAIL'
        self.ledger['controller_cpu_s']=time.process_time();save(self.out/'ledger.json',self.ledger)
        cmd=self.command('finalize_prior_report.py','--workflow',self.out,'--proposal',PKG/'proposal.json','--output',self.out/'report')
        with (self.out/'logs/finalize.log').open('x') as log:
            child=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits(600,6));pid,st,ru=os.wait4(child.pid,0);code=os.waitstatus_to_exitcode(st)
        final=dict(status='PASS' if self.ledger['status']=='PASS' and code==0 and time.process_time()+ru.ru_utime+ru.ru_stime<=AUX_RESERVE else 'FAIL',
            finished_utc=now(),ledger_status=self.ledger['status'],charged_cpu_s=self.ledger['charged_cpu_s'],cap_cpu_s=CAP,
            report_exit=code,report_cpu_s=ru.ru_utime+ru.ru_stime,controller_cpu_s=time.process_time(),postprocessing_reserve_s=AUX_RESERVE,
            report_review_status='PENDING',new_package_only=True,main_worlds_registered=6,main_episodes_required=24)
        save(self.out/'workflow_completion.json',final);print(json.dumps(final,ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source-manifest',type=Path,required=True)
    p.add_argument('--short-probes',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--preparation-base-cpu-s',type=float,required=True);p.add_argument('--package-root',type=Path,required=True);a=p.parse_args()
    a.source_manifest=a.source_manifest.resolve();a.short_probes=a.short_probes.resolve();a.evidence=a.evidence.resolve();a.package_root=a.package_root.resolve()
    hard=resource.getrlimit(resource.RLIMIT_CPU)[1]
    if hard!=resource.RLIM_INFINITY and hard<9000:raise ValueError('inherited CPU hard limit too low')
    resource.setrlimit(resource.RLIMIT_CPU,(300,hard))
    lock=(a.package_root/'workflow.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    w=None
    try:
        w=Workflow(a);rows=w.prepare();w.batch(rows);w.finish()
    except Exception:
        error=dict(status='FAIL',traceback=traceback.format_exc(),utc=now(),main_start_guard_enforced=True,
            main_episodes_launched=0 if w is None else w.ledger.get('main_episodes_launched',0))
        if w is not None:
            w.ledger.update(status='FAIL',phase='stopped_on_gate_or_error',error=error);save(w.out/'ledger.json',w.ledger);save(w.out/'workflow_failure.json',error)
        else:print(json.dumps(error,ensure_ascii=False),file=sys.stderr)
        raise
if __name__=='__main__':main()
