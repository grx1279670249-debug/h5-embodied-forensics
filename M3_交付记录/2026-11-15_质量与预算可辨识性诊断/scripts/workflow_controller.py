"""Bounded four full probes -> immutable registration -> 48+48+48 -> report."""
import argparse,fcntl,json,math,os,resource,secrets,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone
from contracts import ROOT,PACKAGE,load,file_sha,need,verify_pairing,protection_count
from resource_scheduler import resources,can_admit,memory_limit_gib

CAP=250*3600;PREP_CAP=30*3600;MAIN_CAP=210*3600;CLOSEOUT=10*3600;STORAGE=24*1024**3
LIMITS={'main':(24000,16),'audit':(8000,12),'analysis':(1200,6)}
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',**{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')})
ENV.pop('PYTHONPATH',None)

def now():return datetime.now(timezone.utc).isoformat()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def size(p):return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())
def cell(r):return r['policy']+'_'+str(int(r['budget_s']))
def limits(cpu,memory):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu));n=int(memory*1024**3);resource.setrlimit(resource.RLIMIT_AS,(n,n))
        resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024**2,256*1024**2));os.setsid()
    return apply

class Workflow:
    def __init__(self,args):
        self.args=args;self.package=args.package_root.resolve();self.out=self.package/'workflow_v1';self.owned={}
        need(not (self.package/'main_registration.json').exists(),'existing main claim requires explicit recovery')
        self.out.mkdir(exist_ok=False)
        self.proposal=load(PACKAGE/'proposal.json');auth=load(PACKAGE/'授权记录.json')
        need(auth['status']=='AUTHORIZED' and auth['approved_proposal_sha256']==file_sha(PACKAGE/'proposal.json'),'authorization mismatch')
        self.manifest=load(args.source_manifest);self.verify_sources()
        ready=load(PACKAGE/'preparation_evidence/preparation_checks.json')
        need(ready['status']=='PASS' and ready['complete_private_pairing_checked'] and ready['cross_budget_whitelist_checked'],'fixed checks failed')
        need(load(PACKAGE/'diagnosis/public_quality.json')['status']=='PASS','public diagnosis missing')
        need(load(PACKAGE/'preparation_evidence/seed_collision_check.json')['status']=='PASS','main seeds not screened')
        protection_count(load(PACKAGE/'preparation_evidence/baseline_protection.json'))
        base=load(PACKAGE/'preparation_evidence/preparation_accounting.json')['charged_cpu_s']
        need(0<=base<PREP_CAP,'preparation base exceeded')
        self.ledger=dict(schema='quality_budget.workflow.v1',status='RUNNING',phase='four_full_resource_probes',started_utc=now(),pid=os.getpid(),
            cap_cpu_s=CAP,preparation_cap_cpu_s=PREP_CAP,main_audit_analysis_cap_cpu_s=MAIN_CAP,postprocessing_reserve_s=CLOSEOUT,
            preparation_base_cpu_s=base,preparation_charged_cpu_s=base,main_phase_cpu_s=0.,charged_cpu_s=base+CLOSEOUT,
            entries=[],preparation_entries=[],main_episodes_launched=0,main_episodes_completed=0,main_world_seeds_attempted=[],
            max_observed_concurrency=0,technical_retries_used=0,main_worlds_completed_successfully=0)
        self.profiles={k:dict(main_memory_gib=16,audit_memory_gib=12,analysis_memory_gib=6,main_bytes=4*1024**3) for k in ('A_6332','B_6332','A_12663','B_12663')}
        self.flush()
    def verify_sources(self):
        for rel,h in self.manifest['files'].items():need(file_sha(ROOT/rel)==h,'frozen input changed: '+rel)
        for rel,h in self.proposal['old_source_protection'].items():need(file_sha(self.package.parents[1]/rel)==h,'protected original changed: '+rel)
    def flush(self):
        write(self.out/'ledger.json',self.ledger)
        write(self.out/'active_children.json',dict(updated_utc=now(),children=[dict(pid=pid,kind=v['kind'],role=v['role'],cell=cell(v['row']),episode_id=v['row']['episode_id'],cpu_limit_s=v['limit'],memory_gib=v['memory_gib']) for pid,v in self.owned.items()]))
    def cmd(self,script,*args):return [sys.executable,'-B',str(PACKAGE/'scripts'/script),*map(str,args)]
    def validate_result(self,result,kind,row,role):
        need(result.get('status')=='PASS','job did not pass')
        need(result['episode_id']==row['episode_id'],'job episode differs')
        if kind=='main':
            need(result['study_policy']==row['policy'] and result['time_budget_s']==row['budget_s'] and result['max_actions']==row['max_requests'] and result['execution_role']==role,'main identity differs')
            need(result['source_binding_unchanged'] is True,'run source changed')
        elif kind=='audit':
            c=result['contract'];need(c['study_policy']==row['policy'] and c['budget_s']==row['budget_s'] and c['seed']==row['seed'] and c['execution_role']==role,'audit identity differs')
            need(result['missing_required_checks']==[] and result['policy']['status']==result['scheduler']['status']==result['scoring']['status']=='PASS','audit coverage incomplete')
            need(result['audit_script_sha256']==file_sha(PACKAGE/'scripts/audit_prior_episode.py'),'auditor version differs')
            need(result['runtime_sources']['complete_manifest_sha256']==file_sha(self.args.source_manifest),'audit freeze differs')
        else:
            need(result['study_policy']==row['policy'] and result['frozen_budget_s']==row['budget_s'] and result['world_seed']==row['seed'] and result['execution_role']==role,'analysis identity differs')
    def run_stage(self,rows,role):
        base=self.out/('probes' if role=='probe' else 'main');base.mkdir()
        for name in ('episodes','audits','analysis','logs'):(base/name).mkdir()
        queue=[dict(kind='main',row=r) for r in rows];completed=[];committed=size(self.package)
        phase_key='preparation_charged_cpu_s' if role=='probe' else 'main_phase_cpu_s';phase_cap=PREP_CAP if role=='probe' else MAIN_CAP
        while queue or self.owned:
            while queue:
                job=queue[0];kind=job['kind'];r=job['row'];profile=self.profiles[cell(r)];cpu=LIMITS[kind][0];memory=profile[kind+'_memory_gib']
                bytes_limit=profile['main_bytes']+256*1024**2 if kind=='main' else 512*1024**2
                reserved=sum(v['limit'] for v in self.owned.values())
                if self.ledger[phase_key]+reserved+cpu>phase_cap or self.ledger['charged_cpu_s']+reserved+cpu>CAP:break
                if committed+sum(v['bytes_limit'] for v in self.owned.values())+bytes_limit>STORAGE:break
                if not can_admit(memory,self.owned):break
                queue.pop(0);directory=base/'episodes'/r['episode_id']
                if kind=='main':
                    output=directory/'result.json'
                    cmd=self.cmd('episode_runner.py','--output',directory,'--policy',r['policy'],'--private-condition',r['private_condition'],
                        '--seed',r['seed'],'--episode-id',r['episode_id'],'--execution-role',role,'--budget',r['budget_s'],
                        '--max-requests',r['max_requests'],'--output-limit-bytes',profile['main_bytes'],'--source-manifest',self.args.source_manifest)
                    if role=='main':
                        need(file_sha(self.package/'main_registration.json')==self.claim_sha,'permanent registration changed')
                        cmd+=['--gate',str(self.out/'main_gate.json')]
                elif kind=='audit':
                    output=base/'audits'/(r['episode_id']+'.json');cmd=self.cmd('audit_prior_episode.py','--episode',directory,'--output',output,'--cpu-limit-s',cpu,'--memory-gib',memory)
                else:
                    output=base/'analysis'/(r['episode_id']+'.json');cmd=self.cmd('analyze_prior_episode.py','--episode',directory,'--output',output)
                logpath=base/'logs'/(kind+'_'+r['episode_id']+'.log');log=logpath.open('x')
                child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=ENV,preexec_fn=limits(cpu,memory))
                self.owned[child.pid]=dict(kind=kind,row=r,role=role,process=child,log=log,logpath=logpath,limit=cpu,memory_gib=memory,bytes_limit=bytes_limit,output=output,started=now(),wall=time.monotonic(),phase_key=phase_key)
                if role=='main' and kind=='main':
                    self.ledger['main_episodes_launched']+=1
                    self.ledger['main_world_seeds_attempted']=sorted(set(self.ledger['main_world_seeds_attempted'])|{r['seed']})
                self.ledger['max_observed_concurrency']=max(self.ledger['max_observed_concurrency'],len(self.owned));self.flush()
            if not self.owned:
                need(not queue,'resource reservation cannot admit remaining job; no scope reduction');break
            pid,st,ru=os.wait4(-1,0);v=self.owned.pop(pid);v['process'].returncode=os.waitstatus_to_exitcode(st);v['log'].close()
            used=ru.ru_utime+ru.ru_stime;error=None;result={}
            try:
                need(v['process'].returncode==0,'nonzero worker exit');result=load(v['output']);self.validate_result(result,v['kind'],v['row'],role)
            except Exception as exc:error=repr(exc)
            entry=dict(kind=v['kind'],role=role,episode_id=v['row']['episode_id'],policy=v['row']['policy'],budget_s=v['row']['budget_s'],seed=v['row']['seed'],
                status='FAIL' if error else 'PASS',error=error,exit_code=v['process'].returncode,cpu_s=used,peak_rss_kib=ru.ru_maxrss,
                peak_vmsize_kib=result.get('peak_vmsize_kib',result.get('resources',{}).get('peak_vmsize_kib')),started_utc=v['started'],finished_utc=now(),wall_s=time.monotonic()-v['wall'],
                result_path=str(v['output']),result_sha256=file_sha(v['output']) if v['output'].exists() else None)
            self.ledger[phase_key]+=used;self.ledger['charged_cpu_s']+=used
            self.ledger['preparation_entries' if role=='probe' else 'entries'].append(entry);completed.append(entry)
            committed+=(size(v['output'].parent) if v['kind']=='main' else v['output'].stat().st_size if v['output'].exists() else 0)+v['logpath'].stat().st_size
            self.ledger.update(committed_storage_bytes=committed,queued=len(queue),running=len(self.owned));self.flush()
            need(error is None,'job failed: '+str(entry))
            if v['kind']=='main':
                queue[0:0]=[dict(kind='audit',row=v['row']),dict(kind='analysis',row=v['row'])]
                if role=='main':
                    self.ledger['main_episodes_completed']+=1
                    done={e['episode_id'] for e in self.ledger['entries'] if e['kind']=='main' and e['status']=='PASS'}
                    self.ledger['main_worlds_completed_successfully']=sum(all(r['episode_id'] in done for r in rows if r['seed']==s) for s in {r['seed'] for r in rows})
            self.flush()
        need(len(completed)==len(rows)*3,'incomplete stage')
        return completed
    def probe_and_gate(self):
        rows=[dict(seed=self.proposal['probe_seed'],private_condition=self.proposal['probe_private_condition'],policy=p,budget_s=b,max_requests=cap,episode_id='ep_'+secrets.token_hex(12)) for p in ('A','B') for b,cap in ((6332,2263),(12663,4524))]
        write(self.out/'probe_registration.json',dict(status='REGISTERED_BEFORE_RESET',runs=rows,main_worlds_generated=0))
        entries=self.run_stage(rows,'probe');audits=[load(e['result_path']) for e in entries if e['kind']=='audit']
        pairing=verify_pairing(audits,1,12//3);forecast=0.;forecast_bytes=size(self.package)+1024**3
        for row in rows:
            group=[e for e in entries if e['episode_id']==row['episode_id']]
            profile={}
            for e in group:profile[e['kind']+'_memory_gib']=memory_limit_gib(e['peak_vmsize_kib'],LIMITS[e['kind']][1])
            scientific=load(next(e['result_path'] for e in group if e['kind']=='main'))
            need(scientific['actions']>12 and any(t.startswith('inventory:P') and n for t,n in scientific['task_action_counts'].items()),'full probe did not exercise column search')
            need(next(a for a in audits if a['episode_id']==row['episode_id'])['numerical']['all_prefix_views']>6,'full probe did not exercise severe updates')
            profile['main_bytes']=max(64*1024**2,math.ceil(scientific['output_bytes']*1.5)+32*1024**2)
            need(profile['main_bytes']<=4*1024**3,'per-episode storage exceeds permitted bound')
            self.profiles[cell(row)]=profile;forecast+=12*sum(e['cpu_s'] for e in group)*1.25
            forecast_bytes+=math.ceil(12*(scientific['output_bytes']+sum(Path(e['result_path']).stat().st_size for e in group if e['kind']!='main'))*1.25)
        gate=dict(status='PASS',main_authorized=True,proposal_sha256=file_sha(PACKAGE/'proposal.json'),source_manifest_sha256=file_sha(self.args.source_manifest),
            four_complete_probes_and_audits=True,pairing=pairing,forecast_main_audit_analysis_cpu_s=forecast,forecast_total_cpu_s=PREP_CAP+CLOSEOUT+forecast,
            forecast_storage_bytes=forecast_bytes,cpu_cap_s=CAP,storage_cap_bytes=STORAGE,profiles=self.profiles,
            probe_receipts=[dict(path=e['result_path'],sha256=e['result_sha256']) for e in entries],resources=resources())
        free=shutil.disk_usage(self.package).free
        if forecast>MAIN_CAP or gate['forecast_total_cpu_s']>CAP or forecast_bytes>STORAGE or forecast_bytes-size(self.package)>free or any(not can_admit(g,{}) for p in self.profiles.values() for k,g in p.items() if k.endswith('_memory_gib')):
            gate.update(status='FAIL',main_authorized=False)
        write(self.out/'main_gate.json',gate);need(gate['status']=='PASS','full-probe resource gate failed; main worlds not generated')
        self.verify_sources()
        rows=[dict(r,index=i,episode_id='ep_'+secrets.token_hex(12)) for i,r in enumerate(self.proposal['runs'])]
        need(len(rows)==48 and len({r['seed'] for r in rows})==12,'matrix differs')
        claim=dict(status='CLAIMED_BEFORE_MAIN_WORLD_GENERATION',created_utc=now(),episodes=48,new_development_worlds=12,proposal_sha256=file_sha(PACKAGE/'proposal.json'),source_manifest_sha256=file_sha(self.args.source_manifest),gate_sha256=file_sha(self.out/'main_gate.json'))
        with (self.package/'main_registration.json').open('x') as f:json.dump(claim,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        self.claim_sha=file_sha(self.package/'main_registration.json')
        write(self.out/'registered_matrix.json',dict(status='REGISTERED_BEFORE_MAIN_WORLD_GENERATION',runs=rows,proposal_sha256=claim['proposal_sha256'],gate_sha256=claim['gate_sha256']))
        self.ledger.update(phase='main_audit_analysis',profiles=self.profiles,main_registration_sha256=self.claim_sha);self.flush();return rows
    def abort(self,error):
        for pid,v in self.owned.items():
            try:os.killpg(pid,signal.SIGKILL)
            except ProcessLookupError:pass
        for pid,v in list(self.owned.items()):
            _,st,ru=os.wait4(pid,0);v['process'].returncode=os.waitstatus_to_exitcode(st);v['log'].close();used=ru.ru_utime+ru.ru_stime
            if v['role']=='closeout':
                self.ledger.setdefault('auxiliary_entries',[]).append(dict(kind=v['kind'],status='FAIL',cpu_s=used,exit_code=v['process'].returncode))
            else:
                self.ledger[v['phase_key']]+=used;self.ledger['charged_cpu_s']+=used
                self.ledger['preparation_entries' if v['role']=='probe' else 'entries'].append(dict(kind=v['kind'],role=v['role'],episode_id=v['row']['episode_id'],status='FAIL',failure_reason='owned_worker_aborted_after_workflow_failure',cpu_s=used,exit_code=v['process'].returncode))
            self.owned.pop(pid)
        self.ledger.update(status='FAIL',phase='stopped_on_gate_or_error',error=error,finished_utc=now(),running=0);self.flush()
        write(self.out/'workflow_completion.json',dict(status='FAIL',error=error,charged_cpu_s=self.ledger['charged_cpu_s'],main_episodes_launched=self.ledger['main_episodes_launched']))
    def finish(self):
        self.verify_sources()
        audits=[load(e['result_path']) for e in self.ledger['entries'] if e['kind']=='audit']
        pairing=verify_pairing(audits,12,48);write(self.out/'pairing_check.json',pairing)
        protected=dict(status='PASS',checked_files=len(self.proposal['old_source_protection']),protected_files=self.proposal['old_source_protection'],changed=[],missing=[])
        need(protection_count(protected)==len(self.proposal['old_source_protection']),'final protection denominator differs')
        write(self.out/'source_protection_after.json',protected)
        need(len(self.ledger['entries'])==144 and all(e['status']=='PASS' for e in self.ledger['entries']),'matrix incomplete')
        self.ledger.update(status='PASS',phase='automated_report',controller_cpu_s=time.process_time());self.flush()
        cmd=self.cmd('finalize_report.py','--workflow',self.out,'--output',self.out/'report')
        with (self.out/'finalize.log').open('x') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=ENV,preexec_fn=limits(1800,6))
            self.owned[child.pid]=dict(kind='report',role='closeout',row=dict(policy='report',budget_s=0,episode_id='report'),process=child,log=log,limit=1800,memory_gib=6)
            self.flush()
            _,st,ru=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(st)
            self.owned.pop(child.pid)
        need(child.returncode==0 and load(self.out/'report/finalization_receipt.json')['technical_verdict']=='PASS','automated report failed')
        need(size(self.package)<=STORAGE and time.process_time()+ru.ru_utime+ru.ru_stime<=CLOSEOUT,'closeout exceeded bounds')
        self.ledger.update(phase='finished',finished_utc=now(),actual_package_bytes=size(self.package),controller_cpu_s=time.process_time(),report_cpu_s=ru.ru_utime+ru.ru_stime);self.flush()
        write(self.out/'workflow_completion.json',dict(status='PASS',finished_utc=now(),main=48,audit=48,analysis=48,development_worlds=12,
            charged_cpu_s=self.ledger['charged_cpu_s'],cap_cpu_s=CAP,report_review_status='PENDING_INDEPENDENT_REVIEW',
            automatic_followup_experiments=False,scope='automated execution and checks; human/root scientific review remains separate'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package-root',type=Path,required=True);ap.add_argument('--source-manifest',type=Path,required=True);a=ap.parse_args()
    lock=(a.package_root/'workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hard=resource.getrlimit(resource.RLIMIT_CPU)[1];resource.setrlimit(resource.RLIMIT_CPU,(1800,hard))
    def interrupted(s,f):raise RuntimeError('controller signal '+str(s))
    for s in (signal.SIGTERM,signal.SIGINT,signal.SIGXCPU):signal.signal(s,interrupted)
    w=None
    try:w=Workflow(a);rows=w.probe_and_gate();w.run_stage(rows,'main');w.finish()
    except BaseException:
        error=traceback.format_exc()
        if w is not None:w.abort(error)
        else:write(a.package_root/'workflow_constructor_failure.json',dict(status='FAIL',traceback=error))
        raise
if __name__=='__main__':main()
