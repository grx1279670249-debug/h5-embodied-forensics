"""Authorized bounded probe -> gate -> 36 main episodes -> audits -> report.

Fail closed on scientific failures, missing receipts or resource gates. No
automatic seed replacement/retry. Approved technical retries require a logged
diagnosis and a separate fresh attempt; this launcher never hides failures.
"""
from __future__ import annotations
import argparse,fcntl,hashlib,json,math,os,resource,secrets,shutil,subprocess,sys,time,traceback,signal
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve();ROOT=HERE.parents[3];PKG=HERE.parents[1]
from resource_scheduler import resources, memory_limit_gib, can_admit
CAP=432000.;PREP_CAP=28800.;AUX_RESERVE=7200.;STORAGE_CAP=16*1024**3
ARMS=('N-S','P-S','M-S')

def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)
def size(path):return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())

def assert_registration_available(package_root):
    """Any existing claim, including a partial write, requires audited resume."""
    claim=Path(package_root)/'main_registration.json'
    if os.path.lexists(claim):
        raise RuntimeError('package main registration already exists; explicit audited resume required')
    return claim

def create_main_registration(package_root,workflow,proposal_path,gate_path,source_manifest):
    """Exclusive permanent claim. A crash leaves the claim in place, never deleted."""
    package_root=Path(package_root).resolve();workflow=Path(workflow).resolve()
    gate_path=Path(gate_path).resolve()
    assert package_root in workflow.parents and gate_path.parent==workflow,'main registration outside package/workflow'
    gate=load(gate_path)
    assert gate.get('status')=='PASS' and gate.get('main_authorized') is True,'passing probe gate required for main claim'
    assert gate.get('proposal_sha256')==sha(proposal_path),'main claim proposal differs from gate'
    assert gate.get('source_manifest_sha256')==sha(source_manifest),'main claim execution freeze differs from gate'
    claim=assert_registration_available(package_root)
    record=dict(schema='h5.rail_batch_main_registration.v1',status='CLAIMED_BEFORE_MAIN_WORLD_GENERATION',
        created_utc=now(),controller_pid=os.getpid(),workflow_path=str(workflow),
        proposal_sha256=sha(proposal_path),gate_path=str(gate_path),gate_sha256=sha(gate_path),
        source_manifest_path=str(Path(source_manifest).resolve()),source_manifest_sha256=sha(source_manifest),
        scheduler_mode='rail_block4',main_episodes=36,reused_development_worlds=12,new_independent_worlds=0)
    # O_EXCL in mode x supplies the atomic ownership decision. Do not replace or
    # unlink this file on any exception; even a truncated claim blocks a rerun.
    with claim.open('x',encoding='utf8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    fd=os.open(package_root,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(path=str(claim),sha256=sha(claim),workflow_path=str(workflow))

def validate_short_probes(directory,short,manifest,proposal):
    """Check three distinct *new-mode* producers, not just their success labels."""
    directory=Path(directory)
    assert short['status']=='PASS' and len(short['entries'])==3 and all(x['status']=='PASS' for x in short['entries'])
    assert [e['arm'] for e in short['entries']].count('N-S')==1 and {e['arm'] for e in short['entries']}==set(ARMS), 'short probes must cover each prior arm exactly once'
    assert short['seed']==2026110702 and short['condition']=='uniform' and short['main_worlds_generated']==0
    critical=[r for r in manifest['files'] if r.startswith('code/forensics/') and r.endswith('.py') and '/tests/' not in r]
    critical += [r for r in manifest['files'] if r==str((HERE.parent/'episode_runner.py').relative_to(ROOT))
        or (r.startswith('M3_交付记录/2026-11-08_全桥预算档位与参考策略/scripts/') and r.endswith('.py'))]
    critical += [proposal['public_controls_path'],str((PKG/'proposal.json').relative_to(ROOT)),
                 str((PKG/proposal['baseline_reuse']['index']['path']).relative_to(ROOT))]
    records=[];episodes=set();cpu_sum=0.
    for entry in short['entries']:
        d=directory/entry['arm'];plan=load(d/'declared_plan.json');binding=load(d/'source_binding.json');result=load(d/'result.json')
        for field,expected in dict(arm=entry['arm'],execution_role='probe',scheduler_mode='rail_block4',
                                   private_condition='uniform',seed=2026110702).items():
            assert plan.get(field)==result.get(field)==expected,'short probe identity/mode differs: '+field
        assert result['status']=='PASS' and result['source_binding_unchanged'] is True
        assert plan['episode_id']==result['episode_id'] and result['episode_id'] not in episodes,'duplicate short probe episode'
        episodes.add(result['episode_id'])
        assert plan['proposal_sha256']==sha(PKG/'proposal.json')
        assert plan['world_config']==proposal['base_world_config'] and plan['geometry_config']==proposal['base_geometry_config']
        assert plan['config']==dict(time_budget_s=result['time_budget_s'],max_actions=result['max_actions'])
        assert entry['actions']==result['actions'] and entry['simulated_s']==result['simulated_s']
        assert type(entry['cpu_s']) in (int,float) and math.isfinite(entry['cpu_s']) and entry['cpu_s']>0
        assert type(entry['simulated_s']) in (int,float) and math.isfinite(entry['simulated_s']) and 0<entry['simulated_s']<=result['time_budget_s']+1e-9
        assert type(entry['actions']) is int and 0<entry['actions']<=result['max_actions']
        assert plan['source_binding_sha256']==sha(d/'source_binding.json') and binding['before_world_generation'] is True
        for rel in critical:
            assert rel in binding['files'] and binding['files'][rel]==manifest['files'][rel], 'short source identity differs: '+rel
        cpu_sum+=entry['cpu_s']
        records.append(dict(arm=entry['arm'],episode_id=result['episode_id'],
            files={n:sha(d/n) for n in ('declared_plan.json','source_binding.json','result.json')}))
    assert type(short['total_cpu_s']) in (int,float) and math.isfinite(short['total_cpu_s']) and short['total_cpu_s']+1e-9>=cpu_sum,'short-probe CPU total omits successful children'
    return dict(status='PASS',scheduler_mode='rail_block4',arms=list(ARMS),records=records,critical_sources_checked=len(critical))

def audit_identity_ok(result,*,script_sha256,manifest_sha256,episode_id,role,arm):
    if not isinstance(result,dict):return False
    def section(name):return result[name] if isinstance(result.get(name),dict) else {}
    return (result.get('status')=='PASS' and result.get('episode_id')==episode_id
        and result.get('audit_script_sha256')==script_sha256 and result.get('missing_required_checks')==[]
        and section('scoring').get('status')==section('policy').get('status')==section('scheduler').get('status')=='PASS'
        and section('scheduler').get('mode')=='rail_block4' and section('contract').get('scheduler_mode')=='rail_block4'
        and section('contract').get('execution_role')==role and section('contract').get('arm')==arm
        and section('runtime_sources').get('complete_manifest_sha256')==manifest_sha256)

def limits(cpu,memory):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu));n=int(memory*1024**3);resource.setrlimit(resource.RLIMIT_AS,(n,n))
        resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024**2,256*1024**2));os.setsid()
    return apply
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',**{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')})
ENV.pop('PYTHONPATH',None)

class Workflow:
    def __init__(self,a):
        self.owned={}
        self.a=a;self.out=a.output.resolve()
        anchor=next((p for p in (ROOT,*ROOT.parents) if p.name=='final_embodied_AI'),ROOT)
        assert a.package_root.resolve()==(anchor/PKG.relative_to(ROOT)).resolve(),'use the authoritative package root for permanent registration'
        assert a.package_root.resolve() in self.out.parents,'workflow output must be inside its package'
        assert_registration_available(a.package_root)
        self.out.mkdir(parents=True,exist_ok=False)
        for d in ('logs','episodes','audits','analysis','readiness'):(self.out/d).mkdir()
        self.proposal=load(PKG/'proposal.json');auth=load(PKG/'授权记录.json')
        assert auth['status']=='AUTHORIZED' and auth['approved_proposal_sha256']==sha(PKG/'proposal.json')
        self.manifest=load(a.source_manifest)
        for rel,h in self.manifest['files'].items():assert sha(ROOT/rel)==h,'execution source changed: '+rel
        assert self.proposal['resources']['new_cpu_cap_s']==CAP
        short=load(a.short_probes/'resource_summary.json')
        assert math.isfinite(a.preparation_base_cpu_s) and a.preparation_base_cpu_s>=0,'invalid preparation base accounting'
        assert type(short.get('total_cpu_s')) in (int,float) and math.isfinite(short['total_cpu_s']) and short['total_cpu_s']>=0,'invalid short-probe accounting'
        self.short_validation=validate_short_probes(a.short_probes,short,self.manifest,self.proposal)
        self.short=short
        for name in ('x_summary.json','x_review.json','x_signoff.json','baseline_protection.json','preparation_checks.json','seed_collision_check.json'):
            shutil.copyfile(a.evidence/name,self.out/'readiness'/name)
        x=load(self.out/'readiness/x_summary.json');base=load(self.out/'readiness/baseline_protection.json')
        prep=load(self.out/'readiness/preparation_checks.json');collision=load(self.out/'readiness/seed_collision_check.json')
        assert x['status']==base['status']==prep['status']==collision['status']=='PASS'
        assert x['fixed_current_properties']==60 and x['ideal_x_only'] is True and x['main_seeds_used']==[]
        assert x['yz_compatibility']['status']=='PASS' and x['source_changes']==[]
        baseline_index=PKG/self.proposal['baseline_reuse']['index']['path']
        assert sha(baseline_index)==self.proposal['baseline_reuse']['index']['sha256']
        ready=dict(status='PASS',baseline_evidence=dict(path=str(baseline_index),sha256=sha(baseline_index)),x_review=dict(path='readiness/x_review.json',sha256=sha(self.out/'readiness/x_review.json')),x_signoff=dict(path='readiness/x_signoff.json',sha256=sha(self.out/'readiness/x_signoff.json')),x_result=dict(path='readiness/x_summary.json',sha256=sha(self.out/'readiness/x_summary.json')),
            baseline_protection=dict(path='readiness/baseline_protection.json',sha256=sha(self.out/'readiness/baseline_protection.json')),
            preparation_checks=dict(path='readiness/preparation_checks.json',sha256=sha(self.out/'readiness/preparation_checks.json')))
        save(self.out/'readiness_evidence.json',ready)
        prep_base=a.preparation_base_cpu_s+short['total_cpu_s']
        assert prep_base+14400+7200+1200<=PREP_CAP,'remaining preparation envelope cannot fund full probe and verification'
        self.ledger=dict(schema='h5.rail_batch_workflow_ledger.v1',status='RUNNING',phase='full_resource_probe',
            started_utc=now(),controller_pid=os.getpid(),cap_cpu_s=CAP,preparation_cap_cpu_s=PREP_CAP,
            preparation_charged_cpu_s=prep_base,charged_cpu_s=prep_base+AUX_RESERVE,
            preparation_base_cpu_s=a.preparation_base_cpu_s,short_probe_cpu_s=short['total_cpu_s'],
            short_probe_validation=self.short_validation,
            postprocessing_reserve_s=AUX_RESERVE,finalizer_cpu_limit_s=600,controller_cpu_limit_s=300,
            entries=[],preparation_entries=[],concurrency=16,max_observed_concurrency=0,technical_retries_used=prep.get('technical_retries_used',0),
            old_package_accounting_separate=True,baseline_runs_reused=36,total_comparison_records=72,new_independent_worlds=0,scheduler_mode='rail_block4',main_worlds_completed_successfully=0,main_episodes_launched=0,main_world_seeds_attempted=[],queued=0,running=0)
        save(self.out/'ledger.json',self.ledger)
        save(self.out/'source_manifest.json',self.manifest)

    def command(self,script,*args):return [sys.executable,'-B',str(HERE.parent/script),*map(str,args)]
    def record_active_children(self):
        save(self.out/'active_children.json',dict(updated_utc=now(),children=[
            dict(pid=pid,kind=v['kind'],label=v.get('label'),cpu_limit_s=v['limit'],
                 memory_gib=v['memory_gib'],output=str(v['output']),started_utc=v['started_utc'])
            for pid,v in self.owned.items()]))
    def run_one(self,label,cmd,cpu,memory,result_path,expected_key='status',result_validator=None):
        assert self.ledger['preparation_charged_cpu_s']+cpu<=PREP_CAP,'preparation hard reservation exceeds cap'
        logpath=self.out/'logs'/(label+'.log');t=time.monotonic()
        with logpath.open('x') as log:
            child=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits(cpu,memory))
            self.owned[child.pid]=dict(kind='preparation',label=label,process=child,limit=cpu,memory_gib=memory,
                output=result_path,log=log,logpath=logpath,t=t,started_utc=now())
            self.record_active_children()
            save(self.out/'active_preparation.json',dict(label=label,pid=child.pid,started_utc=now(),cpu_limit_s=cpu))
            pid,st,ru=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(st)
            self.owned[child.pid].update(usage_cpu_s=ru.ru_utime+ru.ru_stime,peak_rss_kib=ru.ru_maxrss)
        result_error=None
        try:result=load(result_path) if result_path.exists() else {}
        except Exception as exc:result={};result_error=repr(exc)
        if not isinstance(result,dict):result={};result_error='result was not an object'
        ok=child.returncode==0 and result.get(expected_key)=='PASS'
        if ok and result_validator is not None:
            try:ok=result_validator(result) is True
            except Exception as exc:ok=False;result_error='result identity validation error: '+repr(exc)
            if not ok and result_error is None:result_error='result identity validation failed'
        row=dict(label=label,status='PASS' if ok else 'FAIL',exit_code=child.returncode,cpu_s=ru.ru_utime+ru.ru_stime,
            peak_rss_kib=ru.ru_maxrss,wall_s=time.monotonic()-t,output=str(result_path),log=str(logpath),result_read_error=result_error,finished_utc=now())
        self.ledger['preparation_entries'].append(row);self.ledger['charged_cpu_s']+=row['cpu_s'];self.ledger['preparation_charged_cpu_s']+=row['cpu_s'];save(self.out/'ledger.json',self.ledger)
        self.owned.pop(child.pid);self.record_active_children()
        if not ok:raise RuntimeError('preparation check failed: '+label)
        return row,result

    def prepare(self):
        worst=max(self.short['entries'],key=lambda e:(e['cpu_s']/e['simulated_s'],e['actions'],e['arm']))['arm']
        probe=self.out/'full_probe';eid='ep_'+secrets.token_hex(12)
        cmd=self.command('episode_runner.py','--output',probe,'--arm',worst,'--private-condition','uniform','--seed',2026110702,
            '--episode-id',eid,'--execution-role','probe','--scheduler','rail_block4','--source-manifest',self.a.source_manifest)
        m,scientific=self.run_one('full_probe',cmd,14400,12,probe/'result.json')
        aud=self.out/'probe_audit.json';a,audit=self.run_one('full_probe_audit',self.command('audit_prior_episode.py','--episode',probe,'--output',aud,
            '--cpu-limit-s',7200,'--memory-gib',8),7200,8,aud,result_validator=lambda result:audit_identity_ok(result,
                script_sha256=self.manifest['files'][str((HERE.parent/'audit_prior_episode.py').relative_to(ROOT))],
                manifest_sha256=sha(self.a.source_manifest),episode_id=eid,role='probe',arm=worst))
        ana=self.out/'probe_analysis.json';n,analysis=self.run_one('full_probe_analysis',self.command('analyze_prior_episode.py','--episode',probe,'--output',ana),1200,6,ana)
        assert scientific['scheduler_mode']=='rail_block4' and scientific['time_budget_s']==6332 and scientific['max_actions']==2263 and scientific['simulated_s']>0 and scientific['actions']>12
        assert any(k.startswith('inventory:P') and v>0 for k,v in scientific['task_action_counts'].items()),'full probe never searched columns'
        assert audit['numerical']['all_prefix_views']>6,'full probe missed severe updating'
        total=len(self.proposal['runs']);assert total==36
        fmain=total*m['cpu_s']*1.25;faudit=total*(a['cpu_s']+n['cpu_s'])*1.25
        forecast=PREP_CAP+AUX_RESERVE+fmain+faudit
        new_base=size(self.a.package_root)
        forecast_storage=new_base+math.ceil(total*scientific['output_bytes']*1.25)+1024**3
        disk_free=shutil.disk_usage(self.a.package_root).free
        current=resources();concurrency=current['cpu_slots']
        self.memory_limits=dict(main=memory_limit_gib(scientific['peak_vmsize_kib'],12),
            audit=memory_limit_gib(audit['peak_vmsize_kib'],8),
            analysis=memory_limit_gib(analysis['resources']['peak_vmsize_kib'],6))
        max_rss=max(m['peak_rss_kib'],a['peak_rss_kib'],n['peak_rss_kib'])
        gate=dict(status='PASS',main_authorized=True,proposal_sha256=sha(PKG/'proposal.json'),selected_probe_arm=worst,
            selection_basis='maximum short-probe CPU per executed simulated second, never outcome quality',
            forecast_main_cpu_s=fmain,forecast_audit_analysis_cpu_s=faudit,forecast_total_cpu_s=forecast,
            preparation_reserve_s=PREP_CAP,postprocessing_reserve_s=AUX_RESERVE,cap_cpu_s=CAP,
            forecast_storage_bytes=forecast_storage,storage_cap_bytes=STORAGE_CAP,disk_free_bytes=disk_free,
            actual_preparation_cpu_s=self.ledger['preparation_charged_cpu_s'],probe_main_cpu_s=m['cpu_s'],
            probe_audit_cpu_s=a['cpu_s'],probe_analysis_cpu_s=n['cpu_s'],probe_peak_rss_kib=max_rss,concurrency=concurrency,
            source_manifest_sha256=sha(self.a.source_manifest),probe_receipts_sha256={p.name:sha(p) for p in (probe/'result.json',aud,ana)})
        if forecast>CAP or fmain+faudit>110*3600 or forecast_storage>STORAGE_CAP or forecast_storage-new_base>disk_free or max_rss>12*1024**2:
            gate.update(status='FAIL',main_authorized=False)
        gate.update(resources=current,per_job_memory_gib=self.memory_limits,
            cpu_quota=current['cpu_quota'],available_memory_bytes=current['memory_cap_bytes']-current['memory_current_bytes'],
            memory_reservation_basis='VmPeak*1.2+256MiB rounded up to 0.5GiB; sum address-space headroom plus 4GiB reserve',concurrency=concurrency)
        if any(not can_admit(g,{}) for g in self.memory_limits.values()):
            gate.update(status='FAIL',main_authorized=False)
        if concurrency<1:gate.update(status='FAIL',main_authorized=False)
        save(self.out/'main_gate.json',gate)
        if gate['status']!='PASS':raise RuntimeError('resource gate failed; main worlds not generated')
        main_cap=80*3600;audit_cap=30*3600
        if fmain>main_cap:main_cap=math.ceil(fmain);audit_cap=110*3600-main_cap
        if faudit>audit_cap:audit_cap=math.ceil(faudit);main_cap=110*3600-audit_cap
        assert fmain<=main_cap and faudit<=audit_cap
        self.ledger.update(main_phase_cap_cpu_s=main_cap,audit_phase_cap_cpu_s=audit_cap,main_phase_cpu_s=0.,audit_phase_cpu_s=0.,concurrency=int(concurrency),per_job_memory_gib=self.memory_limits,phase='main_and_audit')
        self.main_bytes=min(1024**3,max(256*1024**2,math.ceil(2*scientific['output_bytes'])))
        assert self.main_bytes>scientific['output_bytes']
        rows=[]
        for i,r in enumerate(self.proposal['runs']):rows.append(dict(r,index=i,episode_id='ep_'+secrets.token_hex(12)))
        self.main_registration=create_main_registration(self.a.package_root,self.out,PKG/'proposal.json',
            self.out/'main_gate.json',self.a.source_manifest)
        self.ledger['main_registration']=self.main_registration
        save(self.out/'registered_matrix.json',dict(status='REGISTERED_BEFORE_MAIN_WORLD_GENERATION',runs=rows,worlds=12,episodes=36,scheduler_mode='rail_block4',reused_development_worlds=12,new_independent_worlds=0,baseline_episodes=36,total_comparison_records=72,proposal_sha256=sha(PKG/'proposal.json'),gate_sha256=sha(self.out/'main_gate.json'),main_registration=self.main_registration))
        save(self.out/'ledger.json',self.ledger);return rows

    def batch(self,rows):
        assert sha(self.main_registration['path'])==self.main_registration['sha256'],'permanent main registration changed or disappeared'
        queue=[dict(kind='main',row=r) for r in rows];running={};self.running=running;failed=False;startup=False
        if not hasattr(self,'owned'):self.owned={}
        committed_storage=size(self.a.package_root)
        self.ledger['main_episodes_completed']=0
        def budget_for(kind):return (14400,self.memory_limits['main'],self.main_bytes+256*1024**2) if kind=='main' else (7200,self.memory_limits['audit'],512*1024**2) if kind=='audit' else (1200,self.memory_limits['analysis'],512*1024**2)
        while queue or running:
            while queue and len(running)<self.ledger['concurrency']:
                job=queue[0];kind=job['kind'];r=job['row'];limit,memory,bytes_limit=budget_for(kind)
                if failed and kind=='main':break
                if not can_admit(memory,running):break
                phase='main' if kind=='main' else 'audit'
                reserved=sum(v['limit'] for v in running.values())
                phase_reserved=sum(v['limit'] for v in running.values() if ('main' if v['kind']=='main' else 'audit')==phase)
                if self.ledger['charged_cpu_s']+reserved+limit>CAP:break
                if self.ledger[phase+'_phase_cpu_s']+phase_reserved+limit>self.ledger[phase+'_phase_cap_cpu_s']:break
                if committed_storage+sum(v['bytes_limit'] for v in running.values())+bytes_limit>STORAGE_CAP:break
                queue.pop(0);eid=r['episode_id'];directory=self.out/'episodes'/eid
                if kind=='main':
                    assert sha(self.main_registration['path'])==self.main_registration['sha256'],'permanent main registration changed or disappeared'
                    output=directory/'result.json'
                    cmd=self.command('episode_runner.py','--output',directory,'--arm',r['arm'],'--private-condition',r['private_condition'],
                        '--seed',r['seed'],'--episode-id',eid,'--execution-role','main','--source-manifest',self.a.source_manifest,
                        '--scheduler','rail_block4','--gate',self.out/'main_gate.json','--output-limit-bytes',self.main_bytes)
                elif kind=='audit':
                    output=self.out/'audits'/(eid+'.json');cmd=self.command('audit_prior_episode.py','--episode',directory,'--output',output,'--cpu-limit-s',limit,'--memory-gib',memory)
                else:
                    output=self.out/'analysis'/(eid+'.json');cmd=self.command('analyze_prior_episode.py','--episode',directory,'--output',output)
                logpath=self.out/'logs'/(kind+'_'+eid+'.log');log=logpath.open('x')
                child=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits(limit,memory))
                if kind=='main':
                    self.ledger['main_episodes_launched']+=1
                    self.ledger['main_world_seeds_attempted']=sorted(set(self.ledger['main_world_seeds_attempted'])|{r['seed']})
                running[child.pid]=dict(kind=kind,row=r,limit=limit,memory_gib=memory,bytes_limit=bytes_limit,output=output,log=log,logpath=logpath,process=child,t=time.monotonic(),started_utc=now())
                self.owned[child.pid]=running[child.pid];self.record_active_children()
                self.ledger['max_observed_concurrency']=max(self.ledger['max_observed_concurrency'],len(running))
                self.ledger.update(queued=len(queue),running=len(running));save(self.out/'ledger.json',self.ledger)
            if not startup and running:
                alive={str(pid):Path('/proc',str(pid)).exists() for pid in running}
                save(self.out/'single_start_confirmation.json',dict(utc=now(),worker_pids=alive,all_present=all(alive.values()),no_continuous_operator_polling=True))
                startup=True
            if not running:break
            pid,st,ru=os.wait4(-1,0);v=running.pop(pid);v['log'].close();code=os.waitstatus_to_exitcode(st);v['process'].returncode=code
            v.update(usage_cpu_s=ru.ru_utime+ru.ru_stime,peak_rss_kib=ru.ru_maxrss)
            try:result=load(v['output']) if v['output'].exists() else {}
            except Exception:result={}
            if not isinstance(result,dict):result={}
            ok=code==0 and result.get('status')=='PASS'
            if v['kind']=='audit':
                ok=ok and audit_identity_ok(result,
                    script_sha256=self.manifest['files'][str((HERE.parent/'audit_prior_episode.py').relative_to(ROOT))],
                    manifest_sha256=sha(self.a.source_manifest),episode_id=v['row']['episode_id'],role='main',arm=v['row']['arm'])
            used=ru.ru_utime+ru.ru_stime;phase='main' if v['kind']=='main' else 'audit'
            entry=dict(kind=v['kind'],episode=v['row']['episode_id'],index=v['row']['index'],status='PASS' if ok else 'FAIL',exit_code=code,
                cpu_s=used,peak_rss_kib=ru.ru_maxrss,started_utc=v['started_utc'],finished_utc=now(),wall_s=time.monotonic()-v['t'],result_path=str(v['output']))
            self.ledger['entries'].append(entry);self.ledger['charged_cpu_s']+=used;self.ledger[phase+'_phase_cpu_s']+=used
            self.owned.pop(pid);self.record_active_children()
            committed_storage+=(size(v['output'].parent) if v['kind']=='main' and v['output'].parent.exists() else v['output'].stat().st_size if v['output'].exists() else 0)+v['logpath'].stat().st_size
            self.ledger['committed_storage_bytes']=committed_storage
            if not ok:failed=True
            elif v['kind']=='main':
                self.ledger['main_episodes_completed']+=1
                done={e['index'] for e in self.ledger['entries'] if e['kind']=='main' and e['status']=='PASS'}
                self.ledger['main_worlds_completed_successfully']=sum(all(r['index'] in done for r in rows if r['seed']==seed) for seed in {r['seed'] for r in rows})
                queue.insert(0,dict(kind='analysis',row=v['row']));queue.insert(0,dict(kind='audit',row=v['row']))
            self.ledger.update(queued=len(queue),running=len(running));save(self.out/'ledger.json',self.ledger)
        self.ledger['unlaunched']=[dict(kind=j['kind'],index=j['row']['index'],episode=j['row']['episode_id']) for j in queue]
        self.ledger['status']='PASS' if len(self.ledger['entries'])==108 and all(e['status']=='PASS' for e in self.ledger['entries']) and not queue else 'FAIL'
        self.ledger['phase']='main_and_audit_finished';self.ledger['finished_utc']=now();save(self.out/'ledger.json',self.ledger)

    def stop_and_account_children(self):
        """Abort only this controller's owned workers and retain their costs."""
        active=getattr(self,'owned',{})
        for pid in list(active):
            if active[pid]['process'].returncode is None:
                try:os.killpg(pid,signal.SIGKILL)
                except ProcessLookupError:pass
        for pid,v in list(active.items()):
            if v['process'].returncode is None:
                try:
                    _,st,ru=os.wait4(pid,0);v['process'].returncode=os.waitstatus_to_exitcode(st)
                    v.update(usage_cpu_s=ru.ru_utime+ru.ru_stime,peak_rss_kib=ru.ru_maxrss)
                except ChildProcessError:pass
            v['log'].close();used=v.get('usage_cpu_s',float(v['limit']));code=v['process'].returncode
            entry=dict(kind=v['kind'],status='FAIL',exit_code=code,cpu_s=used,peak_rss_kib=v.get('peak_rss_kib'),
                started_utc=v['started_utc'],finished_utc=now(),wall_s=time.monotonic()-v['t'],
                result_path=str(v['output']),failure_reason='controller_exception_abort',
                accounting_basis='wait4' if 'usage_cpu_s' in v else 'conservative entire reserved CPU envelope')
            if v['kind']=='preparation':
                entry['label']=v['label']
                if not any(e['label']==v['label'] for e in self.ledger['preparation_entries']):
                    self.ledger['preparation_entries'].append(entry)
                    self.ledger['charged_cpu_s']+=used;self.ledger['preparation_charged_cpu_s']+=used
            elif v['kind']=='finalizer':
                self.ledger.setdefault('auxiliary_entries',[]).append(entry)
            else:
                entry.update(episode=v['row']['episode_id'],index=v['row']['index'])
                if not any(e['kind']==v['kind'] and e['index']==v['row']['index'] for e in self.ledger['entries']):
                    phase='main' if v['kind']=='main' else 'audit'
                    self.ledger['entries'].append(entry);self.ledger['charged_cpu_s']+=used;self.ledger[phase+'_phase_cpu_s']+=used
            active.pop(pid)
            getattr(self,'running',{}).pop(pid,None)
        self.ledger['running']=0
        self.record_active_children()
        save(self.out/'ledger.json',self.ledger)

    def finish(self):
        changed=[];missing=[]
        actual_storage_before=size(self.a.package_root)
        self.ledger['actual_storage_bytes_before_report']=actual_storage_before
        if actual_storage_before>STORAGE_CAP:self.ledger['status']='FAIL'
        for rel,h in self.manifest['files'].items():
            p=ROOT/rel
            if not p.exists():missing.append(rel)
            elif sha(p)!=h:changed.append(rel)
        for rel,h in self.proposal['old_source_protection'].items():
            # Also protect the authoritative original worktree producer files.
            p=self.a.package_root.parents[1]/rel
            if not p.exists():missing.append('original:'+rel)
            elif sha(p)!=h:changed.append('original:'+rel)
        save(self.out/'source_protection_after.json',dict(status='PASS' if not changed and not missing else 'FAIL',
            checked_files=len(self.manifest['files'])+len(self.proposal['old_source_protection']),
            execution_source_files=len(self.manifest['files']),protected_original_files=len(self.proposal['old_source_protection']),
            changed=changed,missing=missing))
        if changed or missing:self.ledger['status']='FAIL'
        self.ledger['controller_cpu_s']=time.process_time();save(self.out/'ledger.json',self.ledger)
        cmd=self.command('finalize_prior_report.py','--workflow',self.out,'--proposal',PKG/'proposal.json','--output',self.out/'report')
        with (self.out/'logs/finalize.log').open('x') as log:
            child=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits(600,6))
            self.owned[child.pid]=dict(kind='finalizer',process=child,limit=600,memory_gib=6,
                output=self.out/'report/finalization_receipt.json',log=log,t=time.monotonic(),started_utc=now())
            self.record_active_children()
            pid,st,ru=os.wait4(child.pid,0);code=os.waitstatus_to_exitcode(st);child.returncode=code
            self.owned[child.pid].update(usage_cpu_s=ru.ru_utime+ru.ru_stime,peak_rss_kib=ru.ru_maxrss)
        try:report=load(self.out/'report/finalization_receipt.json')
        except Exception:report={}
        report_ok=isinstance(report,dict) and report.get('technical_verdict')=='PASS'
        actual_storage_after=size(self.a.package_root)
        final=dict(status='PASS' if self.ledger['status']=='PASS' and code==0 and report_ok and actual_storage_after+1024**2<=STORAGE_CAP and time.process_time()+ru.ru_utime+ru.ru_stime<=AUX_RESERVE else 'FAIL',
            finished_utc=now(),ledger_status=self.ledger['status'],charged_cpu_s=self.ledger['charged_cpu_s'],cap_cpu_s=CAP,
            report_exit=code,report_cpu_s=ru.ru_utime+ru.ru_stime,controller_cpu_s=time.process_time(),postprocessing_reserve_s=AUX_RESERVE,
            report_review_status='PENDING',new_package_only=True,main_worlds_registered=12,main_episodes_required=36,baseline_runs_reused=36,total_comparison_records=72,new_independent_worlds=0,
            actual_storage_bytes_before_final_receipt=actual_storage_after,final_receipt_storage_reserve_bytes=1024**2,
            storage_cap_bytes=STORAGE_CAP)
        self.owned.pop(child.pid);self.record_active_children()
        save(self.out/'workflow_completion.json',final);print(json.dumps(final,ensure_ascii=False),flush=True)
        return 0 if final['status']=='PASS' else 2

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source-manifest',type=Path,required=True)
    p.add_argument('--short-probes',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--preparation-base-cpu-s',type=float,required=True);p.add_argument('--package-root',type=Path,required=True);a=p.parse_args()
    a.source_manifest=a.source_manifest.resolve();a.short_probes=a.short_probes.resolve();a.evidence=a.evidence.resolve();a.package_root=a.package_root.resolve()
    hard=resource.getrlimit(resource.RLIMIT_CPU)[1]
    if hard!=resource.RLIM_INFINITY and hard<14400:raise ValueError('inherited CPU hard limit too low')
    resource.setrlimit(resource.RLIMIT_CPU,(300,hard))
    lock=(a.package_root/'workflow.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def interrupted(signum,frame):raise RuntimeError('controller interrupted by signal '+str(signum))
    for signum in (signal.SIGTERM,signal.SIGINT,signal.SIGXCPU):signal.signal(signum,interrupted)
    w=None
    try:
        w=Workflow(a);rows=w.prepare();w.batch(rows);return w.finish()
    except BaseException:
        error=dict(status='FAIL',traceback=traceback.format_exc(),utc=now(),main_start_guard_enforced=True,
            main_episodes_launched=0 if w is None else w.ledger.get('main_episodes_launched',0))
        if w is not None:
            w.stop_and_account_children()
            w.ledger.update(status='FAIL',phase='stopped_on_gate_or_error',error=error);save(w.out/'ledger.json',w.ledger);save(w.out/'workflow_failure.json',error)
            save(w.out/'workflow_completion.json',dict(status='FAIL',finished_utc=now(),ledger_status='FAIL',
                charged_cpu_s=w.ledger['charged_cpu_s'],cap_cpu_s=CAP,error=error,report_review_status='NOT_READY'))
        else:print(json.dumps(error,ensure_ascii=False),file=sys.stderr)
        raise
if __name__=='__main__':raise SystemExit(main())
