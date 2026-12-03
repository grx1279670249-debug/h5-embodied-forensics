"""Detached bounded preparation, final source freeze, then complete workflow."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone
from contracts import ROOT,PACKAGE,load,save,file_sha,need
from freeze_execution import freeze
from workflow_controller import ENV,write

def now():return datetime.now(timezone.utc).isoformat()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package-root',type=Path,required=True);ap.add_argument('--bootstrap-manifest',type=Path,required=True);a=ap.parse_args()
    actual=a.package_root.resolve();manifest=load(a.bootstrap_manifest)
    for rel,h in manifest['files'].items():need(file_sha(ROOT/rel)==h,'bootstrap input changed')
    state=dict(status='RUNNING',stage='bounded_preparation',started_utc=now(),pid=os.getpid(),main_worlds_generated=0,entries=[])
    path=actual/'pipeline_launch.json';need(not path.exists(),'existing pipeline retained');write(path,state)
    base=load(PACKAGE/'proposal.json')['preparation_auxiliary_reserve_s']
    jobs=[('unit_checks',180,3,[sys.executable,'-B','-m','unittest','discover','-s',str(PACKAGE/'tests'),'-p','test_*.py','-v']),
          ('public_diagnosis',3000,8,[sys.executable,'-B',str(PACKAGE/'scripts/public_diagnosis.py'),'--output',str(actual/'diagnosis/public_quality.json')]),
          ('fixed_checks',6000,8,[sys.executable,'-B',str(PACKAGE/'scripts/fixed_checks.py'),'--output',str(actual/'preparation_evidence/fixed_checks.json')]),
          ('finalizer_readiness',120,3,[sys.executable,'-B',str(PACKAGE/'scripts/finalize_report.py'),'--readiness-only','--package-root',str(actual),'--output',str(actual/'preparation_evidence/finalizer_readiness.json')])]
    try:
        for label,cpu,memory,cmd in jobs:
            need(base+cpu<=30*3600,'preparation reservation exceeded')
            receipt=actual/'execution_records'/(label+'.json')
            command=[sys.executable,'-B',str(PACKAGE/'scripts/bounded_job.py'),'--receipt',str(receipt),'--cpu',str(cpu),'--memory-gib',str(memory),'--label',label,'--',*cmd]
            with (actual/'execution_records'/(label+'.wrapper.log')).open('x') as log:
                child=subprocess.Popen(command,env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                state.update(stage=label,active_pid=child.pid);write(path,state)
                _,st,ru=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(st)
            charged=ru.ru_utime+ru.ru_stime;base+=charged
            row=dict(label=label,exit_code=child.returncode,subtree_cpu_s=charged,receipt=str(receipt),finished_utc=now())
            state['entries'].append(row);state['preparation_charged_cpu_s']=base;write(path,state)
            need(child.returncode==0 and load(receipt)['status']=='PASS','preparation failed: '+label)
        fixed=load(actual/'preparation_evidence/fixed_checks.json');need(fixed['status']=='PASS','fixed checks failed')
        ready=load(actual/'preparation_evidence/finalizer_readiness.json');need(ready['status']=='PASS','finalizer readiness failed')
        combined=dict(fixed,finalizer_readiness_sha256=file_sha(actual/'preparation_evidence/finalizer_readiness.json'),
            public_diagnosis_sha256=file_sha(actual/'diagnosis/public_quality.json'),unit_test_receipt_sha256=file_sha(actual/'execution_records/unit_checks.json'))
        save(actual/'preparation_evidence/preparation_checks.json',combined)
        save(actual/'preparation_evidence/preparation_accounting.json',dict(charged_cpu_s=base,entries=state['entries'],auxiliary_reserve_s=600,
            accounting='wait4 subtree CPU per preparation wrapper exactly once; reserve covers earlier local/server setup and later freeze/launcher overhead',total_cap_s=250*3600))
        final=actual/'freeze_execution_v1';frozen=freeze(actual,final,a.bootstrap_manifest)
        state.update(stage='complete_resource_probes',execution_freeze=str(final),freeze_receipt=frozen);write(path,state)
        controller=final/'project'/PACKAGE.relative_to(ROOT)/'scripts/workflow_controller.py'
        with (actual/'workflow.launch.log').open('x') as log:
            child=subprocess.Popen([sys.executable,'-B',str(controller),'--package-root',str(actual),'--source-manifest',str(final/'source_manifest.json')],
                env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state['active_pid']=child.pid;write(path,state)
            _,st,ru=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(st)
        state.update(status='PASS' if child.returncode==0 else 'FAIL',stage='finished',finished_utc=now(),workflow_exit_code=child.returncode,
            workflow_subtree_cpu_s_diagnostic_only=ru.ru_utime+ru.ru_stime,
            accounting='workflow subtree not added again; authoritative charges are in workflow_v1/ledger.json')
        write(path,state);return child.returncode
    except BaseException:
        state.update(status='FAIL',stage='stopped_on_preparation_or_gate',error=traceback.format_exc(),finished_utc=now(),preparation_charged_cpu_s=base)
        write(path,state);raise
if __name__=='__main__':raise SystemExit(main())
