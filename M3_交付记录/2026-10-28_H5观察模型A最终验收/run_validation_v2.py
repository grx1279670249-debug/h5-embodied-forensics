"""Bounded acceptance tasks, no polling of research jobs and no new experiment."""
from pathlib import Path
import sys,os,subprocess,resource,json,datetime,hashlib,xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def now():return datetime.datetime.now().astimezone().isoformat()
assert not (HERE/'validation_receipts_v2.json').exists()
resource.setrlimit(resource.RLIMIT_CPU,(120,resource.RLIM_INFINITY))
results=HERE/'results_v2';results.mkdir(exist_ok=False)
overlay=HERE/'test_dependency_overlay';assert overlay.is_dir()
old=ROOT/'code/forensics/.venv/lib/python3.12/site-packages'
linked={}
for path in old.iterdir():
    if path.name.startswith(('numpy','scipy','mpmath','pip','__pycache__')):continue
    assert (overlay/path.name).resolve()==path.resolve();linked[path.name]=str(path)
assert load(HERE/'test_dependency_overlay.json')['linked']==linked
env=dict(os.environ,PYTHONPATH=str(overlay)+os.pathsep+str(ROOT/'code'),
         PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
         OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
         NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(HERE/'matplotlib_cache'))
commands={
'artifact_audit':[sys.executable,'-B',str(HERE/'audit_delivery_v2.py'),'--root',str(ROOT),'--output',str(results/'artifact_checks')],
'test_suite':[sys.executable,'-X','faulthandler','-B',str(HERE/'test_launcher.py'),str(ROOT/'code/forensics/tests'),'-p','no:cacheprovider','-q','--junitxml='+str(results/'tests_current.xml'),'--basetemp='+str(HERE/'test_tmp')]
}
children={};records={'started_at':now(),'scope':'artifact audit, full regression rerun and archive only','runs':[],'errors':[]}
def spawn(name,cmd,cpu_cap,memory):
    log=(results/(name+'.log')).open('xb')
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(cpu_cap,cpu_cap))
        resource.setrlimit(resource.RLIMIT_AS,(memory,memory))
    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits)
    children[proc.pid]=(name,proc,log,cpu_cap)
    return proc
try:
    spawn('artifact_audit',commands['artifact_audit'],900,8*1024**3)
    spawn('test_suite',commands['test_suite'],1200,4*1024**3)
except BaseException:
    import signal,traceback
    records['errors'].append(traceback.format_exc())
    for pid in children:
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
def reap():
    pid,status,usage=os.wait4(-1,0);name,proc,log,cap=children.pop(pid);proc.returncode=os.waitstatus_to_exitcode(status);log.close()
    row={'name':name,'pid':pid,'returncode':proc.returncode,'cpu_s':usage.ru_utime+usage.ru_stime,'max_rss_kib':usage.ru_maxrss,'hard_cpu_s':cap,'finished_at':now()}
    records['runs'].append(row);save(HERE/'validation_receipts_v2.json',records)
    print(json.dumps(row,ensure_ascii=False),flush=True)
while children:reap()
checks_ok=not records['errors'] and len(records['runs'])==2 and all(r['returncode']==0 for r in records['runs'])
if checks_ok:
    tree=ET.parse(results/'tests_current.xml');suites=tree.getroot().findall('testsuite')
    tests={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    assert tests=={'tests':1644,'failures':0,'errors':0,'skipped':0},tests
    records['tests']=tests
    artifact=load(results/'artifact_checks/artifact_acceptance.json')
    assert artifact['artifact_verdict']=='PASS'
    spawn('archive',[sys.executable,'-B',str(HERE/'pack_artifacts_v2.py'),'--root',str(ROOT),'--audit',str(HERE)],900,4*1024**3)
    resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    while children:reap()
    checks_ok=all(r['returncode']==0 for r in records['runs'])
if checks_ok:
    pre=artifact['resource_accounting']['corrected_pre_audit_accounted_upper_s']
    records['corrected_pre_audit_upper_cpu_s']=pre
    records['prior_acceptance_failed_runs_cpu_s']=sum(r['cpu_s'] for r in load(HERE/'validation_receipts.json')['runs'])
    records['prior_acceptance_launcher_allowance_s']=120
    records['diagnostic_allowance_s']=120
    records['acceptance_child_cpu_s']=sum(r['cpu_s'] for r in records['runs'])
    records['acceptance_launcher_cpu_snapshot_s']=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime
    records['acceptance_launcher_reserved_cpu_s']=120
    records['cumulative_with_acceptance_upper_cpu_s']=pre+records['prior_acceptance_failed_runs_cpu_s']+records['prior_acceptance_launcher_allowance_s']+records['diagnostic_allowance_s']+records['acceptance_child_cpu_s']+120
    assert records['cumulative_with_acceptance_upper_cpu_s']<65*3600
records['status']='REMOTE_VALIDATION_PASSED_PENDING_LOCAL_ARCHIVE' if checks_ok else 'REVIEW_REQUIRED'
resource.setrlimit(resource.RLIMIT_CPU,(120,120))
records['finished_at']=now();save(HERE/'validation_receipts_v2.json',records)
print(json.dumps({'status':records['status'],'runs':records['runs'],'cumulative_upper_h':records.get('cumulative_with_acceptance_upper_cpu_s',0)/3600},ensure_ascii=False),flush=True)
raise SystemExit(0 if checks_ok else 1)
