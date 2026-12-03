"""Three bounded, already-seen resource probes; never sample registered seeds."""
import argparse,json,os,resource,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
def save(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);freeze=a.freeze.resolve();root=freeze/'project'
 runner=root/'M3_交付记录/2026-11-14_区域内批处理与移动开销/scripts/episode_runner.py'
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',**{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')});env.pop('PYTHONPATH',None)
 def limits():
  resource.setrlimit(resource.RLIMIT_CPU,(900,900));resource.setrlimit(resource.RLIMIT_AS,(6*1024**3,6*1024**3))
 result=dict(status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat(),parent_pid=os.getpid(),seed=2026110702,condition='uniform',role='resource_only_seen_world',main_worlds_generated=0,entries=[]);running={}
 for i,arm in enumerate(('N-S','P-S','M-S')):
  directory=out/arm;log=open(out/(arm+'.log'),'x')
  cmd=[sys.executable,'-B',str(runner),'--output',str(directory),'--arm',arm,'--private-condition','uniform','--seed','2026110702','--episode-id',f'ep_resource_{i:02d}','--execution-role','probe','--budget','600','--max-requests','60','--source-manifest',str(freeze/'source_manifest.json')]
  proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits,start_new_session=True)
  running[proc.pid]=(arm,directory,log,time.monotonic(),proc)
 save(out/'resource_summary.json',result)
 while running:
  pid,st,ru=os.wait4(-1,0);arm,d,log,t,proc=running.pop(pid);log.close();code=os.waitstatus_to_exitcode(st);proc.returncode=code
  try:science=json.loads((d/'result.json').read_text()) if (d/'result.json').exists() else {}
  except Exception:science={}
  result['entries'].append(dict(arm=arm,status='PASS' if code==0 and science.get('status')=='PASS' else 'FAIL',exit_code=code,cpu_s=ru.ru_utime+ru.ru_stime,peak_rss_kib=ru.ru_maxrss,wall_s=time.monotonic()-t,actions=science.get('actions'),simulated_s=science.get('simulated_s'),output_bytes=science.get('output_bytes')))
  save(out/'resource_summary.json',result)
 result['status']='PASS' if all(e['status']=='PASS' for e in result['entries']) else 'FAIL'
 result['parent_cpu_s']=time.process_time();result['total_cpu_s']=sum(e['cpu_s'] for e in result['entries'])+result['parent_cpu_s'];result['finished_utc']=datetime.now(timezone.utc).isoformat();save(out/'resource_summary.json',result)
 print(json.dumps(result,ensure_ascii=False));return 0 if result['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
