"""Run one bounded authorized preparation job; retain failures and actual CPU."""
import argparse,json,os,resource,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
def main():
 p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path,required=True);p.add_argument('--cpu',type=int,required=True);p.add_argument('--memory-gib',type=float,default=6);p.add_argument('--label',required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
 cmd=a.command[1:] if a.command[:1]==['--'] else a.command
 if not cmd or a.receipt.exists():raise ValueError('command required and receipt must be new')
 a.receipt.parent.mkdir(parents=True,exist_ok=True);log=a.receipt.with_suffix('.log');assert not log.exists()
 def limits():
  resource.setrlimit(resource.RLIMIT_CPU,(a.cpu,a.cpu))
  n=int(a.memory_gib*1024**3);resource.setrlimit(resource.RLIMIT_AS,(n,n))
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',**{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')})
 env.pop('PYTHONPATH',None)
 started=datetime.now(timezone.utc).isoformat();t=time.monotonic();p0=time.process_time()
 with log.open('x') as f:
  child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,preexec_fn=limits,start_new_session=True)
  pid,st,ru=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(st)
 r=dict(label=a.label,status='PASS' if child.returncode==0 else 'FAIL',command=cmd,started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),exit_code=child.returncode,cpu_s=ru.ru_utime+ru.ru_stime,wrapper_cpu_s=time.process_time()-p0,wall_s=time.monotonic()-t,peak_rss_kib=ru.ru_maxrss,cpu_limit_s=a.cpu,memory_gib=a.memory_gib,log=str(log))
 with a.receipt.open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(r,ensure_ascii=False));return child.returncode if child.returncode>=0 else 1
if __name__=='__main__':raise SystemExit(main())
