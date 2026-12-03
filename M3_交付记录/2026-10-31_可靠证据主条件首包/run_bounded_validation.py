"""Local bounded preparation or execution; no network, install or automatic retry."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
PYTHON = '/home/gu/大论文/第4章/比赛/project3/.venv/bin/python'
parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=('prepare','run'), required=True)
parser.add_argument('--run-id', required=True)
args = parser.parse_args()
if not args.run_id.replace('_','').isalnum():
    raise ValueError('simple new run identifier required')
out = D/args.run_id
previous_run_cpu_s = sum(json.loads(p.read_text())['cpu_s']
                         for p in D.glob('*_run_receipt.json'))
cpu_limit = 60 if args.mode == 'prepare' else 600-math.ceil(previous_run_cpu_s)
if cpu_limit <= 0:
    raise RuntimeError('cumulative formal-validation CPU allowance exhausted')
memory_limit = (1 if args.mode == 'prepare' else 2)*1024**3
command = [PYTHON,'-B',str(D/'prepare_and_validate.py'),'--output',str(out)]
if args.mode == 'prepare':
    command.append('--prepare-only')
env = dict(os.environ, PYTHONPATH=str(ROOT/'code')+':'+str(
    ROOT/'M3_交付记录/2026-10-30_世界与智能体配置分离/test_dependency_overlay'),
    PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1',
    OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
def limits():
    resource.setrlimit(resource.RLIMIT_CPU,(cpu_limit,cpu_limit))
    resource.setrlimit(resource.RLIMIT_AS,(memory_limit,memory_limit))
start = datetime.datetime.now().astimezone().isoformat()
wall = time.monotonic()
with (D/(args.run_id+'_'+args.mode+'.log')).open('xb') as log:
    process = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
        stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits)
    _, status, usage = os.wait4(process.pid,0)
    process.returncode = os.waitstatus_to_exitcode(status)
receipt = dict(mode=args.mode,started_at=start,
    finished_at=datetime.datetime.now().astimezone().isoformat(),exit_code=process.returncode,
    command=command,cpu_s=usage.ru_utime+usage.ru_stime,wall_s=time.monotonic()-wall,
    peak_rss_kib=usage.ru_maxrss,cpu_limit_s=cpu_limit,memory_limit_bytes=memory_limit,
    previous_formal_run_cpu_s=previous_run_cpu_s,cumulative_formal_cpu_budget_s=600,
    threads=1,pythonhashseed='0',no_remote_or_model_api=True,
    runner_sha256=hashlib.sha256((D/'prepare_and_validate.py').read_bytes()).hexdigest())
with (D/(args.run_id+'_'+args.mode+'_receipt.json')).open('x') as stream:
    json.dump(receipt,stream,ensure_ascii=False,indent=2)
    stream.write('\n')
print(json.dumps(receipt,ensure_ascii=False),flush=True)
raise SystemExit(process.returncode)
