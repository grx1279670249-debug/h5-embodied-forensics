"""Bounded local archive analysis after the parent's full recovery verification."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    if not args.run_id.replace('_','').isalnum():
        raise ValueError('simple new run identifier required')
    verification=HERE/'压缩及逻辑SHA核对.json'
    proof=json.loads(verification.read_text())
    if not (proof.get('status')=='PASS' and proof.get('files')==1400):
        raise ValueError('full 1400-file double SHA verification has not passed')
    out=HERE/args.run_id
    logpath=HERE/(args.run_id+'.log')
    receiptpath=HERE/(args.run_id+'.receipt.json')
    if any(p.exists() for p in (out,logpath,receiptpath)):
        raise ValueError('preserve existing output/log/receipt; do not retry in place')
    script=HERE/'analyze_full_funnel.py'
    command=[sys.executable,'-B',str(script),'--output',str(out)]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(600,600))
        resource.setrlimit(resource.RLIMIT_AS,(1536*1024**2,1536*1024**2))
    start=datetime.datetime.now(datetime.timezone.utc).isoformat()
    clock=time.monotonic()
    with logpath.open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                               stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits)
        _,status,usage=os.wait4(child.pid,0)
        child.returncode=os.waitstatus_to_exitcode(status)
    receipt=dict(started_utc=start,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        exit_code=child.returncode,cpu_s=usage.ru_utime+usage.ru_stime,
        wall_s=time.monotonic()-clock,peak_rss_kib=usage.ru_maxrss,
        python=sys.version,executable=sys.executable,command=command,
        cpu_hard_limit_s=600,address_space_limit_bytes=1536*1024**2,threads=1,pythonhashseed='0',
        analysis_source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        verification_sha256=hashlib.sha256(verification.read_bytes()).hexdigest(),
        scope='local existing archive analysis only; no inference, simulation or network')
    receiptpath.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False),flush=True)
    raise SystemExit(child.returncode)


if __name__=='__main__':
    main()
