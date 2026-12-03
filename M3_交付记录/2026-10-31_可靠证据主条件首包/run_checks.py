"""Bounded local checks; no remote work, downloads or performance experiments."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = Path(__file__).resolve().parent
PYTHON = Path('/home/gu/大论文/第4章/比赛/project3/.venv/bin/python')
SUITES = {
    'combined': ['test_h5_reliable_core_world.py', 'test_h5_reliable_core_env.py',
                 'test_h5_model_a_world.py', 'test_h5_model_a_env.py',
                 'test_h5_separated_env.py', 'test_h5_feedback_trial.py'],
}


def save(path, data):
    with path.open('x') as stream:
        stream.write(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', choices=SUITES, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if not args.run_id.replace('_', '').isalnum():
        raise ValueError('simple new run ID required')
    out = DELIVERY / args.run_id
    tests = [ROOT / 'code/forensics/tests' / name for name in SUITES[args.suite]]
    if args.worker:
        sys.modules['readline'] = None
        import numpy, scipy, mpmath, pytest
        save(out / 'environment.json', {
            'python': sys.version, 'executable': sys.executable,
            'versions': {m.__name__: m.__version__ for m in (numpy, scipy, mpmath, pytest)},
            'dependency_overlay': str(ROOT / 'M3_交付记录/2026-10-30_世界与智能体配置分离/test_dependency_overlay'),
            'overlay_kind': 'symlinks to existing pure-Python packages; no install',
            'readline_disabled': True, 'plugin_autoload_disabled': True,
            'threads': 1, 'cpu_hard_limit_s': 300, 'memory_limit_bytes': 4 * 1024**3,
        })
        raise SystemExit(pytest.main([*[str(p) for p in tests], '-q',
                                     '-p', 'no:cacheprovider',
                                     '--junitxml=' + str(out / 'junit.xml')]))
    out.mkdir(exist_ok=False)
    started, wall_start = now(), time.monotonic()
    command = [str(PYTHON), '-B', str(Path(__file__).resolve()), '--worker',
               '--suite', args.suite, '--run-id', args.run_id]
    env = dict(os.environ, PYTHONPATH=str(ROOT/'code') + ':' + str(ROOT/'M3_交付记录/2026-10-30_世界与智能体配置分离/test_dependency_overlay'),
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1')
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
        resource.setrlimit(resource.RLIMIT_AS, (4*1024**3, 4*1024**3))
    with (out/'pytest.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, preexec_fn=limits)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
    result = dict(suite=args.suite, started_at=started, finished_at=now(),
                  command=command, tests=[str(p.relative_to(ROOT)) for p in tests],
                  exit_code=child.returncode, cpu_s=usage.ru_utime + usage.ru_stime,
                  peak_rss_kib=usage.ru_maxrss, wall_s=time.monotonic()-wall_start,
                  parent_cpu_snapshot_s=time.process_time(),
                  cpu_hard_limit_s=300, no_remote_or_network=True,
                  test_sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in tests},
                  junit_sha256=sha(out/'junit.xml') if (out/'junit.xml').is_file() else None)
    save(out/'receipt.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    raise SystemExit(child.returncode)


if __name__ == '__main__':
    main()
