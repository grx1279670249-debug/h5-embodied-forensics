#!/usr/bin/env python3
"""Remote main-batch launcher: 60 registered episodes, <=16 concurrent workers.

Each worker is one single-threaded process (episode_runner.py) with RLIMIT_CPU
and RLIMIT_AS. Child CPU is collected with wait4 and appended to a locked
ledger; failures are retained and never retried. Before every launch the
launcher reserves the worker CPU limit against the 55 CPU-hour cap, so the cap
cannot be exceeded even if every running worker hits its limit. Progress is
not polled by the operator; status.json is rewritten only on worker exit.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
PLAN = json.loads((PKG / 'experiment_plan.json').read_text())
CAP_S = PLAN['cpu_limit_h'] * 3600.
WORKER_CPU_S = PLAN['per_worker_cpu_limit_s']
WORKER_AS = PLAN['per_worker_memory_limit_gib'] * 1024 ** 3
CONC = PLAN['concurrency']
PARENT_RESERVE_S = 120.
THREADS = {k: '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def main():
    out = Path(sys.argv[1]).resolve()
    python = sys.argv[2]
    # Optional technical rerun: argv[3] = prior ledger, argv[4] = comma-separated run indices.
    prior = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
    only = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None
    out.mkdir(parents=False, exist_ok=False)
    (out / 'episodes').mkdir()
    ledger_path = out / 'ledger.json'
    lock = open(out / 'ledger.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = (PARENT_RESERVE_S + PLAN.get('prep_cpu_charged_s', 0.)) if prior is None else (prior['charged_cpu_s'] + PARENT_RESERVE_S)
    ledger = dict(schema='h5.bridge_budget_matrix_ledger.v1', cap_cpu_s=CAP_S, worker_cpu_limit_s=WORKER_CPU_S,
                  parent_reserve_s=PARENT_RESERVE_S, started_utc=now(), entries=[], prep_cpu_charged_s=PLAN.get('prep_cpu_charged_s', 0.),
                  charged_cpu_s=base, carried_from_prior_ledger_s=None if prior is None else prior['charged_cpu_s'],
                  technical_rerun_indices=only, launcher_pid=os.getpid(), host=os.uname().nodename)
    save(ledger_path, ledger)
    queue = [(i, r) for i, r in enumerate(PLAN['runs']) if only is None or i in only]
    running = {}

    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (WORKER_CPU_S, WORKER_CPU_S + 5))
        resource.setrlimit(resource.RLIMIT_AS, (WORKER_AS, WORKER_AS))
        os.setsid()

    def status():
        save(out / 'status.json', dict(updated_utc=now(), queued=len(queue), running=len(running),
             finished=len(ledger['entries']), charged_cpu_s=ledger['charged_cpu_s'], cap_cpu_s=CAP_S,
             failures=[e['episode'] for e in ledger['entries'] if e['status'] != 'PASS']))

    while queue or running:
        while queue and len(running) < CONC:
            reserved = ledger['charged_cpu_s'] + (len(running) + 1) * WORKER_CPU_S
            if reserved > CAP_S:
                break
            i, r = queue.pop(0)
            name = f"{i:02d}_{r['policy']}_{r['tier']}_{r['seed']}"
            log = open(out / 'episodes' / (name + '.log'), 'w')
            env = dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', **THREADS)
            env.pop('PYTHONPATH', None)
            proc = subprocess.Popen([python, str(HERE.parent / 'episode_runner.py'), '--output',
                                     str(out / 'episodes' / name), '--policy', r['policy'], '--tier', r['tier'],
                                     '--seed', str(r['seed']), '--policy-seed', str(r['policy_seed']),
                                     '--purpose', 'whole-bridge budget/reference-scheduler development matrix; not an H5 effectiveness test'],
                                    stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=limits)
            running[proc.pid] = dict(name=name, start=now(), t0=time.monotonic(), log=log)
        if not running:
            break
        pid, st, ru = os.wait4(-1, 0)
        info = running.pop(pid)
        info['log'].close()
        cpu = ru.ru_utime + ru.ru_stime
        code = os.waitstatus_to_exitcode(st)
        ok = code == 0 and (out / 'episodes' / info['name'] / 'result.json').exists()
        ledger['entries'].append(dict(episode=info['name'], pid=pid, exit_code=code, status='PASS' if ok else 'FAIL',
                                      cpu_s=cpu, peak_rss_kib=ru.ru_maxrss, started_utc=info['start'],
                                      finished_utc=now(), wall_s=time.monotonic() - info['t0']))
        ledger['charged_cpu_s'] += cpu
        save(ledger_path, ledger)
        status()
    ledger['finished_utc'] = now()
    ledger['unlaunched_due_to_cap'] = [f"{i:02d}" for i, _ in queue]
    p = resource.getrusage(resource.RUSAGE_SELF)
    ledger['launcher_own_cpu_s'] = p.ru_utime + p.ru_stime
    save(ledger_path, ledger)
    status()


if __name__ == '__main__':
    main()
