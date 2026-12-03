"""Single-worker resource accounting for the approved reliable-core study.

The parent waits once with wait4, never polls experimental progress. A copied
ledger carries all previous CPU charges, including failed runs, across hosts.
This launcher does not submit or resume a job by itself. Use nohup externally
when the approved main invocation should survive its SSH connection.

The worker must not spawn scientific subprocesses and must enforce the total
artifact-size limit before each write. RLIMIT_FSIZE limits each individual file;
it is not a substitute for the worker's cumulative 5 GiB output accounting.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time


SCHEMA = 'h5.p2_omission_resource_ledger.v1'
TOTAL_CPU_S = 10800
GROUP_LIMITS = {'preparation': 1200, 'main': 8640, 'review': 960}
PHASE_GROUP = {'prepare': 'preparation', 'test': 'preparation',
               'smoke': 'preparation', 'main': 'main', 'review': 'review'}
PARENT_RESERVE_CPU_S = 30
MAX_OUTPUT_BYTES = 5 * 1024**3
MIN_FREE_BYTES = 10 * 1024**3
THREAD_ENV = {'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0',
              'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
              'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
              'VECLIB_MAXIMUM_THREADS': '1', 'BLIS_NUM_THREADS': '1',
              'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    """Atomic metadata update; scientific artifacts are managed by the worker."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False) + '\n'
    with temporary.open('x', encoding='utf-8') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def new_ledger():
    return {'schema_version': SCHEMA, 'created_at_utc': now(),
            'total_cpu_budget_s': TOTAL_CPU_S,
            'phase_group_cpu_budgets_s': dict(GROUP_LIMITS),
            'parent_reserve_per_invocation_s': PARENT_RESERVE_CPU_S,
            'entries': [], 'charged_cpu_s': 0.,
            'charged_by_group_s': {k: 0. for k in GROUP_LIMITS}}


def validate_ledger(ledger):
    if (ledger.get('schema_version') != SCHEMA
            or ledger.get('total_cpu_budget_s') != TOTAL_CPU_S
            or ledger.get('phase_group_cpu_budgets_s') != GROUP_LIMITS
            or ledger.get('parent_reserve_per_invocation_s') != PARENT_RESERVE_CPU_S):
        raise ValueError('ledger budget/schema differs from the approved study')
    entries = ledger.get('entries')
    if not isinstance(entries, list):
        raise ValueError('ledger entries must be a list')
    totals = {key: 0. for key in GROUP_LIMITS}
    for entry in entries:
        if entry.get('status') in ('RUNNING', 'STARTING'):
            raise RuntimeError('unresolved inflight entry; retain it and reconcile before any new run')
        if entry.get('status') not in ('PASS', 'FAIL'):
            raise ValueError('unknown resource entry status')
        group = entry.get('phase_group')
        charge = entry.get('charged_cpu_s')
        if (group not in GROUP_LIMITS or type(charge) not in (int, float)
                or not math.isfinite(charge) or charge < PARENT_RESERVE_CPU_S):
            raise ValueError('invalid completed resource entry')
        totals[group] += charge
    total = sum(totals.values())
    declared = [ledger.get('charged_cpu_s')]
    declared.extend(ledger.get('charged_by_group_s', {}).get(g) for g in totals)
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in declared):
        raise ValueError('nonfinite or invalid resource totals')
    if (abs(total-ledger.get('charged_cpu_s', float('inf'))) > 1e-6
            or any(abs(value-ledger.get('charged_by_group_s', {}).get(group, float('inf'))) > 1e-6
                   for group, value in totals.items())):
        raise ValueError('ledger totals disagree with immutable historical charges')
    if total > TOTAL_CPU_S + 1e-6 or any(totals[g] > GROUP_LIMITS[g]+1e-6 for g in totals):
        raise RuntimeError('existing charged budget is exhausted or exceeded')
    return totals, total


def add_charge(ledger, entry):
    charge = entry['charged_cpu_s']
    ledger['charged_cpu_s'] += charge
    ledger['charged_by_group_s'][entry['phase_group']] += charge
    ledger['updated_at_utc'] = now()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=tuple(PHASE_GROUP), required=True)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='new directory containing wrapper log and receipts')
    parser.add_argument('--ledger', type=Path, required=True,
                        help='shared budget ledger; copy this file to retain charges across hosts')
    parser.add_argument('--cpu-limit-s', type=int, required=True,
                        help='requested worker limit, further reduced by the remaining shared budget')
    parser.add_argument('--memory-limit-mib', type=int, default=1024)
    parser.add_argument('--cwd', type=Path, default=Path.cwd())
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('a worker command is required after --')
    if SCHEMA == 'h5.p2_omission_resource_ledger.v1' and args.phase == 'main':
        parser.error('main allocation is split across four run_shard_bounded ledgers; control ledger cannot spend it')
    if args.cpu_limit_s <= 0 or not 1 <= args.memory_limit_mib <= 4096:
        parser.error('positive CPU seconds and 1..4096 MiB address-space limit required')
    output = args.output_dir.resolve()
    ledger_path = args.ledger.resolve()
    cwd = args.cwd.resolve()
    if not cwd.is_dir():
        parser.error('--cwd does not exist')
    if output.exists():
        parser.error('--output-dir must be new; failed runs are never overwritten')
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_name(ledger_path.name+'.lock')
    parent_start = resource.getrusage(resource.RUSAGE_SELF)
    # Keep the inherited hard limit until after fork, otherwise an unprivileged
    # child could not set its larger approved worker limit. The parent's soft
    # 30-second limit already has the default terminating SIGXCPU disposition.
    inherited_cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    if inherited_cpu_hard != resource.RLIM_INFINITY and inherited_cpu_hard < PARENT_RESERVE_CPU_S:
        raise RuntimeError('inherited CPU hard limit is below the parent allowance')
    resource.setrlimit(resource.RLIMIT_CPU, (PARENT_RESERVE_CPU_S, inherited_cpu_hard))
    # Keep enough hard-limit headroom for the approved worker until fork.
    # The parent itself retains a 1 GiB soft limit and is locked after fork.
    inherited_memory_hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    requested_memory_hard = max(1024**3, args.memory_limit_mib*1024**2)
    if inherited_memory_hard != resource.RLIM_INFINITY and inherited_memory_hard < requested_memory_hard:
        raise RuntimeError('inherited address-space limit is below the approved worker envelope')
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, requested_memory_hard))

    # Retained for the complete worker lifetime, so another launcher fails fast.
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another invocation owns this ledger; no duplicate worker started') from exc
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else new_ledger()
        group_totals, total = validate_ledger(ledger)
        group = PHASE_GROUP[args.phase]
        available = min(TOTAL_CPU_S-total, GROUP_LIMITS[group]-group_totals[group])
        reserve_path = ledger_path.parent/'orchestration_reserve.json'
        if SCHEMA == 'h5.p2_omission_resource_ledger.v1' and group == 'preparation' and reserve_path.exists():
            reserve = json.loads(reserve_path.read_text())
            if reserve.get('charged_cpu_s') != 30 or reserve.get('supervisor_hard_cpu_s') != 20:
                raise ValueError('orchestration reservation changed')
            available -= reserve['charged_cpu_s']
        # Leave one additional second unallocated for kernel CPU-limit delivery
        # granularity; actual worker usage is always charged from wait4.
        worker_limit = min(args.cpu_limit_s, math.floor(available-PARENT_RESERVE_CPU_S)-1)
        if inherited_cpu_hard != resource.RLIM_INFINITY:
            worker_limit = min(worker_limit, inherited_cpu_hard)
        if worker_limit < 1:
            raise RuntimeError('insufficient remaining budget including parent reserve; no worker started')
        output.parent.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(output.parent).free
        if free_bytes < MIN_FREE_BYTES:
            raise RuntimeError('less than 10 GiB free on output filesystem; no worker started')
        output.mkdir()
        started_at = now()
        start_wall = time.monotonic()
        entry = {'entry_id': len(ledger['entries']), 'phase': args.phase,
                 'phase_group': group, 'status': 'STARTING',
                 'started_at_utc': started_at, 'parent_pid': os.getpid(),
                 'worker_pid': None, 'host': os.uname().nodename,
                 'command': command, 'cwd': str(cwd), 'output_dir': str(output),
                 'requested_worker_cpu_limit_s': args.cpu_limit_s,
                 'effective_worker_cpu_limit_s': worker_limit,
                 'parent_reserved_cpu_s': PARENT_RESERVE_CPU_S,
                 'memory_address_space_limit_bytes': args.memory_limit_mib*1024**2,
                 'single_file_limit_bytes': MAX_OUTPUT_BYTES,
                 'worker_total_output_limit_bytes': MAX_OUTPUT_BYTES,
                 'worker_minimum_free_disk_bytes': MIN_FREE_BYTES,
                 'output_filesystem_free_at_start_bytes': free_bytes,
                 'previous_charged_cpu_s': total,
                 'previous_group_charged_cpu_s': group_totals[group],
                 'total_cpu_budget_s': TOTAL_CPU_S,
                 'phase_group_cpu_budget_s': GROUP_LIMITS[group],
                 'environment_overrides': dict(THREAD_ENV),
                 'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'worker_must_not_spawn_scientific_subprocesses': True,
                 'progress_polling': False}
        ledger['entries'].append(entry)
        save(ledger_path, ledger)
        save(output/'launch.json', entry)
        env = dict(os.environ, **THREAD_ENV)
        env.update(FORENSICS_MAX_OUTPUT_BYTES=str(MAX_OUTPUT_BYTES),
                   FORENSICS_MIN_FREE_BYTES=str(MIN_FREE_BYTES),
                   FORENSICS_WORKER_CPU_LIMIT_S=str(worker_limit))
        memory_bytes = args.memory_limit_mib*1024**2

        def worker_limits():
            resource.setrlimit(resource.RLIMIT_CPU, (worker_limit, worker_limit))
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
            resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        process = None
        usage = None
        error = None
        interrupted = {'signal': None}

        def forward_signal(signum, frame):
            interrupted['signal'] = signum
            if process is not None and process.returncode is None:
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

        signal.signal(signal.SIGTERM, forward_signal)
        signal.signal(signal.SIGINT, forward_signal)
        try:
            with (output/'worker.log').open('xb') as log:
                if interrupted['signal'] is not None:
                    raise InterruptedError('interrupted before worker launch')
                process = subprocess.Popen(command, cwd=cwd, env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    preexec_fn=worker_limits, start_new_session=True)
                # The child has now installed its own limit. Lock the parent
                # hard limit as well; its conservative 30-second charge is final.
                resource.setrlimit(resource.RLIMIT_CPU,
                                   (PARENT_RESERVE_CPU_S, PARENT_RESERVE_CPU_S))
                resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
                if interrupted['signal'] is not None:
                    forward_signal(interrupted['signal'], None)
                entry.update(status='RUNNING', worker_pid=process.pid)
                save(ledger_path, ledger)
                save(output/'launch.json', entry)
                print(json.dumps({'status': 'RUNNING', 'phase': args.phase,
                                  'worker_pid': process.pid, 'output_dir': str(output)},
                                 ensure_ascii=False), flush=True)
                # One blocking wait, with no experiment-state or progress query.
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
        except BaseException as exc:
            error = type(exc).__name__ + ': ' + str(exc)
            if process is not None and process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                # Reap the launched worker before releasing the ledger lock.
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)

        parent_usage = resource.getrusage(resource.RUSAGE_SELF)
        worker_cpu = 0. if usage is None else usage.ru_utime+usage.ru_stime
        code = 1 if process is None else process.returncode
        if error is not None and code == 0:
            code = 1
        entry.update(status='PASS' if code == 0 else 'FAIL',
            finished_at_utc=now(), exit_code=code, error=error,
            forwarded_signal=interrupted['signal'], worker_cpu_s=worker_cpu,
            worker_peak_rss_kib=None if usage is None else usage.ru_maxrss,
            parent_cpu_at_receipt_s=parent_usage.ru_utime+parent_usage.ru_stime,
            parent_address_space_limits=list(resource.getrlimit(resource.RLIMIT_AS)),
            parent_cpu_since_setup_s=(parent_usage.ru_utime+parent_usage.ru_stime
                                     - parent_start.ru_utime-parent_start.ru_stime),
            charged_cpu_s=worker_cpu+PARENT_RESERVE_CPU_S,
            charged_cpu_semantics='actual worker CPU plus fixed conservative 30-second parent reserve',
            wall_s=time.monotonic()-start_wall)
        add_charge(ledger, entry)
        save(ledger_path, ledger)
        save(output/'receipt.json', entry)
        print(json.dumps({'status': entry['status'], 'exit_code': code,
                          'worker_cpu_s': worker_cpu,
                          'charged_cpu_s': entry['charged_cpu_s'],
                          'cumulative_charged_cpu_s': ledger['charged_cpu_s'],
                          'receipt': str(output/'receipt.json')}, ensure_ascii=False), flush=True)
        return code if code >= 0 else 128-code


if __name__ == '__main__':
    raise SystemExit(main())
