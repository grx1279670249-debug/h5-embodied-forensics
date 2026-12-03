"""Isolated, bounded independent numerical checks for the approved A batch."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import traceback

from .h5_model_a_design import digest, json_bytes
from .h5_offline_delivery import _compare


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def reference_routes(payload, output, analytic=False):
    """Independent numerical implementation; only pure quadrature caches persist."""
    from forensics.inference.h5_model_a_reference import infer_reference, infer_analytic
    started, cpu = time.perf_counter(), time.process_time()
    routes = {}
    try:
        for name, kwargs in [('precision60', {'precision': 60}),
                             ('precision80', {'precision': 80}),
                             ('subdivided80', {'precision': 80, 'subdivided': True})]:
            t, c = time.perf_counter(), time.process_time()
            value = infer_reference(copy.deepcopy(payload), **kwargs)
            routes[name] = dict(result=value, wall_s=time.perf_counter()-t,
                                cpu_s=time.process_time()-c)
            # Retain completed routes if a later route fails or times out.
            write_json(output, {'routes': routes, 'complete': False,
                                'cpu_s': time.process_time()-cpu,
                                'wall_s': time.perf_counter()-started})
        if analytic:
            t, c = time.perf_counter(), time.process_time()
            value = infer_analytic(copy.deepcopy(payload), precision=80)
            routes['analytic80'] = dict(result=value, wall_s=time.perf_counter()-t,
                                       cpu_s=time.process_time()-c)
        write_json(output, {'routes': routes, 'complete': True,
                            'cpu_s': time.process_time()-cpu,
                            'wall_s': time.perf_counter()-started})
    except BaseException as exc:
        write_json(output, {'routes': routes, 'complete': False,
                            'error': repr(exc), 'traceback': traceback.format_exc(),
                            'cpu_s': time.process_time()-cpu,
                            'wall_s': time.perf_counter()-started})
        raise


class ReferenceDeadline(BaseException):
    """Do not let a calculator's ordinary exception handler hide a timeout."""


def _deadline(signum, frame):
    raise ReferenceDeadline('independent numerical input exceeded its wall-clock allowance')


def worker(source, output, analytic=False):
    """Standalone utility with the same reference computation and hard caps."""
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    reference_routes(json.loads(Path(source).read_text()), output, analytic)


class NumericalChecks:
    """Full-public-input cache; no outcome-driven skipping or precision changes."""
    def __init__(self, output, *, cpu_budget_s=8*3600, input_timeout_s=300,
                 reference_cache_from=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output/'inflight.json').exists():
            raise RuntimeError('interrupted numerical call requires CPU reconciliation before resume')
        current_soft, current_hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = 4*1024**3
        if current_hard != resource.RLIM_INFINITY:
            cap = min(cap, current_hard)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        self.cpu_budget_s = cpu_budget_s
        self.input_timeout_s = input_timeout_s
        if not 0 < cpu_budget_s <= 8*3600 or not 0 < input_timeout_s <= 300:
            raise ValueError('resource limits cannot exceed the approved protocol')
        code = Path(__file__).resolve().parents[1]
        sources = sorted([*code.glob('inference/h5_model_a*.py'),
                          *code.glob('scripts/h5_model_a*.py')])
        import numpy, scipy, mpmath
        self.implementation = digest({'files':{str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in sources},
                                      'python':sys.version, 'numpy':numpy.__version__,
                                      'scipy':scipy.__version__, 'mpmath':mpmath.__version__})
        index = self.output/'index.json'
        saved = json.loads(index.read_text()) if index.exists() else {}
        if saved and saved.get('implementation_signature') != self.implementation:
            raise ValueError('cannot resume numeric cache after source/dependency change')
        if saved and saved.get('cpu_budget_s') != cpu_budget_s:
            raise ValueError('resumed CPU allocation must match its saved ledger')
        self._previous_cpu_s = saved.get('used_cpu_s', 0.0)
        self._started_cpu_s = self._cpu_total()
        self.rows = saved.get('rows', [])
        self.historical_references = None
        if reference_cache_from is not None:
            from .h5_model_a_reference_cache import HistoricalReferences
            self.historical_references = HistoricalReferences(reference_cache_from)

    @staticmethod
    def _cpu_total():
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        return time.process_time() + children.ru_utime + children.ru_stime

    @property
    def used_cpu_s(self):
        return self._previous_cpu_s + self._cpu_total() - self._started_cpu_s

    def _record(self, row):
        for index, old in enumerate(self.rows):
            if (old['name'], old.get('computation_id')) == (row['name'], row.get('computation_id')):
                self.rows[index] = row
                self._save()
                return
        self.rows.append(row)
        self._save()

    def check(self, name, payload, *, analytic=False, legacy=None):
        from forensics.inference.h5_model_a import infer
        identity = digest({'payload': payload, 'analytic': analytic, 'legacy': legacy,
                           'implementation_signature':self.implementation})
        dest = self.output / identity
        dest.mkdir(exist_ok=True)
        write_json(dest/'input.json', payload)
        row = dict(name=name, input_sha256=digest(payload), computation_id=identity,
                   status='not_started', analytic=analytic)
        if self.used_cpu_s >= self.cpu_budget_s:
            row['status'] = 'resource_limit'
            self._record(row)
            return row
        if (dest/'check.json').exists():
            prior = json.loads((dest/'check.json').read_text())
            row.update(prior, name=name, cache_hit=True)
            self._record(row)
            return row
        cpu = time.process_time()
        wall = time.perf_counter()
        write_json(self.output/'inflight.json', {'name':name,'computation_id':identity,
                   'used_cpu_s_before':self.used_cpu_s,'parent_pid':os.getpid(),
                   'note':'Hard interruption blocks resume until remaining CPU is reconciled.'})
        main = infer(copy.deepcopy(payload))
        refined = infer(copy.deepcopy(payload), refined=True)
        cpu_spent = time.process_time()-cpu
        write_json(dest/'float.json', {'main': main, 'refined': refined,
                                      'cpu_s': cpu_spent, 'wall_s': time.perf_counter()-wall})
        # Each route still uses an independently parsed payload and calculator.
        # Keeping the module resident reuses only precision-specific mathematical
        # nodes/powers, never a different input's likelihood or posterior.
        problem = None
        reference_cpu = time.process_time()
        reused = (self.historical_references.load(payload, analytic=analytic)
                  if self.historical_references is not None else None)
        if reused is not None:
            reference, provenance = reused
            write_json(dest/'reference.json', reference)
            write_json(dest/'reference_reuse.json', provenance)
        else:
            old_handler = signal.signal(signal.SIGALRM, _deadline)
            signal.setitimer(signal.ITIMER_REAL, min(self.input_timeout_s,
                             max(.01, self.cpu_budget_s-self.used_cpu_s)))
            try:
                reference_routes(copy.deepcopy(payload), dest/'reference.json', analytic)
            except ReferenceDeadline as exc:
                problem = 'input_resource_limit'
                (dest/'reference_error.txt').write_text(str(exc))
            except Exception as exc:
                problem = 'reference_execution_failed'
                (dest/'reference_error.txt').write_text(traceback.format_exc())
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_handler)
        cpu_spent += time.process_time()-reference_cpu
        reference = json.loads((dest/'reference.json').read_text()) if (dest/'reference.json').exists() else {}
        routes = reference.get('routes', {})
        checks = {}
        pids = {p['id'] for p in payload['scope']['patches']}
        checks['main_refined'] = _compare(main, refined, '1e-9', pids)
        for label, left, right, threshold in [
            ('main_80', main, routes.get('precision80', {}).get('result'), '1e-8'),
            ('refined_80', refined, routes.get('precision80', {}).get('result'), '1e-8'),
            ('60_80', routes.get('precision60', {}).get('result'), routes.get('precision80', {}).get('result'), '1e-30'),
            ('80_subdivided', routes.get('precision80', {}).get('result'), routes.get('subdivided80', {}).get('result'), '1e-30'),
        ]:
            checks[label] = _compare(left, right, threshold, pids)
        if analytic:
            checks['analytic_80'] = _compare(routes.get('analytic80', {}).get('result'),
                                              routes.get('precision80', {}).get('result'), '1e-30', pids)
        if legacy is not None:
            from forensics.inference.h5_offline import infer as old_infer
            from forensics.inference.h5_reference import infer_reference as old_reference
            old = {'main': old_infer(copy.deepcopy(legacy)),
                   'refined': old_infer(copy.deepcopy(legacy), refined=True),
                   'precision60': old_reference(copy.deepcopy(legacy), precision=60),
                   'precision80': old_reference(copy.deepcopy(legacy), precision=80)}
            write_json(dest/'legacy.json', old)
            checks['legacy_main'] = _compare(main, old['main'], '1e-9', pids)
            checks['legacy_refined'] = _compare(refined, old['refined'], '1e-9', pids)
            for precision in ('precision60', 'precision80'):
                checks['legacy_'+precision] = _compare(routes.get(precision, {}).get('result'), old[precision], '1e-30', pids)
        if self.used_cpu_s > self.cpu_budget_s:
            problem = 'total_resource_limit'
        passed = not problem and reference.get('complete') and all(x['passed'] for x in checks.values())
        row.update(status='PASS' if passed else problem or 'FAIL', checks=checks,
                   cpu_s=cpu_spent, cache_hit=False, reference_reused=reused is not None,
                   reference_complete=reference.get('complete', False))
        write_json(dest/'check.json', row)
        self._record(row)
        (self.output/'inflight.json').unlink()
        return row

    def _save(self):
        write_json(self.output/'index.json', {'rows': self.rows,
                   'implementation_signature':self.implementation,
                   'used_cpu_s': self.used_cpu_s, 'cpu_budget_s': self.cpu_budget_s,
                   'input_timeout_s': self.input_timeout_s,
                   'passed': all(x['status'] == 'PASS' for x in self.rows),
                   'status_counts': {s: sum(x['status'] == s for x in self.rows)
                                     for s in sorted({x['status'] for x in self.rows})}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', nargs=2)
    parser.add_argument('--analytic', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker, analytic=args.analytic)
