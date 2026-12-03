#!/usr/bin/env python3
"""Bounded whole-bridge development checks, never an effectiveness experiment.

Seeds and limits are fixed below before execution. The simulator retains its
normal failure channel; neither seed retries nor private-label action choices
are permitted. Every full step snapshot is streamed to disk immediately.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import gc
import gzip
import hashlib
import io
import json
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code'))

from forensics.evaluation.h5_bridge_evaluation import score_episode
from forensics.evaluation.h5_inventory_review_evaluation import score_review_episode
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy
from forensics.sim.h5_bridge_env import WholeBridgeConfig, WholeBridgeEnv
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_world import MixedWorldConfig

FIXED_SEED = 2026110701
POLICY_SEED = 2026110702
TIME_BUDGET_S = 20000.
FIXED_REQUEST_LIMIT = 34
POLICY_REQUEST_LIMIT = 48
DEFAULT_COLUMN_INVENTORY_EXTRA_LIMIT = 128
PURPOSE = 'fixed-seed development functionality preflight; no effectiveness, completeness or engineering-grade claim'
OUTPUT_LIMIT_BYTES = 4 * 1024 ** 3  # Strictly below the 5 GiB artifact envelope.
_storage_root = None
_storage_bytes = 0


def configure_storage(root):
    """One cumulative on-disk budget shared by fixed and policy episodes."""
    global _storage_root, _storage_bytes
    root = Path(root).resolve()
    if _storage_root is None:
        _storage_root = root
        _storage_bytes = sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) if root.exists() else 0
        if _storage_bytes >= OUTPUT_LIMIT_BYTES:
            raise OSError('existing functional-preflight output already reaches the 4 GiB ceiling')
    elif root != _storage_root:
        raise ValueError('one functional-preflight process must retain the same cumulative output root')


class _LimitedBinaryWriter:
    """Check compressed or plain bytes before each physical write."""
    def __init__(self, raw):
        self.raw = raw

    def write(self, data):
        global _storage_bytes
        if _storage_bytes + len(data) >= OUTPUT_LIMIT_BYTES:
            raise OSError('functional-preflight cumulative output would reach the 4 GiB ceiling')
        written = self.raw.write(data)
        _storage_bytes += written
        return written

    def flush(self):
        return self.raw.flush()

    def tell(self):
        return self.raw.tell()


@contextmanager
def output_stream(path):
    """Retain partial files on failure and never overwrite completed output."""
    path = Path(path)
    if _storage_root is None:
        configure_storage(path.parent)
    if not path.resolve().is_relative_to(_storage_root):
        raise ValueError('artifact lies outside the shared functional output root')
    if path.exists():
        raise FileExistsError('existing artifact is immutable: ' + str(path))
    partial = path.with_name(path.name + '.partial')
    with partial.open('xb') as raw:
        guarded = _LimitedBinaryWriter(raw)
        if path.suffix == '.gz':
            with gzip.GzipFile(filename='', mode='wb', fileobj=guarded, mtime=0) as binary:
                with io.TextIOWrapper(binary, encoding='utf-8') as stream:
                    yield stream
        else:
            # Text encoding goes through the same pre-write byte guard.
            class PlainText:
                def write(self, text):
                    guarded.write(text.encode('utf-8'))
                    return len(text)
            yield PlainText()
            guarded.flush()
    partial.replace(path)


def save(path, value):
    path = Path(path)
    with output_stream(path) as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def quotes_for(g, snapshot):
    node = snapshot['agent']['node_id']
    return {aid: None if node is None or (quote := g.nominal_action_costs(aid, node)) is None else quote['total']
            for aid in g.actions}


def fixed_task_action(g, task_id, snapshot):
    """Max public support-point quality, then mean quality, cost, stable ID.

    This consumes only the current public node, registered public actions and
    nominal path costs. It never reads inventory/private quality or outcomes.
    Zero-opportunity tasks remain in the registry and get an explicit failure.
    """
    node = snapshot['agent']['node_id']
    options = []
    if node is not None:
        for aid in g.tasks[task_id]['action_ids']:
            action = g.actions[aid]
            values = [row['quality'] for row in action['support']]
            quote = g.nominal_action_costs(aid, node)
            if not values or quote is None:
                continue
            if quote['total'] > snapshot['execution']['remaining_budget_s']:
                continue
            options.append((-max(values), -sum(values)/len(values), quote['total'], aid))
    if not options:
        return None, dict(task_id=task_id, status='UNAVAILABLE',
            reason='no currently reachable quality-qualified affordable public action',
            full_scope_retained=True, task_completed=False)
    best = min(options)
    return best[-1], dict(task_id=task_id, status='PUBLIC_ACTION_SELECTED', action_id=best[-1],
        maximum_public_sample_quality=-best[0], mean_public_sample_quality=-best[1], nominal_cost_s=best[2],
        selection_uses_private_state=False, task_completed=False)


class StreamingEpisode:
    """Keep standard evaluator schema without retaining all simulation history."""
    def __init__(self, directory, start):
        self.directory = Path(directory)
        self.steps = self.directory / 'steps'
        self.steps.mkdir()
        self.count = 0
        save(self.directory / 'start.json.gz', start)

    def append(self, step, decision):
        self.count += 1
        save(self.steps / f'{self.count:04d}.json.gz', step)
        save(self.steps / f'{self.count:04d}.decision.json.gz', decision)

    def finish(self, end, external_events, *, episode_id, termination):
        save(self.directory / 'end.json.gz', end)
        destination = self.directory / 'public.json.gz'
        with output_stream(destination) as stream:
            stream.write('{"schema_version":"h5.whole_bridge_development_public_episode.v1",')
            stream.write('"run_status":"PASS","episode_id":')
            json.dump(episode_id, stream)
            stream.write(',"start":')
            with gzip.open(self.directory / 'start.json.gz', 'rt', encoding='utf-8') as source:
                shutil.copyfileobj(source, stream)
            stream.write(',"actions":[')
            for index in range(1, self.count+1):
                if index > 1:
                    stream.write(',')
                with gzip.open(self.steps / f'{index:04d}.json.gz', 'rt', encoding='utf-8') as source:
                    shutil.copyfileobj(source, stream)
            stream.write('],"end":')
            json.dump(end, stream, ensure_ascii=False, allow_nan=False)
            stream.write(',"external_events":')
            json.dump(external_events, stream, ensure_ascii=False, allow_nan=False)
            stream.write(',"decisions":[')
            for index in range(1, self.count+1):
                if index > 1:
                    stream.write(',')
                with gzip.open(self.steps / f'{index:04d}.decision.json.gz', 'rt', encoding='utf-8') as source:
                    shutil.copyfileobj(source, stream)
            stream.write('],"controller_termination":')
            json.dump(termination, stream, ensure_ascii=False, allow_nan=False)
            stream.write(',"formal_effectiveness_claim":false,"full_task_complete":false,')
            stream.write('"engineering_grade":null,"engineering_grade_status":"NOT_ASSESSED"}\n')
        return destination


def _evaluate(directory, geometry):
    """Evaluation reloads one completed tape only after executor teardown."""
    public = load(directory / 'public.json.gz')
    private = load(directory / 'private.json.gz')
    domain = public['start']['task']['observation_details']['inventory_truth_scope']
    if domain != private['mixed_world']['inventory_truth_scope']:
        raise ValueError('private/public inventory truth domain differs')
    if domain['truth_domain'] != 'public_external_centres':
        raise ValueError('whole-bridge evaluator cannot mix a legacy truth domain')
    score = score_episode(public, private)
    save(directory / 'scores.json.gz', score)
    review = score_review_episode(public, load(directory / 'review_audit.json.gz'), geometry=geometry,
                                 geometry_audits=private['review_geometry_audits'])
    save(directory / 'review_scores.json.gz', review)
    return dict(evaluation_status=score['status'], review_evaluation_status=review['status'],
                total_cost_s=score['total_cost_s'], task_action_counts=score['task_action_counts'])


def _run(g, output, *, policy_mode):
    output = Path(output)
    if _storage_root is None:
        configure_storage(output.parent)
    output.mkdir(parents=True, exist_ok=False)
    seed = POLICY_SEED if policy_mode else FIXED_SEED
    cap = POLICY_REQUEST_LIMIT if policy_mode else FIXED_REQUEST_LIMIT
    episode_id = 'compiled_policy_48' if policy_mode else 'fixed_34_tasks'
    started, cpu = time.monotonic(), time.process_time()
    env = None
    try:
        config = WholeBridgeConfig(TIME_BUDGET_S, cap)
        wc = MixedWorldConfig(inventory_quality_min=.75)
        save(output / 'declared_plan.json', dict(episode_id=episode_id, fixed_seed=seed, config=asdict(config),
            world_config=asdict(wc), purpose=PURPOSE, seed_retry_allowed=False, private_sampling_for_selection=False,
            geometry_config=asdict(g.config),
            history_storage='full per-step gzip on disk; complete standard public tape streamed at finish'))
        env = WholeBridgeEnv(config=config, geometry=g, world_config=wc)
        start = env.reset(seed, episode_id=episode_id)
        writer = StreamingEpisode(output, start)
        snapshot = start['snapshot']
        order = list(start['task']['scheduler_task_order'])
        if len(order) != 34 or len(set(order)) != 34 or set(order) != set(g.tasks):
            raise ValueError('fixed and compiled controllers require all 34 distinct registered tasks')
        if not policy_mode and cap != len(order):
            raise ValueError('fixed request loop must visit the complete task order exactly once')
        selector = CompiledInventoryReviewPolicy(start['task']) if policy_mode else None
        del start
        save(output / 'initial_private.json.gz', env.private_snapshot())
        probes, counts, termination, step = [], Counter(), None, None
        for index in range(cap):
            if policy_mode:
                quotes = quotes_for(g, snapshot)
                opportunities = env.public_review_opportunities(snapshot)
                decision = selector.choose(snapshot, quotes, snapshot['review_state'], opportunities)
                del quotes, opportunities
                if decision['status'] == 'blocked':
                    raise RuntimeError('compiled policy blocked: ' + str(decision['reason']))
                if decision['status'] != 'chosen':
                    termination = decision
                    break
                request = {'action_id': decision['action_id']}
                if decision['review_target_track_id'] is not None:
                    request['review_target_track_id'] = decision['review_target_track_id']
            else:
                aid, decision = fixed_task_action(g, order[index], snapshot)
                probes.append(decision)
                if aid is None:
                    continue
                request = {'action_id': aid}
            step = env.step(request)
            writer.append(step, decision)
            counts[step['execution']['task_id']] += 1
            snapshot = step['snapshot']
            if step['end_reason'] == 'analysis_blocked':
                raise RuntimeError('executor analysis blocked: ' + str(step['execution']['technical_error_type']))
            if step['ended']:
                termination = dict(status='executor_ended', reason=step['end_reason'], full_task_complete=False)
                break
        if termination is None:
            termination = dict(status='development_request_limit', max_requests=cap, full_task_complete=False)
        end = env.finish()
        writer.finish(end, env.external_events(), episode_id=episode_id, termination=termination)
        save(output / 'private.json.gz', env.private_snapshot())
        save(output / 'facts.json.gz', env.ledger.audit())
        save(output / 'typed_audit.json.gz', env.typed_state.audit())
        save(output / 'numerical.json.gz', env.numerical_audit())
        save(output / 'review_audit.json.gz', env.candidate_review_audit())
        save(output / 'fixed_task_probes.json', probes)
        action_count = writer.count
        simulated_s = end['simulated_s']
        del env, selector, snapshot, end, step
        env = None
        gc.collect()
        evaluation = _evaluate(output, g)
        missing = sorted(set(order)-set(counts))
        status = 'PASS' if policy_mode or not missing else 'INCOMPLETE_PUBLIC_OPPORTUNITY'
        result = dict(status=status, episode_id=episode_id, purpose=PURPOSE, actions=action_count,
            fixed_seed=seed, time_budget_s=TIME_BUDGET_S, simulated_s=simulated_s,
            all_34_tasks_executed=not missing, unexecuted_task_ids=missing,
            task_action_counts=dict(counts), grade_contract=dict(enabled=False, status='NOT_ASSESSED'),
            formal_effectiveness_claim=False, cpu_s=time.process_time()-cpu, wall_s=time.monotonic()-started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, evaluation=evaluation,
            output_storage=dict(cumulative_bytes_before_result=_storage_bytes, hard_limit_bytes=OUTPUT_LIMIT_BYTES,
                                bytes_checked_before_each_physical_write=True))
        save(output / 'result.json', result)
        return result
    except Exception:
        if env is not None:
            try:
                save(output / 'private_partial.json.gz', env.private_snapshot())
            except Exception:
                pass
        failure = dict(status='FAIL', episode_id=episode_id, traceback=traceback.format_exc(),
            partial_steps_retained=True, no_seed_retry_performed=True, formal_effectiveness_claim=False)
        try:
            save(output / 'failure.json', failure)
        except OSError:
            print(json.dumps(failure, ensure_ascii=False), file=sys.stderr, flush=True)
        raise
    finally:
        g.clear_route_cache()
        gc.collect()


def run_fixed(g, output):
    return _run(g, output, policy_mode=False)


def run_policy(g, output):
    return _run(g, output, policy_mode=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('fixed', 'policy', 'both'), default='both')
    parser.add_argument('--column-inventory-extra-limit', type=int, default=DEFAULT_COLUMN_INVENTORY_EXTRA_LIMIT,
                        help='Frozen public external-point supplement per column, 0..128 (default 128).')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configure_storage(args.output)
    geometry_config = WholeBridgeGeometryConfig(column_inventory_extra_limit=args.column_inventory_extra_limit)
    save(args.output / 'preflight_plan.json', dict(fixed_seed=FIXED_SEED, policy_seed=POLICY_SEED,
        fixed_requests=FIXED_REQUEST_LIMIT, policy_requests=POLICY_REQUEST_LIMIT,
        time_budget_s=TIME_BUDGET_S, purpose=PURPOSE, mode=args.mode,
        geometry_config=asdict(geometry_config),
        output_limit_bytes=OUTPUT_LIMIT_BYTES, output_bytes_checked_before_each_write=True))
    g = WholeBridgeGeometry(geometry_config)
    results = []
    if args.mode in ('fixed', 'both'):
        results.append(run_fixed(g, args.output / 'fixed_34_tasks'))
    if args.mode in ('policy', 'both'):
        results.append(run_policy(g, args.output / 'compiled_policy_48'))
    save(args.output / 'results.json', results)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == '__main__':
    main()
