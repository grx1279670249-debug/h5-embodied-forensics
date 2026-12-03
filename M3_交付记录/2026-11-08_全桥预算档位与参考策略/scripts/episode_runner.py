#!/usr/bin/env python3
"""One whole-bridge episode for a named reference scheduler and budget tier.

Reuses the frozen 2026-11-07 functional-preflight artifact helpers (streamed
per-step gzip, immutable outputs, cumulative byte guard, standard evaluator).
Records per-phase CPU so the S3 probe can size the main matrix. A seed retry
or selection on private state is never performed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import traceback

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'M3_交付记录' / '2026-11-07_全桥基础环境与范围合同' / 'scripts'))

import functional_preflight as fp  # noqa: E402
sys.path.insert(0, str(HERE.parent))
from step_delta import encode as delta_encode  # noqa: E402
from streaming_eval import lazy_public  # noqa: E402
from forensics.evaluation.h5_bridge_evaluation import score_episode  # noqa: E402
from forensics.evaluation.h5_inventory_review_evaluation import score_review_episode  # noqa: E402
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy  # noqa: E402
from forensics.policies.h5_bridge_reference_policies import (  # noqa: E402
    LegalRandom, PierBatchedRoundRobin, PublicRouteFollower)
from forensics.sim.h5_bridge_env import WholeBridgeConfig, WholeBridgeEnv  # noqa: E402
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig  # noqa: E402
from forensics.sim.h5_bridge_world import MixedWorldConfig  # noqa: E402

PKG = HERE.parents[1]
BUDGET_FILE = PKG / 'public_route_budget_v1' / 'budget_tiers.json'
ROUTE_FILE = PKG / 'public_route_budget_v1' / 'route_C-pier.json'
POLICIES = ('R0', 'R1', 'R2', 'R3')


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class DeltaEpisode:
    """Archive layer only: start/end full, each step as verified snapshot delta."""
    def __init__(self, directory, start):
        self.directory = Path(directory)
        self.steps = self.directory / 'steps'
        self.steps.mkdir()
        self.count = 0
        self.prev = start['snapshot']
        fp.save(self.directory / 'start.json.gz', start)

    def append(self, step, decision):
        self.count += 1
        fp.save(self.steps / f'{self.count:04d}.delta.json.gz', delta_encode(step, self.prev))
        fp.save(self.steps / f'{self.count:04d}.decision.json.gz', decision)
        self.prev = step['snapshot']

    def finish(self, end, external_events, *, episode_id, termination):
        fp.save(self.directory / 'end.json.gz', end)
        fp.save(self.directory / 'episode_meta.json', dict(
            schema_version='h5.whole_bridge_delta_episode.v1', episode_id=episode_id, steps=self.count,
            external_events=external_events, controller_termination=termination,
            archive='start/end full snapshots; steps/NNNN.delta.json.gz decoded by scripts/step_delta.py',
            formal_effectiveness_claim=False, full_task_complete=False,
            engineering_grade=None, engineering_grade_status='NOT_ASSESSED'))


def evaluate_streamed(output, g, episode_id, count, external_events, termination):
    public = lazy_public(output, episode_id=episode_id, count=count, external_events=external_events,
                         termination=termination)
    private = fp.load(output / 'private.json.gz')
    domain = public['start']['task']['observation_details']['inventory_truth_scope']
    if domain != private['mixed_world']['inventory_truth_scope'] or domain['truth_domain'] != 'public_external_centres':
        raise ValueError('inventory truth domain differs or is legacy')
    score = score_episode(public, private)
    fp.save(output / 'scores.json.gz', score)
    review = score_review_episode(public, fp.load(output / 'review_audit.json.gz'), geometry=g,
                                  geometry_audits=private['review_geometry_audits'])
    fp.save(output / 'review_scores.json.gz', review)
    return dict(evaluation_status=score['status'], review_evaluation_status=review['status'],
                total_cost_s=score['total_cost_s'], task_action_counts=score['task_action_counts'])


def make_policy(name, task, policy_seed):
    if name == 'R0':
        return CompiledInventoryReviewPolicy(task)
    if name == 'R1':
        return PierBatchedRoundRobin(task)
    if name == 'R2':
        route = json.loads(ROUTE_FILE.read_text())
        return PublicRouteFollower(task, route['steps'], sha_file(ROUTE_FILE))
    if name == 'R3':
        return LegalRandom(task, policy_seed)
    raise ValueError(name)


def run(g, output, *, policy, tier, seed, policy_seed, purpose, archive='delta', override=None):
    tiers = json.loads(BUDGET_FILE.read_text())['tiers']
    budget, cap = tiers[tier]['time_budget_s'], tiers[tier]['max_actions']
    if override is not None:  # verification fixtures only; recorded in declared_plan
        budget, cap = override
    output = Path(output)
    # Storage guard is per episode: root is this episode's own fresh directory.
    # (v1 used the shared parent, so the cumulative 4 GiB check counted all
    # sibling episodes and blocked runs 58/59 before world generation.)
    output.mkdir(parents=True, exist_ok=False)
    fp.configure_storage(output)
    episode_id = f'{policy}_{tier}_{seed}'
    started, cpu0 = time.monotonic(), time.process_time()
    phase = Counter()
    env = None
    try:
        config = WholeBridgeConfig(budget, cap)
        wc = MixedWorldConfig(inventory_quality_min=.75)
        fp.save(output / 'declared_plan.json', dict(
            episode_id=episode_id, policy=policy, tier=tier, seed=seed, policy_seed=policy_seed,
            config=asdict(config), world_config=asdict(wc), geometry_config=asdict(g.config), purpose=purpose,
            budget_file_sha256=sha_file(BUDGET_FILE), archive=archive, verification_override=override, route_file_sha256=sha_file(ROUTE_FILE),
            seed_retry_allowed=False, private_sampling_for_selection=False,
            formal_effectiveness_claim=False, engineering_grade_status='NOT_ASSESSED'))
        env = WholeBridgeEnv(config=config, geometry=g, world_config=wc)
        t = time.process_time()
        start = env.reset(seed, episode_id=episode_id)
        phase['reset'] += time.process_time() - t
        writer = DeltaEpisode(output, start) if archive == 'delta' else fp.StreamingEpisode(output, start)
        snapshot = start['snapshot']
        selector = make_policy(policy, start['task'], policy_seed)
        del start
        fp.save(output / 'initial_private.json.gz', env.private_snapshot())
        counts, termination, step = Counter(), None, None
        for _ in range(cap):
            t = time.process_time()
            quotes = fp.quotes_for(g, snapshot)
            phase['quotes'] += time.process_time() - t
            t = time.process_time()
            opportunities = env.public_review_opportunities(snapshot) if policy in ('R0', 'R1') else []
            decision = selector.choose(snapshot, quotes, snapshot['review_state'], opportunities)
            phase['choose'] += time.process_time() - t
            del quotes, opportunities
            if decision['status'] == 'blocked':
                raise RuntimeError('policy blocked: ' + str(decision.get('reason')))
            if decision['status'] != 'chosen':
                termination = decision
                break
            request = {'action_id': decision['action_id']}
            if decision.get('review_target_track_id') is not None:
                request['review_target_track_id'] = decision['review_target_track_id']
            t = time.process_time()
            step = env.step(request)
            phase['step'] += time.process_time() - t
            t = time.process_time()
            writer.append(step, decision)
            phase['write'] += time.process_time() - t
            counts[step['execution']['task_id']] += 1
            snapshot = step['snapshot']
            if step['end_reason'] == 'analysis_blocked':
                raise RuntimeError('executor analysis blocked: ' + str(step['execution']['technical_error_type']))
            if step['ended']:
                termination = dict(status='executor_ended', reason=step['end_reason'], full_task_complete=False)
                break
        if termination is None:
            termination = dict(status='request_protection_limit', max_requests=cap, full_task_complete=False)
        t = time.process_time()
        end = env.finish()
        external_events = env.external_events()
        writer.finish(end, external_events, episode_id=episode_id, termination=termination)
        fp.save(output / 'private.json.gz', env.private_snapshot())
        fp.save(output / 'facts.json.gz', env.ledger.audit())
        fp.save(output / 'typed_audit.json.gz', env.typed_state.audit())
        fp.save(output / 'numerical.json.gz', env.numerical_audit())
        fp.save(output / 'review_audit.json.gz', env.candidate_review_audit())
        phase['finish_archive'] += time.process_time() - t
        actions, simulated_s = writer.count, end['simulated_s']
        del env, selector, snapshot, end, step
        env = None
        gc.collect()
        t = time.process_time()
        evaluation = (evaluate_streamed(output, g, episode_id, actions, external_events, termination)
                      if archive == 'delta' else fp._evaluate(output, g))
        phase['evaluate'] += time.process_time() - t
        size = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        result = dict(status='PASS', episode_id=episode_id, policy=policy, tier=tier, seed=seed, purpose=purpose,
                      actions=actions, time_budget_s=budget, max_actions=cap, simulated_s=simulated_s,
                      termination=termination, task_action_counts=dict(counts),
                      cpu_s=time.process_time() - cpu0, cpu_by_phase_s=dict(phase),
                      wall_s=time.monotonic() - started,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      output_bytes=size, evaluation=evaluation, formal_effectiveness_claim=False,
                      grade_contract=dict(enabled=False, status='NOT_ASSESSED'))
        fp.save(output / 'result.json', result)
        return result
    except Exception:
        if env is not None:
            try:
                fp.save(output / 'private_partial.json.gz', env.private_snapshot())
            except Exception:
                pass
        failure = dict(status='FAIL', episode_id=episode_id, traceback=traceback.format_exc(),
                       cpu_s=time.process_time() - cpu0, cpu_by_phase_s=dict(phase),
                       partial_steps_retained=True, no_seed_retry_performed=True)
        try:
            fp.save(output / 'failure.json', failure)
        except OSError:
            print(json.dumps(failure, ensure_ascii=False), file=sys.stderr, flush=True)
        raise
    finally:
        g.clear_route_cache()
        gc.collect()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--policy', choices=POLICIES, required=True)
    p.add_argument('--tier', choices=('scarce', 'tight', 'reference', 'review_room'), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--policy-seed', type=int, default=0)
    p.add_argument('--purpose', required=True)
    a = p.parse_args()
    t = time.process_time()
    g = WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))
    geometry_cpu = time.process_time() - t
    r = run(g, a.output, policy=a.policy, tier=a.tier, seed=a.seed, policy_seed=a.policy_seed, purpose=a.purpose)
    r['geometry_build_cpu_s'] = geometry_cpu
    print(json.dumps({k: r[k] for k in ('status', 'actions', 'simulated_s', 'cpu_s', 'cpu_by_phase_s',
                                        'peak_rss_kib', 'output_bytes', 'termination')} | {'geometry_cpu_s': geometry_cpu},
                     ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
