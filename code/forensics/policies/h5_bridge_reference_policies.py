"""Whole-bridge pure reference schedulers R1/R2/R3 (2026-11-08 budget study).

None of these reads structural priors, private truth or future observations.
They are measuring sticks for later prior-driven scheduling, not methods.

R1 ``PierBatchedRoundRobin``: identical within-task rule to R0 (frozen
    compiled reference, including inventory search/review alternation), but the
    public rotation is restricted to the tasks of the current *zone*. A zone is
    a station (A0, P1, P2, P3, A4: its bearings, severe and inventory columns)
    or the rail span between two adjacent stations. The scheduler advances to
    the next zone only when the current zone has no positive-gain action; it
    never returns. Rails are task-level indivisible in the registry, so a rail
    span zone restricts the rail inventory task to actions whose public camera
    x lies within that span; this is a scheduling unit only and changes no
    registry, scope or evaluation denominator.
R2 ``PublicRouteFollower``: open-loop replay of a frozen public construction
    (route_C-pier.json). Each listed action is requested once in order; a
    failed capture is not retried; actions no longer affordable are skipped.
R3 ``LegalRandom``: uniform choice over currently legal affordable actions
    (pose cap, severe report cap, bearing reference qualification), from a
    dedicated policy RNG stream that is independent of the world seed stream.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy

VERSION = 'h5.bridge_reference_policies.v1'
STATIONS = ('A0', 'P1', 'P2', 'P3', 'A4')
STATION_X = (0., 20., 40., 60., 80.)
RAIL_IDS = ('RAIL_L', 'RAIL_R')
TIME_TOLERANCE = 1e-9


class PolicyError(RuntimeError):
    pass


def _need(ok, message):
    if not ok:
        raise PolicyError(message)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def zone_plan(task):
    """Public zone sequence: station k, then rail span k (k=0..3), then A4."""
    registry = task['registry']
    zones = []
    for k, st in enumerate(STATIONS):
        members = sorted(tid for tid, e in registry.items()
                         if e['component_id'] not in RAIL_IDS and e['component_id'].startswith(st + '_'))
        _need(members, 'station without registered tasks: ' + st)
        zones.append(dict(zone_id='station:' + st, task_ids=members, rail_x_range=None))
        if k < len(STATIONS) - 1:
            rails = sorted(tid for tid, e in registry.items() if e['component_id'] in RAIL_IDS)
            zones.append(dict(zone_id=f'rail_span:{k}', task_ids=rails,
                              rail_x_range=[STATION_X[k], STATION_X[k + 1]]))
    covered = {t for z in zones for t in z['task_ids']}
    _need(covered == set(registry), 'zone plan must cover every registered task')
    return zones


class PierBatchedRoundRobin:
    """R1. Wraps the frozen R0 rule; only masks actions outside the zone."""
    policy_id = 'bridge_pier_batched_round_robin_v1'

    def __init__(self, task):
        self._task = task
        self._inner = CompiledInventoryReviewPolicy(task)
        self._zones = zone_plan(task)
        self._zone_index = 0
        self._actions = task['actions']
        self._rail_ids = {tid for tid, e in task['registry'].items() if e['component_id'] in RAIL_IDS}
        self._exit_log = []

    def _in_zone(self, aid, zone):
        a = self._actions[aid]
        if a['task_id'] not in zone['task_ids']:
            return False
        if zone['rail_x_range'] is not None and a['task_id'] in self._rail_ids:
            lo, hi = zone['rail_x_range']
            x = a['platform_position_m'][0]
            last = zone['zone_id'] == f'rail_span:{len(STATIONS) - 2}'
            first = zone['zone_id'] == 'rail_span:0'
            return (x >= lo or first) and (x < hi or last)
        return True

    def choose(self, snapshot, quotes, review_state, review_opportunities):
        while True:
            zone = self._zones[self._zone_index]
            masked = {aid: (q if self._in_zone(aid, zone) else None) for aid, q in quotes.items()}
            ops = [o for o in review_opportunities if self._in_zone(o['opportunity']['action_id'], zone)]
            decision = self._inner.choose(snapshot, masked, review_state, ops)
            if decision['status'] == 'chosen':
                decision = dict(decision, scheduler_policy_id=self.policy_id, zone_id=zone['zone_id'],
                                zone_index=self._zone_index, zone_exits=list(self._exit_log),
                                masked_actions_are_out_of_zone_not_unreachable=True)
                return decision
            if decision['status'] == 'blocked' or decision['reason'] in (
                    'request_cap_reached', 'global_budget_exhausted', 'execution_not_ready'):
                return dict(decision, scheduler_policy_id=self.policy_id, zone_id=zone['zone_id'])
            self._exit_log.append(dict(zone_id=zone['zone_id'], reason=decision['reason'],
                                       requests_used=snapshot['execution']['requests_used']))
            if self._zone_index == len(self._zones) - 1:
                return dict(decision, scheduler_policy_id=self.policy_id, zone_id=zone['zone_id'],
                            termination_reason='all_zones_exhausted', zone_exits=list(self._exit_log))
            self._zone_index += 1


class PublicRouteFollower:
    """R2. Open-loop replay of a frozen public route; no feedback, no retry."""
    policy_id = 'bridge_public_route_follower_v1'

    def __init__(self, task, route_steps, route_sha256):
        _need(all(s['action_id'] in task['actions'] for s in route_steps), 'route action outside catalog')
        self._steps = [s['action_id'] for s in route_steps]
        self._route_sha256 = route_sha256
        self._i = 0
        self._skipped = []

    def choose(self, snapshot, quotes, review_state=None, review_opportunities=None):
        ex = snapshot['execution']
        base = dict(schema_version=VERSION, policy_id=self.policy_id, route_sha256=self._route_sha256,
                    review_target_track_id=None, uses_feedback=False, structural_prior_used=False,
                    formal_effectiveness_claim=False, full_task_complete=False)
        if ex['requests_used'] >= ex['max_requests']:
            return dict(base, status='terminated', reason='request_cap_reached', action_id=None)
        if not (snapshot['current'] and snapshot['execution_ready'] and snapshot['agent']['node_id'] is not None):
            return dict(base, status='blocked', reason='execution_not_ready', action_id=None)
        left = ex['remaining_budget_s']
        while self._i < len(self._steps):
            aid = self._steps[self._i]
            self._i += 1
            q = quotes.get(aid)
            if q is not None and q <= left + TIME_TOLERANCE:
                return dict(base, status='chosen', action_id=aid, route_index=self._i - 1,
                            nominal_cost_s=q, skipped_unaffordable_or_unreachable=len(self._skipped))
            self._skipped.append(dict(route_index=self._i - 1, action_id=aid,
                                      reason='no_public_path' if q is None else 'exceeds_remaining_budget'))
        return dict(base, status='terminated', reason='route_exhausted', action_id=None,
                    skipped=list(self._skipped))


class LegalRandom:
    """R3. Uniform over legal affordable actions; independent policy RNG."""
    policy_id = 'bridge_legal_random_v1'

    def __init__(self, task, policy_seed):
        _need(type(policy_seed) is int, 'explicit integer policy seed required')
        self._rng = random.Random(f'{VERSION}|policy|{policy_seed}')
        self._actions = task['actions']
        self._registry = task['registry']
        self._ids = sorted(self._actions)

    def _legal(self, aid, snapshot, quotes, left):
        a = self._actions[aid]
        q = quotes.get(aid)
        if q is None or q > left + TIME_TOLERANCE:
            return False
        if not a['qualified_patch_ids']:
            return False
        if snapshot['execution']['task_pose_attempts'].get(a['task_id'] + '|' + a['pose_group_id'], 0) >= 3:
            return False
        if a['task_kind'] == 'bearing' and not a['reference_visibility']['measurement_qualified']:
            return False
        if a['task_kind'] == 'severe':
            counts = snapshot['components'][a['component_id']]['report_counts']
            if any(counts[p] >= 32 for p in a['qualified_patch_ids']):
                return False
        return True

    def choose(self, snapshot, quotes, review_state=None, review_opportunities=None):
        ex = snapshot['execution']
        base = dict(schema_version=VERSION, policy_id=self.policy_id, review_target_track_id=None,
                    uses_feedback=False, structural_prior_used=False, formal_effectiveness_claim=False,
                    full_task_complete=False)
        if ex['requests_used'] >= ex['max_requests']:
            return dict(base, status='terminated', reason='request_cap_reached', action_id=None)
        if not (snapshot['current'] and snapshot['execution_ready'] and snapshot['agent']['node_id'] is not None):
            return dict(base, status='blocked', reason='execution_not_ready', action_id=None)
        legal = [aid for aid in self._ids if self._legal(aid, snapshot, quotes, ex['remaining_budget_s'])]
        if not legal:
            return dict(base, status='terminated', reason='no_legal_affordable_action', action_id=None)
        aid = legal[self._rng.randrange(len(legal))]
        return dict(base, status='chosen', action_id=aid, legal_count=len(legal), nominal_cost_s=quotes[aid])
