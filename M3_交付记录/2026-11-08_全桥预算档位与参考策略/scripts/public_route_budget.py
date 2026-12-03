#!/usr/bin/env python3
"""S1: public-only whole-bridge coverage constructions and budget tiers.

Never draws a world, observation or posterior. Inputs are the frozen public
whole-bridge geometry (public_preflight_v2, catalog semantic SHA fixed below),
its action phase costs and the nominal motion graph. Constructions assume
nominal success and are upper-bound references, not optimal routes.

Approved design (2026-11-08, user "按你的建议来"):
  Q1(b) tokens are counted within one task only; tasks are concatenated in a
        fixed order, never ranked by cross-task token counts.
  Q2    R = min(C-global, C-pier); both reported.
  Q3    tiers scarce/tight/reference/review_room = 0.5/0.75/1.0/1.5 R.
  Q5    rails are cut into span segments and covered between adjacent piers.
The P2 mixed-count rule is computed as a continuity diagnostic only and is not
eligible to define R.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code'))

from forensics.sim.h5_bridge_geometry import (  # noqa: E402
    WholeBridgeGeometry, WholeBridgeGeometryConfig, COLUMN_IDS, BEARING_IDS, RAIL_IDS)

FROZEN_CATALOG_SHA256 = 'fea2ac792d4a50a33287c6e7b99d8617037b2ce5d89cd746c667e5e131c2c429'
STATIONS = ('A0', 'P1', 'P2', 'P3', 'A4')
STATION_X = (0., 20., 40., 60., 80.)
TIERS = (('scarce', .5), ('tight', .75), ('reference', 1.), ('review_room', 1.5))
MIN_ATTEMPT_S = 2.8          # request + preparation + acquisition on failure, no motion (P2 contract)
POSE_LIMIT = 3               # per (task, pose group), as in the execution contract
ENV_TIME_LIMIT_S = 100000.   # WholeBridgeConfig hard bound
ENV_ACTION_LIMIT = 10000
LEGACY_POLICY_TIME_LIMIT_S = 20000.  # h5_mixed_policy validation bound


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def save(path, value):
    data = canonical(value)
    with Path(path).open('xb') as stream:
        stream.write(data)
    return dict(path=Path(path).name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def station_of_x(x):
    return STATIONS[min(range(len(STATION_X)), key=lambda i: (abs(STATION_X[i] - x), i))]


def rail_segment(g, patch_id):
    """Span index 0..3 from the public plane frame; endpoints clipped."""
    patch = g.patches[patch_id]
    surface = g.surfaces[patch['surface_id']]
    origin, axis_u = surface['frame']['origin'], surface['frame']['axes'][0]
    x = origin[0] + axis_u[0] * patch['uv_m'][0]
    return min(3, max(0, int(x // 20.)))


def build_tokens(g):
    """Per-action fresh-token sets, strictly within the action's own task."""
    tokens, task_tokens = {}, defaultdict(set)
    for aid, action in g.actions.items():
        task = g.tasks[action['task_id']]
        if action['task_kind'] == 'bearing':
            support = ({task['task_id'] + '|' + p for p in task['required_properties']}
                       if action['reference_visibility']['measurement_qualified'] else set())
        else:
            support = {task['task_id'] + '|' + pid for pid in action['qualified_patch_ids']}
        tokens[aid] = frozenset(support)
        task_tokens[action['task_id']] |= support
    return tokens, {k: frozenset(v) for k, v in task_tokens.items()}


class Construction:
    def __init__(self, g, tokens, name):
        self.g, self.tokens, self.name = g, tokens, name
        self.node, self.cost, self.move = g.start, 0., 0.
        self.covered, self.steps = set(), []
        self.poses, self.counts = Counter(), Counter()
        self.rate = g.agent.time_multiplier / g.agent.speed_m_s
        self.task_actions = defaultdict(list)
        for aid, a in g.actions.items():
            self.task_actions[a['task_id']].append(aid)

    def _choices(self, action_ids, unit_tokens):
        distances, _ = self.g._tree(self.node)
        out = []
        for aid in action_ids:
            a = self.g.actions[aid]
            fresh = (self.tokens[aid] & unit_tokens) - self.covered
            if not fresh or self.poses[a['task_id'] + '|' + a['pose_group_id']] >= POSE_LIMIT:
                continue
            if a['node_id'] not in distances:
                continue
            quote = math.fsum(a['phase_costs'].values()) + distances[a['node_id']] * self.rate
            out.append((-len(fresh) / quote, aid, quote, fresh))
        return out

    def _take(self, aid, quote, unit_label):
        g, a = self.g, self.g.actions[aid]
        route = g.route(self.node, aid)
        if not g.route_is_publicly_clear(route):
            raise RuntimeError('public route not clear: ' + aid)
        actual = g.nominal_action_costs(aid, self.node)
        if abs(actual['total'] - quote) > 1e-9:
            raise RuntimeError('quote mismatch for ' + aid)
        fresh_all = self.tokens[aid] - self.covered
        prev_station = self.steps[-1]['station'] if self.steps else None
        station = station_of_x(a['platform_position_m'][0])
        self.cost += actual['total']
        self.move += actual['movement']
        self.covered |= fresh_all
        self.poses[a['task_id'] + '|' + a['pose_group_id']] += 1
        self.counts[a['task_id']] += 1
        self.steps.append(dict(action_id=aid, task_id=a['task_id'], unit=unit_label, from_node=self.node,
                               to_node=a['node_id'], station=station, station_change=prev_station not in (None, station),
                               new_token_count=len(fresh_all), movement_s=actual['movement'],
                               distance_m=actual['distance_m'], total_s=actual['total'], cumulative_s=self.cost))
        self.node = a['node_id']
        self.g.clear_route_cache()

    def cover_unit(self, action_ids, unit_tokens, unit_label):
        while True:
            choices = self._choices(action_ids, unit_tokens)
            if not choices:
                break
            _, aid, quote, _ = min(choices, key=lambda c: (c[0], c[1]))
            self._take(aid, quote, unit_label)
        missing = (unit_tokens - self.covered)
        if missing:
            raise RuntimeError(f'{self.name}: unit {unit_label} left {len(missing)} supported tokens uncovered')

    def summary(self, all_tokens):
        switches = sum(1 for a, b in zip(self.steps, self.steps[1:]) if a['task_id'] != b['task_id'])
        station_changes = sum(1 for s in self.steps if s['station_change'])
        kind_cost = Counter()
        for s in self.steps:
            kind_cost[s['task_id'].split(':')[0]] += s['total_s']
        return dict(construction=self.name, actions=len(self.steps), nominal_cost_s=self.cost,
                    movement_s=self.move, movement_share=self.move / self.cost if self.cost else None,
                    fixed_phase_s=self.cost - self.move, task_switches=switches,
                    station_changes=station_changes, cost_by_task_kind_s=dict(kind_cost),
                    task_action_counts=dict(sorted(self.counts.items())),
                    supported_tokens=len(all_tokens), covered_tokens=len(self.covered & all_tokens),
                    nominal_success_assumed=True, is_global_optimum=False)


def units_for_station(g, task_tokens, station_index):
    """Bearings, then severe, then inventory at a station; rail span after it."""
    station = STATIONS[station_index]
    units = []
    for bid in BEARING_IDS:
        if bid.startswith(station + '_'):
            units.append(('bearing:' + bid, task_tokens['bearing:' + bid], 'bearing:' + bid))
    cols = [c for c in COLUMN_IDS if c.startswith(station + '_')]
    for kind in ('severe', 'inventory'):
        for c in cols:
            units.append((f'{kind}:{c}', task_tokens[f'{kind}:{c}'], f'{kind}:{c}'))
    return units


def rail_units(g, task_tokens, span):
    units = []
    for rid in RAIL_IDS:
        tid = 'inventory:' + rid
        seg = frozenset(t for t in task_tokens[tid] if rail_segment(g, t.split('|', 1)[1]) == span)
        units.append((tid, seg, f'{tid}#span{span}'))
    return units


def run_pier(g, tokens, task_tokens):
    c = Construction(g, tokens, 'C-pier')
    for i in range(len(STATIONS)):
        for tid, unit, label in units_for_station(g, task_tokens, i):
            c.cover_unit(c.task_actions[tid], unit, label)
        if i < 4:
            for tid, unit, label in rail_units(g, task_tokens, i):
                c.cover_unit(c.task_actions[tid], unit, label)
    return c


def run_kind(g, tokens, task_tokens):
    c = Construction(g, tokens, 'C-kind')
    order = (['bearing:' + b for b in BEARING_IDS] + ['severe:' + x for x in COLUMN_IDS]
             + ['inventory:' + x for x in COLUMN_IDS] + ['inventory:' + r for r in RAIL_IDS])
    for tid in order:
        c.cover_unit(c.task_actions[tid], task_tokens[tid], tid)
    return c


def run_global(g, tokens, task_tokens):
    """Nearest-next-task chaining; tokens are never compared across tasks."""
    c = Construction(g, tokens, 'C-global')
    remaining = set(task_tokens)
    while remaining:
        best = None
        for tid in sorted(remaining):
            ch = c._choices(c.task_actions[tid], task_tokens[tid])
            if not ch:
                continue
            q = min(x[2] for x in ch)
            if best is None or (q, tid) < best:
                best = (q, tid)
        if best is None:
            raise RuntimeError('C-global: remaining tasks have no admissible action')
        tid = best[1]
        c.cover_unit(c.task_actions[tid], task_tokens[tid], tid)
        remaining.discard(tid)
    return c


def run_p2_mixed(g, tokens, all_tokens):
    """Diagnostic only: the P2 cross-task token/quote rule; not eligible for R."""
    c = Construction(g, tokens, 'D-p2-mixed')
    ids = sorted(g.actions)
    while True:
        ch = c._choices(ids, all_tokens)
        if not ch:
            break
        _, aid, quote, _ = min(ch, key=lambda x: (x[0], x[1]))
        c._take(aid, quote, 'mixed')
    if all_tokens - c.covered:
        raise RuntimeError('D-p2-mixed left supported tokens')
    return c


def lower_bound(g, tokens, task_tokens):
    rate = g.agent.time_multiplier / g.agent.speed_m_s
    distances, _ = g._tree(g.start)
    per_task, fixed, far = {}, 0., 0.
    for tid, tt in sorted(task_tokens.items()):
        ids = [a for a in g.actions if g.actions[a]['task_id'] == tid and tokens[a]]
        best_tokens = max(len(tokens[a]) for a in ids)
        n = math.ceil(len(tt) / best_tokens)
        phase = min(math.fsum(g.actions[a]['phase_costs'].values()) for a in ids)
        reach = min(distances[g.actions[a]['node_id']] for a in ids)
        per_task[tid] = dict(tokens=len(tt), max_tokens_per_action=best_tokens, min_actions=n,
                             min_phase_s=phase, min_start_distance_m=reach)
        fixed += n * phase
        far = max(far, reach)
    return dict(min_actions=sum(v['min_actions'] for v in per_task.values()), fixed_phase_lower_s=fixed,
                farthest_required_task_distance_m=far, movement_lower_s=far * rate,
                total_lower_s=fixed + far * rate, per_task=per_task,
                note='ceil(tokens/max tokens per action) per task plus one-way reach of the farthest task; '
                     'a valid but loose lower bound, not a route')


def curve(c, task_tokens, points=40):
    kinds = defaultdict(set)
    for tid, tt in task_tokens.items():
        kinds['rail' if tid.split(':')[1] in RAIL_IDS else tid.split(':')[0]] |= tt
    totals = {k: len(v) for k, v in kinds.items()}
    covered, rows, marks = set(), [], [c.cost * i / points for i in range(1, points + 1)]
    mi = 0
    for s in c.steps:
        covered |= c.tokens[s['action_id']]
        while mi < len(marks) and s['cumulative_s'] >= marks[mi] - 1e-9:
            rows.append(dict(cost_s=s['cumulative_s'], **{k: len(covered & v) / totals[k] for k, v in kinds.items()}))
            mi += 1
    return dict(token_totals=totals, rows=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('output directory must be new')
    args.output.mkdir(parents=True)
    t0, w0 = time.process_time(), time.time()
    g = WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))
    catalog_sha = g.public_catalog()['catalog_sha256']
    if catalog_sha != FROZEN_CATALOG_SHA256:
        raise RuntimeError('catalog differs from frozen public_preflight_v2: ' + catalog_sha)
    t_geom = time.process_time() - t0
    tokens, task_tokens = build_tokens(g)
    all_tokens = frozenset().union(*task_tokens.values())
    runs, timing = {}, {}
    for name, fn in (('C-pier', lambda: run_pier(g, tokens, task_tokens)),
                     ('C-global', lambda: run_global(g, tokens, task_tokens)),
                     ('C-kind', lambda: run_kind(g, tokens, task_tokens)),
                     ('D-p2-mixed', lambda: run_p2_mixed(g, tokens, all_tokens))):
        s = time.process_time()
        runs[name] = fn()
        timing[name] = time.process_time() - s
        print(name, round(runs[name].cost, 3), len(runs[name].steps), round(timing[name], 1), flush=True)
    lb = lower_bound(g, tokens, task_tokens)
    summaries = {k: v.summary(all_tokens) for k, v in runs.items()}
    eligible = {k: summaries[k]['nominal_cost_s'] for k in ('C-global', 'C-pier')}
    r_name = min(eligible, key=lambda k: (eligible[k], k))
    R = eligible[r_name]
    tiers = {}
    for name, f in TIERS:
        b = math.ceil(R * f)
        cap = math.ceil(b / MIN_ATTEMPT_S) + 1
        tiers[name] = dict(factor=f, time_budget_s=float(b), max_actions=cap,
                           within_env_limits=b <= ENV_TIME_LIMIT_S and cap <= ENV_ACTION_LIMIT,
                           exceeds_legacy_mixed_policy_20000_s_check=b > LEGACY_POLICY_TIME_LIMIT_S)
    budget = dict(schema_version='h5.whole_bridge_budget_tiers.v1', reference_cost_s=R, reference_construction=r_name,
                  eligible_constructions=eligible, tiers=tiers,
                  basis='ceil(factor x min(C-global, C-pier)); request cap ceil(B/2.8)+1 is runaway protection only',
                  budget_is_not_field_duration_or_guaranteed_completion=True, frozen_before_any_new_world=True,
                  lower_bound_s=lb['total_lower_s'], catalog_semantic_sha256=catalog_sha)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    summary = dict(status='PASS', schema_version='h5.whole_bridge_public_route_budget.v1',
                   worlds_drawn=0, observations_generated=0, posteriors_computed=0,
                   catalog_semantic_sha256=catalog_sha, tokens_by_task={k: len(v) for k, v in sorted(task_tokens.items())},
                   supported_tokens=len(all_tokens), constructions=summaries, lower_bound=lb, budget=budget,
                   d_p2_mixed_is_diagnostic_only=True,
                   cpu_s=dict(geometry=t_geom, constructions=timing, total=time.process_time() - t0),
                   wall_s=time.time() - w0, peak_rss_kib=ru.ru_maxrss, python=sys.version.split()[0])
    files = [save(args.output / 'budget_tiers.json', budget), save(args.output / 'lower_bound.json', lb)]
    for k, v in runs.items():
        files.append(save(args.output / f'route_{k}.json', dict(summary=summaries[k], steps=v.steps,
                                                               coverage_curve=curve(v, task_tokens))))
    summary['files'] = files
    save(args.output / 'summary.json', summary)
    print(json.dumps(dict(R=R, by=r_name, tiers={k: v['time_budget_s'] for k, v in tiers.items()},
                          lb=lb['total_lower_s'], cpu=summary['cpu_s']['total']), ensure_ascii=False))


if __name__ == '__main__':
    main()
