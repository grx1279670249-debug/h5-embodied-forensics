"""R1/R2/R3 whole-bridge reference schedulers: public-only, legal, reproducible."""
import pytest

from forensics.policies.h5_bridge_reference_policies import (
    LegalRandom, PierBatchedRoundRobin, PublicRouteFollower, zone_plan)
from forensics.sim.h5_bridge_env import WholeBridgeConfig, WholeBridgeEnv
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_world import MixedWorldConfig

SEEN_SEED = 2026110702  # already-seen functional seed; never a statistical sample


@pytest.fixture(scope='module')
def geometry():
    return WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))


def _env(g, budget=18994., cap=8):
    env = WholeBridgeEnv(config=WholeBridgeConfig(budget, cap), geometry=g,
                         world_config=MixedWorldConfig(inventory_quality_min=.75))
    return env, env.reset(SEEN_SEED, episode_id='ref_policy_test')


def _quotes(g, snap):
    node = snap['agent']['node_id']
    return {aid: None if (c := g.nominal_action_costs(aid, node)) is None else c['total'] for aid in g.actions}


def _drive(g, env, start, policy, n):
    snap, out = start['snapshot'], []
    for _ in range(n):
        d = policy.choose(snap, _quotes(g, snap), snap['review_state'], env.public_review_opportunities(snap))
        if d['status'] != 'chosen':
            out.append(d)
            break
        req = {'action_id': d['action_id']}
        if d.get('review_target_track_id') is not None:
            req['review_target_track_id'] = d['review_target_track_id']
        step = env.step(req)
        out.append(d)
        snap = step['snapshot']
        if step['ended']:
            break
    return out, snap


def test_zone_plan_covers_all_tasks_in_station_order(geometry):
    env, start = _env(geometry)
    zones = zone_plan(start['task'])
    assert [z['zone_id'] for z in zones] == ['station:A0', 'rail_span:0', 'station:P1', 'rail_span:1', 'station:P2',
                                             'rail_span:2', 'station:P3', 'rail_span:3', 'station:A4']
    stations = [t for z in zones if z['rail_x_range'] is None for t in z['task_ids']]
    assert len(stations) == len(set(stations)) == 32


def test_r1_stays_in_first_zone_and_reads_no_private_state(geometry):
    env, start = _env(geometry)
    decisions, _ = _drive(geometry, env, start, PierBatchedRoundRobin(start['task']), 4)
    chosen = [d for d in decisions if d['status'] == 'chosen']
    assert len(chosen) == 4 and all(d['zone_id'] == 'station:A0' for d in chosen)
    assert sorted(d['task_id'] for d in chosen) == [f'bearing:A0_B_G{i}' for i in range(1, 5)]
    assert all(d['formal_effectiveness_claim'] is False for d in chosen)


def test_r1_advances_zone_when_exhausted(geometry):
    env, start = _env(geometry, cap=8)
    decisions, _ = _drive(geometry, env, start, PierBatchedRoundRobin(start['task']), 8)
    chosen = [d for d in decisions if d['status'] == 'chosen']
    zones = [d['zone_id'] for d in chosen]
    # A0 has only four bearings; once none has positive reference gain the scheduler moves on, never back.
    assert zones[0] == 'station:A0' and 'rail_span:0' in zones
    order = [z['zone_id'] for z in zone_plan(start['task'])]
    assert [order.index(z) for z in zones] == sorted(order.index(z) for z in zones)
    rail = [d for d in chosen if d['zone_id'] == 'rail_span:0']
    assert all(d['task_id'] in ('inventory:RAIL_L', 'inventory:RAIL_R') for d in rail)
    assert all(geometry.actions[d['action_id']]['platform_position_m'][0] < 20. for d in rail)


def test_r2_follows_route_and_skips_unaffordable(geometry):
    env, start = _env(geometry, budget=40., cap=8)
    route = [dict(action_id=a) for a in sorted(geometry.tasks['bearing:A0_B_G1']['action_ids'])[:3]]
    route.append(dict(action_id=sorted(geometry.tasks['severe:P3_C2']['action_ids'])[0]))
    policy = PublicRouteFollower(start['task'], route, 'test')
    decisions, _ = _drive(geometry, env, start, policy, 8)
    chosen = [d['action_id'] for d in decisions if d['status'] == 'chosen']
    assert chosen == [r['action_id'] for r in route[:len(chosen)]]
    assert route[-1]['action_id'] not in chosen  # far column action exceeds the 40 s budget
    assert decisions[-1]['status'] == 'terminated'


def test_r3_is_reproducible_and_independent_of_world_stream(geometry):
    runs = []
    for _ in range(2):
        env, start = _env(geometry, cap=5)
        decisions, _ = _drive(geometry, env, start, LegalRandom(start['task'], 7), 5)
        runs.append([d['action_id'] for d in decisions if d['status'] == 'chosen'])
    assert runs[0] == runs[1] and len(runs[0]) == 5
    env, start = _env(geometry, cap=5)
    other, _ = _drive(geometry, env, start, LegalRandom(start['task'], 8), 5)
    assert [d['action_id'] for d in other if d['status'] == 'chosen'] != runs[0]
