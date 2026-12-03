"""Validate and exercise preparation interfaces using public geometry only.

No reset, step, hidden world, report sampling, posterior, or policy run occurs.
All outputs go to a new directory; legacy inputs are fingerprinted, not edited.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

from forensics.evidence.experiment_contract import (
    CapabilityError, ContractError, contract_sha256, require_capability,
    validate_contract,
)
from forensics.evidence.observation_conditions import (
    describe_nominal_conditions, geometry_quality, validate_nominal_conditions,
)
from forensics.sim.motion_protocol import (
    Polyline, advance_with_budget, navigation_survival_probability, quote_route,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _value(contract, section, key):
    return contract[section][key]['value']


def _refs(node):
    result = set()
    if isinstance(node, dict):
        result.update(node.get('source_refs', []))
        for value in node.values():
            result.update(_refs(value))
    elif isinstance(node, list):
        for value in node:
            result.update(_refs(value))
    return result


def _write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def _forbidden(*args, **kwargs):
    raise AssertionError('preparation delivery must not reset or execute an environment')


def run(root, output, contract_path=None):
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise FileExistsError('refuse to overwrite prior delivery: ' + str(output))
    contract_path = Path(contract_path) if contract_path else root / 'code/forensics/configs/experiment_contract/p2_c1_preparation_v1.json'
    contract = validate_contract(json.loads(contract_path.read_text()))
    require_capability(contract, 'motion_math')
    require_capability(contract, 'nominal_observation')
    sources = _refs(contract) | {
        'code/forensics/evidence/experiment_contract.py',
        'code/forensics/evidence/observation_conditions.py',
        'code/forensics/sim/motion_protocol.py',
        'code/forensics/scripts/preparation_delivery.py',
        'code/forensics/sim/bridge_geometry.py',
        'code/forensics/sim/bridge_motion.py',
        'code/forensics/sim/bridge_tasks.py',
        'code/forensics/sim/buckling_env.py',
    }
    source_hashes = {rel: _sha(root / rel) for rel in sorted(sources)}
    protected_path = root / 'M3_交付记录/2026-10-24_实验规则与准备接口/protected_before.json'
    protected = json.loads(protected_path.read_text())
    for rel, expected in protected.items():
        if _sha(root / rel) != expected:
            raise ValueError('protected input changed: ' + rel)

    # Check invalid contracts/capabilities before constructing any geometry.
    denied = []
    for capability in ('stress_execution', 'new_world', 'online_inference',
                       'low_quality_inference', 'lighting_inference', 'completion'):
        try:
            require_capability(contract, capability)
        except CapabilityError:
            denied.append(capability)
        else:
            raise AssertionError('unsupported capability was allowed')

    from forensics.sim.bridge_reference import DrawingBridgeConfig
    from forensics.sim.bridge_geometry import build_bridge, sub, unit, dot
    from forensics.sim.bridge_agents import platforms
    from forensics.sim.bridge_motion import build_graph
    from forensics.sim.buckling_env import BucklingConfig, BucklingEnv
    from forensics.sim.h5_sequential_env import _PublicGeometryQuality

    speed = _value(contract, 'motion', 'speed_m_s')
    multiplier = _value(contract, 'motion', 'time_multiplier')
    request = _value(contract, 'motion', 'request_s')
    quotes, budgets = [], []
    for segments in (1, 2, 10):
        line = Polyline(tuple((80.0 * i / segments, 0.0, 0.0) for i in range(segments + 1)))
        quote = quote_route(line, speed_m_s=speed, time_multiplier=multiplier, request_cost_s=request)
        advance = advance_with_budget(line, budget_s=request + 10.0,
            speed_m_s=speed, time_multiplier=multiplier, request_cost_s=request)
        assert quote.total_cost_s == 80.5
        assert advance.position_m == (10.0, 0.0, 0.0)
        quotes.append({'segments': segments, **asdict(quote)})
        budgets.append({'segments': segments, **asdict(advance)})

    # Equal physical routes in the actual bridge's existing public graphs.
    bridge = DrawingBridgeConfig()
    geometry = build_bridge(bridge)
    graph_rows = []
    for spacing in (8.0, 4.0, 2.0):
        for agent in platforms(('ground', 'spatial'), 'task_conditioned'):
            graph = build_graph(geometry, agent, bridge.axes_x[2], scope='whole_bridge', max_step_m=spacing)
            y = -3.7 if agent.agent_id == 'ground' else -(bridge.width_m / 2 + 1.0)
            z = bridge.deck_elevation(y) + 0.4 if agent.agent_id == 'ground' else bridge.ground_top_m + max(.7, agent.radius_m + .1)
            ids = []
            for x in (0.0, 80.0):
                found = [n.node_id for n in graph.nodes.values() if
                    all(math.isclose(a, b, abs_tol=1e-10, rel_tol=0.0)
                        for a, b in zip(n.position, (x, y, z)))]
                assert len(found) == 1
                ids.append(found[0])
            path = graph.shortest_path(*ids)
            assert path is not None
            route = Polyline(tuple([graph.nodes[ids[0]].position] + [graph.nodes[e.end].position for e in path]))
            assert math.isclose(route.length_m, 80.0, abs_tol=1e-10)
            assert all(not geometry.blocked(graph.nodes[e.start].position, graph.nodes[e.end].position,
                       margin=agent.radius_m, navigation=True) for e in path)
            # This is only a new core movement quote on the same public path.
            # No claim that BridgeStateEnv.step has adopted the protocol.
            quote = quote_route(route, speed_m_s=agent.speed_m_s,
                                time_multiplier=agent.time_multiplier, request_cost_s=0.0)
            assert math.isclose(quote.movement_cost_s, 80.0, abs_tol=1e-10)
            graph_rows.append({'agent': agent.agent_id, 'grid_spacing_m': spacing,
                'legacy_graph_edges': len(path), 'movement_only_quote': asdict(quote),
                'core_navigation_survival': navigation_survival_probability(route.length_m, profile='core'),
                'basis': 'mathematical_core_quote_not_legacy_environment_execution'})

    conditions, counts = [], Counter()
    supported = set()
    with patch.object(BucklingEnv, 'reset', _forbidden), patch.object(BucklingEnv, 'step', _forbidden):
        env = BucklingEnv(BucklingConfig(ultrasound_enabled=False))
        assert not env._active and not hasattr(env, '_private')
        quality = _PublicGeometryQuality(env._geometry)
        for action in env._task['actions']:
            camera = tuple(action['camera_position_m'])
            for cell in env._task['patches']:
                point = env._surface.point(*cell['uv_m'])
                normal = env._surface.normal(*cell['uv_m'])
                distance = math.dist(camera, point)
                incidence = dot(unit(sub(camera, point)), normal)
                assert -1.0 - 1e-12 <= incidence <= 1.0 + 1e-12
                incidence = max(-1.0, min(1.0, incidence))
                status, q = quality.point_quality(camera, tuple(action['forward']),
                                                  env._surface, *cell['uv_m'], env._agent)
                if status == 'observed':
                    recalculated = geometry_quality(distance_m=distance, incidence_cos=incidence,
                        quality_scale=_value(contract, 'observation', 'quality_scale'),
                        platform_multiplier=_value(contract, 'observation', 'platform_quality_multiplier'),
                        decay_length_m=_value(contract, 'observation', 'distance_scale_m'))
                    assert math.isclose(q, recalculated, rel_tol=0.0, abs_tol=1e-14)
                desc = describe_nominal_conditions(action_id=action['id'], patch_id=cell['id'],
                    geometric_status=status, distance_m=distance, incidence_cos=incidence,
                    q_geometry=q, profile='synthetic_rational_q.v1')
                validate_nominal_conditions(json.loads(json.dumps(desc, allow_nan=False)))
                assert desc['counts_as_acquired_evidence'] is False
                counts[desc['h5_reference_support']['reason']] += 1
                if desc['h5_reference_support']['reference_quality_supported']:
                    supported.add(cell['id'])
                conditions.append(desc)
        assert len(env._task['actions']) == 42 and len(env._task['patches']) == 144
        assert len(conditions) == 6048 and len(supported) == 14

    for rel, expected in {**protected, **source_hashes}.items():
        assert _sha(root / rel) == expected, rel
    summary = {'status': 'PASS', 'scope': 'preparation_interfaces_only',
        'contract_sha256': contract_sha256(contract), 'protected_files_verified': len(protected),
        'denied_capabilities': denied, 'pure_subdivision_cases': len(quotes),
        'bridge_core_quotes': len(graph_rows), 'nominal_conditions': len(conditions),
        'nominal_supported_positions': len(supported), 'nominal_support_reason_counts': dict(counts),
        'world_generated': False, 'observations_acquired': False, 'posterior_computed': False,
        'new_environment_integrated': False, 'task1_scientific_contract_complete': False}
    output.mkdir(parents=True, exist_ok=False)
    _write(output / 'contract.json', contract)
    _write(output / 'source_hashes.json', source_hashes)
    _write(output / 'motion_checks.json', {'quotes': quotes, 'budget_cutoffs': budgets, 'bridge_graph_quotes': graph_rows})
    _write(output / 'nominal_conditions.json', conditions)
    _write(output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--contract', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.output, args.contract), ensure_ascii=False))


if __name__ == '__main__':
    main()
