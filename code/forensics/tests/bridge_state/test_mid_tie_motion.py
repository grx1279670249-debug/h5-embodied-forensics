"""Mid-height upper tie changes local partitions without widening the task."""
import copy
import math
from dataclasses import replace
from pathlib import Path

import pytest

from forensics.sim.bridge_reference import DrawingBridgeConfig,build_drawing_bridge,MIDPOINT_TIE_REVISION
from forensics.sim.bridge_motion import build_graph
from forensics.sim.bridge_agents import platforms
from forensics.sim.bridge_observation import ObservationConfig
from forensics.sim.bridge_state_env import BridgeStateEnv
from forensics.sim.bridge_tasks import build_task
from forensics.scripts.bridge_state import load_config


@pytest.fixture(scope='module')
def env():
    config=load_config(Path(__file__).parents[2]/'configs/bridge_state/whole_bridge.json')
    return BridgeStateEnv(replace(config,platform_profile='ideal',observation=ObservationConfig(ideal=True)))


def test_midpoint_tie_partitions_priorities_and_area(env):
    task=env._task;cfg=env.config.bridge
    assert cfg.geometry_revision==MIDPOINT_TIE_REVISION
    assert cfg.tie_beam_levels_m[1]==pytest.approx(4.3)
    assert task['id']=='bridge_whole_four_box_v4'
    assert len(task['regions'])==158
    assert (task['max_actions'],task['time_budget_s'])==(512,2400.)
    for surface in task['surfaces']:
        regions=[r for r in task['regions'] if r['surface_id']==surface['id']]
        assert all(r['required'] for r in regions)
        assert sum(r['area_m2'] for r in regions)==pytest.approx(surface['width_m']*surface['height_m'])
        if surface['kind']=='cylinder':
            assert len(regions)==16
            assert sorted({v for r in regions for v in r['bounds_uv_m'][2:]})==pytest.approx([0.,1.,2.9,4.1,7.])
            assert sum(r['area_m2'] for r in regions)==pytest.approx(2*math.pi*.6*7.)
            priority={z['kind']:z for z in task['priority_zones'] if z['surface_id']==surface['id']}
            assert priority['upper_tie_connection']['bounds_z_m']==pytest.approx([3.45,5.15])
            assert priority['top']['bounds_z_m']==pytest.approx([7.3,7.8])
            assert priority['bottom']['bounds_z_m']==pytest.approx([.8,1.8])
            assert all(not z['exempts_other_regions'] and not z['calibrated_event_probability'] for z in priority.values())
    columns={r['component_id'] for r in task['regions'] if '_C' in r['component_id']}
    bearings={r['component_id'] for r in task['regions'] if r['task_kind']=='known_asset'}
    assert columns=={f'P{p}_C{c}' for p in (1,2,3) for c in (1,2)}
    assert bearings=={f'{p}_B_G{g}' for p in ('A0','P1','P2','P3','A4') for g in range(1,5)}


def test_midpoint_motion_is_legal_connected_and_ground_keeps_its_limits(env):
    task=env._task;cfg=env.config.bridge
    assert {c['component_id'] for c in task['candidates']}=={r['component_id'] for r in task['regions']}
    for agent in env._agents:
        graph=env._graphs[agent.agent_id];reachable=graph.reachable()
        for node in graph.nodes.values():
            assert node.position[2]-agent.radius_m>cfg.ground_top_m
            assert not env._geometry.blocked(node.position,node.position,margin=agent.radius_m,navigation=True)
        for x in cfg.axes_x:
            assert any(graph.nodes[n].position[0]==x for n in reachable)
        if agent.agent_id=='ground':
            assert all(graph.nodes[n].layer=='deck' for n in reachable)
            assert all(n.position[2]==pytest.approx(1.2) and n.node_id not in reachable
                       for n in graph.nodes.values() if n.layer=='under_bridge')
        else:
            assert reachable==set(graph.nodes)
            assert graph.discretization['height_basis']=='public_ground_column_and_superstructure'
            assert any(abs(z-4.3)<1e-9 for z in graph.discretization['z_coordinates_m'])
        assert all(c['node_id'] in reachable for c in task['candidates'] if c['agent_id']==agent.agent_id)
    assert all(c['component_id'].startswith('RAIL') for c in task['candidates'] if c['agent_id']=='ground')


def test_actual_twenty_bearings_retain_reference_supported_measurements(env):
    e=copy.deepcopy(env);e.reset(84);measured=set()
    for support in ('A0','P1','P2','P3','A4'):
        for i in range(1,5):
            cid=f'{support}_B_G{i}'
            candidates=[c for c in e._task['candidates'] if c['component_id']==cid and c['nominal_measurement_opportunity']]
            assert candidates,cid
            for candidate in candidates:
                result=e.step(dict(agent_id=candidate['agent_id'],action_id=candidate['id']))
                assert result['execution']['navigation_success'] and result['execution']['acquisition_success']
                for event in result['observations']:
                    for detail in event['detection_details'].values():
                        if detail['surface_id']==cid+':front' and detail['reference_observed']:
                            for key in ('offset_m','gap_m'):
                                if detail['attributes'][key]['status']=='estimated':
                                    assert detail['attributes'][key]['value'] is not None
                                    measured.add((cid,key))
                if all((cid,key) in measured for key in ('offset_m','gap_m')):break
            assert all((cid,key) in measured for key in ('offset_m','gap_m')),cid
    assert len(measured)==40


@pytest.mark.parametrize('revision,version,regions,height_basis',[
    ('legacy_2026_10_02','v1',22,'historical_absolute_layers'),
    ('ground_tie_2026_10_14','v2',38,'historical_absolute_layers'),
    ('buried_pile_column7_2026_10_14','v3',38,'public_ground_column_and_superstructure'),
    ('mid_tie_column7_2026_10_14','v4',38,'public_ground_column_and_superstructure'),
])
def test_versions_do_not_follow_a_moving_current_alias(revision,version,regions,height_basis):
    geometry=build_drawing_bridge(DrawingBridgeConfig(geometry_revision=revision))
    agent=platforms(('spatial',),'ideal')[0];graph=build_graph(geometry,agent,40.)
    task=build_task(geometry,(agent,),{'spatial':graph})
    assert task['id']==f'bridge_p2_four_box_{version}'
    assert len(task['regions'])==regions
    assert graph.discretization['height_basis']==height_basis
    if version in ('v3','v4'):
        whole=build_task(geometry,(),{},scope='whole_bridge')
        assert whole['id']==f'bridge_whole_four_box_{version}' and len(whole['regions'])==158
        z_expected=6.35 if version=='v3' else 4.3
        assert geometry.config.tie_beam_levels_m[1]==pytest.approx(z_expected)
        assert any(abs(z-z_expected)<1e-9 for z in graph.discretization['z_coordinates_m'])


@pytest.mark.parametrize('filename',['default.json','ground_core.json','whole_bridge.json'])
def test_current_configs_use_midpoint_revision(filename):
    config=load_config(Path(__file__).parents[2]/'configs/bridge_state'/filename)
    assert config.bridge.geometry_revision==MIDPOINT_TIE_REVISION
    assert config.bridge.pier_height_m==7.
