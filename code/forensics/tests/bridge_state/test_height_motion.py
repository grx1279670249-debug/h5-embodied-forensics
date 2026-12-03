"""Ground-aligned piles and 7 m columns retain executable whole-bridge tasks."""
import copy
import math
from dataclasses import replace
from pathlib import Path

import pytest

from forensics.sim.bridge_reference import DrawingBridgeConfig,build_drawing_bridge,BURIED_PILE_REVISION
from forensics.sim.bridge_scope import full_column_partitions,column_priority_zones
from forensics.sim.bridge_motion import build_graph
from forensics.sim.bridge_agents import platforms
from forensics.sim.bridge_observation import ObservationConfig
from forensics.sim.bridge_state_env import BridgeStateEnv,BridgeStateConfig
from forensics.sim.bridge_tasks import build_task
from forensics.scripts.bridge_state import load_config

# Freeze the original buried-pile/v3 geometry; midpoint placement is tested
# independently in test_mid_tie_motion.py.
CURRENT_GEOMETRY = BURIED_PILE_REVISION


@pytest.fixture(scope='module')
def env():
    config=load_config(Path(__file__).parents[2]/'configs/bridge_state/whole_bridge.json')
    return BridgeStateEnv(replace(config,bridge=DrawingBridgeConfig(geometry_revision=CURRENT_GEOMETRY),
        platform_profile='ideal',observation=ObservationConfig(ideal=True)))


def test_seven_metre_task_preserves_full_scope_and_budget(env):
    task=env._task;cfg=env.config.bridge
    assert cfg.geometry_revision==CURRENT_GEOMETRY
    assert cfg.column_top-cfg.column_bottom_m==pytest.approx(7.)
    assert (cfg.ground_top_m,cfg.column_bottom_m,cfg.column_top,cfg.cap_top,cfg.deck_top_m)==pytest.approx((.8,.8,7.8,9.2,10.85))
    assert task['id']=='bridge_whole_four_box_v3'
    assert len(task['regions'])==158
    assert task['max_actions']==512 and task['time_budget_s']==2400.
    required={r['component_id'] for r in task['regions']}
    assert len(required)==28
    assert {c['component_id'] for c in task['candidates']}==required
    for surface in task['surfaces']:
        regions=[r for r in task['regions'] if r['surface_id']==surface['id']]
        assert all(r['required'] for r in regions)
        assert sum(r['area_m2'] for r in regions)==pytest.approx(surface['width_m']*surface['height_m'])
        if surface['kind']=='cylinder':
            assert len(regions)==16 and surface['height_m']==pytest.approx(7.)
            assert min(r['bounds_uv_m'][2] for r in regions)==0.
            assert max(r['bounds_uv_m'][3] for r in regions)==pytest.approx(7.)
            assert sum(r['area_m2'] for r in regions)==pytest.approx(2*math.pi*.6*7.)


def test_priority_and_partitions_follow_column_height_and_upper_tie():
    for height in (7.,8.):
        cfg=DrawingBridgeConfig(geometry_revision=CURRENT_GEOMETRY,pier_height_m=height)
        s=build_drawing_bridge(cfg).surface('P2_C1:shell')
        partitions=full_column_partitions(s,cfg)
        zones,union_area=column_priority_zones(s,cfg)
        by_kind={z['kind']:z['bounds_z_m'] for z in zones}
        assert by_kind['bottom']==pytest.approx([cfg.column_bottom_m,cfg.column_bottom_m+1.])
        assert by_kind['top']==pytest.approx([cfg.column_top-.5,cfg.column_top])
        assert by_kind['upper_tie_connection']==pytest.approx([cfg.upper_tie_bottom_m-.25,cfg.upper_tie_top_m+.25])
        assert len(partitions)==16
        assert max(p[3] for p in partitions)==pytest.approx(height)
        assert sum((p[1]-p[0])*(p[3]-p[2]) for p in partitions)==pytest.approx(s.width*height)
        assert union_area<=s.width*height


def test_no_platform_nodes_are_inside_soil_and_ground_cannot_teleport(env):
    cfg=env.config.bridge
    for agent in env._agents:
        graph=env._graphs[agent.agent_id]
        for node in graph.nodes.values():
            assert node.position[2]-agent.radius_m>cfg.ground_top_m
            assert not env._geometry.blocked(node.position,node.position,margin=agent.radius_m,navigation=True)
        reachable=graph.reachable()
        if agent.agent_id=='ground':
            assert all(graph.nodes[n].layer=='deck' for n in reachable)
            under=[n for n in graph.nodes.values() if n.layer=='under_bridge']
            assert len(under)==2
            assert all(n.position[2]==pytest.approx(cfg.ground_top_m+.4) and n.node_id not in reachable for n in under)
        else:
            assert reachable==set(graph.nodes)
            assert graph.discretization['height_basis']=='public_ground_column_and_superstructure'
            assert max(n.position[2] for n in graph.nodes.values())>cfg.deck_elevation(0.)+cfg.railing_height_m
    assert all(c['component_id'].startswith('RAIL') for c in env._task['candidates'] if c['agent_id']=='ground')


def test_each_support_axis_and_candidate_remains_reachable(env):
    for aid,graph in env._graphs.items():
        reachable=graph.reachable()
        for x in env.config.bridge.axes_x:
            assert any(n.position[0]==x and n.node_id in reachable for n in graph.nodes.values())
        for candidate in env._task['candidates']:
            if candidate['agent_id']==aid:
                assert candidate['node_id'] in reachable


def test_actual_reference_supported_measurements_for_all_twenty_bearings(env):
    e=copy.deepcopy(env);e.reset(83)
    acquired=set()
    for support in ('A0','P1','P2','P3','A4'):
        for i in range(1,5):
            cid=f'{support}_B_G{i}'
            candidates=[c for c in e._task['candidates'] if c['component_id']==cid and c['nominal_measurement_opportunity']]
            assert candidates,cid
            for c in candidates:
                result=e.step(dict(agent_id=c['agent_id'],action_id=c['id']))
                assert result['execution']['navigation_success'],(cid,result['execution']['failure_reason'])
                details=[d for event in result['observations'] for d in event['detection_details'].values() if d['surface_id']==cid+':front']
                if any(d['reference_observed'] and all(d['attributes'][key]['status']=='estimated' for key in ('offset_m','gap_m')) for d in details):
                    acquired.add(cid);break
            assert cid in acquired,cid
    assert len(acquired)==20


def test_new_p2_retains_four_reference_measurement_opportunities():
    e=BridgeStateEnv(BridgeStateConfig(bridge=DrawingBridgeConfig(geometry_revision=CURRENT_GEOMETRY)))
    assert e._task['id']=='bridge_p2_four_box_v3'
    assert len(e._task['regions'])==38
    assert {c['component_id'] for c in e._task['candidates'] if c['nominal_measurement_opportunity']}=={f'P2_B_G{i}' for i in range(1,5)}


def test_archived_revisions_keep_their_task_and_motion_semantics():
    agent=platforms(('spatial',),'ideal')[0]
    for revision,task_id,region_count,layers in (
        ('legacy_2026_10_02','bridge_p2_four_box_v1',22,8),
        ('ground_tie_2026_10_14','bridge_p2_four_box_v2',38,9)):
        cfg=DrawingBridgeConfig(geometry_revision=revision)
        geometry=build_drawing_bridge(cfg)
        graph=build_graph(geometry,agent,40.)
        assert len(graph.discretization['z_coordinates_m'])==layers
        task=build_task(geometry,(agent,),{'spatial':graph})
        assert task['id']==task_id and len(task['regions'])==region_count
        assert task['partition_parameters']['column_full_height']==(revision=='ground_tie_2026_10_14')
