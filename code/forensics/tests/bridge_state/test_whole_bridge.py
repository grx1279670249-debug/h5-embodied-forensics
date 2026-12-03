"""Whole-bridge scope, independent priorities and legal platform opportunities."""
import math
import copy
from dataclasses import replace
from pathlib import Path

import pytest

from forensics.sim.bridge_state_env import BridgeStateEnv,BridgeStateConfig
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_tasks import build_task
from forensics.sim.bridge_observation import ObservationConfig
from forensics.sim.bridge_scope import column_priority_zones
from forensics.evidence.bridge_state_contract import surface_distance
from forensics.scripts.bridge_state import load_config
from forensics.state.bridge_state import BridgeEvidenceState


@pytest.fixture(scope='module')
def env():
    path=Path(__file__).parents[2]/'configs/bridge_state/whole_bridge.json'
    cfg=load_config(path)
    # Preserve the first 2026-10-14 delivery as an explicit historical fixture.
    return BridgeStateEnv(replace(cfg,bridge=DrawingBridgeConfig(geometry_revision='ground_tie_2026_10_14'),
        platform_profile='ideal',observation=ObservationConfig(ideal=True)))


def test_whole_bridge_includes_six_columns_twenty_bearings_and_both_rails(env):
    task=env._task
    assert task['id']=='bridge_whole_four_box_v2'
    columns={r['component_id'] for r in task['regions'] if '_C' in r['component_id']}
    bearings={r['component_id'] for r in task['regions'] if r['task_kind']=='known_asset'}
    assert columns=={f'P{p}_C{c}' for p in (1,2,3) for c in (1,2)}
    assert bearings=={f'{p}_B_G{g}' for p in ('A0','P1','P2','P3','A4') for g in (1,2,3,4)}
    assert {r['component_id'] for r in task['regions'] if r['component_id'].startswith('RAIL')}=={'RAIL_L','RAIL_R'}
    assert len(task['regions'])==158
    assert all(r['required'] for r in task['regions'])


def test_full_columns_and_rails_have_exact_nonoverlapping_area(env):
    task=env._task
    for surface in task['surfaces']:
        regions=[r for r in task['regions'] if r['surface_id']==surface['id']]
        assert sum(r['area_m2'] for r in regions)==pytest.approx(surface['width_m']*surface['height_m'])
        for i,a in enumerate(regions):
            au0,au1,av0,av1=a['bounds_uv_m']
            assert 0<=au0<au1<=surface['width_m']+1e-10
            assert 0<=av0<av1<=surface['height_m']+1e-10
            assert sum(p['area_m2'] for p in a['samples'])==pytest.approx(a['area_m2'])
            for b in regions[i+1:]:
                bu0,bu1,bv0,bv1=b['bounds_uv_m']
                assert max(0,min(au1,bu1)-max(au0,bu0))*max(0,min(av1,bv1)-max(av0,bv0))<1e-10
        if surface['kind']=='cylinder':
            assert len(regions)==16
            assert surface['frame']['origin'][2]==pytest.approx(.8)
            assert surface['height_m']==pytest.approx(4.15)
            assert surface_distance(surface,(.01,1.),(surface['width_m']-.01,1.))==pytest.approx(.02)
        if surface['id'].startswith('RAIL'):
            assert max(r['bounds_uv_m'][1]-r['bounds_uv_m'][0] for r in regions)<=4.+1e-10
            s=env._geometry.surface(surface['id'])
            assert sorted((s.point(0.,0.)[0],s.point(s.width,0.)[0]))==pytest.approx([-.6,80.6])


def test_priorities_are_separate_from_required_area_and_truth(env):
    task=env._task
    assert len(task['priority_zones'])==18
    for zone in task['priority_zones']:
        assert zone['meaning']=='planning_priority_only'
        assert not zone['exempts_other_regions'] and not zone['calibrated_event_probability']
        assert not {'truth','event_label','buckled','defect_id','seed'}&set(zone)
    s=env._geometry.surface('P2_C1:shell')
    zones,union_area=column_priority_zones(s,env.config.bridge,bottom_m=5.,top_m=5.,connection_margin_m=5.)
    assert union_area==pytest.approx(s.width*s.height)
    assert sum((z['bounds_uv_m'][3]-z['bounds_uv_m'][2])*s.width for z in zones)>union_area
    before=env.reset(7)['task'];after=env.reset(900)['task']
    assert before==after
    assert all(0<=r['synthetic_priority']['overlap_fraction']<=1.+1e-12
               for r in task['regions'] if 'synthetic_priority' in r)


def test_whole_bridge_motion_reaches_each_axis_without_teleport(env):
    for aid,graph in env._graphs.items():
        reachable=graph.reachable()
        assert graph.discretization['max_longitudinal_spacing_m']<=4.+1e-10
        for x in env.config.bridge.axes_x:
            targets=[n for n in graph.nodes.values() if n.node_id in reachable and n.position[0]==x]
            assert targets,(aid,x)
        goal=max((graph.nodes[n] for n in reachable),key=lambda n:n.position[0])
        path=graph.shortest_path(graph.start,goal.node_id)
        assert path is not None
        previous=graph.start
        for edge in path:
            assert edge.start==previous
            assert edge.length_m==pytest.approx(math.dist(graph.nodes[edge.start].position,graph.nodes[edge.end].position))
            previous=edge.end
        assert previous==goal.node_id
        assert sum(e.length_m for e in path)>=80.
    for c in env._task['candidates']:
        assert c['node_id'] in env._graphs[c['agent_id']].reachable()


def test_every_declared_component_has_an_opportunity_or_a_retained_gap(env):
    required={r['component_id'] for r in env._task['regions']}
    offered={c['component_id'] for c in env._task['candidates']}
    # Default whole-bridge geometry offers at least one view per component;
    # individual occluded regions may still lack a view and stay required.
    assert offered==required
    assert all(c['component_id'].startswith('RAIL') for c in env._task['candidates'] if c['agent_id']=='ground')


def test_ground_only_keeps_all_below_deck_obligations(env):
    ground=next(a for a in env._agents if a.agent_id=='ground')
    task=build_task(env._geometry,(ground,),{'ground':env._graphs['ground']},scope='whole_bridge')
    assert len(task['regions'])==158
    assert all(c['component_id'].startswith('RAIL') for c in task['candidates'])
    state=BridgeEvidenceState(dict(schema_version='bridge_state.v1',episode_id='ground_only',
        task=task,prior=env.reset(1)['prior'],agents=[],observations=[]))
    assert not state.rule_can_declare()
    assert any('P1_C1' in gap for gap in state.report()['region_gaps'])
    graph=env._graphs['ground']
    assert all(n.layer=='deck' for nid,n in graph.nodes.items() if nid in graph.reachable())


def test_legacy_task_and_revised_p2_are_distinct():
    old=BridgeStateEnv(BridgeStateConfig(bridge=DrawingBridgeConfig(geometry_revision='legacy_2026_10_02')))
    new=BridgeStateEnv(BridgeStateConfig(bridge=DrawingBridgeConfig(geometry_revision='ground_tie_2026_10_14')))
    assert old._task['id']=='bridge_p2_four_box_v1' and len(old._task['regions'])==22
    assert new._task['id']=='bridge_p2_four_box_v2' and len(new._task['regions'])==38
    assert new.config.scope=='p2_mixed'


def test_whole_bridge_refuses_legacy_geometry():
    with pytest.raises(ValueError,match='revised full-column'):
        build_task(type('Geometry',(),{'config':DrawingBridgeConfig(geometry_revision='legacy_2026_10_02')})(),(),{},scope='whole_bridge')


def test_all_twenty_bearings_have_executable_reference_measurements(env):
    e=copy.deepcopy(env);e.reset(81)
    bearings=sorted({r['component_id'] for r in e._task['regions'] if r['task_kind']=='known_asset'})
    confirmed=set()
    for cid in bearings:
        candidates=[c for c in e._task['candidates'] if c['component_id']==cid and c['nominal_measurement_opportunity']]
        assert candidates,cid
        for candidate in candidates:
            assert candidate['nominal_target_visible'] and candidate['nominal_reference_visible']
            result=e.step(dict(agent_id=candidate['agent_id'],action_id=candidate['id']))
            assert result['execution']['navigation_success'],(cid,result['execution']['failure_reason'])
            details=[d for event in result['observations'] for d in event['detection_details'].values()
                     if d['surface_id']==cid+':front']
            if any(d['reference_observed'] and all(d['attributes'][a]['status']=='estimated'
                       for a in ('offset_m','gap_m')) for d in details):
                confirmed.add(cid);break
        assert cid in confirmed,(cid,details)
    assert len(confirmed)==20


def test_visible_bearing_without_reference_does_not_fabricate_measurement(env):
    e=copy.deepcopy(env);e.reset(82)
    candidate=next(c for c in e._task['candidates'] if c['component_id']=='P2_B_G2'
        and c['mode']=='measure' and c['nominal_target_visible'] and c['nominal_reference_visible'] is False)
    assert not candidate['nominal_measurement_opportunity']
    result=e.step(dict(agent_id=candidate['agent_id'],action_id=candidate['id']))
    details=[d for event in result['observations'] for d in event['detection_details'].values()
             if d['surface_id']=='P2_B_G2:front']
    assert details
    for detail in details:
        assert not detail['reference_observed']
        for attribute in ('offset_m','gap_m'):
            assert detail['attributes'][attribute]['status']=='not_observable'
            assert detail['attributes'][attribute]['value'] is None
            assert detail['attributes'][attribute]['std'] is None
