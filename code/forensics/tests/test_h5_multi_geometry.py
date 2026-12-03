"""Actual public geometry, shared movement and component-scope regression."""
from copy import deepcopy
import json
import math

import pytest

from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_reliable_core_env import ReliableCoreGeometry
from forensics.sim.h5_multi_geometry import P2MultiGeometry,COMPONENT_IDS,TARGET_SCOPE_POLICY
from forensics.sim.motion_protocol import Polyline


@pytest.fixture(scope='module')
def geometry():
    return P2MultiGeometry()


def test_complete_disjoint_registered_scopes_and_action_namespaces(geometry):
    g=geometry
    assert tuple(g.components)==COMPONENT_IDS
    assert len(g.patches)==288 and len(g.actions)==804
    all_patches=set();all_actions=set()
    for cid,row in g.components.items():
        assert row['component_id']==cid and row['surface_id']==cid+':shell'
        assert len(row['patches'])==144 and len(row['action_ids'])==402
        assert not (all_patches&set(row['patches'])) and not (all_actions&set(row['action_ids']))
        all_patches.update(row['patches']);all_actions.update(row['action_ids'])
        assert set(row['supported_patch_ids'])|set(row['unsupported_patch_ids'])==set(row['patches'])
        assert not set(row['supported_patch_ids'])&set(row['unsupported_patch_ids'])
        assert len(row['supported_patch_ids'])==132 and len(row['unsupported_patch_ids'])==12
        for local,global_id in row['local_to_global_action_ids'].items():
            action=g.actions[global_id]
            assert action['id']==action['action_id']==global_id==cid+'::'+local
            assert action['component_id']==cid and action['local_action_id']==local
            assert row['global_to_local_action_ids'][global_id]==local
    assert all_patches==set(g.patches) and all_actions==set(g.actions)
    assert len(g.supported_patch_ids)==264 and len(g.unsupported_patch_ids)==24
    assert all(pid in g.components[cid]['patches'] for pid,cid in g.patch_owners.items())


def test_kernel_identity_map_is_bijective_and_preserves_area_uv(geometry):
    g=geometry;c1=g.components['P2_C1']
    for cid,row in g.components.items():
        mapping=row['canonical_to_global_patch_ids'];reverse=row['global_to_canonical_patch_ids']
        assert set(mapping)==set(c1['patches']) and set(mapping.values())==set(row['patches'])
        for canonical,global_pid in mapping.items():
            assert reverse[global_pid]==canonical
            assert row['patches'][global_pid]['uv_m']==c1['patches'][canonical]['uv_m']
            assert row['patches'][global_pid]['area_m2']==c1['patches'][canonical]['area_m2']
    assert g.surfaces['P2_C1'].frame.origin!=g.surfaces['P2_C2'].frame.origin


def test_c1_registered_views_quality_and_start_cost_match_legacy_exactly(geometry):
    old=get_geometry();old_core=ReliableCoreGeometry(old);g=geometry
    assert g.start==old.start and g.nodes[g.start]==old.nodes[old.start]
    for local,aid in g.components['P2_C1']['local_to_global_action_ids'].items():
        action=g.actions[aid]
        for key in ('camera_position_m','forward','platform_position_m'):
            assert action[key]==old.actions[local][key]
        assert [{k:v for k,v in row.items() if k!='component_id'} for row in g.quality_rows(aid)]==old_core.quality_rows(local)
        assert g.nominal_action_costs(aid)==old.nominal_action_costs(local)
        assert g.route(g.start,aid).points==old.route(old.start,local).points
    g.clear_route_cache();old._trees.clear()


@pytest.mark.parametrize('origin',['visual_action_0001','column_view_0099_01','column_view_0003_01'])
def test_c1_costs_from_existing_candidate_positions_are_unchanged(geometry,origin):
    g=geometry;old=get_geometry();mapping=g.components['P2_C1']['local_to_global_action_ids']
    actual_start=g.actions[mapping[origin]]['node_id'];old_start=old.actions[origin]['node_id']
    for local,aid in mapping.items():
        assert g.nominal_action_costs(aid,actual_start)==old.nominal_action_costs(local,old_start)
    g.clear_route_cache();old._trees.clear()


def test_c2_candidates_are_actual_surface_normal_views_with_checked_connections(geometry):
    g=geometry;surface=g.surfaces['P2_C2'];entry=g.components['P2_C2']
    for candidate in g.candidate_designs['P2_C2']['candidates']:
        patch=entry['patches'][candidate['patch_id']]
        target=surface.point(*patch['uv_m']);normal=surface.normal(*patch['uv_m'])
        length=math.hypot(*normal);normal=tuple(x/length for x in normal)
        expected=tuple(x+candidate['offset_m']*n for x,n in zip(target,normal))
        assert tuple(candidate['camera_position_m'])==expected
        assert candidate['component_id']=='P2_C2' and candidate['surface_id']==surface.surface_id
        connection=candidate['connection']
        assert tuple(connection['polyline_m'][0])==g.nodes[connection['anchor_node_id']]
        route=Polyline(tuple(tuple(p) for p in connection['polyline_m']))
        assert g.route_is_publicly_clear(route)
        assert not g.geometry.blocked(expected,expected,margin=g.agent.radius_m,navigation=True)


def test_global_route_charges_real_cross_column_motion_and_one_observation(geometry):
    g=geometry
    a=g.components['P2_C1']['local_to_global_action_ids']['column_view_0003_01']
    b=g.components['P2_C2']['local_to_global_action_ids']['column_view_0003_01']
    start=g.actions[a]['node_id'];route=g.route(start,b);quote=g.nominal_action_costs(b,start)
    assert route.points[0]==g.nodes[start]
    assert route.points[-1]==g.nodes[g.actions[b]['node_id']]
    assert g.route_is_publicly_clear(route)
    assert route.length_m>=math.dist(route.points[0],route.points[-1])>0
    assert quote['distance_m']==route.length_m
    assert quote['movement']==pytest.approx(route.length_m/g.agent.speed_m_s*g.agent.time_multiplier)
    assert quote['total']==pytest.approx(quote['movement']+3.2)
    assert quote['total']>3.2
    repeat=g.nominal_action_costs(b,g.actions[b]['node_id'])
    assert repeat['distance_m']==0 and repeat['total']==pytest.approx(3.2)
    g.clear_route_cache()


def test_quality_crop_never_returns_another_components_negative(geometry):
    g=geometry
    for aid in g.actions:
        cid=g.actions[aid]['component_id'];rows=g.quality_rows(aid)
        assert len(rows)==144 and {r['patch_id'] for r in rows}==set(g.components[cid]['patches'])
        assert all(r['component_id']==cid for r in rows)
        for row in rows:
            expected=row['geometric_status']=='observed' and row['quality_proxy'] is not None and row['quality_proxy']>=.8
            assert row['model_scope_supported']==expected
            assert row['assessment']==('pending' if expected else 'not_assessed')
        assert g.actions[aid]['target_scope_policy']==TARGET_SCOPE_POLICY


def test_public_task_is_detached_plain_json_without_truth_or_reset(geometry):
    task=geometry.public_task_geometry()
    assert json.loads(json.dumps(task,allow_nan=False))==task
    def inspect(v):
        assert type(v) in (dict,list,str,int,float,bool,type(None))
        if isinstance(v,dict):
            assert not {'seed','world','truth','b','e','m'}&set(v)
            for x in v.values():inspect(x)
        elif isinstance(v,list):
            for x in v:inspect(x)
    inspect(task)
    task['components']['P2_C2']['patches'].clear();task['actions'][0]['forward'][0]=999
    assert len(geometry.components['P2_C2']['patches'])==144
    assert geometry.public_task_geometry()['actions'][0]['forward'][0]!=999
    assert not hasattr(geometry,'reset') and not hasattr(geometry,'step')


def test_unknown_global_ids_fail_and_cache_release_preserves_routes(geometry):
    g=geometry;aid=g.components['P2_C2']['action_ids'][0]
    before=g.route(g.start,aid);quote=g.nominal_action_costs(aid)
    assert g.clear_route_cache()>0
    assert g.route(g.start,aid)==before and g.nominal_action_costs(aid)==quote
    with pytest.raises(ValueError):g.quality_rows('visual_action_0001')
    with pytest.raises(ValueError):g.route('unknown-node',aid)
    with pytest.raises(ValueError):g.route(g.start,'unknown-action')
    with pytest.raises(TypeError):P2MultiGeometry(world={'b':True})
    g.clear_route_cache()
