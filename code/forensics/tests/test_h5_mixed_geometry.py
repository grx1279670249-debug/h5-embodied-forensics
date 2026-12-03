from copy import deepcopy
import math
import pytest

from forensics.sim.h5_multi_geometry import P2MultiGeometry
from forensics.sim.h5_mixed_geometry import MixedGeometry,BEARING_IDS
from forensics.sim.h5_model_a_geometry import AxisAlignedBox


@pytest.fixture(scope='module')
def g():
    value=MixedGeometry()
    yield value
    value.clear_route_cache()


def test_eight_task_scopes_share_physical_area_without_double_counting(g):
    assert len(g.tasks)==8 and len(g.patches)==324
    assert {t['task_kind'] for t in g.tasks.values()}=={'severe','inventory','bearing'}
    for cid in ('P2_C1','P2_C2'):
        severe=g.tasks['severe:'+cid];inventory=g.tasks['inventory:'+cid]
        assert severe['scope_ref']!=inventory['scope_ref']
        assert severe['full_scope_patch_ids']==inventory['full_scope_patch_ids']
        assert len(severe['full_scope_patch_ids'])==144
        assert len(severe['supported_patch_ids'])==len(inventory['supported_patch_ids'])==132
        assert len(severe['unsupported_patch_ids'])==len(inventory['unsupported_patch_ids'])==12
        assert severe['semantic_declaration']!=inventory['semantic_declaration']
    catalog=g.public_catalog()
    assert catalog['same_surface_shared_across_tasks_is_not_double_physical_area']
    assert catalog['physical_scope_area_m2']==pytest.approx(sum(p['area_m2'] for p in g.patches.values()))


def test_all_804_severe_views_and_qualities_are_retained(g):
    old=g.column_geometry
    assert isinstance(old,P2MultiGeometry) and len(old.actions)==804
    assert {a for a,r in g.actions.items() if r['task_kind']=='severe'}==set(old.actions)
    for aid,original in old.actions.items():
        assert all(g.actions[aid][key]==value for key,value in original.items())
        assert g.severe_quality_rows(aid)==old.quality_rows(aid)
        assert g.quality_rows(aid)==old.quality_rows(aid)
        assert g.nominal_action_costs(aid)==old.nominal_action_costs(aid)


def test_inventory_views_are_new_processing_tasks_at_the_same_world_poses(g):
    original=g.column_geometry
    inventory=[a for a in g.actions.values() if a['task_kind']=='inventory']
    assert len(inventory)==804
    for action in inventory:
        old_id=action['action_id'][len('inventory:'):];old=original.actions[old_id]
        assert all(action[k]==old[k] for k in ('component_id','surface_id','node_id','camera_position_m','forward','platform_position_m'))
        assert action['pose_group_id']==g.actions[old_id]['pose_group_id']
        assert action['task_id']!=g.actions[old_id]['task_id']
        assert g.quality_rows(action['action_id'])==original.quality_rows(old_id)
        assert action['qualified_patch_ids']==g.inventory_visible_support(action['action_id'])


def test_new_bearing_branches_do_not_shortcut_old_severe_routes(g):
    old=g.column_geometry;ids=sorted(old.actions)
    for from_id in (ids[0],ids[401],ids[-1]):
        node=old.actions[from_id]['node_id']
        for to_id in (ids[9],ids[390],ids[420],ids[-8]):
            assert g.route_nodes(node,to_id)==old.route_nodes(node,to_id)
            assert g.nominal_action_costs(to_id,node)==old.nominal_action_costs(to_id,node)
    g.clear_route_cache()


def test_four_bearings_have_real_joint_views_and_paid_continuous_routes(g):
    node=g.start
    for cid in BEARING_IDS:
        task=g.tasks['bearing:'+cid]
        assert task['reference_id']==cid+'_PED:front'
        assert len(task['full_scope_patch_ids'])==9 and task['action_ids']
        assert len(task['action_ids'])<=18
        for aid in task['action_ids']:
            action=g.actions[aid];visibility=g.bearing_reference_visibility(aid)
            assert visibility['measurement_qualified'] and visibility['target_quality']>=.6 and visibility['reference_quality']>=.6
            assert action['phase_costs']==dict(request_checks=.5,preparation=.3,acquisition=4.,processing=.8)
            assert g.route_is_publicly_clear(g.route(g.start,aid))
            assert not g.geometry.blocked(tuple(action['platform_position_m']),tuple(action['platform_position_m']),
                                          margin=g.agent.radius_m,navigation=True)
        aid=task['action_ids'][0];quote=g.nominal_action_costs(aid,node)
        assert quote['total']==pytest.approx(quote['movement']+5.6)
        route=g.route_nodes(node,aid);assert route[0]==node and route[-1]==g.actions[aid]['node_id']
        node=route[-1]


def test_relative_measurement_axes_and_nominal_contact_values_are_explicit(g):
    for cid in BEARING_IDS:
        contracts=g.tasks['bearing:'+cid]['property_contracts']
        assert contracts['offset_m']['axis']=='world_y_positive'
        assert contracts['gap_m']['axis']=='world_z_positive'
        for row in contracts.values():
            assert row['nominal_value']==0. and row['unit']=='m' and row['reference_id']==cid+'_PED:front'
            assert row['actual_pixel_metrology_or_field_calibration'] is False
            assert row['longitudinal_x_displacement_in_scope'] is False
        assert contracts['gap_m']['nominal_target_plane_z_m']==pytest.approx(contracts['gap_m']['nominal_reference_plane_z_m'])


def test_reference_can_be_occluded_without_relabeling_target_as_unseen(g):
    aid=g.tasks['bearing:P2_B_G1']['action_ids'][0]
    reference=g.bearing_reference_visibility(aid)['reference_marker_world_m']
    box=AxisAlignedBox(tuple(x-.003 for x in reference),tuple(x+.003 for x in reference))
    actual=g.bearing_reference_visibility(aid,(box,))
    assert actual['target_qualified'] is True
    assert actual['reference_qualified'] is False and actual['measurement_qualified'] is False
    assert actual['reason']=='reference_not_visible'


def test_public_catalog_is_detached_and_contains_no_private_world(g):
    before=g.public_catalog();changed=deepcopy(before)
    changed['tasks']['inventory:P2_C1']['supported_patch_ids'].clear()
    assert g.public_catalog()==before
    forbidden={'global_world_seed','truth_id','instances','fixed_bias','actual_damage','true_count'}
    def walk(value):
        if isinstance(value,dict):
            assert not set(value)&forbidden
            for item in value.values():walk(item)
        elif isinstance(value,list):
            for item in value:walk(item)
    walk(before)
    assert before['source_id']=='visual_0' and before['source_changes_on_task_switch'] is False


def test_coverage_marks_low_quality_and_invisible_points_without_negative_claims(g):
    aid=next(a for a,r in g.actions.items() if r['task_kind']=='inventory' and not r['qualified_patch_ids'])
    rows=g.coverage_rows(aid)
    assert len(rows)==144 and not any(r['status']=='observed' for r in rows)
    assert set(r['status'] for r in rows)<={'no_information','not_observed'}
    with pytest.raises(ValueError):g.severe_quality_rows(aid)
    with pytest.raises(ValueError):g.bearing_reference_visibility(aid)
