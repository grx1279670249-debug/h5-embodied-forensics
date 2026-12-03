"""Small public geometry fixtures; no private worlds or observation sampling."""
from types import SimpleNamespace
import math
import numpy as np
import pytest

from forensics.sim.bridge_geometry import Surface,Frame
from forensics.sim.bridge_agents import AgentConfig
from forensics.sim.h5_sequential_env import _PublicGeometryQuality
from forensics.sim.h5_inventory_geometry_v2 import (
    surface_grid,PublicQualityBatch,InventoryGeometryV2Config,InventoryGeometryV2,STATUS_NAMES,
)


def surface():return Surface('C:shell','C','cylinder',Frame(),2*math.pi*.6,1.,('crack','spall','rust'),.6)


def geometry(occlusion=False):
    class PublicSolids:
        def blocked(self,camera,point):return bool(occlusion and point[2]>.4)
    solids=PublicSolids();quality=_PublicGeometryQuality(solids)
    return SimpleNamespace(geometry=solids,column_geometry=SimpleNamespace(_public_quality=quality),
        agent=AgentConfig('spatial',quality_multiplier=.9,max_range_m=8.,fov_deg=85.))


def test_grid_preserves_area_periodic_u_and_nonperiodic_vertical_boundaries():
    s=surface();nodes=surface_grid(s,.2);offset=surface_grid(s,.2,offset=True)
    for grid in (nodes,offset):
        assert max(grid['actual_pitch_uv_m'])<=.2
        assert math.fsum(p['area_m2'] for p in grid['points'])==pytest.approx(s.width*s.height)
        assert len({tuple(p['uv_m']) for p in grid['points']})==len(grid['points'])
        assert all(0<=p['uv_m'][0]<s.width and 0<=p['uv_m'][1]<=s.height for p in grid['points'])
        assert grid['periodic_u'] is True and grid['periodic_v'] is False
    assert min(p['uv_m'][1] for p in nodes['points'])==0.
    assert max(p['uv_m'][1] for p in nodes['points'])==s.height
    assert min(p['uv_m'][1] for p in offset['points'])>0.
    assert max(p['uv_m'][1] for p in offset['points'])<s.height


@pytest.mark.parametrize('occlusion',[False,True])
def test_vector_quality_keeps_the_scalar_fov_backface_and_occlusion_rules(occlusion):
    s=surface();points=surface_grid(s,.2)['points'];g=geometry(occlusion)
    engine=PublicQualityBatch(g,s,points)
    action={'camera_position_m':[1.6,0.,.2],'forward':[-1.,0.,0.]}
    status,q=engine.one(action);engine.check(action,status,q,limit=len(points))
    assert engine.scalar_checks==len(points) and engine.max_quality_difference<=1e-12
    assert set(status.tolist())>={0,2}
    if occlusion:assert 1 in status
    assert all(np.isfinite(q[i])==(STATUS_NAMES[int(status[i])]=='observed') for i in range(len(points)))


def test_threshold_boundary_is_decided_by_the_original_scalar_kernel():
    s=surface();g=geometry();points=[dict(id='boundary',uv_m=[0.,.2],area_m2=1.)]
    distance=5*math.sqrt(.9/.8-1.)
    engine=PublicQualityBatch(g,s,points)
    action={'camera_position_m':[s.radius+distance,0.,.2],'forward':[-1.,0.,0.]}
    status,q=engine.one(action);engine.check(action,status,q)
    expected=g.column_geometry._public_quality.point_quality(tuple(action['camera_position_m']),tuple(action['forward']),s,0.,.2,g.agent)
    assert engine.boundary_scalar_calls==1
    assert STATUS_NAMES[int(status[0])]==expected[0] and float(q[0])==expected[1]


def test_out_of_range_cannot_become_an_unoccluded_quality():
    s=surface();g=geometry();engine=PublicQualityBatch(g,s,[dict(id='far',uv_m=[0.,.2],area_m2=1.)])
    status,q=engine.one({'camera_position_m':[20.,0.,.2],'forward':[-1.,0.,0.]})
    assert status.tolist()==[0] and not np.isfinite(q[0])


@pytest.mark.parametrize('kwargs',[dict(grid_step_m=.3,quality_min=.8,registered_support_required=True),
    dict(grid_step_m=.2,quality_min=.65,registered_support_required=True),
    dict(grid_step_m=.2,quality_min=.8,registered_support_required=True,max_inventory_actions_per_column=801),
    dict(grid_step_m=.2,quality_min=.8,registered_support_required=1)])
def test_v2_choices_require_explicit_supported_limits(kwargs):
    with pytest.raises(ValueError):InventoryGeometryV2Config(**kwargs)


@pytest.fixture(scope='module')
def v2_geometry():
    from forensics.sim.h5_mixed_geometry import MixedGeometry
    baseline=MixedGeometry()
    value=InventoryGeometryV2(InventoryGeometryV2Config(.2,.75,False,406,3),base_geometry=baseline)
    yield baseline,value
    value.clear_route_cache();baseline.clear_route_cache()


def test_v2_inventory_grid_does_not_replace_severe_or_bearing_scopes(v2_geometry):
    baseline,value=v2_geometry
    for tid,task in baseline.tasks.items():
        if task['task_kind']=='inventory':
            current=value.tasks[tid]
            assert current['scope_ref'].endswith('inventory.grid.v2')
            assert current['qualification_basis']=='continuous_instance_centre' and current['registered_support_required'] is False
            assert len(current['full_scope_patch_ids'])>144
            assert set(current['full_scope_patch_ids']).isdisjoint(task['full_scope_patch_ids'])
            assert set(task['action_ids'])<=set(current['action_ids']) and len(current['action_ids'])<=406
        else:
            assert value.tasks[tid]==task
            for aid in task['action_ids']:
                assert value.actions[aid]==baseline.actions[aid]
                assert value.quality_rows(aid)==baseline.quality_rows(aid)
    assert value.public_catalog()['physical_scope_area_m2']==pytest.approx(baseline.public_catalog()['physical_scope_area_m2'])


def test_v2_leaf_connections_preserve_old_routes_and_are_collision_checked(v2_geometry):
    baseline,value=v2_geometry
    old=list(baseline.actions)
    for node in (baseline.start,baseline.actions[old[100]]['node_id']):
        for aid in (old[0],old[500],old[-1]):
            assert value.route_nodes(node,aid)==baseline.route_nodes(node,aid)
            assert value.nominal_action_costs(aid,node)==baseline.nominal_action_costs(aid,node)
    new=set(value.actions)-set(baseline.actions)
    assert new
    for aid in new:
        assert value.actions[aid]['task_kind']=='inventory'
        assert value.route_is_publicly_clear(value.route(value.start,aid))
        assert value.actions[aid]['phase_costs']==dict(request_checks=.5,preparation=.3,acquisition=2.,processing=.4)


def test_v2_registered_quality_matches_the_original_scalar_kernel(v2_geometry):
    _,value=v2_geometry
    for cid in ('P2_C1','P2_C2'):
        task=value.tasks['inventory:'+cid]
        for aid in (task['action_ids'][0],task['action_ids'][-1]):
            rows=value.quality_rows(aid);assert len(rows)==len(task['patches'])
            for row in rows[::max(1,len(rows)//17)]:
                point=task['patches'][row['patch_id']]
                status,q=value.inventory_point_quality(aid,point['uv_m'])
                assert status==row['geometric_status']
                if q is None:assert row['quality_proxy'] is None
                else:assert row['quality_proxy']==pytest.approx(q,abs=1e-12)
                assert row['model_scope_supported']==(status=='observed' and q is not None and q>=.75)
