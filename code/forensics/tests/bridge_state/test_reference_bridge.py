"""Drawing dimensions and independent engineering geometry checks.

These checks add bearing contact/support coherence missing in the earlier suite.
They do not perform a structural load-capacity verification.
"""
import copy
import math
from dataclasses import replace,asdict

import pytest

from forensics.sim.bridge_geometry import Frame,Solid,build_bridge,BridgeConfig
from forensics.sim.bridge_reference import DrawingBridgeConfig,build_drawing_bridge
from forensics.sim.bridge_state_env import BridgeStateEnv,BridgeStateConfig
from forensics.sim.bridge_observation import ObservationConfig
from forensics.scripts.bridge_state import load_config,run_episode
from forensics.evidence.bridge_state_contract import replay
from forensics.state.bridge_state import BridgeEvidenceState


@pytest.fixture(scope='module')
def geometry():return build_drawing_bridge()


@pytest.fixture(scope='module')
def env():
    # Freeze the historical 22-region P2 fixture. New complete-column and
    # whole-bridge tasks have separate independent acceptance tests.
    return BridgeStateEnv(BridgeStateConfig(bridge=DrawingBridgeConfig(geometry_revision='legacy_2026_10_02'),platform_profile='ideal',
        observation=ObservationConfig(ideal=True),max_actions=48,time_budget_s=800.))


@pytest.mark.parametrize('width,spacing,gap',[(12.25,2.9833333333333334,.5833333333333335),(12.5,3.0666666666666664,.6666666666666665),(12.75,3.15,.75)])
def test_drawing_width_variants_close_exactly(width,spacing,gap):
    c=DrawingBridgeConfig(width_m=width)
    assert c.girder_spacing_m==pytest.approx(spacing)
    assert c.wet_joint_width_m==pytest.approx(gap)
    assert 2*1.65+3*(2.4+c.wet_joint_width_m)==pytest.approx(width)


def test_four_girder_lines_sixteen_precast_pieces(geometry):
    assert len([c for c in geometry.components if c['kind']=='precast_box_girder_line'])==4
    assert len([c for c in geometry.components if c['kind']=='precast_girder_piece'])==16
    assert {c['parent_id'] for c in geometry.components if c['kind']=='precast_girder_piece'}=={'G1','G2','G3','G4'}


def test_reference_bearing_layout_axes_and_count(geometry):
    c=geometry.config;bearings=[x for x in geometry.components if x['kind']=='generic_bearing']
    assert len(bearings)==20
    assert sorted({x['position_m'][0] for x in bearings})==[0,20,40,60,80]
    assert sorted({round(x['position_m'][1],6) for x in bearings})==[-4.725,-1.575,1.575,4.725]
    assert all(sum(x['support_id']==p for x in bearings)==4 for p in ('A0','P1','P2','P3','A4'))
    assert c.girder_centers_y[0]+c.cap_width_m/2==pytest.approx(.95)
    assert c.cap_width_m/2-c.column_y_m==pytest.approx(2.125)


def test_every_bearing_has_full_projected_girder_and_cap_support(geometry):
    cfg=geometry.config;solids={s.solid_id:s for s in geometry.solids}
    for b in [c for c in geometry.components if c['kind']=='generic_bearing']:
        x,y,_=b['position_m'];idx=cfg.axes_x.index(x)
        diaphragm=solids[f'{b["girder_id"]}:diaphragm{idx}']
        cap=solids[b['support_id']+'_CAP'];ped=solids[b['component_id']+'_PED']
        for dx in (-.49*cfg.bearing_length_m,0,.49*cfg.bearing_length_m):
            for dy in (-.49*cfg.bearing_width_m,0,.49*cfg.bearing_width_m):
                p=(x+dx,y+dy,cfg.girder_bottom+cfg.crossfall*(y+dy)+1e-6)
                assert diaphragm.intersects(p,p,open_ends=False),b['component_id']
                p=(x+dx,y+dy,cfg.girder_bottom-cfg.bearing_height_m+cfg.crossfall*(y+dy)-1e-6)
                assert ped.intersects(p,p,open_ends=False),b['component_id']
        for dx in (-.49*cfg.pedestal_length_m,.49*cfg.pedestal_length_m):
            for dy in (-.49*cfg.pedestal_width_m,.49*cfg.pedestal_width_m):
                p=(x+dx,y+dy,cfg.cap_top+cfg.crossfall*(y+dy)-1e-6)
                assert cap.intersects(p,p,open_ends=False)


def test_reference_pier_dimensions_units_and_piles(geometry):
    cfg=geometry.config;solids={s.solid_id:s for s in geometry.solids}
    assert (cfg.cap_width_m,cfg.cap_length_m,cfg.cap_height_m)==(11.35,1.70,1.40)
    assert (cfg.cap_chamfer_width_m,cfg.cap_chamfer_height_m)==(.75,.65)
    columns=[c for c in geometry.components if c['kind']=='column']
    assert len(columns)==6
    for c in columns:
        column=solids[c['component_id']];pile=solids[c['component_id']+'_PILE']
        assert column.size[0]*2==pytest.approx(1.20)
        assert pile.size[0]*2==pytest.approx(1.40)
        assert column.frame.origin[:2]==pile.frame.origin[:2]
        assert pile.frame.origin[2]+pile.size[2]/2==pytest.approx(cfg.column_bottom_m)
    assert sorted({s.frame.origin[1] for s in solids.values() if s.solid_id in {'P2_C1','P2_C2'}})==[-3.55,3.55]


@pytest.mark.parametrize('crossfall,expected_rise',[(0.0,0.0),(.02,.255)])
def test_crossfall_and_layer_thickness(crossfall,expected_rise):
    geometry=build_drawing_bridge(DrawingBridgeConfig(crossfall=crossfall))
    c=geometry.config;s=geometry.surface('DECK:top')
    left,right=s.point(1.,0.),s.point(1.,s.height)
    assert right[1]-left[1]==pytest.approx(12.75)
    assert right[2]-left[2]==pytest.approx(expected_rise)
    assert c.cast_topping_m==c.pavement_m==.1
    assert c.girder_depth_m==1.2


def test_four_hollow_cells_midspan_and_solid_support_sections(geometry):
    c=geometry.config
    for y in c.girder_centers_y:
        z=c.girder_bottom+.60+c.crossfall*y
        assert not geometry.blocked((9.5,y,z),(10.5,y,z))
        assert geometry.blocked((19.9,y,z),(20.1,y,z))
    # Wet joint exists only in the upper layer; the inter-girder underside is open.
    assert not geometry.blocked((9.5,0.,c.girder_bottom+.6),(10.5,0.,c.girder_bottom+.6))
    assert geometry.blocked((10,0.,c.precast_top-.1),(10,0.,c.precast_top+.2))


def test_end_and_midspan_thicknesses_are_separate(geometry):
    s={x.solid_id:x for x in geometry.solids};c=geometry.config
    for tag,thickness in [('bottom0',.25),('bottom1',.18),('bottom2',.25)]:
        solid=s['G2:span2:'+tag]
        vertices=solid.mesh()['vertices_world_m']
        zs=[p[2]-c.crossfall*p[1] for p in vertices]
        assert max(zs)-min(zs)==pytest.approx(thickness)
    assert c.midspan_web_thickness_m==.2 and c.support_web_thickness_m==.25


def test_cap_chamfer_is_not_a_solid_rectangular_box(geometry):
    c=geometry.config;cap=next(s for s in geometry.solids if s.solid_id=='P2_CAP')
    y=c.cap_width_m/2-.05
    p=(40,y,c.column_top+c.crossfall*y+.05)
    assert not cap.intersects(p,p,open_ends=False)
    p=(40,y,c.cap_top+c.crossfall*y-.05)
    assert cap.intersects(p,p,open_ends=False)


def test_prism_mesh_and_analytic_shape_agree(geometry):
    for solid in geometry.solids:
        mesh=solid.mesh()
        assert all(0<=i<len(mesh['vertices_world_m']) for f in mesh['faces'] for i in f)
        assert len(mesh['faces'])>=6
        # Move slightly toward the vertex mean to avoid endpoint tolerance noise.
        vertices=mesh['vertices_world_m'];center=[sum(p[i] for p in vertices)/len(vertices) for i in range(3)]
        for p in vertices:
            q=tuple(.999*p[i]+.001*center[i] for i in range(3))
            assert solid.intersects(q,q,open_ends=False),solid.solid_id


def test_malformed_prism_and_unseated_bearing_rejected():
    with pytest.raises(ValueError):Solid('p','p','prism',Frame(),(1,2,2),((0,0),(1,0),(0,1),(1,1)))
    with pytest.raises(ValueError):DrawingBridgeConfig(bearing_width_m=1.5)
    with pytest.raises(ValueError):DrawingBridgeConfig(cap_width_m=9.)
    with pytest.raises(ValueError):DrawingBridgeConfig(girder_depth_m=.3)
    with pytest.raises(ValueError):DrawingBridgeConfig(deck_top_m=20.)


def test_new_cli_default_and_old_geometry_are_explicit():
    assert isinstance(load_config(None).bridge,DrawingBridgeConfig)
    assert load_config(None).bridge.crossfall==0.0
    assert build_bridge(BridgeConfig()).config.width_m==10.
    assert isinstance(build_bridge(DrawingBridgeConfig()).config,DrawingBridgeConfig)


def test_task_contains_all_four_p2_bearings_and_six_components(env):
    s=copy.deepcopy(env).reset(17);task=s['task']
    assert task['id']=='bridge_p2_four_box_v1'
    bearings={r['component_id'] for r in task['regions'] if r['task_kind']=='known_asset'}
    assert bearings=={'P2_B_G1','P2_B_G2','P2_B_G3','P2_B_G4'}
    assert len(task['regions'])==22
    assert bearings<={c['component_id'] for c in task['candidates']}


def test_known_bearing_records_and_actual_m2_replay(env):
    e=copy.deepcopy(env);s=e.reset(19,episode_id='episode_ref');state=BridgeEvidenceState(s);results=[]
    assert sum(d.task_kind=='known_asset' for d in e._defects)==4
    for cid in ('P2_B_G1','P2_B_G2','P2_B_G3','P2_B_G4'):
        c=next(c for c in s['task']['candidates'] if c['component_id']==cid and c['mode']=='measure')
        result=e.step(dict(action_id=c['id'],agent_id=c['agent_id']));state.apply(result);results.append(result)
        assert result['execution']['navigation_success'] and result['observations']
    assert replay(s['task'],results)['executions']==4
    assert all(k in state.assets for k in ('P2_B_G1:front','P2_B_G2:front','P2_B_G3:front','P2_B_G4:front'))


def test_motion_adaptation_follows_surface_without_changing_adjacency(env):
    cfg=env.config.bridge;graph=env._graphs['ground']
    for node in graph.nodes.values():
        if node.layer=='deck':assert node.position[2]==pytest.approx(cfg.deck_elevation(node.position[1])+.4)
    x_steps={round(abs(graph.nodes[e.end].position[0]-graph.nodes[e.start].position[0]),6) for e in graph.edges.values()}
    assert x_steps=={0.,1.5}
    spatial=env._graphs['spatial']
    assert max(abs(n.position[1]) for n in spatial.nodes.values())==pytest.approx(cfg.width_m/2+1.)
    assert len(spatial.reachable())>0


def test_ground_only_cannot_remove_new_bearing_requirements():
    e=BridgeStateEnv(BridgeStateConfig(bridge=DrawingBridgeConfig(),agent_ids=('ground',)))
    s=e.reset(8);state=BridgeEvidenceState(s)
    assert len([r for r in s['task']['regions'] if r['task_kind']=='known_asset'])==4
    assert not state.rule_can_declare()
    assert any('P2_B_G' in g for g in state.report()['region_gaps'])
