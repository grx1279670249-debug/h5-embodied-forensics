"""Model-A public-route, execution-phase, and provenance boundary checks."""
import copy
import json
import math
from pathlib import Path

import pytest

from forensics.inference.h5_model_a_contract import adapt_payload
from forensics.sim.h5_model_a_env import ModelAEnv, ModelAConfig
from forensics.sim.h5_model_a_geometry import get_geometry, AxisAlignedBox, first_obstacle_stop
from forensics.sim.h5_model_a_world import ModelAWorld
from forensics.sim.motion_protocol import Polyline, advance_with_budget


FIXTURE=Path(__file__).resolve().parents[1]/'fixtures/h5_offline_v1/public/case_0001.json'
ACTION='visual_action_0004'
SUCCESS={i:{'acquisition':.999} for i in range(1,9)}


def base(g='1',noise='center'):
    old=json.loads(FIXTURE.read_text());old['reports']=[]
    return adapt_payload(old,illumination=g,noise=noise)


@pytest.fixture(scope='module')
def geometry():
    return get_geometry()


def env(geometry,budget=600,**fixtures):
    result=ModelAEnv(base(),geometry=geometry,config=ModelAConfig(time_budget_s=budget))
    fixtures.setdefault('execution_uniform_overrides',SUCCESS)
    initial=result.reset(9921,episode_id='neutral-test',**fixtures)
    assert initial['provenance_snapshot']['status']=='ready'
    return result


def records(environment,kind=None):
    rows=[row['record'] for row in environment.deliveries()]
    return [r for r in rows if kind is None or r['kind']==kind]


def step(environment,aid=ACTION):
    return environment.step({'action_id':aid})


def obstacle_on_route(geometry):
    route=geometry.route(geometry.start,ACTION)
    travelled=0.
    for a,b,length in zip(route.points,route.points[1:],route.segment_lengths_m):
        if length>1 and travelled+length/2>.7:
            middle=tuple((x+y)/2 for x,y in zip(a,b))
            return AxisAlignedBox(tuple(x-.05 for x in middle),tuple(x+.05 for x in middle))
        travelled+=length
    raise AssertionError('no suitable fixture route segment')


def test_public_catalog_and_frozen_script(geometry):
    assert len(geometry.actions)==402 and len(geometry.patches)==144
    sequence=geometry.fixed_sequence()
    assert 3<=len(sequence)<=8
    assert sequence[0]==sequence[2]==ACTION
    rows=geometry.quality_rows(sequence[1])
    assert any(r['model_scope_supported'] for r in rows)
    assert not any(r['geometric_status']=='observed' and r['quality_proxy']>=.8 for r in rows)
    expected=set()
    for aid in geometry.actions:
        route=geometry.route(geometry.start,aid)
        assert route is not None and route.points[-1]==tuple(geometry.actions[aid]['platform_position_m'])
        expected.update(r['patch_id'] for r in geometry.quality_rows(aid)
                        if r['geometric_status']=='observed' and r['quality_proxy']>=.8)
    assert len(expected)==132
    sequence[0]='mutated'
    assert geometry.fixed_sequence()[0]==ACTION


def test_fixed_sequence_actual_execution_and_public_replay_inputs(geometry):
    environment=env(geometry)
    for aid in geometry.fixed_sequence():
        result=step(environment,aid)
        assert result['execution']['failure_reason'] is None, result['stages'][-4:]
        assert result['provenance_snapshot']['status']=='ready'
        assert len(result['quality_rows'])==144
        assert len(result['reports'])==len(result['target_ids'])
        assert result['execution']['cost_s']['processing']==.4
        assert result['execution']['actual_node']==geometry.actions[aid]['node_id']
        assert result['execution']['actual_position_m']==geometry.actions[aid]['platform_position_m']
        if result['ended']:break
    final=environment.finish()
    assert final['end_reason'] in {'action_cap_reached','sequence_exhausted'}
    assert final['full_task_complete'] is False and final['completion_claim'] is None
    snapshot=environment.private_snapshot()
    assert len(snapshot['world']['observation_audits'])==sum(len(r['reports']) for r in environment.public_history())


def test_all_targets_selected_before_private_observation(geometry,monkeypatch):
    environment=env(geometry)
    original=ModelAWorld.observe
    calls=[]
    def audited(world,acquisition_id,pid,quality,**kw):
        tape=records(environment)
        request=next(r for r in tape if r['kind']=='processing_request')
        selected={r['patch_id'] for r in tape if r['kind']=='selection'}
        assert selected=={r['patch_id'] for r in request['targets']}
        assert pid in selected
        assert not [r for r in tape if r['kind']=='report']
        calls.append(pid)
        return original(world,acquisition_id,pid,quality,**kw)
    monkeypatch.setattr(ModelAWorld,'observe',audited)
    result=step(environment)
    assert set(calls)==set(result['target_ids']) and len(calls)>2
    assert result['provenance_snapshot']['status']=='ready'


def test_request_no_path_and_initial_at_target(geometry):
    too_small=env(geometry,budget=.49)
    row=step(too_small)
    assert row['execution']['elapsed_s']==0 and not records(too_small,'acquisition')
    assert row['end_reason']=='budget_exhausted'
    no_path=env(geometry,no_path_action_ids=[ACTION])
    row=step(no_path)
    assert row['execution']['elapsed_s']==.5 and row['end_reason']=='no_known_path'
    at_target=env(geometry,start_node=geometry.actions[ACTION]['node_id'])
    row=step(at_target)
    assert row['execution']['cost_s']['movement']==0
    assert row['execution']['elapsed_s']==pytest.approx(3.2)


def test_motion_budget_stops_continuously_and_does_not_publish_previous_node(geometry):
    route=geometry.route(geometry.start,ACTION)
    distance=route.segment_lengths_m[0]*.43
    environment=env(geometry,budget=.5+distance)
    row=step(environment)
    assert row['end_reason']=='budget_exhausted'
    assert row['execution']['actual_node'] is None
    assert row['execution']['actual_position_m']==pytest.approx(route.position_at(distance))
    assert row['execution']['travelled_distance_m']==pytest.approx(distance)
    assert row['execution']['cost_s']['movement']==pytest.approx(distance)
    assert not row['reports'] and not records(environment,'acquisition')


@pytest.mark.parametrize('phase,extra,expected',[('preparation',.2,'budget_exhausted'),
    ('acquisition',.3+1.9,'budget_exhausted'),('processing',.3+2.+.3,'processing_pending')])
def test_atomic_stage_budget_boundaries(geometry,phase,extra,expected):
    movement=geometry.nominal_action_costs(ACTION)['movement']
    environment=env(geometry,budget=.5+movement+extra)
    row=step(environment)
    assert row['end_reason']==expected
    assert row['execution']['cost_s'][phase]==0
    assert not row['reports']
    if phase=='processing':
        assert records(environment,'data') and records(environment,'selection')
        assert row['provenance_snapshot']['current'] is False
        assert row['provenance_snapshot']['posterior'] is None


def test_exact_stage_budget_is_accepted(geometry):
    total=geometry.nominal_action_costs(ACTION)['total']
    environment=env(geometry,budget=total)
    row=step(environment)
    assert row['execution']['processing_completed']
    assert row['provenance_snapshot']['status']=='ready'
    assert row['execution']['cumulative_s']<=total+1e-9


def test_failed_capture_preserves_paid_costs_and_next_slot(geometry):
    environment=env(geometry,execution_uniform_overrides={1:{'acquisition':0.},2:{'acquisition':.999}})
    first=step(environment)
    assert first['execution']['failure_reason']=='acquisition_failure'
    assert not first['ended'] and first['execution']['cost_s']['processing']==0
    assert records(environment,'acquisition')[0]['status']=='failed'
    assert not records(environment,'data')
    second=step(environment)
    assert second['execution']['processing_completed'] and second['reports']
    assert second['execution']['cost_s']['movement']==0


def test_zero_target_capture_and_no_target_pending(geometry):
    aid=next(a for a in sorted(geometry.actions) if not any(r['model_scope_supported'] for r in geometry.quality_rows(a)))
    environment=env(geometry)
    complete=step(environment,aid)
    assert complete['execution']['processing_completed']
    assert complete['execution']['cost_s']['processing']==.4
    assert not records(environment,'processing_request') and not complete['reports']
    budget=geometry.nominal_action_costs(aid)['total']-.1
    environment=env(geometry,budget=budget)
    pending=step(environment,aid)
    assert pending['end_reason']=='processing_pending'
    assert pending['execution']['failure_subtype']=='no_target_check'
    assert pending['provenance_snapshot']['current'] is False
    assert pending['provenance_snapshot']['posterior'] is None
    assert environment.ledger.project()['status']=='ready'
    assert not records(environment,'processing_request')


def test_unknown_box_stop_and_same_point_budget_precedence(geometry):
    box=obstacle_on_route(geometry)
    route=geometry.route(geometry.start,ACTION)
    stop=first_obstacle_stop(route,(box,),geometry.agent.radius_m)
    for budget in (600., .5+stop):
        environment=env(geometry,budget=budget,obstacles=(box,))
        row=step(environment)
        assert row['end_reason']=='obstacle_blocked'
        assert row['execution']['actual_node'] is None
        assert row['execution']['actual_position_m']==pytest.approx(route.position_at(stop))
        assert row['execution']['cost_s']['movement']==pytest.approx(stop)
        assert not records(environment,'acquisition')
        assert not box.intersects(row['execution']['actual_position_m'],row['execution']['actual_position_m'],
                                  margin=geometry.agent.radius_m,open_ends=False)
    environment=env(geometry,budget=.5+stop/2,obstacles=(box,))
    row=step(environment)
    assert row['end_reason']=='budget_exhausted'
    assert not [r for r in row['stages'] if r['type']=='local_obstacle_discovered']


def test_initial_obstacle_overlap_rejected_without_world_or_reports(geometry):
    point=geometry.nodes[geometry.start]
    box=AxisAlignedBox(tuple(x-.1 for x in point),tuple(x+.1 for x in point))
    environment=ModelAEnv(base(),geometry=geometry)
    with pytest.raises(ValueError):environment.reset(1,obstacles=(box,))
    assert not hasattr(environment,'_world')


def test_optical_only_box_removes_visible_reports_without_changing_catalog(geometry):
    action=geometry.actions[ACTION]
    camera=action['camera_position_m']
    rows=geometry.quality_rows(ACTION)
    pid=next(r['patch_id'] for r in rows if r['model_scope_supported'])
    target=geometry.surface.point(*geometry.patches[pid]['uv_m'])
    center=tuple(.2*a+.8*b for a,b in zip(camera,target))
    box=AxisAlignedBox(tuple(x-.025 for x in center),tuple(x+.025 for x in center))
    changed=geometry.quality_rows(ACTION,(box,))
    affected=next(r for r in changed if r['patch_id']==pid)
    assert affected['geometric_status']=='occluded' and affected['quality_proxy'] is None
    assert not affected['model_scope_supported']
    assert geometry.quality_rows(ACTION)==rows


def test_public_collision_override_rejected(geometry):
    route=geometry.route(geometry.start,ACTION)
    # Through the column centre, using the same public endpoints.
    center=geometry.surface.frame.world((0.,0.,geometry.surface.height/2))
    invalid=Polyline((route.points[0],center,route.points[-1]))
    assert not geometry.route_is_publicly_clear(invalid)
    environment=env(geometry,route_overrides={ACTION:invalid})
    row=step(environment)
    assert row['end_reason']=='analysis_blocked' and row['execution']['failure_reason']=='public_path_rejected'
    assert row['execution']['cost_s']['movement']==0 and not row['reports']


def test_route_refinement_preserves_length_budget_and_obstacle_stop(geometry):
    route=geometry.route(geometry.start,ACTION)
    points=[route.points[0]]
    for a,b in zip(route.points,route.points[1:]):
        points.extend([tuple((x+y)/2 for x,y in zip(a,b)),b])
    fine=Polyline(tuple(points))
    box=obstacle_on_route(geometry)
    old_stop=first_obstacle_stop(route,(box,),.25)
    new_stop=first_obstacle_stop(fine,(box,),.25)
    assert old_stop==pytest.approx(new_stop,abs=1e-12)
    def advance(path):return advance_with_budget(path,budget_s=4.2,speed_m_s=1.5,
        time_multiplier=1.5,request_cost_s=.5)
    old,new=advance(route),advance(fine)
    assert old.total_cost_s==pytest.approx(new.total_cost_s,abs=1e-12)
    assert old.position_m==pytest.approx(new.position_m,abs=1e-12)


def test_pairing_uses_private_slot_not_public_alias_and_retransmission_is_free(geometry):
    first=ModelAEnv(base('.6'),geometry=geometry);second=ModelAEnv(base('.6'),geometry=geometry)
    first.reset(787,episode_id='public-one',execution_uniform_overrides=SUCCESS)
    second.reset(787,episode_id='another-public-alias',execution_uniform_overrides=SUCCESS)
    a,b=step(first),step(second)
    signatures=lambda row:[(r['patch_id'],r['quality'],r['qualification'],r['outcome']) for r in row['reports']]
    assert signatures(a)==signatures(b)
    count=len(first.private_snapshot()['world']['observation_audits'])
    before=first.ledger.infer_snapshot()
    report=records(first,'report')[0]
    receipt=first.deliver(report)
    assert receipt['status']=='duplicate'
    assert first.ledger.infer_snapshot()['posterior']==before['posterior']
    assert len(first.private_snapshot()['world']['observation_audits'])==count
    assert len(records(first,'execution'))==1


def test_policy_action_cannot_supply_private_controls_and_invalid_request_is_free(geometry):
    environment=env(geometry)
    for action in ({'action_id':ACTION,'cell_overrides':{}},{'action_id':'unknown'}, {'action_id':ACTION,'illumination':'0'}):
        with pytest.raises(ValueError):environment.step(action)
    assert environment._step==0 and not records(environment)
    row=step(environment)
    public=json.dumps(row,ensure_ascii=False)
    for forbidden in ('uniform_overrides','source_degraded_override','world_draw_audit','mixture_branch','lower_m'):
        assert forbidden not in public
