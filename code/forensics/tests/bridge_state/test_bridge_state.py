"""Acceptance counterexamples for bridge_state.v1. T-037 is a P1 exclusion.

Assertions test physical/semantic outcomes and information invariance. The test
IDs map to the supplied acceptance matrix; passing does not validate H5/H6.
"""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import replace,asdict

import pytest

from forensics.sim.bridge_geometry import (Frame,Solid,Surface,BridgeConfig,build_bridge,IDENTITY)
from forensics.sim.bridge_agents import AgentConfig,platforms
from forensics.sim.bridge_motion import MotionGraph,Node,Edge,build_graph
from forensics.sim.bridge_damage import (count_distribution,latent_risks,make_prior,validate_prior,
    validate_defects,generate_damage,PrivateDefect)
from forensics.sim.bridge_state_env import BridgeStateEnv,BridgeStateConfig
from forensics.sim.bridge_observation import ObservationConfig,ObservationModel
from forensics.sim.bridge_scenarios import fixed_scenario,railing_defect,SCENARIOS
from forensics.evidence.bridge_state_contract import (replay,public_copy,validate_task,validate_result,
    adapt_legacy_prior,surface_distance)
from forensics.evidence.schema import observation_from_dict,observation_to_dict,task_from_dict
from forensics.evidence.structural_prior import StructuralPriorTable,ComponentDamageStatePrior
from forensics.evaluation.bridge_state_eval import evaluate,aggregate,EvaluationConfig
from forensics.state.bridge_state import BridgeEvidenceState
from forensics.scripts.bridge_state import run_episode,split_for_base,load_config

ROOT=Path(__file__).resolve().parents[4]
CODE=ROOT/'code'


@pytest.fixture(scope='module')
def base():
    return BridgeStateEnv(BridgeStateConfig(bridge=BridgeConfig(),agent_ids=('ground',),scope='ground_core',platform_profile='ideal',
        observation=ObservationConfig(ideal=True)),defects=(railing_defect(),))


@pytest.fixture(scope='module')
def mixed():
    return BridgeStateEnv(BridgeStateConfig(bridge=BridgeConfig(),platform_profile='ideal',observation=ObservationConfig(ideal=True)))


@pytest.fixture(scope='module')
def fixed():
    out={}
    for i,sid in enumerate(SCENARIOS):
        env,actions,kwargs=fixed_scenario(sid)
        out[sid]=run_episode(env,100+i,episode_id=f'episode_{i:03d}',actions=actions,reset_kwargs=kwargs)
    return out


def first(env,seed=2,mode='measure',**kwargs):
    e=copy.deepcopy(env);start=e.reset(seed,episode_id='neutral',**kwargs)
    c=next(c for c in start['task']['candidates'] if c['mode']==mode)
    action=dict(action_id=c['id'],agent_id=c['agent_id'])
    return e,start,e.step(action),action


def text_public(result):
    return json.dumps({k:result[k] for k in ('start','results','end')},sort_keys=True)


def test_T001_legacy_sources_unchanged():
    manifest=json.loads((ROOT/'数值模拟/重建交付/2026-10-01/baseline_manifest.json').read_text())
    for rel,digest in manifest.items():
        if rel.endswith('.py'):
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel


def test_T002_real_m2_contract(base):
    _,start,r,_=first(base)
    task=task_from_dict(start['task']['m2_task']);event=observation_from_dict(r['observations'][0]['m2_event'])
    assert task.schema_version==event.schema_version=='m2.v2'
    assert event.detections and event.detections[0].event_id==event.observation_id


def test_T003_public_whitelist(fixed):
    forbidden={'truth_id','true_instance_count','seed','prior_condition','hidden_blocked_edges','detection_truth_ids'}
    def check(value):
        if isinstance(value,dict):
            assert not forbidden.intersection(value)
            for v in value.values():check(v)
        elif isinstance(value,list):
            for v in value:check(v)
    for r in fixed.values():
        check({k:r[k] for k in ('start','results','end')})


def test_T004_candidates_do_not_depend_on_truth(base):
    e=copy.deepcopy(base);a=e.reset(1)['task']['candidates']
    e._provided_defects=();b=e.reset(99)['task']['candidates']
    assert a==b
    e._occluders=(Solid('private','private','box',Frame((40,4,9)),(1,1,1)),)
    assert e.reset(42)['task']['candidates']==a


def test_T005_separate_supervision(base,tmp_path):
    r=run_episode(copy.deepcopy(base),out=tmp_path/'run')
    public=''.join(p.read_text() for p in (tmp_path/'run/public').iterdir())
    assert 'truth_id' not in public and 'seed' not in public
    labels=(tmp_path/'run/private/supervision.jsonl').read_text()
    assert 'new_true_instances' in labels
    assert len(r['results'])>0


def test_T006_prediction_is_not_fact(base):
    e=copy.deepcopy(base);state=BridgeEvidenceState(e.reset(1));before=state.report()
    state.add_prediction({'new_targets':99,'coverage':1.})
    assert state.report()==before


def test_T007_rigid_frames_and_surface_roundtrip(mixed):
    frame=Frame((1,2,3),((0,1,0),(-1,0,0),(0,0,1)))
    assert frame.local(frame.world((4,5,6)))==pytest.approx((4,5,6))
    for s in mixed._geometry.surfaces:
        uv=(s.width*.4,s.height*.6)
        assert s.uv(s.point(*uv))==pytest.approx(uv)


def test_T008_invalid_geometry_rejected():
    for kwargs in ({'width_m':-1},{'deck_top_m':float('nan')},{'cap_height_m':20}):
        with pytest.raises(ValueError):BridgeConfig(**kwargs)
    with pytest.raises(ValueError):Frame(axes=((1,0,0),(1,0,0),(0,0,1)))
    with pytest.raises(ValueError):Frame(axes=((1,0,0),(0,1,0),(0,0,-1)))


def test_T009_continuity_and_support_counts(mixed):
    g=mixed._geometry;cs=g.components
    assert g.config.axes_x==(0,20,40,60,80)
    assert sum(c['kind']=='pier' for c in cs)==3
    assert sum(c['kind']=='column' for c in cs)==6
    assert sum(c['kind']=='generic_bearing' for c in cs)==10
    top=next(s for s in g.solids if s.solid_id=='U01:top')
    assert top.size[0]==81.2 and top.intersects((20,0,9),(20,0,7))


def test_T010_cross_component_occlusion(mixed):
    g=mixed._geometry;t=(39.675,-2.5,6.475)
    assert g.blocked((38.5,-2.5,5.5),t)
    assert not g.blocked((38.5,-2.5,6.2),t)
    assert g.blocked((40,0,10),(40,0,5))


def test_T011_front_endpoint_and_backface():
    cylinder=Solid('c','c','cylinder',Frame(),(1,1,2))
    assert not cylinder.intersects((2,0,0),(1,0,0))
    assert cylinder.intersects((2,0,0),(-1,0,0))
    assert cylinder.intersects((2,0,0),(1,0,0),open_ends=False)


def test_T012_hollow_box_and_underpass(mixed):
    assert not mixed._geometry.blocked((37,0,7.2),(43,0,7.2))
    assert not mixed._geometry.blocked((37,0,2),(43,0,2))


def test_T013_cylinder_seam(mixed):
    s=mixed._geometry.surface('P2_C1:shell')
    assert s.distance_uv((.01,1),(s.width-.01,1))==pytest.approx(.02)
    pub=next(s for s in mixed._task['surfaces'] if s['kind']=='cylinder')
    assert surface_distance(pub,(.01,1),(pub['width_m']-.01,1))==pytest.approx(.02)


def test_T014_ids_stable(base):
    e=copy.deepcopy(base);a=e.reset(1)['task'];b=e.reset(2)['task']
    for key in ('regions','candidates','components','surfaces'):assert a[key]==b[key]


def test_T015_inaccessible_regions_remain(fixed):
    r=fixed['S09'];task=r['start']['task']
    assert any(x['component_id']=='P2_C1' for x in task['regions'])
    assert not any(c['component_id']=='P2_C1' for c in task['candidates'])
    assert any('P2_C1' in x for x in r['metrics']['coverage_gaps'])
    assert not r['metrics']['autonomous_success']


def test_T016_low_prior_not_exemption(fixed):
    r=fixed['S13'];state=BridgeEvidenceState(r['start'])
    assert state.prior['entries'][0]['p_anomaly']==.02
    assert len(state.report()['region_gaps'])==len(r['start']['task']['regions'])


def test_T017_hidden_instances_and_invalid_ids(base):
    s=base._geometry.surfaces;d=railing_defect()
    validate_defects((),s);validate_defects((d,replace(d,truth_id='other',u_m=d.u_m+.02)),s)
    with pytest.raises(ValueError):validate_defects((d,d),s)
    with pytest.raises(ValueError):validate_defects((replace(d,u_m=-1),),s)
    assert len(d.support_uv_m)>1


def test_T018_composite_one_instance(fixed):
    r=fixed['S05']
    assert len(r['private']['defects'])==1
    assert r['private']['defects'][0]['labels']==('spall','exposed_rebar')
    assert len(r['end']['report']['targets'])==1
    assert 'exposed_rebar' in r['end']['report']['targets'][0]['attributes']


def test_T019_material_category_compatibility(mixed):
    d=replace(railing_defect(),surface_id='DECK:top',u_m=40,v_m=4)
    with pytest.raises(ValueError):validate_defects((d,),mixed._geometry.surfaces)
    s=mixed._geometry.surface('P2_B_L:front')
    with pytest.raises(ValueError):replace(d,surface_id=s.surface_id,category='rubber_bulging').validate(s)


def test_T020_multicomponent_generation(mixed):
    found=set()
    for seed in range(20):
        components=sorted({r['component_id'] for r in mixed._task['regions']})
        ds=generate_damage(seed,mixed._geometry.surfaces,mixed._task['regions'],latent_risks(seed,components))
        found|={mixed._geometry.surface(d.surface_id).component_id for d in ds}
    assert {'RAIL_R','P2_C1','P2_C2','P2_B_L','P2_B_R'}<=found
    with pytest.raises(ValueError):generate_damage(2,mixed._geometry.surfaces,mixed._task['regions'],{c:.9 for c in components},float('nan'))


def test_T021_latent_generation_not_truth_encoding():
    risks=latent_risks(1,['a','b']);assert all(0<x<1 for x in risks.values())
    prior=make_prior(1,risks);assert prior==make_prior(1,risks,truth_counts={'a':100,'b':0})
    assert all('DS' not in json.dumps(p) for p in prior['entries'])


def test_T022_legacy_prior_loss_aware_adapter():
    old=StructuralPriorTable('t',(ComponentDamageStatePrior('a',(.2,.2,.2,.2,.2)),))
    new=adapt_legacy_prior(old)
    assert new['entries'][0]['p_anomaly']==.8
    assert new['entries'][0]['miss_consequence_weight'] is None
    assert new['entries'][0]['count_given_positive'] is None
    assert StructuralPriorTable.from_dict(old.to_dict())==old


def test_T023_prior_conditions_and_validation():
    for mode in ('disabled','uniform','informative','miscalibrated'):
        p=make_prior(5,{'a':.6},mode);validate_prior(p,{'a'})
        assert json.dumps(mode) not in json.dumps(p)
    bad=make_prior(1,{'a':.5});bad['entries'][0]['p_anomaly']=0
    with pytest.raises(ValueError):validate_prior(bad,{'a'})
    upper=make_prior(1,{'a':.5},'oracle_upper_bound',{'a':3})
    validate_prior(upper,{'a'},privileged=True)
    assert upper['entries'][0]['count_probabilities'][3]==1


def test_T024_prior_swap_sensor_invariant(base):
    _,_,a,_=first(base,prior_mode='informative');_,_,b,_=first(base,prior_mode='miscalibrated')
    assert a==b


def test_T025_agent_stream_isolation(mixed):
    e=copy.deepcopy(mixed);s=e.reset(8);ground=next(c for c in s['task']['candidates'] if c['agent_id']=='ground');spatial=next(c for c in s['task']['candidates'] if c['agent_id']=='spatial')
    ga={'action_id':ground['id'],'agent_id':'ground'};sa={'action_id':spatial['id'],'agent_id':'spatial'}
    a=e.step(ga);e.reset(8);e.step(sa);b=e.step(ga)
    assert a['execution']['elapsed_s']==b['execution']['elapsed_s']
    da=a['observations'][0]['m2_event']['detections'];db=b['observations'][0]['m2_event']['detections']
    assert [(x['category'],x['x_est'],x['y_est']) for x in da]==[(x['category'],x['x_est'],x['y_est']) for x in db]


def test_T026_single_and_double_platforms():
    for ids in (('ground',),('spatial',),('ground','spatial')):
        e=BridgeStateEnv(BridgeStateConfig(agent_ids=ids));s=e.reset(3)
        assert {a['id'] for a in s['agents']}==set(ids)
    legacy=platforms(('spatial',),'legacy_penalty')[0]
    assert legacy.time_multiplier==2.5 and legacy.quality_multiplier==.7


def test_T027_graph_detour_and_layers(base):
    nodes={n:Node(n,p,'deck') for n,p in [('a',(0,0,0)),('b',(0,3,0)),('c',(1,3,0)),('d',(1,0,0))]}
    edges={a+b:Edge(a+b,a,b,l,l) for a,b,l in [('a','b',3),('b','c',1),('c','d',3)]}
    graph=MotionGraph(nodes,edges,'a')
    assert sum(e.length_m for e in graph.shortest_path('a','d'))==7
    assert base._graphs['ground'].shortest_path(base._graphs['ground'].start,'ground:under0') is None


def test_T028_whole_path_and_envelope():
    obstacle=Solid('x','x','box',Frame(),(1,1,1))
    assert obstacle.intersects((-2,0,0),(2,0,0),open_ends=False)
    walls=[Solid(str(x),str(x),'box',Frame((x,0,0)),(.2,4,4)) for x in (-.3,.3)]
    assert not any(w.intersects((0,-1,0),(0,1,0)) for w in walls)
    assert any(w.intersects((0,-1,0),(0,1,0),margin=.25,open_ends=False) for w in walls)


def test_T029_hidden_obstacle_feedback(fixed):
    r=fixed['S11'];assert not r['start']['agents'][0]['known_blocked_edges']
    ex=r['results'][0]['execution'];assert ex['failure_reason']=='path_blocked'
    assert len(r['results'][0]['agents'][0]['known_blocked_edges'])==1


def test_T030_camera_workspace():
    a=replace(platforms(('ground',),'ideal')[0],camera_reach_m=.1)
    e=BridgeStateEnv(BridgeStateConfig(scope='ground_core'),defects=(),agent_overrides=(a,))
    s=e.reset(1);assert s['task']['candidates']==[]
    assert not BridgeEvidenceState(s).rule_can_declare()


def test_T031_failure_endpoint_cost(fixed):
    ex=fixed['S11']['results'][0]['execution']
    assert ex['actual_node']!=ex['requested_node'] and ex['elapsed_s']>0
    assert len(ex['traversed_edges'])==1 and ex['distance_m']>0


def test_T032_three_execution_states(fixed):
    empty=fixed['S01']['results'][0];failed=fixed['S12']['results'][0];bad=fixed['S15']['results'][0]
    assert empty['observations'] and not empty['observations'][0]['m2_event']['detections']
    assert failed['execution']['navigation_success'] and not failed['execution']['acquisition_success']
    assert not failed['observations'] and failed['execution']['evidence_assessment_status']=='not_assessed'
    assert bad['execution']['acquisition_success'] and bad['execution']['evidence_assessment_status']=='insufficient'


def test_T033_reset_protocol(base):
    from forensics.sim.bridge_surface import BridgeSurfaceEnv
    assert BridgeSurfaceEnv().reset(1).step_index==0
    s=copy.deepcopy(base).reset(1);assert s['observations']==[]
    assert BridgeEvidenceState(s).cost_s==0


def test_T034_phase_budgets(fixed):
    r=fixed['S16'];ex=r['results'][0]['execution']
    assert r['end']['end_reason']=='budget_exhausted' and not r['results'][0]['observations']
    assert ex['elapsed_s']==sum(ex['cost_s'].values())<=.01
    assert r['wall_clock_s']>=0 and 'wall_clock_s' not in ex


def test_T035_invalid_action_no_execution(base):
    e=copy.deepcopy(base);s=e.reset(1)
    for a in ({'action_id':'absent','agent_id':'ground'}, {'action_id':s['task']['candidates'][0]['id'],'agent_id':'spatial'},
              {'action_id':s['task']['candidates'][0]['id'],'agent_id':'ground','mode':'illegal'}):
        with pytest.raises(ValueError):e.step(a)
    assert e._step==0 and e._elapsed==0
    r=run_episode(copy.deepcopy(base),actions=[{'action_id':'absent','agent_id':'ground'}]*10)
    assert r['end']['end_reason']=='execution_error' and r['end']['actions']==0


def test_T036_terminal_ownership(base):
    e=copy.deepcopy(base);s=e.reset(1);state=BridgeEvidenceState(s)
    end=e.finish('declared_complete',state.report())
    assert 'false_completion' not in end
    assert evaluate(s['task'],e._evaluation_snapshot(),end)['false_completion']
    with pytest.raises(RuntimeError):e.step({'action_id':s['task']['candidates'][0]['id'],'agent_id':'ground'})
    e.reset(2);assert e.finish('transferred',{})['end_reason']=='transferred'


def test_T038_observation_response(base):
    e=copy.deepcopy(base);e.reset(2);model=e._sensor;model.config=ObservationConfig()
    d=railing_defect();near=model.detect_probability(d,.8,1.,1.,'measure',1.)
    far=model.detect_probability(d,.8,1.,5.,'measure',1.)
    assert near>far>0
    assert model.detect_probability(d,.8,0.,1.,'measure',1.)==0
    assert model.detect_probability(replace(d,attributes={'width_m':.0001}),.8,1,1,'measure',1)<near


def test_T039_discovery_and_property_modes(base):
    _,_,survey,_=first(base,mode='survey');_,_,measure,_=first(base)
    ds=next(iter(survey['observations'][0]['detection_details'].values()))
    dm=next(iter(measure['observations'][0]['detection_details'].values()))
    assert ds['attributes']['width_m']['status']=='unknown'
    assert dm['attributes']['width_m']['status']=='estimated'


def test_T040_bearing_reference(fixed):
    records=[d for r in fixed['S06']['results'] for o in r['observations'] for d in o['detection_details'].values() if d['surface_id']=='P2_B_L:front']
    assert records and any(not d['reference_observed'] for d in records)
    for d in records:
        if not d['reference_observed']:
            assert d['attributes']['offset_m']['status']=='not_observable'
            assert d['attributes']['offset_m']['value'] is None


def test_T041_false_cues_supported_by_current_view(fixed):
    r=fixed['S17'];assert not r['private']['defects']
    detections=[d for x in r['results'] for o in x['observations'] for d in o['m2_event']['detections']]
    assert detections and all(d['coordinate_frame']=='RAIL_R:inner:uv' for d in detections)
    assert all(d['quality_proxy']>0 for d in detections)


def test_T042_true_and_estimated_pose(base):
    e=copy.deepcopy(base)
    e._agents=(replace(e._agents[0],pose_bias_std_m=.03),)
    _,_,r,_=first(e)
    e,start,result,_=first(e)
    assert result['observations'][0]['m2_event']['sensor_pose']['position']!=e._audit[0]['actual_camera_position_m']


def test_T043_persistent_error_no_false_precision(base):
    e=copy.deepcopy(base);e._agents=(replace(e._agents[0],sensor_bias_std_m=.02),)
    e,s,r,action=first(e);state=BridgeEvidenceState(s);state.apply(r)
    before=state.report()['targets'][0]['position_std_m']
    state.apply(e.step(action));after=state.report()['targets'][0]['position_std_m']
    assert after==before and min(after)>.019
    assert len(state.report()['targets'][0]['sources'])==2


def test_T044_score_and_uncertainty_basis(base):
    _,_,r,_=first(base);d=r['observations'][0]['m2_event']['detections'][0]
    assert 'uncalibrated' in d['confidence_basis']
    assert d['confidence']!=d['quality_proxy'] and d['position_std'] is not None


def test_T045_coverage_independent_of_damage(base):
    _,_,r,_=first(base);e=copy.deepcopy(base);e._provided_defects=()
    _,_,empty,_=first(e)
    assert r['observations'][0]['m2_event']['regions']==empty['observations'][0]['m2_event']['regions']


def test_T046_no_fake_images(fixed):
    for r in fixed.values():
        for step in r['results']:
            for obs in step['observations']:
                assert obs['observation_kind']=='synthetic_state' and obs['image'] is None
                assert '.jpg' not in json.dumps(obs)


def test_T047_detached_and_finite(base):
    e=copy.deepcopy(base);s=e.reset(1);s['task']['regions'][0]['required']=False
    assert e.reset(1)['task']['regions'][0]['required']
    with pytest.raises(ValueError):public_copy({'x':float('nan')})
    with pytest.raises(ValueError):public_copy({'x':float('inf')})


def test_T048_detection_ids_not_truth(base):
    _,_,a,_=first(base);e=copy.deepcopy(base);e._provided_defects=(replace(railing_defect(),truth_id='completely_renamed'),)
    _,_,b,_=first(e);assert a==b


def test_T049_m2_projection_and_new_replay(base,fixed):
    _,s,r,_=first(base);data=r['observations'][0]['m2_event']
    assert public_copy(observation_to_dict(observation_from_dict(data)))==data
    assert replay(s['task'],[r])['executions']==1
    assert replay(fixed['S12']['start']['task'],fixed['S12']['results'])['observations']==0


def test_T050_consumer_only_reads_public_contract(fixed):
    path=CODE/'forensics/state/bridge_state.py';tree=ast.parse(path.read_text())
    assert not any(isinstance(n,ast.ImportFrom) and n.module and ('.sim' in n.module or '.evaluation' in n.module) for n in ast.walk(tree))
    r=fixed['S01'];state=BridgeEvidenceState(r['start'])
    assert not state.events
    for event in r['results']:state.apply(event)
    assert state.events and all(not x['insufficient'] for x in state.region_summary())


def test_T051_parameter_roles(base):
    start=copy.deepcopy(base).reset(1);a=BridgeEvidenceState(start,association_radius_m=.5,sample_attribution_radius_m=.02)
    assert a.association_radius!=a.sample_radius!=EvaluationConfig().match_tolerance_m
    assert base.config.min_target_gap_m!=a.association_radius


def test_T052_baseline_not_calibrated(base):
    e=copy.deepcopy(base);s=e.reset(1);state=BridgeEvidenceState(s)
    assert not state.report()['calibrated'] and not state.rule_can_declare()
    assert state.report()['completion_assessed'] is False


def test_T053_action_specific_public_features(base):
    e=copy.deepcopy(base);s=e.reset(1);state=BridgeEvidenceState(s)
    fs=[state.action_features(c['id']) for c in s['task']['candidates'][:3]]
    assert len({f['mode'] for f in fs})==3
    assert all(f['nominal_path_s'] is not None for f in fs)
    assert all('true' not in k and 'future' not in k for f in fs for k in f)


def test_T054_cross_process_determinism(tmp_path):
    script="from forensics.sim.bridge_state_env import *;import json,hashlib;e=BridgeStateEnv(BridgeStateConfig(agent_ids=('ground',),scope='ground_core'));s=e.reset(12);c=s['task']['candidates'][0];r=e.step({'action_id':c['id'],'agent_id':c['agent_id']});print(hashlib.sha256(json.dumps([s,r],sort_keys=True).encode()).hexdigest())"
    env={**os.environ,'PYTHONPATH':str(CODE),'PYTHONDONTWRITEBYTECODE':'1'}
    a=subprocess.check_output([sys.executable,'-c',script],cwd=tmp_path,env=env)
    b=subprocess.check_output([sys.executable,'-c',script],cwd=tmp_path,env=env)
    assert a==b


def test_T055_event_tape_stable(fixed):
    r=fixed['S03'];tape=copy.deepcopy(r['results']);a=BridgeEvidenceState(r['start']);b=BridgeEvidenceState(r['start'])
    a.apply(tape[0])
    for e in tape:b.apply(e)
    assert tape==r['results'] and len(a.events)<len(b.events)
    bad=copy.deepcopy(tape);bad[0]['execution']['step_index']=5
    with pytest.raises(ValueError):replay(r['start']['task'],bad)


def test_T056_neutral_logs(base,tmp_path):
    r=run_episode(copy.deepcopy(base),out=tmp_path/'neutral')
    public=''.join(p.read_text() for p in (tmp_path/'neutral/public').iterdir())
    assert 'informative' not in public and 'oracle_upper_bound' not in public
    assert (tmp_path/'neutral/private/truth.json').exists()


def test_T057_count_cancellation_and_matching(fixed):
    r=fixed['S04'];end=copy.deepcopy(r['end']);end['end_reason']='declared_complete'
    assert len(end['report']['targets'])==2
    end['report']['targets'][0]['uv_m']=[70.,.5]
    metric=evaluate(r['start']['task'],r['private'],end)
    assert metric['true_instance_count']==metric['reported_instance_count']==2
    assert metric['omissions']==1 and metric['false_positives']==1 and metric['false_completion']
    end['report']['targets'][0]['uv_m']=end['report']['targets'][1]['uv_m']
    tight=EvaluationConfig(match_tolerance_m=.05)
    metric=evaluate(r['start']['task'],r['private'],end,tight)
    assert metric['duplicate_counts']==1
    end=copy.deepcopy(r['end']);end['end_reason']='declared_complete'
    p=end['report']['targets'][0];p['uv_m'][0]=sum(t['uv_m'][0] for t in end['report']['targets'])/2
    end['report']['targets']=[p]
    metric=evaluate(r['start']['task'],r['private'],end)
    assert metric['merge_diagnostics']==1 and metric['omissions']==1


def test_T058_correct_count_insufficient_evidence(fixed):
    r=fixed['S02'];private=copy.deepcopy(r['private']);private['acquisitions']=[]
    end=copy.deepcopy(r['end']);end['end_reason']='declared_complete'
    metric=evaluate(r['start']['task'],private,end)
    assert metric['true_instance_count']==metric['reported_instance_count']==1
    assert metric['false_completion'] and metric['coverage_gaps']


def test_T059_denominators_and_abstention(fixed):
    r=copy.deepcopy(fixed['S15']['metrics']);r.update(end_reason='transferred',declared_complete=False,false_completion=False,autonomous_success=False,strong_negative_declaration=False,false_strong_negative=False)
    result=aggregate([r,r])
    assert result['false_completion_conditional'] is None
    assert result['autonomous_success_rate']==0 and result['end_reason_rates']['transferred']==1
    assert sum(result['end_reason_rates'].values())==1


def test_T060_scene_level_split_stable():
    a={i:split_for_base(f'base_{i}') for i in range(100)}
    b={i:split_for_base(f'base_{i}') for i in reversed(range(100))}
    assert a==b and set(a.values())=={'train','selection','calibration','test'}


def test_T061_no_rendering_dependency(tmp_path):
    script="import sys\nclass Guard:\n def find_spec(self,fullname,*args):\n  if fullname.split('.')[0] in {'matplotlib','torch','bpy','pxr','rclpy'}:raise RuntimeError(fullname)\nsys.meta_path.insert(0,Guard())\nfrom forensics.sim.bridge_state_env import *\ne=BridgeStateEnv(BridgeStateConfig(agent_ids=('ground',),scope='ground_core'));assert e.reset(1)['observations']==[]"
    subprocess.run([sys.executable,'-c',script],env={**os.environ,'PYTHONPATH':str(CODE),'PYTHONDONTWRITEBYTECODE':'1'},cwd=tmp_path,check=True)


def test_T062_portable_cli(tmp_path):
    subprocess.run([sys.executable,str(CODE/'run_bridge_state.py'),'generate','--config',str(CODE/'forensics/configs/bridge_state/ground_core.json'),'--out',str(tmp_path/'generated')],cwd=tmp_path,check=True,capture_output=True)
    assert (tmp_path/'generated/public/start.json').exists()


def test_T063_fixed_scenarios_execute(fixed):
    assert set(fixed)==set(SCENARIOS)
    for r in fixed.values():
        assert r['end']['end_reason'] in {'transferred','declared_complete','budget_exhausted','execution_error'}
        assert r['metrics']['simulated_s']<=r['start']['task']['time_budget_s']
        replay(r['start']['task'],r['results'])


def test_T064_documentation_and_entrypoints():
    docs=CODE/'forensics/docs/bridge_state'
    for name in ('README.md','repository_audit.md','assumptions.md','change_log.md','known_limitations.md','field_mapping.md'):
        assert (docs/name).is_file(),name
    assert (CODE/'run_bridge_state.py').is_file()


def test_quantity_prior_preserves_multiple_possible_counts():
    for p in (.02,.5,.98):
        d=count_distribution(p);assert sum(d)==pytest.approx(1)
        assert d[0]==pytest.approx(1-p) and all(v>0 for v in d)
    assert count_distribution(.5,1.)!=count_distribution(.5,4.)


def test_empty_candidate_task_is_not_success():
    e,actions,kw=fixed_scenario('S18');start=e.reset(1);task=copy.deepcopy(start['task']);task['candidates']=[];task['m2_task']=None
    validate_task(task);start['task']=task
    assert not BridgeEvidenceState(start).rule_can_declare()


def test_prior_correlation_shared_latent_not_same_outcome():
    risks=[latent_risks(i,['a','b']) for i in range(500)]
    ma=sum(x['a'] for x in risks)/500;mb=sum(x['b'] for x in risks)/500
    covariance=sum((x['a']-ma)*(x['b']-mb) for x in risks)/500
    assert covariance>.005 and any(abs(x['a']-x['b'])>.2 for x in risks)


def test_property_guess_requires_actual_measurement(fixed):
    r=fixed['S02'];end=copy.deepcopy(r['end']);private=copy.deepcopy(r['private']);end['end_reason']='declared_complete'
    for audit in private['acquisitions']:
        for entry in audit['attribute_evidence']:entry['measured_properties']=[]
    result=evaluate(r['start']['task'],private,end)
    assert result['false_completion'] and result['attribute_errors']
    assert any(x['reason']=='no_actual_measurement_evidence' for x in result['attribute_errors'])


def test_consumer_region_order_and_episode_identity(base):
    e,s,r,action=first(base);a=BridgeEvidenceState(s);b=BridgeEvidenceState(s)
    shuffled=copy.deepcopy(r);shuffled['observations'][0]['m2_event']['regions'].reverse()
    a.apply(r);b.apply(shuffled);assert a.report()==b.report()
    wrong=copy.deepcopy(r);wrong['execution']['episode_id']='other'
    with pytest.raises(ValueError):BridgeEvidenceState(s).apply(wrong)


def test_wrong_class_does_not_reveal_true_attribute_schema(base):
    e=copy.deepcopy(base);e.config=replace(e.config,observation=ObservationConfig(ideal=False,recall=1.,confusion=1.,persistent_clutter=0.,transient_false_positive=0.,difficult_region_probability=0.))
    observed=[]
    for seed in range(10):
        _,_,r,_=first(e,seed=seed)
        for o in r['observations']:
            for d in o['m2_event']['detections']:
                fields=o['detection_details'][d['observation_id']]['attributes']
                assert d['category']!='crack'
                assert 'width_m' not in fields
                observed.append(d)
    assert observed


@pytest.mark.parametrize('sid',list(SCENARIOS))
def test_functional_scenario_expected_behavior(fixed,sid):
    from forensics.scripts.verify_bridge_state_delivery import check_fixed
    assert check_fixed(sid,fixed[sid]),sid


def test_sample_density_preserves_partial_occlusion():
    from forensics.scripts.verify_bridge_state_delivery import sampling_sensitivity
    result=sampling_sensitivity()
    assert result['center_visible']
    assert all(r['visible_area_fraction']<1 for r in result['rows'])


def test_known_asset_prior_does_not_invent_unknown_instances(mixed):
    s=copy.deepcopy(mixed).reset(1)
    for p in s['prior']['entries']:
        if p['component_id'] in {'P2_B_L','P2_B_R'}:
            assert len(p['count_probabilities'])==2
            assert p['count_scope']=='anomalous_known_asset_indicator'
        else:
            assert len(p['count_probabilities'])>2 and p['count_scope']=='unknown_surface_instances'


def test_observation_family_can_change_without_world_or_policy_change(base):
    _,start,a,_=first(base)
    alternate=copy.deepcopy(base);alternate.config=replace(alternate.config,observation=ObservationConfig(family='exponential',ideal=True))
    e,s,b,_=first(alternate)
    assert start['task']==s['task']
    assert a['observations'][0]['m2_event']['regions']!=b['observations'][0]['m2_event']['regions']
    assert e._defects==base._provided_defects


def test_first_spatial_cost_exactly_matches_cumulative(mixed):
    e=copy.deepcopy(mixed);s=e.reset(1000)
    c=next(c for c in s['task']['candidates'] if c['agent_id']=='spatial' and c['mode']=='measure')
    r=e.step({'action_id':c['id'],'agent_id':'spatial'})
    assert r['execution']['cumulative_s']==r['execution']['elapsed_s']
    assert r['execution']['elapsed_s']==sum(r['execution']['cost_s'].values())


def test_runner_does_not_swallow_internal_contract_failure(base,monkeypatch):
    e=copy.deepcopy(base)
    def broken(action):raise ValueError('internal contract failure')
    monkeypatch.setattr(e,'step',broken)
    with pytest.raises(ValueError,match='internal contract failure'):run_episode(e)
