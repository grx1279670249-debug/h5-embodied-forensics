"""Independent whole-order diagnostics and public feature cache regressions."""
import copy

import pytest

from forensics.evaluation.bridge_state_eval import evaluate,aggregate
from forensics.sim.bridge_scenarios import fixed_scenario
from forensics.state.bridge_state import BridgeEvidenceState


def small_order():
    """Two surface inspections, two healthy bearing states; B2 unacquired."""
    surfaces=[dict(id=c+':s',component_id=c,kind='plane',width_m=1.,task_kind=kind)
              for c,kind in [('C1','instances'),('C2','instances'),('B1','known_asset'),('B2','known_asset')]]
    task=dict(surfaces=surfaces,quality_threshold=.3,
        attribute_requirements=dict(crack=['width_m','length_m'],bearing_anomaly=['offset_m','gap_m']),
        regions=[dict(id=s['id']+':r',surface_id=s['id'],component_id=s['component_id'],
            task_kind=s['task_kind'],required=True,min_distinct_conditions=1,min_qualified_fraction=.85,
            required_attributes=['offset_m','gap_m'] if s['task_kind']=='known_asset' else ['class_and_extent'],
            samples=[dict(id=s['id']+':p',area_m2=1.)]) for s in surfaces])
    truth=[dict(truth_id='crack',surface_id='C1:s',u_m=.5,v_m=.5,category='crack',
                task_kind='instances',attributes=dict(width_m=.001,length_m=.1))]
    truth.extend(dict(truth_id=b,surface_id=b+':s',u_m=.5,v_m=.5,category='bearing_anomaly',
        task_kind='known_asset',attributes=dict(offset_m=0.,gap_m=0.)) for b in ('B1','B2'))
    def report(t,source):
        return dict(surface_id=t['surface_id'],uv_m=[.5,.5],category=t['category'],sources=[source],
            attributes={key:dict(value=value,status='estimated') for key,value in t['attributes'].items()})
    end=dict(episode_id='order',end_reason='declared_complete',simulated_s=10.,actions=1,
        report=dict(targets=[report(truth[0],'o1')],assets=[report(truth[1],'o1')],
                    region_gaps=[],attribute_gaps=[],completion_assessed=True))
    private=dict(defects=truth,acquisitions=[dict(agent_id='spatial',viewpoint_id=1,
        coverage={c+':s:p':1. for c in ('C1','C2','B1')},
        attribute_evidence=[dict(truth_id=t['truth_id'],observation_id='o1',
                                 measured_properties=list(t['attributes'])) for t in truth[:2]])])
    return task,private,end


def test_order_reports_unseen_bearing_without_erasing_completed_components():
    task,private,end=small_order();result=evaluate(task,private,end)
    assert result['false_completion']
    assert result['work_order']['required_component_count']==4
    assert result['work_order']['qualified_component_count']==3
    assert result['work_order']['unresolved_components']==['B2']
    assert result['task_tracks']['surface_instances']['correct_and_qualified']
    bearing=result['task_tracks']['known_asset_properties']
    assert not bearing['correct_and_qualified']
    assert (bearing['known_asset_count'],bearing['reported_known_asset_count'])==(2,1)
    assert (bearing['required_property_count'],bearing['qualified_property_count'])==(4,2)
    assert bearing['coverage_gaps']==['B2:s:r']
    aggregate_result=aggregate([result])
    assert aggregate_result['task_tracks']['surface_instances']['qualified_episode_rate']==1.
    assert aggregate_result['task_tracks']['known_asset_properties']['qualified_property_rate']==.5
    assert aggregate_result['task_tracks']['known_asset_properties']['denominators']['known_asset_episodes']==2


def test_forged_complete_report_cannot_replace_acquisition_or_property_evidence():
    task,private,end=small_order()
    fabricated=copy.deepcopy(end['report']['assets'][0]);fabricated['surface_id']='B2:s'
    end['report']['assets'].append(fabricated)
    end['report']['region_evidence']=[dict(region_id=r['id'],qualified_fraction=1.) for r in task['regions']]
    result=evaluate(task,private,end)
    assert result['per_component']['B2']['coverage_gaps']==['B2:s:r']
    assert all(e['reason']=='no_actual_measurement_evidence' for e in result['per_component']['B2']['attribute_errors'])
    assert not result['work_order']['all_components_qualified']


def test_absent_reference_state_does_not_remove_bearing_obligation():
    task,private,end=small_order()
    private['defects']=[t for t in private['defects'] if t['truth_id']!='B2']
    result=evaluate(task,private,end)
    bearing=result['task_tracks']['known_asset_properties']
    assert bearing['known_asset_count']==2 and bearing['required_property_count']==4
    assert any(e['reason']=='missing_private_reference_state' for e in bearing['attribute_errors'])


def test_coverage_requires_distinct_actual_conditions_not_duplicate_reports():
    task,private,end=small_order();task['regions'][1]['min_distinct_conditions']=2
    private['acquisitions'].append(copy.deepcopy(private['acquisitions'][0]))
    assert 'C2:s:r' in evaluate(task,private,end)['coverage_gaps']
    private['acquisitions'][-1]['viewpoint_id']=2
    assert 'C2:s:r' not in evaluate(task,private,end)['coverage_gaps']


def test_unmatched_instance_properties_remain_in_denominator():
    task,private,end=small_order();end['report']['targets']=[]
    result=evaluate(task,private,end)['task_tracks']['surface_instances']
    assert result['omissions']==1
    assert (result['required_property_count'],result['qualified_property_count'])==(2,0)


def test_inapplicable_track_and_legacy_diagnostics_have_null_denominators():
    task,private,end=small_order()
    task['regions']=[r for r in task['regions'] if r['task_kind']=='instances']
    private['defects']=[d for d in private['defects'] if d['task_kind']=='instances']
    end['report']['assets']=[]
    result=evaluate(task,private,end)
    assert result['task_tracks']['known_asset_properties']['correct_and_qualified'] is None
    summary=aggregate([result])['task_tracks']['known_asset_properties']
    assert summary['denominators']['applicable_episodes']==0
    assert summary['qualified_property_rate'] is None
    legacy={k:v for k,v in result.items() if k not in {'per_component','task_tracks','region_checks','work_order'}}
    assert aggregate([legacy])['diagnostic_episodes']==0
    assert aggregate([legacy])['work_order']['all_components_qualified_rate'] is None
    assert aggregate([legacy,result])['diagnostic_episodes']==1


def fresh_replay(start,results):
    state=BridgeEvidenceState(start)
    for result in results:
        state.apply(result)
    return state


def test_feature_cache_refreshes_after_real_motion_and_observation():
    env,_,kwargs=fixed_scenario('S01');start=env.reset(13,**kwargs);state=BridgeEvidenceState(start)
    candidate=next(c for c in start['task']['candidates'] if c['mode']=='measure' and
                   c['node_id']!=start['agents'][0]['node_id'])
    before=state.action_features(candidate['id'])
    original_summary=state.region_summary()
    mutated_summary=state.region_summary();mutated_summary[0]['qualified_fraction']=100.
    assert state.region_summary()==original_summary
    result=env.step(dict(action_id=candidate['id'],agent_id=candidate['agent_id']));state.apply(result)
    after=state.action_features(candidate['id'])
    assert before['nominal_path_s']>0 and after['nominal_path_s']==0.
    assert after['visits']==1 and after['remaining_time_s']<before['remaining_time_s']
    assert after['region_qualified_fraction']>before['region_qualified_fraction']
    assert state.action_features_batch()==fresh_replay(start,[result]).action_features_batch()


def test_feature_routes_refresh_after_discovered_blocked_edge():
    env,actions,kwargs=fixed_scenario('S11');start=env.reset(17,**kwargs);state=BridgeEvidenceState(start)
    action=actions[0];before=state.action_features(action['action_id'])
    result=env.step(action)
    assert result['execution']['failure_reason']=='path_blocked'
    state.apply(result)
    after=state.action_features(action['action_id'])
    assert state.agents[0]['known_blocked_edges']
    assert after==fresh_replay(start,[result]).action_features(action['action_id'])
    graph=env._graphs[action['agent_id']];agent=state.agents[0]
    candidate=next(c for c in start['task']['candidates'] if c['id']==action['action_id'])
    path=graph.shortest_path(agent['node_id'],candidate['node_id'],set(agent['known_blocked_edges']))
    assert after['nominal_path_s']==pytest.approx(sum(e.time_s for e in path)) if path is not None else after['nominal_path_s'] is None
    assert before['remaining_time_s']>after['remaining_time_s']


def test_feature_routes_reused_until_public_agent_state_changes(monkeypatch):
    env,_,kwargs=fixed_scenario('S01');start=env.reset(19,**kwargs);state=BridgeEvidenceState(start)
    import forensics.state.bridge_state as module
    original=module.heapq.heappop;calls=[]
    def pop(queue):
        calls.append(1)
        return original(queue)
    monkeypatch.setattr(module.heapq,'heappop',pop)
    first=state.action_features_batch();count=len(calls)
    assert count>0
    assert state.action_features_batch()==first and len(calls)==count
    # Known-edge updates are public feedback, and must invalidate even without
    # an intervening observation (e.g. a consumer applying navigation feedback).
    state.agents[0]['known_blocked_edges'].append(start['task']['nominal_graphs']['ground']['edges'][0]['edge_id'])
    state.action_features_batch()
    assert len(calls)>count


def test_failed_capture_does_not_fill_cached_region_gap():
    env,actions,kwargs=fixed_scenario('S12');start=env.reset(23,**kwargs);state=BridgeEvidenceState(start)
    action=actions[0];before=state.action_features(action['action_id'])
    result=env.step(action);state.apply(result)
    after=state.action_features(action['action_id'])
    assert not result['observations']
    assert after['region_qualified_fraction']==before['region_qualified_fraction']==0.
    assert after['region_gap'] and not state.rule_can_declare()


def test_public_synthetic_priority_is_metadata_not_evidence():
    env,_,kwargs=fixed_scenario('S01');start=env.reset(29,**kwargs)
    initial=BridgeEvidenceState(start);before=initial.report()
    priority=dict(source_kind='synthetic_geometric_priority',zone_ids=['bottom'],overlap_fraction=.5,planning_only=True)
    start['task']['regions'][0]['synthetic_priority']=priority
    state=BridgeEvidenceState(start)
    candidate=next(c for c in start['task']['candidates'] if c['region_id']==start['task']['regions'][0]['id'])
    assert state.action_features(candidate['id'])['synthetic_priority']==priority
    assert state.report()==before and not state.rule_can_declare()
