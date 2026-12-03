"""Analytic fixtures for mixed-task evaluation; no simulator or policy."""
from copy import deepcopy
from collections import Counter
import math
import pytest

from forensics.evaluation.h5_mixed_evaluation import (
    EvaluationConfig, EvaluationError, match_inventory_instances,
    surface_distance, _position_loss, _residual_summary, score_episode,
    _canonical_hash, _pose_key,
)


def surfaces():
    return {'cylinder': dict(surface_id='cylinder', kind='cylinder', periodic_u=True,
                             width_m=2., height_m=3.),
            'plane': dict(surface_id='plane', kind='plane', periodic_u=False,
                          width_m=2., height_m=3.)}


def instance(identity, uv, *, truth=False, category='crack', surface='plane'):
    return {('truth_id' if truth else 'track_id'): identity,
            'surface_id': surface, 'category': category, 'uv_m': list(uv), 'attributes': {}}


def test_periodic_surface_distance_wraps_only_the_cylinder_coordinate():
    s=surfaces()
    assert surface_distance(s['cylinder'], [.01, 1.], [1.99, 1.]) == pytest.approx(.02)
    assert surface_distance(s['plane'], [.01, 1.], [1.99, 1.]) == pytest.approx(1.98)
    with pytest.raises(EvaluationError):
        surface_distance(dict(s['plane'], periodic_u=True), [.01, 1.], [1.99, 1.])


def test_inventory_matching_respects_surface_category_and_periodic_location():
    truth=[instance('true', [.01, 1.], truth=True, surface='cylinder')]
    predictions=[instance('wrap', [1.99, 1.], surface='cylinder'),
                 instance('wrong_class', [.01, 1.], category='spall', surface='cylinder'),
                 instance('wrong_surface', [.01, 1.])]
    assert match_inventory_instances(truth, predictions, surfaces()) == {0: 0}


def test_matching_uses_augmenting_paths_instead_of_greedy_nearest_only():
    truth=[instance('left', [0., 1.], truth=True), instance('right', [.07, 1.], truth=True)]
    predictions=[instance('A', [.03, 1.]), instance('B', [0., 1.])]
    assert match_inventory_instances(truth, predictions, surfaces()) == {1: 0, 0: 1}


def test_matching_is_stable_under_record_order_changes():
    truth=[instance('left', [0., 1.], truth=True), instance('right', [.07, 1.], truth=True)]
    predictions=[instance('A', [.03, 1.]), instance('B', [0., 1.])]
    def names(t, p):
        return {p[i]['track_id']: t[j]['truth_id']
                for i, j in match_inventory_instances(t, p, surfaces()).items()}
    assert names(truth, predictions) == names(truth[::-1], predictions[::-1])


@pytest.mark.parametrize('side', ['truth', 'predictions'])
def test_duplicate_instance_id_cannot_increase_matching_denominator(side):
    truth=[instance('true', [0., 1.], truth=True)]
    predictions=[instance('track', [0., 1.])]
    (truth if side=='truth' else predictions).append(deepcopy((truth if side=='truth' else predictions)[0]))
    with pytest.raises(EvaluationError):match_inventory_instances(truth, predictions, surfaces())


@pytest.mark.parametrize('tolerance', [0., -.01, float('inf'), float('nan'), True])
def test_matching_tolerance_is_a_positive_finite_evaluation_parameter(tolerance):
    with pytest.raises(EvaluationError):EvaluationConfig(tolerance)


def test_position_brier_preserves_area_and_position_weighting():
    probabilities={'a': .2, 'b': .4};truth={'a': {'b': True}, 'b': {'b': False}}
    areas={'a': 1., 'b': 3.}
    full=_position_loss({'a', 'b'}, probabilities, truth, areas)
    assert full['area_brier'] == pytest.approx(.28)
    assert full['position_brier'] == pytest.approx(.4)
    assert _position_loss({'a'}, probabilities, truth, areas)['area_brier'] == pytest.approx(.64)
    assert _position_loss(set(), probabilities, truth, areas)['area_brier'] is None


def test_raw_signed_residual_summary_keeps_negative_errors_and_empty_denominators():
    value=_residual_summary([-.01, .02])
    assert value['signed_bias'] == pytest.approx(.005)
    assert value['mae'] == pytest.approx(.015)
    assert value['rmse'] == pytest.approx(math.sqrt(.00025))
    assert _residual_summary([]) == {'compared_values': 0, 'signed_bias': None, 'mae': None, 'rmse': None}


def mixed_fixture():
    """Small hand-authored physical tape; only the separate public consumer runs."""
    from forensics.state.h5_mixed_state import MixedEvidenceState
    requirements={'crack':['length_m','width_m'],'spall':['area_m2','exposed_rebar'],'rust':['area_m2']}
    registry={};patches={};surface_map={};actions={};nodes={'n0':[0.,0.,0.]}
    components={};worlds={};inventory={};bearings={}
    for i,cid in enumerate(('C1','C2')):
        sid=cid+':shell';pid=cid+':p0'
        surface_map[sid]=dict(surface_id=sid,kind='cylinder',periodic_u=True,width_m=2.,height_m=3.)
        patch=dict(id=pid,surface_id=sid,uv_m=[.5,1.],area_m2=1.)
        patches[pid]=patch
        for kind in ('severe','inventory'):
            tid=kind+':'+cid
            registry[tid]=dict(task_id=tid,task_kind=kind,component_id=cid,scope_ref=tid+':scope',
                surface_id=sid,surface=surface_map[sid],patches={pid:patch},full_scope_patch_ids=[pid],
                supported_patch_ids=[pid],unsupported_patch_ids=[],quality_min_inclusive=.8,
                required_properties=deepcopy(requirements) if kind=='inventory' else [],
                reference_id=None,property_contracts={},semantic_declaration='synthetic fixture')
        components[cid]=dict(component_id=cid,status='ready',current=True,reports=[],report_counts={pid:0},
            posterior={'status':'ok','patches':{pid:{'event':.1}},'global':{'any_event':.1}},
            prior_sha256='fixed_'+cid)
        worlds[cid]=dict(cells={pid:dict(b=cid=='C1',e=True,m=False)},observation_audits=[])
        inventory[cid]=dict(instances=([dict(truth_id='private_crack',component_id=cid,surface_id=sid,
            category='crack',uv_m=[.5,1.],attributes={'length_m':.2,'width_m':.001})] if cid=='C1' else []))
    for n in range(1,5):
        cid='B'+str(n);sid=cid+':front';reference=cid+':ped';pid=cid+':p0';tid='bearing:'+cid
        surface_map[sid]=dict(surface_id=sid,kind='plane',periodic_u=False,width_m=1.,height_m=1.)
        surface_map[reference]=dict(surface_id=reference,kind='plane',periodic_u=False,width_m=1.,height_m=1.)
        patch=dict(id=pid,surface_id=sid,uv_m=[.5,.5],area_m2=1.);patches[pid]=patch
        contracts={name:dict(unit='m',axis='world_y_positive' if name=='offset_m' else 'world_z_positive',
                            nominal_value=0.,reference_id=reference) for name in ('offset_m','gap_m')}
        registry[tid]=dict(task_id=tid,task_kind='bearing',component_id=cid,scope_ref=tid+':scope',
            surface_id=sid,surface=surface_map[sid],patches={pid:patch},full_scope_patch_ids=[pid],
            supported_patch_ids=[pid],unsupported_patch_ids=[],quality_min_inclusive=.6,
            required_properties=['offset_m','gap_m'],reference_id=reference,property_contracts=contracts,
            semantic_declaration='synthetic relative fixture')
        bearings[cid]=dict(offset_m=.01,gap_m=.002,reference_id=reference)
    for index,(tid,entry) in enumerate(registry.items()):
        node='n'+str(index);nodes[node]=[float(index),0.,0.]
        action=dict(action_id=tid+'::view',task_id=tid,task_kind=entry['task_kind'],component_id=entry['component_id'],
            node_id=node,platform_position_m=nodes[node],camera_position_m=[float(index),0.,1.],forward=[1.,0.,0.],
            qualified_patch_ids=list(entry['patches']),phase_costs=dict(request_checks=.5,preparation=.3,
            acquisition=4. if entry['task_kind']=='bearing' else 2.,processing=.8 if entry['task_kind']=='bearing' else .4))
        action['pose_group_id']=_pose_key(action);actions[action['action_id']]=action
    edges=[]
    for i in range(len(nodes)-1):
        for a,b in [('n'+str(i),'n'+str(i+1)),('n'+str(i+1),'n'+str(i))]:
            edges.append(dict(start=a,end=b,length_m=1.))
    task=dict(registry=registry,surfaces=surface_map,patches=patches,actions=actions,observation_contract={},severe_observation_contract={},
        max_actions=10000,time_budget_s=2000.,execution_parameters=dict(speed_m_s=1.5,time_multiplier=1.5),
        request_caps=dict(per_task_camera_pose=3),nominal_graph=dict(nodes=[dict(id=n,position_m=p) for n,p in nodes.items()],edges=edges,one_start=True,start='n0'))
    state=MixedEvidenceState(registry,surfaces=surface_map,patches=patches)
    private=dict(worlds=worlds,inventory=inventory,bearings=bearings,mixed_world={'config':{}},observation_audits=[])
    tape=[];poses={};task_poses={};position=nodes['n0'];node='n0';elapsed=0.;eid='fixture'
    profile=_canonical_hash(dict(task_registry=registry,observation_contract={},severe_observation_contract={},
                                source_id='visual_0',kind='typed_current_capture_only'))

    def snapshot():
        obs=[o for step in tape for o in step['observations']]
        value=dict(episode_id=eid,components=deepcopy(components),typed_state=state.snapshot(),blocked_task_ids=[],
            agent=dict(id='spatial',node_id=node,actual_position_m=list(position)),
            execution=dict(requests_used=len(tape),max_requests=10000,remaining_requests=10000-len(tape),
                elapsed_s=elapsed,time_budget_s=2000.,remaining_budget_s=2000.-elapsed,
                pose_attempts=dict(poses),task_pose_attempts=dict(task_poses),
                last_task_id=tape[-1]['execution']['task_id'] if tape else None),
            factual_projection=dict(executions=len(tape),cost_s=elapsed,accepted_observation_ids=[o['id'] for o in obs],
                accepted_capture_roots=[o['capture_root'] for o in obs],
                observation_counts_by_task=dict(Counter(o['task_id'] for o in obs)),
                blocked_task_ids=[],global_execution_blocked=False,issues=[],source_semantics='one visual source'),
            task_status=dict(full_task_complete=False,completion_claim=None,bridge_event_probability=None))
        value['snapshot_id']='fixture:'+_canonical_hash(value)
        return value

    public=dict(episode_id=eid,run_status='PASS',start=dict(episode_id=eid,task=task,snapshot=snapshot()),actions=tape)

    def append(tid, *, detections=None, measurements=None, capture_success=True):
        nonlocal position,node,elapsed
        entry=registry[tid];action=actions[tid+'::view'];index=len(tape)+1;exid=eid+f':exec{index:04d}'
        capture=exid+':capture';processing=capture+':processing';observations=[];reports=[]
        start=int(node[1:]);finish=int(action['node_id'][1:]);direction=1 if finish>=start else -1
        traversed=['n'+str(n) for n in range(start,finish+direction,direction)]
        distance=float(abs(finish-start));position=action['platform_position_m'];node=action['node_id']
        costs=dict(action['phase_costs'],movement=distance)
        if not capture_success:costs['processing']=0.
        elapsed+=sum(costs.values());pose=action['pose_group_id'];poses[pose]=poses.get(pose,0)+1
        task_pose=tid+'|'+pose;task_poses[task_pose]=task_poses.get(task_pose,0)+1
        coverage=[dict(patch_id=p,status='observed',quality=.9) for p in entry['patches']] if capture_success else []
        if capture_success:
            obs=dict(schema_version='h5.mixed_observation.v1',id=processing+':observation',task_id=tid,task_kind=entry['task_kind'],
                component_id=entry['component_id'],scope_ref=entry['scope_ref'],source_id='visual_0',execution_id=exid,
                capture_root=capture,processing_id=processing,processing_profile=profile,status='completed',coverage=coverage,
                detections=deepcopy(detections or []),measurements=deepcopy(measurements or {}),reports=[])
            if entry['task_kind']=='severe':
                cid=entry['component_id'];pid=next(iter(entry['patches']))
                report=dict(kind='report',id=processing+':report000',component_id=cid,processing_id=processing,capture_root=capture,
                    scope_ref=entry['scope_ref'],patch_id=pid,property_id='buckling_presence',source_group='visual_0',repeat_group='visual_0:'+pid,
                    modality='visual',quality='.9',qualification=True,outcome='buckling_cue')
                reports=[report];obs['reports']=reports
                private['worlds'][cid]['observation_audits'].append(dict(acquisition_id=capture,patch_id=pid,slot_index=index,
                    quality='.9',report=dict(qualification=True,outcome='buckling_cue')))
                components[cid]['reports'].extend(deepcopy(reports));components[cid]['report_counts'][pid]+=1
                components[cid]['posterior']['patches'][pid]['event']=.8;components[cid]['posterior']['global']['any_event']=.8
            else:
                body={k:obs[k] for k in ('status','coverage','detections','measurements')}
                statuses={name:dict(estimated=r['status']=='estimated',reference_observed=r['reference_observed'],
                    estimate=r['value'],reported_std=r['std']) for name,r in obs['measurements'].items()}
                private['observation_audits'].append(dict(task_id=tid,capture_root=capture,task_kind=entry['task_kind'],
                    component_id=entry['component_id'],action_id=action['action_id'],slot_index=index,source_id='visual_0',
                    qualified_patch_ids=list(entry['patches']),public_body_sha256=_canonical_hash(body),
                    detection_bindings=[{'detection_id':d['id']} for d in obs['detections']],measurement_statuses=statuses,
                    reference_visibility={'measurement_qualified':any(r['status']=='estimated' for r in obs['measurements'].values())}))
                state.apply(obs)
            observations=[obs]
        acquisition=dict(id=capture,execution_ref=exid,task_id=tid,basis='simulated',producer_id='camera0',
            status='captured' if capture_success else 'failed',pose=dict(frame_id='world',position=action['camera_position_m'],forward=action['forward']))
        execution=dict(id=exid,episode_id=eid,step_index=index,action_id=action['action_id'],task_id=tid,task_kind=entry['task_kind'],
            component_id=entry['component_id'],actual_node=node,actual_position_m=list(position),traversed_nodes=traversed,
            travelled_distance_m=distance,nominal_camera_pose=dict(position_m=action['camera_position_m'],forward=action['forward']),
            acquisition_success=capture_success,processing_completed=capture_success,processing_profile=profile,frozen_coverage=coverage,
            failure_reason=None if capture_success else 'acquisition_failure',cost_s=costs,elapsed_s=sum(costs.values()),cumulative_s=elapsed)
        tape.append(dict(execution=execution,acquisition=acquisition,observations=observations,reports=deepcopy(reports)))
        tape[-1]['snapshot']=snapshot()
        return tape[-1]

    def finish():
        public['end']=dict(full_task_complete=False,completion_claim=None,snapshot=snapshot())
        return public,private
    return task,append,finish


def crack_detection(identity='d0', *, category='crack', uv=(.5,1.)):
    attributes=({'length_m':dict(status='estimated',value=.21,std=.01,unit='m'),
                 'width_m':dict(status='estimated',value=.0015,std=.0005,unit='m')} if category=='crack' else {})
    return dict(id=identity,surface_id='C1:shell',uv_m=list(uv),category=category,position_std_m=[.01,.01],attributes=attributes)


def bearing_readings(*,offset=.012,gap=-.001,reference_observed=True):
    return {name:dict(status='estimated' if reference_observed else 'not_observable',
        value=value if reference_observed else None,std=.002 if reference_observed else None,unit='m',
        reference_id='B1:ped',reference_observed=reference_observed,reason=None if reference_observed else 'reference_missing',
        axis='world_y_positive' if name=='offset_m' else 'world_z_positive',nominal_value=0.)
        for name,value in [('offset_m',offset),('gap_m',gap)]}


def test_mixed_tape_preserves_all_three_scopes_and_charges_physics_once():
    _,append,finish=mixed_fixture()
    append('severe:C1');append('inventory:C1',detections=[crack_detection()]);append('bearing:B1',measurements=bearing_readings())
    public,private=finish();result=score_episode(public,private)
    terminal=result['terminal'];bearing=terminal['bearings']['overall'];inventory=terminal['inventory']['overall']
    assert result['action_count']==3 and result['total_cost_s']==pytest.approx(16.)
    assert result['cost_by_stage_s']['movement']==pytest.approx(4.)
    assert terminal['severe']['components']['C1']['full_scope']['area_brier']==pytest.approx(.04)
    assert inventory['matched_instances']==1 and inventory['omissions']==inventory['false_positive_predictions']==0
    assert bearing['registered_asset_count']==4 and bearing['required_property_count']==8
    assert bearing['actual_status_observed_properties']==bearing['current_estimated_properties']==2
    assert bearing['numeric_observation_rate']==pytest.approx(.25)
    assert bearing['current_errors']['gap_m']['signed_bias']==pytest.approx(-.003)
    assert bearing['within_tolerance_rate'] is None and not result['full_task_complete']


def test_missing_reference_is_not_zero_measurement_and_does_not_reduce_eight_obligations():
    _,append,finish=mixed_fixture();append('bearing:B1',measurements=bearing_readings(reference_observed=False))
    result=score_episode(*finish());bearing=result['terminal']['bearings']['overall']
    assert bearing['required_property_count']==8 and bearing['actual_status_observed_properties']==2
    assert bearing['properties_with_valid_numeric_observation']==bearing['current_estimated_properties']==0
    assert bearing['current_errors']['offset_m']['mae'] is None


def test_capture_failure_keeps_cost_and_does_not_fabricate_inventory_coverage():
    _,append,finish=mixed_fixture();append('inventory:C1',capture_success=False)
    result=score_episode(*finish());inventory=result['terminal']['inventory']['tasks']['inventory:C1']
    assert result['total_cost_s']==pytest.approx(3.8)
    assert inventory['coverage']['observed_positions']==0 and inventory['instance_metrics']['omissions']==1


def test_numeric_conflict_invalidates_current_measurement_but_keeps_history_and_denominator():
    _,append,finish=mixed_fixture()
    append('bearing:B1',measurements=bearing_readings(offset=.01,gap=.002))
    append('bearing:B1',measurements=bearing_readings(offset=.10,gap=.002))
    result=score_episode(*finish());bearing=result['terminal']['bearings']['overall']
    assert bearing['required_property_count']==8 and bearing['properties_with_valid_numeric_observation']==2
    assert bearing['current_estimated_properties']==1
    assert bearing['current_errors']['offset_m']['mae'] is None


def test_inventory_wrong_class_is_a_miss_and_extra_prediction_not_a_correct_match():
    _,append,finish=mixed_fixture();append('inventory:C1',detections=[crack_detection(category='rust')])
    result=score_episode(*finish());score=result['terminal']['inventory']['tasks']['inventory:C1']['instance_metrics']
    assert score['matched_instances']==0 and score['omissions']==score['false_positive_predictions']==1
    assert score['nearby_wrong_category_prediction_count']==1


def test_duplicate_or_split_predictions_remain_false_positives_in_precision():
    _,append,finish=mixed_fixture()
    append('inventory:C1',detections=[crack_detection('d0',uv=(.46,1.)),crack_detection('d1',uv=(.54,1.))])
    score=score_episode(*finish())['terminal']['inventory']['tasks']['inventory:C1']['instance_metrics']
    assert score['matched_instances']==1 and score['false_positive_predictions']==1
    assert score['duplicate_or_split_prediction_count']==1 and score['spurious_prediction_count']==0
    assert score['precision']==.5 and score['recall']==1.


def test_nearby_omitted_truth_is_a_merge_diagnostic_without_claiming_its_cause():
    _,append,finish=mixed_fixture();append('inventory:C1',detections=[crack_detection(uv=(.51,1.))])
    public,private=finish();other=deepcopy(private['inventory']['C1']['instances'][0])
    other['truth_id']='second_truth';other['uv_m']=[.52,1.];private['inventory']['C1']['instances'].append(other)
    score=score_episode(public,private)['terminal']['inventory']['tasks']['inventory:C1']['instance_metrics']
    assert score['matched_instances']==1 and score['omissions']==1 and score['merge_candidate_omission_count']==1
    assert score['split_merge_are_spatial_diagnostics_not_identified_causes'] is True


def test_noncurrent_inventory_does_not_score_historical_tracks_as_current_predictions():
    _,append,finish=mixed_fixture();append('inventory:C1',detections=[crack_detection()])
    public,private=finish();public=deepcopy(public)
    for snapshot in [public['actions'][-1]['snapshot'],public['end']['snapshot']]:
        state=snapshot['typed_state']['tasks']['inventory:C1'];state.update(status='provenance_conflict',current=False)
        for track in state['tracks']:
            track.update(current=False,status='provenance_conflict')
            for prop in track['attributes'].values():prop.update(current=False,status='provenance_conflict',best_single=None)
    score=score_episode(public,private)['terminal']['inventory']
    assert score['status']=='NOT_ASSESSED' and score['overall'] is None
    own=score['tasks']['inventory:C1']
    assert own['true_instance_count']==1 and own['historical_track_count']==1
    assert own['reported_track_count'] is None and own['instance_metrics'] is None


def test_unobserved_known_assets_and_zero_instance_surfaces_keep_their_denominators():
    _,_,finish=mixed_fixture();result=score_episode(*finish())
    bearing=result['terminal']['bearings']['overall']
    assert bearing['registered_asset_count']==4 and bearing['required_property_count']==8
    assert bearing['property_status_observation_rate']==bearing['numeric_observation_rate']==0.
    empty=result['terminal']['inventory']['tasks']['inventory:C2']['instance_metrics']
    assert empty['precision'] is None and empty['recall'] is None
    assert result['initial']==result['terminal'] and result['total_cost_s']==0.


def external_delivery(public, *, conflict=False):
    public=deepcopy(public);original=public['actions'][0]['observations'][0]
    incoming=deepcopy(original);previous=public['actions'][-1]['snapshot'];snapshot=deepcopy(previous)
    receipt={'status':'duplicate','new_evidence':False}
    if conflict:
        incoming['detections'][0]['attributes']['length_m']['value']=.9
        code='actual_processor_output_conflict';receipt=dict(status='conflict',new_evidence=False,code=code)
        tid=original['task_id'];snapshot['blocked_task_ids']=[tid]
        snapshot['factual_projection']['blocked_task_ids']=[tid]
        snapshot['factual_projection']['issues'].append(dict(task_id=tid,observation_id=incoming['id'],code=code))
        typed=snapshot['typed_state']['tasks'][tid]
        typed.update(current=False,status='pending_or_provenance_conflict',evidence_status='unresolved_source_or_processing')
        for track in typed['tracks']:
            track['current']=False
            for value in track['attributes'].values():value.update(current=False,best_single=None)
        snapshot['snapshot_id']='fixture:'+_canonical_hash({k:v for k,v in snapshot.items() if k!='snapshot_id'})
    public['external_events']=[dict(event_index=1,after_step=len(public['actions']),event_kind='observation_delivery',
        message_id='external_retry',observation=incoming,receipt=receipt,before_snapshot_id=previous['snapshot_id'],
        snapshot=snapshot,added_cost_s=0.)]
    public['end']['snapshot']=deepcopy(snapshot)
    return public


def test_external_duplicate_is_zero_cost_and_creates_no_new_physical_observation():
    _,append,finish=mixed_fixture();append('inventory:C1',detections=[crack_detection()])
    public,private=finish();result=score_episode(external_delivery(public),private)
    assert result['typed_observations']==1 and result['total_cost_s']==pytest.approx(4.2)
    assert result['external_source_events'][0]['status']=='duplicate'
    assert result['terminal']==result['checkpoints'][-1]


def test_explicit_external_conflict_invalidates_current_task_without_rewriting_past_measurements():
    _,append,finish=mixed_fixture();append('inventory:C1',detections=[crack_detection()])
    public,private=finish();result=score_episode(external_delivery(public,conflict=True),private)
    assert result['checkpoints'][-1]['inventory']['status']=='ASSESSED'
    assert result['terminal']['inventory']['status']=='NOT_ASSESSED'
    assert result['typed_observations']==1 and result['action_count']==1 and result['total_cost_s']==pytest.approx(4.2)
    assert result['source_event_checkpoints'][0]['added_cost_s']==0.
    assert result['external_source_events'][0]['new_physical_observations']==0


@pytest.mark.parametrize('fault',['charged','unknown_capture','unrecorded_end_change','rewritten_history','wrong_receipt'])
def test_external_source_event_cannot_hide_new_evidence_cost_or_silent_invalidation(fault):
    _,append,finish=mixed_fixture();append('inventory:C1',detections=[crack_detection()])
    public,private=finish();public=external_delivery(public,conflict=True);event=public['external_events'][0]
    if fault=='charged':event['added_cost_s']=1.
    elif fault=='unknown_capture':event['observation']['capture_root']='unknown:capture'
    elif fault=='unrecorded_end_change':public['external_events']=[]
    elif fault=='rewritten_history':
        event['snapshot']['typed_state']['tasks']['inventory:C1']['tracks'][0]['uv_m']=[.9,1.]
    else:event['receipt']={'status':'accepted','new_evidence':True}
    with pytest.raises(EvaluationError):score_episode(public,private)


@pytest.mark.parametrize('fault',['unpaid_processing','wrong_axis','wrong_reference','observer_body_change','unobserved_task_change','free_movement','duplicate_capture','invented_coverage_quality'])
def test_forged_source_scope_payment_or_state_is_rejected(fault):
    _,append,finish=mixed_fixture()
    append('inventory:C1',detections=[crack_detection()]);append('bearing:B1',measurements=bearing_readings())
    public,private=finish();public=deepcopy(public);step=public['actions'][1]
    if fault=='unpaid_processing':step['execution']['cost_s']['processing']=0.
    elif fault=='wrong_axis':step['observations'][0]['measurements']['offset_m']['axis']='world_x_positive'
    elif fault=='wrong_reference':step['observations'][0]['measurements']['gap_m']['reference_id']='B2:ped'
    elif fault=='observer_body_change':step['observations'][0]['measurements']['offset_m']['value']=99.
    elif fault=='unobserved_task_change':
        step['snapshot']['components']['C2']['posterior']['patches']['C2:p0']['event']=.99
    elif fault=='free_movement':step['execution']['travelled_distance_m']=0.
    elif fault=='duplicate_capture':step['observations'][0]['capture_root']=public['actions'][0]['observations'][0]['capture_root']
    else:step['snapshot']['typed_state']['tasks']['bearing:B1']['coverage']['B1:p0']['best_observed_quality']=1.
    with pytest.raises(EvaluationError):score_episode(public,private)
