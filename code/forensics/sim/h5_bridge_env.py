"""Whole-bridge single-start executor, versioned from inventory Env v2.

All six severe columns retain ComponentWorld/ComponentBelief unchanged. The
public registry owns the eight inventory surfaces and twenty bearing tasks.
No component grade, bridge risk or engineering completion is inferred.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict,dataclass
import copy,math

from forensics.evidence.h5_mixed_ledger import MixedLedger,clone,sha,need,validate_observation
from forensics.inference.h5_component_core import ComponentBinding,ComponentBelief,build_component_priors
from forensics.sim.h5_component_world import ComponentWorld
from forensics.sim.h5_reliable_core_world import make_reliable_payload
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry
from forensics.sim.h5_bridge_world import WholeBridgeWorld,MixedWorldConfig,public_observation_contract
from forensics.sim.h5_model_a_geometry import boxes_from_records,first_obstacle_stop
from forensics.sim.h5_model_a_env import _uniform
from forensics.sim.bridge_damage import rng_for
from forensics.sim.motion_protocol import advance_with_budget
from forensics.policies.h5_feedback_policy import pose_group_id
from forensics.state.h5_inventory_state_v2 import MixedEvidenceState,public_copy
from forensics.state.h5_inventory_review import (
    InventoryReviewState,freeze_public_target,review_template_points,
    OPPORTUNITY_VERSION,OBSERVABILITY_VERSION,
)

from forensics.sim.h5_inventory_review_geometry import ReviewOpportunityProvider,target_opportunity

VERSION='h5.whole_bridge_execution.v1'
EXECUTION_RNG_NAMESPACE='h5_whole_bridge_execution_v1'

@dataclass(frozen=True)
class WholeBridgeConfig:
    time_budget_s:float
    max_actions:int
    def __post_init__(self):
        need(type(self.time_budget_s) in (int,float) and math.isfinite(self.time_budget_s)
             and 0<self.time_budget_s<=100000,'explicit positive bounded mixed time budget required')
        need(type(self.max_actions) is int and 1<=self.max_actions<=10000,'bounded request protection required')

def coverage_from_rows(rows):
    return [dict(patch_id=r['patch_id'],status='observed' if r['model_scope_supported'] else
        'no_information' if r['geometric_status']=='observed' else 'not_observed',quality=r['quality_proxy']) for r in rows]


def default_task_order(geometry):
    """Stable public station order; long surfaces use their x midpoint.

    Severe and inventory tasks on a column stay adjacent. A rail spans several
    stations and is explicitly anchored at its surface midpoint for this finite
    task ordering, without asserting that one action surveys its full length.
    """
    keys={}
    for tid,task in geometry.tasks.items():
        surface=geometry.geometry.surface(task['surface_id'])
        point=surface.point(surface.width/2,surface.height/2)
        kind=task['task_kind']
        keys[tid]=(round(point[0],9),kind=='bearing',round(point[1],9),
                   task['component_id'],{'severe':0,'inventory':1,'bearing':2}[kind],tid)
    return sorted(geometry.tasks,key=keys.__getitem__)


def grade_contract():
    return dict(enabled=False,status='NOT_ASSESSED',component_grade=None,
                whole_bridge_grade=None,damage_grade=None,safety_assessment=None,
                bridge_risk=None,engineering_completion=False)


class WholeBridgeEnv:
    def __init__(self,*,config,geometry,world_config,task_order=None):
        need(type(config) is WholeBridgeConfig,'WholeBridgeConfig required')
        need(isinstance(geometry,WholeBridgeGeometry),'registered whole-bridge geometry required')
        self.config=config;self.geometry=geometry
        self.world_config=world_config
        need(type(world_config) is MixedWorldConfig,'explicit inherited observation contract required')
        self.catalog=self.geometry.public_catalog();self.tasks=clone(self.geometry.tasks)
        self.actions=clone(self.geometry.actions);self._token=object()
        need(Counter(t['task_kind'] for t in self.tasks.values())==dict(severe=6,inventory=8,bearing=20),
             'whole-bridge v1 requires all 34 registered tasks: 6 severe, 8 inventory, 20 bearing')
        severe_components={t['component_id'] for t in self.tasks.values() if t['task_kind']=='severe'}
        need(set(self.geometry.components)==severe_components,'only severe column bindings may enter the SH kernel')
        for task in self.tasks.values():
            task.update(grade_contract=grade_contract(),damage_grade=None,safety_assessment=None,
                nonexternal_surface_condition=dict(solid_contact_or_covered='NOT_DIAGNOSED',
                    boundary_unknown='NOT_DIAGNOSED',full_scope_obligation_retained=True,
                    absence_of_inventory_instances_is_not_negative_condition_evidence=True))
        self.bindings={cid:ComponentBinding(entry) for cid,entry in self.geometry.components.items()}
        priors={cid:build_component_priors(binding)['public_priors']['structural'] for cid,binding in self.bindings.items()}
        core=make_reliable_payload()
        severe_channel=dict(model=core['model'],observation_model=core['observation_model'],
                            eligibility='E1',mimic='M0',source='known_normal',illumination=1.,quality_min=.8)
        self._task=dict(self.catalog,registry=self.tasks,severe_priors=priors,severe_observation_contract=severe_channel,
            schema_version=VERSION+'.task',max_actions=config.max_actions,time_budget_s=float(config.time_budget_s),
            observation_contract=asdict(self.world_config),
            observation_details=public_observation_contract(self.world_config),
            capture_contract=dict(one_task_one_processing=True,capture_failure_probability=.02,
                physical_source_id='visual_0',task_changes_create_source_independence=False),
            request_caps=dict(per_task_camera_pose=3,global_camera_pose_counts_retained=True,severe_reports_per_patch=32),
            engineering_completion_enabled=False,bridge_probability_enabled=False,
            new_properties_do_not_update_column_buckling_truth=True,grade_contract=grade_contract(),
            damage_grade=None,safety_assessment=None,whole_bridge_risk=None)
        self._task['execution_parameters']=dict(self.catalog['execution_parameters'],acquisition_failure=.02)
        self._task['geometry_catalog_sha256']=self._task.pop('catalog_sha256')
        # Keep the complete construction history in the frozen catalog. It is
        # not a per-step decision input; registry is the single task mapping.
        self._task.pop('tasks',None)
        self._task.pop('inventory_candidate_design',None)
        self._task.pop('bearing_candidate_diagnostics',None)
        order=list(task_order) if task_order is not None else default_task_order(self.geometry)
        need(len(order)==len(set(order)) and set(order)==set(self.tasks),'scheduler order must include each registered task once')
        self._task['scheduler_task_order']=order
        self._task['scheduler_order_contract']=dict(task_count=34,each_registered_task_once=True,
            default_basis='ascending longitudinal world-x surface midpoint; paired column severe/inventory, then bearing at each station',
            long_surface_station_anchor='surface midpoint, including both full-length rails',
            custom_order_supplied=task_order is not None,order_is_not_completion=True)
        self._task['candidate_review_contract']=dict(max_attempts_per_track=2,match_radius_m=.04,
            finite_template_std_multiplier=3.,observation_reused=False,reference_rule_only=True,
            calibrated_existence_probability=False,engineering_confirmation=False)
        self._task['task_sha256']=sha(self._task)
        self._configuration_sha=sha(dict(task=self._task,config=asdict(config)))
        self.profile=sha(dict(task_registry=self.tasks,observation_contract=asdict(self.world_config),severe_observation_contract=severe_channel,
                              source_id='visual_0',kind='typed_current_capture_only'))
        self._started=False;self._active=False;self._finished=False

    def public_task(self):return clone(self._task)

    def _assert_configuration(self):
        need(sha(dict(task=self._task,config=asdict(self.config)))==self._configuration_sha,'mixed task configuration changed')

    def reset(self,seed=0,*,episode_id='whole_bridge_episode',cell_overrides=None,inventory_overrides=None,
              bearing_overrides=None,fixed_bias_overrides=None,execution_uniform_overrides=None,observation_overrides=None,
              obstacles=(),visibility_occluders=(),no_path_action_ids=(),start_node=None):
        self._assert_configuration();need(not self._started,'a mixed task cannot reset at component/task switches')
        need(type(seed) is int and type(episode_id) is str and episode_id,'private seed/neutral episode identity required')
        node=self.geometry.start if start_node is None else start_node
        need(node==self.geometry.start and node in self.geometry.nodes,'whole-bridge execution requires its one declared start')
        self._boxes=boxes_from_records(obstacles);self._visibility_boxes=boxes_from_records(visibility_occluders)
        position=tuple(self.geometry.nodes[node])
        need(not any(b.intersects(position,position,margin=self.geometry.agent.radius_m,open_ends=False) for b in self._boxes),'initial collision')
        self._no_path=set(no_path_action_ids);need(self._no_path<=set(self.actions),'unknown no-path fixture')
        overrides=copy.deepcopy(cell_overrides or {});need(set(overrides)<=set(self.bindings),'unknown severe fixture component')
        self.worlds={cid:ComponentWorld(binding,seed,cell_overrides=overrides.get(cid)) for cid,binding in self.bindings.items()}
        self.beliefs={cid:ComponentBelief(binding) for cid,binding in self.bindings.items()}
        self.mixed_world=WholeBridgeWorld(self.geometry,seed,config=self.world_config,
            inventory_overrides=inventory_overrides,bearing_overrides=bearing_overrides,fixed_bias_overrides=fixed_bias_overrides)
        self.typed_state=MixedEvidenceState(self.tasks,surfaces=self.geometry.surfaces,patches=self.geometry.patches)
        self.ledger=MixedLedger(self.tasks,self.actions,executor_token=self._token)
        self.review_state=InventoryReviewState(self.tasks,self.actions,self.geometry.surfaces,max_attempts_per_track=2)
        self._review_provider=ReviewOpportunityProvider(self.geometry);self._review_geometry_audits=[]
        self._seed,self._episode_id=seed,episode_id;self._node,self._position=node,position
        self._step=0;self._elapsed=0.;self._end_reason=None;self._pending_task=None
        self._pose_counts=Counter();self._task_pose_counts=Counter();self._report_counts={cid:Counter() for cid in self.bindings}
        self._severe_reports={cid:[] for cid in self.bindings};self._math_views={};self._latest_math={}
        self._admitted=set();self._consumer_faults={};self._history=[];self._random_audits=[];self._handoff=None;self._external_events=[]
        self._execution_controls=copy.deepcopy(execution_uniform_overrides or {})
        self._observation_controls=copy.deepcopy(observation_overrides or {})
        for slot,controls in self._execution_controls.items():
            need(type(slot) is int and 1<=slot<=self.config.max_actions and set(controls)=={'acquisition'},'invalid execution control')
            _uniform(controls['acquisition'])
        self._fixtures=copy.deepcopy(dict(cells=overrides,inventory=inventory_overrides,bearings=bearing_overrides,fixed_bias=fixed_bias_overrides,
            execution=execution_uniform_overrides,observation=observation_overrides,obstacles=[asdict(x) for x in self._boxes],
            visibility_occluders=[asdict(x) for x in self._visibility_boxes],no_path=sorted(self._no_path)))
        self._started=True;self._active=True
        for cid in self.bindings:self._refresh_belief(cid)
        return dict(schema_version=VERSION,episode_id=episode_id,task=self.public_task(),snapshot=self.snapshot())

    def _refresh_belief(self,cid):
        view=self.beliefs[cid].snapshot();key=cid+':'+view['numerical_validation']['input_sha256']
        if key not in self._math_views:self._math_views[key]=view
        self._latest_math[cid]=key

    def _admit(self,obs):
        if obs['id'] in self._admitted:return
        if obs['task_kind']=='severe':
            cid=obs['component_id']
            for report in obs['reports']:
                self.beliefs[cid].receive(report,capture_root=obs['capture_root'])
                self._severe_reports[cid].append(clone(report));self._report_counts[cid][report['patch_id']]+=1
            if obs['reports']:self._refresh_belief(cid)
        else:self.typed_state.apply(obs)
        self._admitted.add(obs['id'])

    def receive_observation(self,observation,message_id):
        """External retransmission path; cannot create physical execution facts."""
        need(self._started,'reset required')
        public_copy(observation)
        if observation.get('task_kind') in ('inventory','bearing'):self.typed_state._validate_observation(observation)
        before=self.snapshot()
        result=self.ledger.receive(message_id,observation)
        if result.get('new_evidence'):self._admit(observation)
        self._external_events.append(dict(event_index=len(self._external_events)+1,after_step=self._step,
            event_kind='observation_delivery',message_id=message_id,observation=clone(observation),receipt=clone(result),
            before_snapshot_id=before['snapshot_id'],snapshot=self.snapshot(),added_cost_s=0.))
        return clone(result)

    def external_events(self):return clone(self._external_events)

    def _target_opportunity(self,target,action_id,boxes=()):
        return target_opportunity(self.geometry,target,action_id,boxes)

    def public_review_opportunities(self,snapshot=None):
        state=self.snapshot() if snapshot is None else snapshot
        need(state['episode_id']==self._episode_id,'review query belongs to another episode')
        return self._review_provider.query(state)

    def _actual_review_observability(self,intent,result):
        ex=result['execution'];acq=result['acquisition'];obs=result['observations'][0] if result['observations'] else None
        meta=dict(schema_version=OBSERVABILITY_VERSION,intent_id=intent['intent_id'],target_snapshot_id=intent['target_snapshot_id'],
            task_id=intent['task_id'],action_id=intent['action_id'],execution_id=ex['id'],
            capture_root=None if acq is None else acq['id'],processing_id=None if obs is None else obs['processing_id'],
            source_id=None if obs is None else obs['source_id'],status='unavailable',quality_min=self.tasks[intent['task_id']]['quality_min_inclusive'],
            centre=None,template_points=[],template_all_qualified=False)
        if ex['processing_completed'] and ex['acquisition_success'] and obs is not None:
            actual=self._target_opportunity(intent['target_snapshot'],intent['action_id'],self._boxes+self._visibility_boxes)
            meta.update(status='available',centre=actual['centre'],template_points=actual['template_points'],
                        template_all_qualified=actual['template_all_qualified'])
        self._review_geometry_audits.append(dict(intent_id=intent['intent_id'],execution_id=ex['id'],action_id=intent['action_id'],
            target_snapshot_id=intent['target_snapshot_id'],
            target_origin='preexecution public estimate, never a private instance position',
            actual_observability=clone(meta),observability_sha256=sha(meta),
            occluders=[asdict(b) for b in self._boxes+self._visibility_boxes]))
        return meta

    def snapshot(self):
        need(self._started,'reset required');projection=self.ledger.public_projection()
        need(abs(projection['cost_s']-self._elapsed)<=1e-9,'factual costs differ from physical executor')
        typed=self.typed_state.snapshot();blocked=set(projection['blocked_task_ids'])|set(self._consumer_faults)
        if self._pending_task:blocked.add(self._pending_task)
        components={}
        for cid in self.bindings:
            tid='severe:'+cid;ref=self._latest_math[cid];view=self._math_views[ref]
            current=tid not in blocked
            components[cid]=dict(component_id=cid,scope_ref=self.tasks[tid]['scope_ref'],task_id=tid,
                status='ready' if current else 'pending_or_provenance_conflict',current=current,
                posterior=clone(view['posterior']) if current else None,reports=clone(self._severe_reports[cid]),
                report_counts={pid:self._report_counts[cid][pid] for pid in self.geometry.components[cid]['patches']},
                prior_sha256=view['prior_sha256'],numerical_ref=ref if current else None,
                numerical_validation=clone(view['numerical_validation']['comparison']) if current else None,
                probability_scope='component_only',full_task_complete=False,completion_claim=None,
                grade_contract=grade_contract(),damage_grade=None,safety_assessment=None)
        for tid,state in typed['tasks'].items():
            state.update(grade_contract=grade_contract(),damage_grade=None,safety_assessment=None)
            if not state['current']:blocked.add(tid)
            if tid in blocked:
                state.update(status='pending_or_provenance_conflict',current=False,evidence_status='unresolved_source_or_processing',needs_review=True)
                for prop in state['properties'].values():prop.update(current=False,best_single=None)
                state['missing_required_properties']=sorted(state['properties'])
                for track in state['tracks']:
                    track['current']=False
                    for prop in track['attributes'].values():prop.update(current=False,best_single=None)
        result=dict(schema_version=VERSION+'.state',episode_id=self._episode_id,status='ready',current=not self.ledger.global_blocked,
            execution_ready=self._active and self._node is not None and not self.ledger.global_blocked,
            execution_gate={'status':self._end_reason} if self._end_reason in ('processing_pending','analysis_blocked','no_known_path','obstacle_blocked') or self._node is None else None,
            agent=dict(id='spatial',node_id=self._node,actual_position_m=list(self._position)),
            execution=dict(requests_used=self._step,elapsed_s=self._elapsed,time_budget_s=float(self.config.time_budget_s),
                remaining_budget_s=max(0.,self.config.time_budget_s-self._elapsed),max_requests=self.config.max_actions,
                remaining_requests=self.config.max_actions-self._step,pose_attempts=dict(self._pose_counts),
                task_pose_attempts=dict(self._task_pose_counts),last_task_id=self.ledger.executions[-1]['task_id'] if self.ledger.executions else None),
            components=components,typed_state=typed,review_state=self.review_state.snapshot(),factual_projection=projection,blocked_task_ids=sorted(blocked),
            task_status=dict(full_task_complete=False,completion_claim=None,engineering_sufficiency_assessed=False,
                unresolved_task_ids=sorted(self.tasks),bridge_event_probability=None,component_probability_aggregation='not_computed',
                handoff=clone(self._handoff),grade_contract=grade_contract(),damage_grade=None,
                whole_bridge_grade=None,whole_bridge_risk=None,safety_assessment=None,
                nonexternal_surface_condition_status='NOT_DIAGNOSED'))
        result['snapshot_id']='whole_bridge_state:'+sha(result);return clone(result)

    def step(self,action):
        self._assert_configuration();need(self._active and not self._finished,'reset required or task ended')
        need(type(action) is dict and set(action) in ({'action_id'},{'action_id','review_target_track_id'}) and action['action_id'] in self.actions,
             'registered action and optional public review track only')
        candidate=self.actions[action['action_id']];tid=candidate['task_id'];cid=candidate['component_id'];kind=candidate['task_kind']
        before_state=self.snapshot();need(tid not in before_state['blocked_task_ids'] and before_state['current'],'task provenance blocked')
        pose=pose_group_id(candidate['camera_position_m'],candidate['forward']);task_pose=tid+'|'+pose
        need(self._task_pose_counts[task_pose]<3,'per-task physical camera pose cap')
        if kind=='severe':
            need(all(self._report_counts[cid][r['patch_id']]<32 for r in self.geometry.severe_quality_rows(candidate['action_id'])
                if r['model_scope_supported']),'severe mathematical report capacity reached')
        intent=None
        if 'review_target_track_id' in action:
            need(kind=='inventory','only inventory candidates support this review interface')
            target=freeze_public_target(before_state,tid,action['review_target_track_id'])
            opportunity=self._target_opportunity(target,candidate['action_id'])
            intent=self.review_state.register_intent(before_state,tid,action['review_target_track_id'],candidate['action_id'],opportunity)
        self._step+=1;self._pose_counts[pose]+=1;self._task_pose_counts[task_pose]+=1
        eid=f'{self._episode_id}:exec{self._step:04d}';capture=eid+':capture';processing=capture+':processing'
        costs=dict.fromkeys(('request_checks','movement','preparation','acquisition','processing'),0.)
        previous_elapsed=self._elapsed;acquisition=None;observation=None;reports=[];coverage=[];distance=0.;nodes=[]
        processed=False;failure=None;phases=candidate['phase_costs'];technical=None
        def pay(name):
            nonlocal failure
            if self.config.time_budget_s-self._elapsed+1e-9<phases[name]:
                failure='processing_pending' if name=='processing' else 'insufficient_time_for_next_phase'
                self._end_reason='processing_pending' if name=='processing' else 'budget_exhausted'
                if name=='processing':self._pending_task=tid
                return False
            costs[name]=phases[name];self._elapsed+=phases[name];return True
        try:
            proceed=pay('request_checks')
            route=None if candidate['action_id'] in self._no_path else self.geometry.route(self._node,candidate['action_id'])
            if proceed and route is None:failure=self._end_reason='no_known_path';proceed=False
            if proceed:
                need(route.points[0]==self._position and route.points[-1]==tuple(candidate['platform_position_m'])
                     and self.geometry.route_is_publicly_clear(route),'public route rejected')
                old_node=self._node
                motion=advance_with_budget(route,budget_s=max(0.,self.config.time_budget_s-self._elapsed),
                    speed_m_s=self.geometry.agent.speed_m_s,time_multiplier=self.geometry.agent.time_multiplier,
                    request_cost_s=0.,external_stop_distance_m=first_obstacle_stop(route,self._boxes,self.geometry.agent.radius_m))
                self._position=motion.position_m;distance=motion.travelled_distance_m;costs['movement']=motion.movement_cost_s
                self._elapsed+=motion.movement_cost_s;path=self.geometry.route_nodes(old_node,candidate['action_id']);walked=0.;nodes=[path[0]]
                for a,b in zip(path,path[1:]):
                    walked+=math.dist(self.geometry.nodes[a],self.geometry.nodes[b])
                    if walked<=distance+1e-12:nodes.append(b)
                self._node=candidate['node_id'] if motion.status=='reached_goal' else next((n for n in nodes if tuple(self.geometry.nodes[n])==self._position),None)
                if motion.status!='reached_goal':
                    failure=self._end_reason='obstacle_blocked' if motion.status=='external_stop' else 'budget_exhausted';proceed=False
            if proceed:proceed=pay('preparation')
            if proceed:proceed=pay('acquisition')
            if proceed:
                value=self._execution_controls.get(self._step,{}).get('acquisition')
                if value is None:value=rng_for(self._seed,EXECUTION_RNG_NAMESPACE,'execution',self._step,'acquisition').random()
                failed=value<.02
                self._random_audits.append(dict(slot=self._step,capture_root=capture,uniform=value,failed=failed,
                    namespace=EXECUTION_RNG_NAMESPACE+'/execution/global_slot/acquisition'))
                acquisition=dict(kind='acquisition',id=capture,execution_ref=eid,task_id=tid,producer_id=self._episode_id+':visual:source0',
                    basis='simulated',status='failed' if failed else 'captured',
                    pose=dict(frame_id='world',position=candidate['camera_position_m'],forward=candidate['forward']))
                if failed:failure='acquisition_failure'
                else:
                    rows=self.geometry.quality_rows(candidate['action_id'],self._boxes+self._visibility_boxes)
                    coverage=coverage_from_rows(rows)
                    if pay('processing'):
                        if kind=='severe':
                            controls=self._observation_controls.get(self._step,{})
                            for j,row in enumerate(r for r in rows if r['model_scope_supported']):
                                pid=row['patch_id'];result=self.worlds[cid].observe(capture,pid,row['quality_proxy'],slot_index=self._step,
                                    uniform_overrides=controls.get('severe',{}).get(pid))
                                reports.append(dict(kind='report',id=processing+f':report{j:03d}',component_id=cid,processing_id=processing,
                                    capture_root=capture,scope_ref=self.tasks[tid]['scope_ref'],patch_id=pid,property_id='buckling_presence',
                                    source_group='visual_0',repeat_group='visual_0:'+pid,modality='visual',quality=str(row['quality_proxy']),
                                    assessment='assessed',qualification=result['qualification'],outcome=result['outcome']))
                            body=dict(status='completed',coverage=coverage,detections=[],measurements={})
                        else:
                            controls=self._observation_controls.get(self._step,{})
                            body=self.mixed_world.observe(candidate['action_id'],capture,slot_index=self._step,
                                occluders=self._boxes+self._visibility_boxes,uniform_overrides=controls.get('uniform'),normal_overrides=controls.get('normal'))
                            need(set(body)=={'status','coverage','detections','measurements'},'processor body includes extra/private fields')
                        observation=dict(schema_version='h5.mixed_observation.v1',id=processing+':observation',
                            task_id=tid,task_kind=kind,component_id=cid,scope_ref=self.tasks[tid]['scope_ref'],source_id='visual_0',
                            execution_id=eid,capture_root=capture,processing_id=processing,processing_profile=self.profile,
                            **body,reports=reports)
                        public_copy(observation);validate_observation(observation,self.tasks)
                        if kind!='severe':self.typed_state._validate_observation(observation)
                        processed=True
        except Exception as exc:
            failure=self._end_reason='analysis_blocked';technical=type(exc).__name__;observation=None;reports=[];processed=False
        self._elapsed=previous_elapsed+math.fsum(costs.values())
        ex=dict(id=eid,episode_id=self._episode_id,step_index=self._step,action_id=candidate['action_id'],task_id=tid,
            task_kind=kind,component_id=cid,actual_node=self._node,actual_position_m=list(self._position),traversed_nodes=nodes,
            travelled_distance_m=distance,nominal_camera_pose=dict(position_m=candidate['camera_position_m'],forward=candidate['forward']),
            acquisition_success=acquisition is not None and acquisition['status']=='captured',processing_completed=processed,
            processing_profile=self.profile,frozen_coverage=coverage,failure_reason=failure,technical_error_type=technical,
            cost_s=costs,elapsed_s=math.fsum(costs.values()),cumulative_s=self._elapsed)
        try:receipt=self.ledger.freeze_execution(ex,acquisition,observation,executor_token=self._token)
        except Exception as exc:
            # Retain actual payment even if the produced payload cannot enter
            # the factual contract. No invalid observation becomes evidence.
            self._end_reason='analysis_blocked';observation=None;reports=[]
            ex.update(processing_completed=False,failure_reason='factual_commit_error',technical_error_type=type(exc).__name__)
            receipt=self.ledger.freeze_execution(ex,acquisition,None,executor_token=self._token)
        if receipt.get('new_evidence'):
            try:self._admit(observation)
            except Exception as exc:
                self._consumer_faults[tid]=type(exc).__name__;self._end_reason='analysis_blocked'
        if self._end_reason is None and self._elapsed>=self.config.time_budget_s-1e-9:self._end_reason='budget_exhausted'
        if self._end_reason is None and self._step>=self.config.max_actions:self._end_reason='request_cap_reached'
        self._active=self._end_reason is None
        result=dict(schema_version=VERSION,execution=ex,acquisition=acquisition,observations=[] if observation is None else [observation],
            reports=reports,request_intent=intent,review_observability=None,review_receipt=None,
            snapshot=self.snapshot(),ended=not self._active,end_reason=self._end_reason,full_task_complete=False)
        if kind=='inventory':
            if intent is None:
                result['review_receipt']=self.review_state.record_search_execution(result,result['snapshot'])
            else:
                result['review_observability']=self._actual_review_observability(intent,result)
                result['review_receipt']=self.review_state.consume(intent['intent_id'],result,result['snapshot'])
            result['snapshot']=self.snapshot()
        self.geometry.clear_route_cache();return clone(result)

    def finish(self):
        need(self._started and not self._finished,'unfinalized episode required')
        self._end_reason=self._end_reason or 'controller_stopped';self._active=False;self._finished=True
        return dict(schema_version=VERSION,episode_id=self._episode_id,end_reason=self._end_reason,actions=self._step,
            simulated_s=self._elapsed,snapshot=self.snapshot(),full_task_complete=False,completion_claim=None)

    def request_handoff(self,task_ids=None):
        need(self._started and not self._finished,'unfinalized task required')
        ids=sorted(self.tasks if task_ids is None else task_ids);need(ids and set(ids)<=set(self.tasks),'registered handoff tasks required')
        self._handoff=dict(status='requested_not_executed',task_ids=ids,new_observations=0,added_cost_s=0.,prior_end_reason=self._end_reason)
        return self.finish()

    def private_snapshot(self):
        need(self._started,'reset required');mixed=self.mixed_world.private_snapshot()
        return clone(dict(global_world_seed=self._seed,worlds={cid:w.snapshot() for cid,w in self.worlds.items()},
            inventory=mixed['inventory'],bearings=mixed['bearings'],mixed_world=mixed,
            observation_audits=mixed['observation_audits'],execution_random_audits=self._random_audits,fixture_overrides=self._fixtures,
            review_geometry_audits=self._review_geometry_audits))

    def numerical_audit(self):return clone(dict(schema_version=VERSION+'.numerical_views',views=self._math_views))
    def candidate_review_audit(self):return self.review_state.audit()

BridgeConfig=WholeBridgeConfig
MixedConfig=WholeBridgeConfig
BridgeEnv=WholeBridgeEnv
MixedEnv=WholeBridgeEnv
InventoryReviewEnv=WholeBridgeEnv
