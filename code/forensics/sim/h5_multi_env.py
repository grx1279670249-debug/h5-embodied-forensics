"""One physical executor, budget and factual ledger for the P2 two-column task.

The inherited Model-A step implements the already verified continuous motion
and phase costs. Its one-column processing labels are explicitly rebound at
the factual boundary to the actual selected component. Mathematical models
are component-local; switching never resets physical state or evidence.
"""
from __future__ import annotations
from collections import Counter
import copy,json,math
from dataclasses import dataclass,asdict

from forensics.inference.h5_contract import InputError,OutOfScope
from forensics.inference.h5_component_core import ComponentBinding,ComponentBelief
from forensics.sim.h5_component_world import ComponentWorld
from forensics.evidence.h5_multi_provenance import MultiEvidenceLedger,sha,canonical
from forensics.sim.h5_multi_geometry import P2MultiGeometry
from forensics.sim.h5_model_a_env import ModelAEnv,_uniform
from forensics.sim.h5_model_a_geometry import boxes_from_records
from forensics.sim.h5_reliable_core_env import _indexed_core
from forensics.policies.h5_feedback_policy import pose_group_id
from forensics.sim.motion_protocol import Polyline
from forensics.sim.h5_reliable_core_world import make_reliable_payload

VERSION='h5.p2_shared_execution.v1'


@dataclass(frozen=True)
class MultiConfig:
    max_actions:int=864
    time_budget_s:float=1200.
    def __post_init__(self):
        if type(self.max_actions) is not int or not 1<=self.max_actions<=864:
            raise InputError('shared P2 envelope allows 1..864 requests')
        if type(self.time_budget_s) not in (int,float) or not math.isfinite(self.time_budget_s) or not 0<self.time_budget_s<=1200:
            raise InputError('shared P2 budget must be positive and at most 1200 seconds')


class _WorldRouter:
    def __init__(self,worlds,owners):self.worlds,self.owners=worlds,owners
    def observe(self,capture_root,patch_id,quality,**kwargs):
        return self.worlds[self.owners[patch_id]].observe(capture_root,patch_id,quality,**kwargs)


class P2MultiEnv(ModelAEnv):
    def __init__(self,*,geometry=None,config=None,agent_prior_variants=None):
        self.geometry=P2MultiGeometry() if geometry is None else geometry
        self.config=MultiConfig() if config is None else config
        if type(self.config) is not MultiConfig:raise InputError('explicit MultiConfig required')
        self.bindings={cid:ComponentBinding(entry) for cid,entry in self.geometry.components.items()}
        variants={cid:'structural' for cid in self.bindings}
        if agent_prior_variants is not None:
            if set(agent_prior_variants)!=set(variants):raise InputError('complete per-component agent assumptions required')
            variants.update(agent_prior_variants)
        if any(v not in {'structural','area_neutral','same_area_misaligned'} for v in variants.values()):
            raise InputError('unknown component prior')
        self.__variants=copy.deepcopy(variants)
        core=make_reliable_payload()
        self.profile=dict(id='multi_visual_core_primary',processor_id='synthetic_reliable_visual_reporter',
            version='1',config_ref='sha256:'+sha(dict(components=sorted(self.bindings),
                model=core['model'],observation_model=core['observation_model'],
                scopes={cid:sorted(entry['patches']) for cid,entry in self.geometry.components.items()},
                quality_gate=.8,scope_crop='requested_component_only')),
            quality_basis='synthetic_geometry_not_field_calibration')
        self._task={**self.geometry.public_task_geometry(),
            'schema_version':VERSION,'id':'p2_two_column_shared_execution_v1','image':None,
            'source_kind':'synthetic_state','max_actions':self.config.max_actions,
            'time_budget_s':self.config.time_budget_s,'completion_rule_enabled':False,
            'motion_protocol':'continuous_distance_core_v1','completion_claim':None,
            'scope_crop':'only the requested component is processed; other surfaces are not negative observations',
            'execution_parameters':dict(request_checks_s=.5,preparation_s=.3,acquisition_s=2.,processing_s=.4,
                acquisition_failure=.02,navigation_profile='core',speed_m_s=self.geometry.agent.speed_m_s,
                time_multiplier=self.geometry.agent.time_multiplier,basis='unchanged_synthetic_phase_cost_contract'),
            'source_semantics':'one shared visual source across all components; C is declared normal',
            'component_tasks':{cid:dict(task_kind='severe_event_presence',property_id='buckling_presence',
                scope_ref=cid+':grid.v1',calibrated_completion_enabled=False,
                allowed_result_states=['evidence_accumulating','undetermined','handoff_requested']) for cid in self.bindings},
            'belief_semantics':'one component-local SH belief per registered component; no bridge-level probability',
            'world_dependence_assumption':'independent component S/F and Gamma draws in this declared implementation version',
            'max_requests_per_nominal_pose':3,'numerical_max_reports_per_position':32}
        self.__frozen=sha(dict(task=self._task,config=asdict(self.config),variants=self.__variants))
        self._active=False;self._finished=False;self._active_component=None;self._active_action=None

    def _assert_config(self):
        if sha(dict(task=self._task,config=asdict(self.config),variants=self.__variants))!=self.__frozen:
            raise InputError('frozen shared configuration changed')

    def public_task(self):self._assert_config();return json.loads(canonical(self._task))

    def reset(self,seed=0,*,episode_id='episode_0000',cell_overrides=None,
              execution_uniform_overrides=None,observation_uniform_overrides=None,
              obstacles=(),start_node=None,no_path_action_ids=(),route_overrides=None):
        self._assert_config()
        if self._active:raise RuntimeError('cannot reset a live shared task when changing components')
        if type(seed) is not int or not isinstance(episode_id,str) or not episode_id:raise InputError('private seed and neutral episode ID required')
        node=self.geometry.start if start_node is None else start_node
        if node not in self.geometry.nodes:raise InputError('unknown shared start node')
        boxes=boxes_from_records(obstacles);position=self.geometry.nodes[node]
        if any(b.intersects(position,position,margin=self.geometry.agent.radius_m,open_ends=False) for b in boxes):
            raise InputError('initial platform intersects obstacle')
        overrides=copy.deepcopy(cell_overrides or {})
        if set(overrides)-set(self.bindings):raise InputError('unknown component B fixture')
        execution=_indexed_core(execution_uniform_overrides,self.config.max_actions,'execution fixtures')
        for slot,values in execution.items():
            if set(values)-{'acquisition'}:raise InputError('unknown execution fixture')
            execution[slot]={k:_uniform(v) for k,v in values.items()}
        observation=_indexed_core(observation_uniform_overrides,self.config.max_actions,'observation fixtures')
        for slot,patches in observation.items():
            if set(patches)-set(self.geometry.patches):raise InputError('unknown global fixture patch')
            for pid,values in patches.items():
                if set(values)-{'qualification','classification'}:raise InputError('unknown observation fixture')
                observation[slot][pid]={k:_uniform(v) for k,v in values.items()}
        no_path=tuple(no_path_action_ids)
        if len(set(no_path))!=len(no_path) or set(no_path)-set(self.geometry.actions):raise InputError('unknown no-path action')
        routes=copy.deepcopy(route_overrides or {})
        if set(routes)-set(self.geometry.actions):raise InputError('unknown route override')
        routes={aid:r if isinstance(r,Polyline) else Polyline(tuple(tuple(p) for p in r)) for aid,r in routes.items()}
        worlds={cid:ComponentWorld(binding,seed,cell_overrides=overrides.get(cid)) for cid,binding in self.bindings.items()}
        beliefs={cid:ComponentBelief(binding,variant=self.__variants[cid]) for cid,binding in self.bindings.items()}
        self.worlds,self.beliefs=worlds,beliefs
        nominal={aid:{r['patch_id']:r['quality_proxy'] for r in self.geometry.quality_rows(aid)
                      if r['model_scope_supported']} for aid in self.geometry.actions}
        self.ledger=MultiEvidenceLedger(self.geometry.components,self.geometry.actions,self.profile,nominal,
                                       episode_id+':visual:source0')
        self._world=_WorldRouter(worlds,self.geometry.patch_owners)
        self._seed,self._episode_id=seed,episode_id
        self._boxes,self._no_path,self._route_overrides=boxes,frozenset(no_path),routes
        self._execution_overrides,self._observation_overrides=execution,observation
        self._node,self._last_reached_node,self._position=node,node,position
        self._elapsed,self._step,self._capture_count=0.,0,0
        self._stages,self._history,self._execution_audits=[],[],[]
        self._end_reason,self._execution_pending=None,None
        self._active,self._finished=True,False
        self._pose_requests=Counter();self._admitted=set();self._handoff=None
        self._active_component=None;self._active_action=None
        self._physical_execution=None
        self._source_alias=dict(original_source_id=episode_id+':visual:source0',model_source_group='visual_0',
            scope='whole_episode_all_registered_components',source_reset_on_component_switch=False)
        self._private_fixtures=dict(cells=overrides,execution=execution,observation=observation,
            obstacles=[asdict(x) for x in boxes],no_path=list(no_path),routes={k:[list(p) for p in v.points] for k,v in routes.items()})
        return dict(schema_version=VERSION,episode_id=episode_id,task=self.public_task(),snapshot=self._snapshot())

    def _normalize_fact(self,record):
        r=copy.deepcopy(record);cid=r.get('component_id') or self._active_component
        if 'patch_id' in r:
            owner=self.geometry.patch_owners.get(r['patch_id'])
            if r.get('component_id',owner)!=owner:raise InputError('factual component contradicts registered patch owner')
            cid=owner
        if cid not in self.bindings:raise InputError('factual record requires actual component owner')
        if self._active_component is None and r.get('component_id')!=cid:
            raise InputError('external factual delivery must name its registered component')
        r['component_id']=cid
        if r['kind']=='acquisition' and self._active_action is not None:
            action=self.geometry.actions[self._active_action]
            r['pose']=dict(frame_id='world',position=list(action['camera_position_m']),forward=list(action['forward']))
        if r['kind'] in {'selection','report'}:
            if self._active_component is None and r.get('scope_ref')!=cid+':grid.v1':
                raise InputError('external factual delivery has a contradictory scope')
            r['scope_ref']=cid+':grid.v1'
        if r['kind']=='report':r.setdefault('capture_root',r['processing_id'].removesuffix(':primary'))
        if r['kind']=='processing_request':
            for target in r['targets']:
                owner=self.geometry.patch_owners[target['patch_id']]
                if owner!=cid:raise InputError('processing expanded the requested component crop')
                target['component_id']=cid;target['scope_ref']=cid+':grid.v1'
        return r

    def deliver(self,record,message_id=None):
        if not hasattr(self,'ledger'):raise RuntimeError('reset required')
        if record.get('kind')=='execution_receipt':raise InputError('physical execution receipts cannot be externally delivered')
        r=self._normalize_fact(record)
        if message_id is None:message_id=f'{self._episode_id}:message{len(self.ledger._deliveries)+1:06d}'
        receipt=self.ledger.receive(message_id,r)
        if r['kind']=='execution' and self._physical_execution is not None:
            physical=dict(self._physical_execution,kind='execution_receipt',id=r['id']+':physical',execution_ref=r['id'],
                actual_node=self._node,actual_position_m=list(self._position))
            self.ledger.freeze_execution(f'{self._episode_id}:message{len(self.ledger._deliveries)+1:06d}',physical)
        self._stage('provenance_delivered',message_id=message_id,record_kind=r['kind'],record_id=r['id'],
                    receipt_status=receipt['status'],delivery_sequence=receipt['sequence'])
        return receipt

    def _stage(self,kind,**fields):
        physical=getattr(self,'_physical_execution',None)
        if physical is not None:
            if kind=='phase_paid':physical['phase_costs'][fields['phase']]+=fields['cost_s']
            elif kind=='movement_finished':physical['phase_costs']['movement']+=fields['cost_s']
            elif kind in {'capture_succeeded','capture_failed'}:
                physical['capture_root']=fields['acquisition_id'];physical['acquisition_success']=kind=='capture_succeeded'
            elif kind=='execution_interface_error':physical['processing_completed']=False
        if kind=='targets_frozen':
            rows=self.geometry.quality_rows(self._active_action,self._boxes)
            quality={r['patch_id']:r['quality_proxy'] for r in rows if r['model_scope_supported']}
            if set(quality)!=set(fields['target_ids']):raise InputError('actual target manifest differs from captured geometry')
            capture=fields['acquisition_id']
            self._physical_execution['patch_quality']=copy.deepcopy(quality)
            self.deliver(dict(kind='target_manifest',id=capture+':targets',component_id=self._active_component,
                              acquisition_id=capture,patch_quality=quality))
        return ModelAEnv._stage(self,kind,component_id=self._active_component,**fields)

    def _checkpoint(self,phase):
        if phase=='complete_target_reports_received' and self._physical_execution is not None:
            self._physical_execution['processing_completed']=True
        return ModelAEnv._checkpoint(self,phase)

    def _snapshot(self):
        projection=self.ledger.project()
        for item in projection['selected']:
            cid=item['component_id'];r=item['report']
            if projection['component_status'][cid]=='ready' and r['id'] not in self._admitted:
                self.beliefs[cid].receive(r,capture_root=item['capture_root']);self._admitted.add(r['id'])
        components={}
        for cid,belief in self.beliefs.items():
            state=belief.snapshot()
            state.update(task_kind='severe_event_presence',property_id='buckling_presence',probability_scope='component_only')
            facts=[copy.deepcopy(x['report']) for x in projection['selected'] if x['component_id']==cid]
            if projection['component_status'][cid]!='ready':
                previous_projection=state['projection']['projection_id']
                state.update(status=projection['component_status'][cid],current=False,posterior=None,
                    canonical_posterior=None,numerical_validation=None,
                    projection=dict(status=projection['component_status'][cid],
                        last_math_projection_id=previous_projection,current_math_payload_available=False,
                        source_global_projection_id=projection['projection_id']),
                    provenance_gate=dict(status=projection['component_status'][cid],issues=[x for x in projection['issues'] if x['component_id']==cid]))
            state['reports']=facts
            counter=Counter(r['patch_id'] for r in facts)
            state['report_counts']={pid:counter.get(pid,0) for pid in self.geometry.components[cid]['patches']}
            seen={r['patch_id'] for r in facts};info={r['patch_id'] for r in facts if r['qualification'] and r['outcome'] in {'buckling_cue','local_no_detection'}}
            entry=self.geometry.components[cid]
            state['scope_status']=dict(full_scope_patch_ids=sorted(entry['patches']),
                supported_patch_ids=list(entry['supported_patch_ids']),unsupported_patch_ids=list(entry['unsupported_patch_ids']),
                reported_patch_ids=sorted(seen),informative_patch_ids=sorted(info),
                no_report_patch_ids=sorted(set(entry['patches'])-seen),no_informative_report_patch_ids=sorted(set(entry['patches'])-info),
                component_task_complete=False,completion_claim=None,sufficiency_evaluated=False)
            components[cid]=state
        paid=float(projection['counts']['known_execution_cost_s'])
        if abs(paid-self._elapsed)>1e-9:raise InputError('global ledger cost differs from physical executor')
        gate=None
        if projection['global_execution_blocked']:gate=dict(status='global_execution_conflict')
        elif self._execution_pending is not None:gate=dict(status='processing_pending',subtype=self._execution_pending)
        elif self._node is None:gate=dict(status='no_current_route_node')
        ready=gate is None and any(c.get('current') is True for c in components.values())
        result=dict(schema_version=VERSION+'.state',episode_id=self._episode_id,status='ready' if ready else 'blocked',current=ready,
            agent=dict(id='spatial',node_id=self._node,actual_position_m=list(self._position)),
            execution=dict(requests_used=self._step,elapsed_s=self._elapsed,time_budget_s=self.config.time_budget_s,
                max_requests=self.config.max_actions,remaining_budget_s=max(0.,self.config.time_budget_s-self._elapsed),
                remaining_requests=self.config.max_actions-self._step,pose_attempts=dict(self._pose_requests)),
            components=components,factual_projection=dict(projection_id=projection['projection_id'],counts=projection['counts'],
                component_status=projection['component_status'],issues=projection['issues']),
            blocked_components=sorted(cid for cid,c in components.items() if not c.get('current')),
            task_status=dict(full_task_complete=False,completion_claim=None,engineering_sufficiency_evaluated=False,
                unresolved_component_ids=sorted(self.bindings),bridge_event_probability=None,
                component_probability_aggregation='not_computed',handoff=copy.deepcopy(self._handoff)),
            execution_gate=gate)
        result['snapshot_id']='state:'+sha(result)
        return json.loads(canonical(result))

    def _coverage(self,snapshot):
        return dict(full_scope_patch_count=len(self.geometry.patches),component_scope_status={c:x['scope_status'] for c,x in snapshot['components'].items()},
                    full_task_complete=False,sufficiency_not_evaluated=True)

    def step(self,action):
        self._assert_config()
        if not self._active:raise RuntimeError('reset required or shared task ended')
        if type(action) is not dict or set(action)!={'action_id'} or action['action_id'] not in self.geometry.actions:
            raise InputError('exactly one registered global action_id required')
        candidate=self.geometry.actions[action['action_id']];cid=candidate['component_id']
        before=self._snapshot()
        if not before['current'] or not before['components'][cid]['current']:raise InputError('execution or selected component evidence blocked')
        group=pose_group_id(candidate['camera_position_m'],candidate['forward'])
        if self._pose_requests[group]>=3:raise InputError('same global camera pose already requested three times')
        counts=Counter(r['patch_id'] for r in before['components'][cid]['reports'])
        if any(r['model_scope_supported'] and counts[r['patch_id']]>=32 for r in self.geometry.quality_rows(action['action_id'])):
            raise OutOfScope('one of the actual supported positions would exceed 32 reports')
        self._pose_requests[group]+=1
        self._active_component,self._active_action=cid,action['action_id']
        self._physical_execution=dict(component_id=cid,action_ref=action['action_id'],
            phase_costs=dict.fromkeys(('request_checks','movement','preparation','acquisition','processing'),0.),
            capture_root=None,acquisition_success=False,processing_completed=False,patch_quality={})
        try:
            result=ModelAEnv.step(self,action)
            result['schema_version']=VERSION;result['execution']['component_id']=cid
            result['reports']=[self._normalize_fact(r) for r in result['reports']]
            if result['acquisition'] is not None:result['acquisition']=self._normalize_fact(result['acquisition'])
            result['snapshot']=result.pop('provenance_snapshot')
            self._history[-1]=copy.deepcopy(result)
            self.geometry.clear_route_cache()
            return json.loads(canonical(result))
        finally:self._active_component,self._active_action,self._physical_execution=None,None,None

    def take_public_history(self):
        """Transfer archived step objects to a consumer without duplicating them.

        This drains only the optional public tape. Factual evidence, component
        beliefs, physical state and global counters remain owned by the task.
        Consumers must retain or persist the returned list before discarding it.
        """
        if not hasattr(self,'worlds'):raise RuntimeError('reset required')
        result=self._history
        self._history=[]
        return result

    def finish(self):
        self._assert_config()
        if not hasattr(self,'worlds') or self._finished:raise RuntimeError('reset required or shared task already finished')
        self._end_reason=self._end_reason or 'controller_stopped'
        self._active=False;self._finished=True
        return dict(schema_version=VERSION,episode_id=self._episode_id,end_reason=self._end_reason,
            actions=self._step,simulated_s=self._elapsed,actual_node=self._node,actual_position_m=list(self._position),
            snapshot=self._snapshot(),completion_claim=None,full_task_complete=False)

    def request_handoff(self,component_ids=None):
        if not hasattr(self,'worlds') or self._finished or self._handoff is not None:
            raise RuntimeError('one unfinalized shared task required')
        ids=sorted(self.bindings if component_ids is None else component_ids)
        if not ids or set(ids)-set(self.bindings):raise InputError('handoff requires registered components')
        self._handoff=dict(status='requested_not_executed',component_ids=ids,new_reports=0,added_cost_s=0.,
                           prior_end_reason=self._end_reason)
        self._end_reason=self._end_reason or 'handoff_requested'
        return self.finish()

    def private_snapshot(self):
        if not hasattr(self,'worlds'):raise RuntimeError('reset required')
        return copy.deepcopy(dict(schema_version=VERSION+'.private',global_world_seed=self._seed,
            worlds={cid:w.snapshot() for cid,w in self.worlds.items()},
            agent_prior_variants=self.__variants,fixture_overrides=self._private_fixtures,
            execution_random_audits=self._execution_audits,environment_config=asdict(self.config)))
