"""CPU state-level bridge environment. Runner owns this object, policies do not.

No free observation at reset. Each inspect pays for graph execution and capture;
failure stops at the last reached node. All private snapshots are runner-only.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict,dataclass,field
from forensics.evidence.bridge_state_contract import VERSION,END_REASONS,public_copy,validate_result
from forensics.evidence.bridge_state_adapter import acquisition_to_event
from forensics.sim.bridge_geometry import BridgeConfig,build_bridge,add
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_agents import platforms,MODES,AgentConfig
from forensics.sim.bridge_motion import build_graph
from forensics.sim.bridge_tasks import build_task
from forensics.sim.bridge_damage import generate_damage,latent_risks,make_prior,validate_prior,validate_defects,rng_for
from forensics.sim.bridge_observation import ObservationConfig,ObservationModel


class InvalidAction(ValueError):
    """Rejected before execution; distinct from an internal contract failure."""


@dataclass(frozen=True)
class BridgeStateConfig:
    bridge: BridgeConfig | DrawingBridgeConfig = field(default_factory=DrawingBridgeConfig)
    agent_ids: tuple[str,...] = ('ground','spatial')
    platform_profile: str = 'task_conditioned'
    scope: str = 'p2_mixed'
    max_actions: int = 32
    time_budget_s: float = 240.
    samples_per_axis: int = 3
    quality_threshold: float = .3
    railing_region_max_length_m: float = 4.
    motion_max_step_m: float = 4.
    column_priority_bottom_m: float = 1.
    column_priority_top_m: float = .5
    column_priority_connection_margin_m: float = .25
    min_target_gap_m: float = .04
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    agent_configs: tuple[AgentConfig,...] = ()


class BridgeStateEnv:
    def __init__(self,config:BridgeStateConfig|None=None,*,defects=None,occluders=(),blocked_edges=(),
                 agent_overrides:tuple[AgentConfig,...]|None=None):
        # Old geometry remains explicitly selectable as bridge=BridgeConfig().
        self.config=config or BridgeStateConfig()
        self._geometry=build_bridge(self.config.bridge)
        self._agents=agent_overrides or self.config.agent_configs or platforms(self.config.agent_ids,self.config.platform_profile)
        if len({a.agent_id for a in self._agents})!=len(self._agents):
            raise ValueError('duplicate agent id')
        self._graphs={a.agent_id:build_graph(self._geometry,a,self.config.bridge.axes_x[2],
            scope=self.config.scope,max_step_m=self.config.motion_max_step_m) for a in self._agents}
        self._task=build_task(self._geometry,self._agents,self._graphs,scope=self.config.scope,
            samples_per_axis=self.config.samples_per_axis,max_actions=self.config.max_actions,
            time_budget_s=self.config.time_budget_s,quality_threshold=self.config.quality_threshold,
            railing_region_max_length_m=self.config.railing_region_max_length_m,
            column_priority_bottom_m=self.config.column_priority_bottom_m,
            column_priority_top_m=self.config.column_priority_top_m,
            column_priority_connection_margin_m=self.config.column_priority_connection_margin_m)
        self._candidates={c['id']:c for c in self._task['candidates']}
        self._provided_defects=copy.deepcopy(defects)
        self._occluders=tuple(occluders);self._hidden_blocked=set(blocked_edges)
        known_edges={eid for g in self._graphs.values() for eid in g.edges}
        if self._hidden_blocked-known_edges:
            raise ValueError('hidden obstacle references nonexistent edge')
        self._active=False

    def reset(self,seed:int=0,*,episode_id:str='episode_000',prior_mode='informative',prior_override=None) -> dict:
        if not isinstance(seed,int) or not episode_id:
            raise ValueError('runner must supply a private integer seed and neutral public episode id')
        self._seed=seed;self._episode_id=episode_id;self._step=0;self._elapsed=0.;self._ended=None;self._finished=False
        self._positions={aid:g.start for aid,g in self._graphs.items()}
        self._known_blocked={aid:set() for aid in self._graphs};self._occurrences={aid:0 for aid in self._graphs}
        components=sorted({r['component_id'] for r in self._task['regions']})
        risks=latent_risks(seed,components)
        self._defects=generate_damage(seed,self._geometry.surfaces,self._task['regions'],risks,
            self.config.min_target_gap_m) if self._provided_defects is None else tuple(copy.deepcopy(self._provided_defects))
        validate_defects(self._defects,self._geometry.surfaces)
        # Require one state record for each known asset even in nominal health.
        expected={r['surface_id'] for r in self._task['regions'] if r['task_kind']=='known_asset'}
        actual=[d.surface_id for d in self._defects if d.task_kind=='known_asset']
        if set(actual)!=expected or len(actual)!=len(expected):
            raise ValueError('each declared known asset requires exactly one private property record')
        self._sensor=ObservationModel(self._geometry,self.config.observation,seed,self._agents,self._task['regions'],self._occluders)
        counts={cid:sum(self._geometry.surface(d.surface_id).component_id==cid and d.task_kind=='instances' for d in self._defects) for cid in components}
        known_components={r['component_id'] for r in self._task['regions'] if r['task_kind']=='known_asset'}
        for cid in known_components:
            counts[cid]=int(any(self._geometry.surface(d.surface_id).component_id==cid and abs(d.attributes.get('offset_m',0.))>.02 for d in self._defects))
        self._prior=make_prior(seed,risks,prior_mode,counts,known_components) if prior_override is None else public_copy(prior_override)
        validate_prior(self._prior,set(components),privileged=prior_mode=='oracle_upper_bound')
        self._prior_mode=prior_mode;self._audit=[];self._records=[];self._active=True
        return public_copy(dict(schema_version=VERSION,episode_id=episode_id,task=self._task,
            prior=self._prior,agents=self._public_agents(),observations=[]))

    def _public_agents(self):
        return [dict(id=aid,node_id=nid,position_estimate_m=list(add(self._graphs[aid].nodes[nid].position,
            add(self._sensor.actual_offset[aid],self._sensor.pose_bias[aid]))),
            known_blocked_edges=sorted(self._known_blocked[aid])) for aid,nid in sorted(self._positions.items())]

    def step(self,action:dict) -> dict:
        if not self._active:
            raise RuntimeError('reset required; ended episodes cannot step')
        if not isinstance(action,dict) or set(action)-{'type','action_id','agent_id'}:
            raise InvalidAction('unexpected action fields; choose a declared action including its mode')
        if action.get('type','inspect')!='inspect':
            raise InvalidAction('use finish for complete/transfer decisions')
        candidate=self._candidates.get(action.get('action_id'))
        if candidate is None or candidate['agent_id']!=action.get('agent_id'):
            raise InvalidAction('unknown action or wrong platform')
        aid=candidate['agent_id'];agent=next(a for a in self._agents if a.agent_id==aid);graph=self._graphs[aid]
        self._step+=1;self._occurrences[aid]+=1;occurrence=self._occurrences[aid]
        rng=rng_for(self._seed,'motion',aid,occurrence)
        costs=dict(movement=0.,attempt_checks=0.,camera_adjustment=0.,acquisition=0.,processing=0.)
        traversed=[];distance=0.;failure=None;acquired=False;navigation=False;capture=None;audit=None
        start=self._positions[aid]
        starting_elapsed=self._elapsed

        def pay(part,seconds):
            nonlocal failure
            if self._elapsed+seconds>self.config.time_budget_s+1e-9:
                failure='insufficient_time_for_next_phase';self._ended='budget_exhausted';return False
            self._elapsed+=seconds;costs[part]+=seconds;return True

        path=graph.shortest_path(start,candidate['node_id'],self._known_blocked[aid])
        if path is None:
            if pay('attempt_checks',.2*agent.time_multiplier):
                failure='no_known_path'
        else:
            for edge in path:
                if not pay('attempt_checks',.15*agent.time_multiplier):
                    break
                a=add(graph.nodes[edge.start].position,self._sensor.actual_offset[aid])
                b=add(graph.nodes[edge.end].position,self._sensor.actual_offset[aid])
                blocked=edge.edge_id in self._hidden_blocked or any(o.intersects(a,b,margin=agent.radius_m,open_ends=False) for o in self._occluders)
                blocked=blocked or self._geometry.blocked(a,b,margin=agent.radius_m,navigation=True)
                if blocked:
                    failure='path_blocked';self._known_blocked[aid].add(edge.edge_id);break
                if rng.random()<agent.navigation_failure:
                    failure='motion_failure';break
                if not pay('movement',edge.time_s):
                    break
                self._positions[aid]=edge.end;traversed.append(edge.edge_id);distance+=edge.length_m
            navigation=self._positions[aid]==candidate['node_id'] and failure is None
            if navigation and pay('camera_adjustment',.3*agent.time_multiplier):
                mode=MODES[candidate['mode']]
                if pay('acquisition',mode['acquisition_s']*agent.time_multiplier):
                    if rng_for(self._seed,'acquisition',aid,occurrence).random()<agent.acquisition_failure:
                        failure='acquisition_failure'
                    elif pay('processing',mode['processing_s']*agent.time_multiplier):
                        capture,audit=self._sensor.capture(self._task,candidate,self._defects,occurrence);acquired=True
        # Canonical summation: the first cumulative amount must be exactly the
        # sum of its parts, including under the legacy M2 strict comparison.
        self._elapsed=starting_elapsed+sum(costs.values())
        if self._step>=self.config.max_actions or self._elapsed>=self.config.time_budget_s-1e-9:
            self._ended='budget_exhausted'
        node=self._positions[aid]
        ex=dict(id=f'{self._episode_id}:exec{self._step:04d}',episode_id=self._episode_id,step_index=self._step,
            agent_id=aid,action_id=candidate['id'],requested_node=candidate['node_id'],actual_node=node,
            position_estimate_m=list(add(graph.nodes[node].position,add(self._sensor.actual_offset[aid],self._sensor.pose_bias[aid]))),
            navigation_success=navigation,acquisition_success=acquired,
            evidence_assessment_status='not_assessed',failure_reason=failure,
            traversed_edges=traversed,distance_m=distance,cost_s=costs,elapsed_s=sum(costs.values()),
            cumulative_s=self._elapsed,remaining_time_s=max(0.,self.config.time_budget_s-self._elapsed),
            remaining_actions=max(0,self.config.max_actions-self._step),
            actual_reachability_feedback='blocked' if failure=='path_blocked' else 'reached' if navigation else 'unknown')
        observations=[]
        if acquired:
            ex['evidence_assessment_status']='qualified_proxy' if any(p['status']=='observed' and p['quality_proxy']>=self.config.quality_threshold for r in capture['regions'] for p in r['samples']) else 'insufficient'
            observations=[acquisition_to_event(self._task,ex,candidate,capture)]
            audit['execution_id']=ex['id'];audit['agent_id']=aid;audit['mode']=candidate['mode'];audit['viewpoint_id']=candidate['viewpoint_id']
            for i,item in enumerate(audit['attribute_evidence']):
                item['observation_id']=ex['id']+f':obs0:d{i}'
            self._audit.append(audit)
        result=dict(schema_version=VERSION,execution=ex,observations=observations,agents=self._public_agents(),
            ended=self._ended is not None,end_reason=self._ended)
        validate_result(self._task,result)
        self._records.append(copy.deepcopy(result));self._active=self._ended is None
        return public_copy(result)

    def finish(self,decision:str,report:dict) -> dict:
        report=public_copy(report)
        if not hasattr(self,'_episode_id'):
            raise RuntimeError('reset required')
        if decision not in END_REASONS:
            raise ValueError('unknown end decision')
        if self._ended is not None and decision != self._ended:
            raise ValueError('cannot overwrite terminal reason')
        if hasattr(self,'_finished') and self._finished:
            raise RuntimeError('episode already finalized')
        if decision=='budget_exhausted' and self._ended is None:
            raise ValueError('budget end is owned by environment')
        self._active=False;self._ended=decision;self._finished=True
        return public_copy(dict(schema_version=VERSION,episode_id=self._episode_id,end_reason=decision,
            report=report,simulated_s=self._elapsed,actions=self._step))

    def _evaluation_snapshot(self) -> dict:
        """Private runner/evaluator handoff, never included in public reset/step."""
        return copy.deepcopy(dict(seed=self._seed,prior_condition=self._prior_mode,
            defects=[asdict(d) for d in self._defects],acquisitions=self._audit,
            config=asdict(self.config),hidden_blocked_edges=sorted(self._hidden_blocked)))
