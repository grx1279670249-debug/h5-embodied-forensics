"""Four-arm public priority planner over unchanged evidence and review rules."""
from __future__ import annotations
from copy import deepcopy
import math

from forensics.inference.h5_column_inventory_priority import digest,need,validate_priority_table,_reject_private
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy,_review_decision
from forensics.policies.h5_bridge_reference_policies import zone_plan,STATIONS

VERSION='h5.column_inventory_bounded_prior_policy.v1'
ARMS=('N-S','P-S','N-F','P-F')


def search_best(task,tid,quotes,snapshot,weights,covered):
    """Same public search eligibility; only within-column numerator changes."""
    entry=task['registry'][tid];best=None;legal=0;positive=0;zero=0
    left=snapshot['execution']['remaining_budget_s'];attempts=snapshot['execution']['task_pose_attempts']
    for aid in sorted(entry['action_ids']):
        a=task['actions'][aid];cost=quotes[aid]
        if cost is None or cost>left+1e-9 or not a['qualified_patch_ids']:continue
        if attempts.get(tid+'|'+a['pose_group_id'],0)>=3:continue
        need(type(cost) in (int,float) and math.isfinite(cost) and cost>0,'positive complete public quote required')
        legal+=1
        numerator=math.fsum(weights[p] for p in a['qualified_patch_ids'] if p not in covered)
        if numerator<=0:zero+=1;continue
        positive+=1;c=dict(action_id=aid,task_id=tid,component_id=entry['component_id'],task_kind='inventory',
            pose_group_id=a['pose_group_id'],numerator=numerator,score=numerator/cost,nominal_cost_s=cost)
        if best is None or c['score']>best['score'] or (c['score']==best['score'] and aid<best['action_id']):best=c
    return best,dict(feasible_candidates=legal,positive_gain_candidates=positive,zero_gain_candidates=zero)


class ColumnPriorPolicy:
    policy_id=VERSION

    def __init__(self,task,priority_table,arm='N-S'):
        need(arm in ARMS,'unknown four-arm identifier');validate_priority_table(task,priority_table)
        self._task=deepcopy(task);self._priority=deepcopy(priority_table);self.arm=arm
        self._inner=CompiledInventoryReviewPolicy(task);self._zones=zone_plan(task)
        order=task['scheduler_task_order']
        for zone in self._zones:
            members=set(zone['task_ids'])
            zone['task_ids']=[tid for tid in order if tid in members]
            need(set(zone['task_ids'])==members,'regional task order omitted a registered member')
        self._zone=0;self._visit=0;self._visit_requests=0;self._pointers=[0]*len(self._zones)
        self._covered={tid:set() for tid in priority_table['tasks']};self._last_step=0;self._total=0
        self._transitions=[];self._pending=None;self._episode_id=None
        self._weights={tid:{pid:r['pi_'+arm[0]] for pid,r in e['patches'].items()} for tid,e in priority_table['tasks'].items()}

    def snapshot(self):
        result=dict(schema_version=VERSION+'.sidecar',arm=self.arm,priority_sha256=self._priority['priority_sha256'],
            episode_id=self._episode_id,zone_index=self._zone,visit_index=self._visit,
            accepted_requests_in_visit=self._visit_requests,max_accepted_requests_per_visit=8,
            region_task_order_by_zone={z['zone_id']:list(z['task_ids']) for z in self._zones},
            next_task_index_by_zone={z['zone_id']:self._pointers[i] for i,z in enumerate(self._zones)},
            search_covered_patch_ids_by_task={tid:sorted(v) for tid,v in self._covered.items()},
            last_accepted_step=self._last_step,accepted_requests_total=self._total,zone_transitions=deepcopy(self._transitions),
            coverage_mode='requested_nominal_plan' if self.arm[-1]=='S' else 'actual_qualified_search_observation',
            inventory_probability_assessed=False,engineering_completion_assessed=False)
        result['sidecar_sha256']=digest(result);return result

    export_state=snapshot

    def _advance(self,reason):
        self._transitions.append(dict(from_zone=self._zone,visit_index=self._visit,accepted_requests=self._visit_requests,
                                      after_step=self._last_step,reason=reason))
        self._zone=(self._zone+1)%len(self._zones);self._visit+=1;self._visit_requests=0

    def _in_zone(self,aid,zone):
        a=self._task['actions'][aid]
        if a['task_id'] not in zone['task_ids']:return False
        if zone['rail_x_range'] is not None and a['component_id'].startswith('RAIL_'):
            lo,hi=zone['rail_x_range'];x=a['platform_position_m'][0]
            return (x>=lo or zone['zone_id']=='rail_span:0') and (x<hi or zone['zone_id']==f'rail_span:{len(STATIONS)-2}')
        return True

    def choose(self,snapshot,quotes,review_state,opportunities):
        for value in (snapshot,quotes,review_state,opportunities):_reject_private(value)
        need(self._pending is None,'observe accepted or explicitly rejected result before choosing again')
        need(snapshot['execution']['requests_used']==self._last_step,'policy did not observe every accepted execution')
        if self._episode_id is not None:need(snapshot['episode_id']==self._episode_id,'policy cannot cross episodes')
        caller_before=self.snapshot()['sidecar_sha256']
        if self._visit_requests>=8:self._advance('accepted_request_visit_cap')
        for skipped in range(len(self._zones)):
            zone=self._zones[self._zone];masked={aid:q if self._in_zone(aid,zone) else None for aid,q in quotes.items()}
            ops=[o for o in opportunities if self._in_zone(o['opportunity']['action_id'],zone)]
            # Original validator/eligibility, severe/bearing and rail search are retained.
            raw=self._inner.choose(snapshot,masked,review_state,ops)
            base=deepcopy(raw);base['policy_id']=raw['base_policy_id'];base['context_sha256']=raw['base_context_sha256']
            early=raw['reason'] in ('execution_not_ready','request_cap_reached','global_budget_exhausted')
            for row in base['task_summaries']:
                tid=row['task_id']
                if row['task_kind']=='inventory':row['best']=deepcopy(row['base_search_best'])
                if tid in self._weights and row['current'] and not early:
                    best,counts=search_best(self._task,tid,masked,snapshot,self._weights[tid],self._covered[tid])
                    row['best']=best;row.update(counts)
                    row['reference_objective']='normalized_public_external_location_mass_not_yet_search_covered_per_cost'
            members=zone['task_ids'];pointer=self._pointers[self._zone]
            base['scan_order']=members[pointer:]+members[:pointer]
            decision_state=self.snapshot()
            context=digest(dict(frozen_inner_context_sha256=raw['context_sha256'],priority_sha256=self._priority['priority_sha256'],
                                sidecar_sha256=decision_state['sidecar_sha256'],scan_order=base['scan_order']))
            decision=_review_decision(self._task,snapshot,masked,review_state,ops,base,context)
            for row in decision['task_summaries']:
                if row['task_id'] in self._weights:
                    row['column_search_priority']=dict(arm=self.arm,priority_sha256=self._priority['priority_sha256'],
                        search_coverage_count=len(self._covered[row['task_id']]),calibrated_probability=False)
                    if row.get('inventory_mode')=='search':row['reference_objective']='normalized_public_external_location_mass_not_yet_search_covered_per_cost'
            decision.update(policy_id=VERSION,arm=self.arm,episode_id=snapshot['episode_id'],zone_id=zone['zone_id'],zone_index=self._zone,
                visit_index=self._visit,accepted_requests_before=self._visit_requests,region_pointer_before=pointer,
                sidecar_before_sha256=decision_state['sidecar_sha256'],choose_input_sidecar_sha256=caller_before,
                priority_sha256=self._priority['priority_sha256'],mask_is_scheduling_not_physical_unreachability=True,
                persistent_pointer_does_not_change_factual_last_task_id=True,inventory_probability_assessed=False)
            if decision['status']=='chosen':
                decision['reason']='bounded_region_persistent_rotation_with_column_location_priority'
                decision['termination_reason']=None
                self._pending=deepcopy(decision);return decision
            if early:return decision
            self._advance('no_legal_affordable_positive_search_or_review_action')
        decision.update(reason='complete_region_cycle_without_executable_action',termination_reason='complete_region_cycle_without_executable_action',
                        status='terminated',sidecar_after_choose_sha256=self.snapshot()['sidecar_sha256'])
        return decision

    def observe(self,step,decision):
        need(self._pending is not None and decision==self._pending,'observe must bind the pending decision exactly')
        ex=step.get('execution') if isinstance(step,dict) else None
        if ex is None:
            need(isinstance(step,dict) and step.get('status') in ('rejected','illegal_request'),'explicit rejected request required')
            self._pending=None;return self.snapshot()
        aid=decision['action_id'];a=self._task['actions'][aid];tid=a['task_id']
        need(ex.get('action_id')==aid and ex.get('task_id')==tid and ex.get('step_index')==self._last_step+1,'accepted execution does not bind decision/next step')
        need(step['snapshot']['execution']['requests_used']==ex['step_index'],'accepted snapshot request count differs')
        need(ex.get('episode_id')==step['snapshot']['episode_id']==decision['episode_id'],'execution/decision/snapshot episode identity differs')
        need(step['snapshot']['execution']['last_task_id']==tid,'factual last task differs from accepted execution')
        if self._episode_id is not None:need(ex['episode_id']==self._episode_id,'accepted execution changed episode')
        need(decision['zone_index']==self._zone and decision['visit_index']==self._visit and self._visit_requests<8,'accepted execution outside active bounded visit')
        observations=step.get('observations',[])
        need(type(observations) is list and len(observations)<=1,'one typed observation at most per accepted request')
        need(type(ex.get('processing_completed')) is bool and type(ex.get('acquisition_success')) is bool,'explicit accepted execution outcomes required')
        need(len(observations)==int(ex['processing_completed']),'processing result omitted or invented its observation')
        for obs in observations:
            need(ex['acquisition_success'] and obs.get('execution_id')==ex['id'] and obs.get('task_id')==tid and obs.get('status')=='completed',
                 'returned observation does not bind the successful accepted request')
        additions=set()
        if tid in self._covered and decision['request_mode']=='search':
            if self.arm[-1]=='S':additions.update(a['qualified_patch_ids'])
            else:
                threshold=self._task['registry'][tid]['quality_min_inclusive'];known=set(self._task['registry'][tid]['patches'])
                for obs in observations:
                    need(ex.get('processing_completed') is True and ex.get('acquisition_success') is True,'observation without completed acquisition/processing')
                    need(obs.get('execution_id')==ex['id'] and obs.get('task_id')==tid and obs.get('status')=='completed','search observation execution/task binding differs')
                    ids=[r['patch_id'] for r in obs['coverage']];need(len(ids)==len(set(ids)) and set(ids)<=known,'search coverage identities differ')
                    for row in obs['coverage']:
                        q=row.get('quality')
                        if row['status']=='observed' and type(q) in (int,float) and math.isfinite(q) and q>=threshold:
                            additions.add(row['patch_id'])
        members=self._zones[self._zone]['task_ids'];need(tid in members,'accepted task outside active region')
        if tid in self._covered:self._covered[tid].update(additions)
        self._pointers[self._zone]=(members.index(tid)+1)%len(members)
        self._visit_requests+=1;self._total+=1;self._last_step=ex['step_index'];self._episode_id=ex['episode_id'];self._pending=None
        return self.snapshot()
