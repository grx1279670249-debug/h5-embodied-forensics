"""Public rail-side batching; old sources and scientific scoring are unchanged.

The inherited choose body is copied verbatim except for one scan-order hook and
one metadata-only trace call.  Station scans return the original order.  Four is
only a preference threshold, never a side quota; accepted-task run counts can
reach eight if the opposite side has no executable action.
"""
from __future__ import annotations
from copy import deepcopy
from forensics.inference.h5_column_inventory_priority import digest,need,_reject_private
from forensics.inference.h5_column_location_controls import legacy_priority_table
from forensics.policies.h5_column_prior_policy import ColumnPriorPolicy,search_best,VERSION
from forensics.policies.h5_inventory_compiled_policy import _review_decision
from forensics.policies.h5_column_location_policy import ColumnLocationPolicy

SCHEDULER_VERSION='h5.rail_batch_policy.v1'
SCHEDULERS=('baseline','rail_block4')
RAILS=('inventory:RAIL_L','inventory:RAIL_R')
REGION_REQUEST_CAP=8
PREFERENCE_THRESHOLD=REGION_REQUEST_CAP//2
SCHEDULER_FIELDS=frozenset(('scheduler_version','scheduler_mode','scheduler_state','scheduler_trace',
                           'scheduler_sidecar_sha256','scheduler_decision_sha256'))


def strip_scheduler_metadata(record):
    return {k:deepcopy(v) for k,v in record.items() if k not in SCHEDULER_FIELDS}


class _RailBlockCore(ColumnPriorPolicy):
    def __init__(self,task,legacy_table,arm,weights):
        super().__init__(task,legacy_table,'N-S' if arm=='N-S' else 'P-S')
        self.arm=arm;self._weights=deepcopy(weights)
        self._rail_history=dict(visit_index=None,zone_id=None,last_task_id=None,consecutive_run=0,
                                accepted_by_task=dict.fromkeys(RAILS,0))
        self._trace_proposal=None;self._last_choice_trace=None
        need(self.snapshot()['max_accepted_requests_per_visit']==REGION_REQUEST_CAP,'inherited regional quota changed')

    def scheduler_state(self):
        return dict(rail_batching_applied=True,preference_threshold=PREFERENCE_THRESHOLD,
            hard_per_side_quota=False,region_request_cap=REGION_REQUEST_CAP,
            counter_basis='environment-accepted rail task, not achieved physical pose',
            last_accepted_rail_visit=deepcopy(self._rail_history))

    def _scan(self,zone,original_scan):
        trace=dict(applies_to_rail=zone['rail_x_range'] is not None,zone_id=zone['zone_id'],
            visit_index=self._visit,region_accepted_requests_before=self._visit_requests,
            base_scan_order=list(original_scan),applied_scan_order=list(original_scan),
            preferred_task_id=None,other_task_id=None,effective_last_task_id=None,effective_consecutive_before=None,
            preference_rule='station_original_scan')
        if not trace['applies_to_rail']:
            self._trace_proposal=trace;return original_scan
        need(set(original_scan)==set(RAILS) and len(original_scan)==2,'rail zone requires exactly the two registered rail tasks')
        h=self._rail_history;same=h['visit_index']==self._visit and h['zone_id']==zone['zone_id']
        if self._visit_requests:
            need(same and sum(h['accepted_by_task'].values())==self._visit_requests,'current rail visit history omitted accepted requests')
        last=h['last_task_id'] if same else None;run=h['consecutive_run'] if same else 0
        if last is None:
            preferred=original_scan[0];rule='start_from_persistent_region_pointer'
        elif run<PREFERENCE_THRESHOLD:
            preferred=last;rule='prefer_last_accepted_side_before_four'
        else:
            preferred=next(t for t in RAILS if t!=last);rule='prefer_other_side_after_four'
        other=next(t for t in RAILS if t!=preferred);scan=[preferred,other]
        trace.update(applied_scan_order=scan,preferred_task_id=preferred,other_task_id=other,
            effective_last_task_id=last,effective_consecutive_before=run,preference_rule=rule)
        self._trace_proposal=trace;return scan

    def _record_choice(self,decision):
        trace=deepcopy(self._trace_proposal);trace['selected_task_id']=decision['task_id']
        trace.update(preferred_feasible=None,other_feasible=None,fallback_reason=None)
        if trace['applies_to_rail']:
            by_id={r['task_id']:r for r in decision['task_summaries']}
            preferred=trace['preferred_task_id'];other=trace['other_task_id']
            p=by_id[preferred]['best'] is not None;o=by_id[other]['best'] is not None
            trace.update(preferred_feasible=p,other_feasible=o)
            if not p and o:trace['fallback_reason']='preferred_side_unavailable_other_selected'
            elif not p and not o:trace['fallback_reason']='both_sides_unavailable'
            expected=preferred if p else other if o else None
            need(decision['task_id']==expected,'rail selector did not choose first executable task in its public scan')
        self._last_choice_trace=trace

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
            base['scan_order']=self._scan(zone,members[pointer:]+members[:pointer])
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
            self._record_choice(decision)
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
        ex=step.get('execution') if isinstance(step,dict) else None
        updated=None
        if ex is not None and decision['zone_id'].startswith('rail_span:'):
            tid=decision['task_id'];need(tid in RAILS,'accepted rail request targeted another task')
            h=self._rail_history;same=h['visit_index']==decision['visit_index'] and h['zone_id']==decision['zone_id']
            counts=deepcopy(h['accepted_by_task']) if same else dict.fromkeys(RAILS,0)
            counts[tid]+=1
            run=h['consecutive_run']+1 if same and h['last_task_id']==tid else 1
            updated=dict(visit_index=decision['visit_index'],zone_id=decision['zone_id'],last_task_id=tid,
                         consecutive_run=run,accepted_by_task=counts)
        result=super().observe(step,decision)
        if updated is not None:
            need(sum(updated['accepted_by_task'].values())==self._visit_requests,'rail accepted counter differs from inherited regional total')
            self._rail_history=updated
        return result


class RailBatchPolicy:
    policy_id=SCHEDULER_VERSION

    def __init__(self,task,priority_table,arm,scheduler='baseline'):
        need(scheduler in SCHEDULERS,'unknown rail scheduler mode')
        self.arm=arm;self.scheduler=scheduler;self._delegate=ColumnLocationPolicy(task,priority_table,arm)
        if scheduler=='rail_block4':
            inherited=self._delegate._core
            replacement=_RailBlockCore(task,legacy_priority_table(task,priority_table),arm,inherited._weights)
            need(replacement.snapshot()==inherited.snapshot(),'new core changed inherited initial state')
            self._delegate._core=replacement
        self._pending_external=None;self._pending_delegate=None

    def _state(self):
        if self.scheduler=='baseline':return dict(rail_batching_applied=False,last_accepted_rail_visit=None)
        return self._delegate._core.scheduler_state()

    def snapshot(self):
        result=self._delegate.snapshot()
        result.update(scheduler_version=SCHEDULER_VERSION,scheduler_mode=self.scheduler,scheduler_state=self._state())
        result['scheduler_sidecar_sha256']=digest(result);return result

    export_state=snapshot

    def choose(self,snapshot,quotes,review_state,opportunities):
        need(self._pending_external is None,'observe accepted/rejected result before choosing again')
        before=self.snapshot()['scheduler_sidecar_sha256']
        inherited=self._delegate.choose(snapshot,quotes,review_state,opportunities)
        trace=(dict(applies_to_rail=False,reason='unchanged_location_policy_delegation',selected_task_id=inherited['task_id'])
               if self.scheduler=='baseline' else deepcopy(self._delegate._core._last_choice_trace))
        trace.update(input_scheduler_sidecar_sha256=before,
                     post_choose_scheduler_sidecar_sha256=self.snapshot()['scheduler_sidecar_sha256'])
        result=deepcopy(inherited)
        result.update(scheduler_version=SCHEDULER_VERSION,scheduler_mode=self.scheduler,scheduler_trace=trace)
        result['scheduler_decision_sha256']=digest(result)
        if result['status']=='chosen':
            self._pending_external=deepcopy(result);self._pending_delegate=deepcopy(inherited)
        return result

    def observe(self,step,decision):
        need(self._pending_external is not None and decision==self._pending_external,'complete scheduler decision binding differs')
        self._delegate.observe(step,self._pending_delegate)
        self._pending_external=None;self._pending_delegate=None
        return self.snapshot()
