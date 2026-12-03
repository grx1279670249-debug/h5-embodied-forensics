"""Archive adapters; original policy choices and failure behaviour are preserved."""
from copy import deepcopy
from contracts import ROOT,load,file_sha,need
from forensics.policies.h5_rail_batch_policy import RailBatchPolicy
from forensics.policies.h5_bridge_reference_policies import PublicRouteFollower

ROUTE=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json'

class PolicyAdapter:
    def __init__(self,task,priority,policy):
        need(policy in ('A','B'),'unknown study policy');self.name=policy;self.task=task
        self.inner=(RailBatchPolicy(task,priority,'N-S',scheduler='rail_block4') if policy=='A'
                    else PublicRouteFollower(task,load(ROUTE)['steps'],file_sha(ROUTE)))
    def snapshot(self):
        if self.name=='A':return self.inner.snapshot()
        return dict(schema_version='quality_budget.r2_archive.v1',policy_id=self.inner.policy_id,
                    route_sha256=self.inner._route_sha256,next_route_index=self.inner._i,
                    skipped=deepcopy(self.inner._skipped),uses_S_mask=False,uses_location_weights=False)
    def choose(self,snapshot,quotes,review_state,opportunities):
        d=self.inner.choose(snapshot,quotes,review_state,opportunities)
        if self.name=='B' and d['status']=='chosen':
            task=self.task['actions'][d['action_id']]['task_id'];kind=self.task['registry'][task]['task_kind']
            d=dict(d,task_id=task,request_mode={'inventory':'search','severe':'severe','bearing':'measure'}[kind])
        return d
    def observe(self,step,decision):
        if self.name=='A':return self.inner.observe(step,decision)
        need(step['execution']['action_id']==decision['action_id'],'R2 action mismatch')
        return self.snapshot()

def verify_r2_choice(before,decision,after,snapshot,quotes,route_steps,task):
    """Independent pointer/skip equations, including no retry after failed capture."""
    i=before['next_route_index'];skipped=deepcopy(before['skipped']);ex=snapshot['execution']
    if ex['requests_used']>=ex['max_requests']:
        need(decision['status']=='terminated' and decision['reason']=='request_cap_reached','R2 cap decision differs')
    elif not(snapshot['current'] and snapshot['execution_ready'] and snapshot['agent']['node_id'] is not None):
        need(decision['status']=='blocked','R2 execution gate differs')
    else:
        selected=None
        while i<len(route_steps):
            aid=route_steps[i]['action_id'];index=i;i+=1;q=quotes.get(aid)
            if q is not None and q<=ex['remaining_budget_s']+1e-9:selected=(index,aid,q);break
            skipped.append(dict(route_index=index,action_id=aid,reason='no_public_path' if q is None else 'exceeds_remaining_budget'))
        if selected is None:
            need(decision['status']=='terminated' and decision['reason']=='route_exhausted' and decision['skipped']==skipped,'R2 exhaustion differs')
        else:
            index,aid,q=selected
            need(decision['status']=='chosen' and decision['action_id']==aid and decision['route_index']==index,'R2 skipped a feasible earlier item')
            need(decision['nominal_cost_s']==q and decision['skipped_unaffordable_or_unreachable']==len(skipped),'R2 quote/skip count differs')
            need(decision['task_id']==task['actions'][aid]['task_id'] and decision.get('review_target_track_id') is None,'R2 changed task or added review')
    need(after['next_route_index']==i and after['skipped']==skipped,'R2 pointer/skip state differs')
    need(after['route_sha256']==before['route_sha256']==file_sha(ROUTE),'R2 route changed')
    return True
