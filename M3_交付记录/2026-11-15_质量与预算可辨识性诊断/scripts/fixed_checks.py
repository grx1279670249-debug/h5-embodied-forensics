"""Seen-world bounded compatibility, real receipt-contract and pairing checks."""
import argparse,copy,gc,time
from dataclasses import asdict
from contracts import ROOT,PACKAGE,load,save,file_sha,digest,need,normalized_task,protection_count
from policy_adapter import PolicyAdapter,PublicRouteFollower,RailBatchPolicy,ROUTE,verify_r2_choice
from episode_runner import archive,lazy_quotes
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_world import MixedWorldConfig
from forensics.sim.h5_column_prior_env import ColumnPriorEnv,WholeBridgeConfig
from forensics.inference.h5_column_location_controls import validate_location_controls

def strip_logs(value):
    if isinstance(value,dict):return {k:strip_logs(v) for k,v in value.items() if k not in ('observation_audits','execution_random_audits','review_geometry_audits')}
    if isinstance(value,list):return [strip_logs(v) for v in value]
    return value

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();t=time.process_time()
    p=load(PACKAGE/'proposal.json');g=WholeBridgeGeometry(WholeBridgeGeometryConfig(**p['base_geometry_config']))
    priority=load(ROOT/p['public_controls_path']);rows=[];artifacts=[]
    ready=load(PACKAGE/'preparation_evidence/baseline_protection.json')
    n=protection_count(ready);need(n==len(p['old_source_protection']),'actual readiness protection denominator differs')
    negative_checks=0
    for bad in (dict(status='PASS',count=n,checked_files=n+1),dict(status='FAIL',count=n),dict(status='PASS')):
        try:protection_count(bad)
        except ValueError:negative_checks+=1
        else:raise ValueError('invalid protection receipt accepted')
    for policy_name in ('A','B'):
        for budget,cap in ((6332,2263),(12663,4524)):
            env=ColumnPriorEnv(condition='uniform',config=WholeBridgeConfig(budget,cap),geometry=g,world_config=MixedWorldConfig(**p['base_world_config']))
            task=env.public_task();validate_location_controls(task,priority)
            policy=PolicyAdapter(task,priority,policy_name)
            original=RailBatchPolicy(task,priority,'N-S',scheduler='rail_block4') if policy_name=='A' else PublicRouteFollower(task,load(ROUTE)['steps'],file_sha(ROUTE))
            start=env.reset(p['probe_seed'],episode_id='ep_fixed_'+policy_name.lower()+str(budget));snapshot=start['snapshot']
            static=digest(strip_logs(env.private_snapshot()));capture_hashes=[]
            for index in range(12):
                quotes=archive.fp.quotes_for(g,snapshot) if policy_name=='A' else lazy_quotes(g,snapshot)
                ops=env.public_review_opportunities(snapshot) if policy_name=='A' else []
                before=policy.snapshot();decision=policy.choose(snapshot,quotes,snapshot['review_state'],ops)
                raw=original.choose(snapshot,quotes,snapshot['review_state'],ops)
                compared=decision if policy_name=='A' else {k:v for k,v in decision.items() if k not in ('task_id','request_mode')}
                need(compared==raw and decision['status']=='chosen','adapter changed frozen selection')
                request={'action_id':decision['action_id']}
                if decision.get('review_target_track_id') is not None:request['review_target_track_id']=decision['review_target_track_id']
                step=env.step(request);after=policy.observe(step,decision)
                if policy_name=='A':need(original.observe(step,raw)==after,'adapter changed rail state')
                else:verify_r2_choice(before,decision,after,snapshot,quotes,load(ROUTE)['steps'],task)
                capture_hashes.append(dict(action_id=decision['action_id'],execution_step=step['execution']['step_index'],cost_s=step['execution']['cost_s'],observation_count=len(step['observations'])))
                snapshot=step['snapshot']
            need(digest(strip_logs(env.private_snapshot()))==static,'fixed truth changed during actions')
            rows.append(dict(policy=policy_name,budget_s=budget,requests=12,static_private_sha256=static,
                public_task_sha256=task['task_sha256'],normalized_public_task_sha256=digest(normalized_task(task)),
                scientific_configuration_sha256=digest(dict(geometry=asdict(g.config),observer=asdict(env.world_config))),
                decision_compatibility=True,independent_R2_pointer_check=policy_name=='B'))
            artifacts.append(dict(policy=policy_name,budget_s=budget,prefix=capture_hashes))
            del env,policy,original,start,snapshot,task;gc.collect()
    need(len({r['static_private_sha256'] for r in rows})==1,'four-cell static world differs')
    need(len({r['normalized_public_task_sha256'] for r in rows})==1,'cross-budget whitelist failed')
    for budget in (6332,12663):need(len({r['public_task_sha256'] for r in rows if r['budget_s']==budget})==1,'same-budget task differs')
    result=dict(status='PASS',schema='quality_budget.fixed_checks.v1',rows=rows,executed_requests=48,
        old_policy_choices_preserved=True,complete_private_pairing_checked=True,cross_budget_whitelist_checked=True,
        actual_protection_receipt_checked=True,protection_count=n,negative_receipts_rejected=negative_checks,
        source_sha256={str(f.relative_to(ROOT)):file_sha(f) for f in (PACKAGE/'scripts').glob('*.py')},
        already_seen_seed=p['probe_seed'],main_seeds_used=[],cpu_s=time.process_time()-t,prefixes=artifacts)
    save(a.output,result);print({'status':'PASS','requests':48,'cpu_s':result['cpu_s']})
if __name__=='__main__':main()
