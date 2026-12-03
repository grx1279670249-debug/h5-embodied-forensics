"""Public-only mixed opportunity/cost construction; never instantiate a world."""
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import argparse,hashlib,json,math,time
from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_mixed_world import MixedWorldConfig,public_observation_contract

def canonical(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def save(path,value):
    with path.open('xb') as f:f.write(canonical(value))

def reference_plan(g):
    tokens={};all_tokens=set()
    for aid,action in g.actions.items():
        task=g.tasks[action['task_id']]
        if action['task_kind']=='bearing':
            support={task['task_id']+'|'+p for p in task['required_properties']} if action['reference_visibility']['measurement_qualified'] else set()
        else:support={task['task_id']+'|'+pid for pid in action['qualified_patch_ids']}
        tokens[aid]=support;all_tokens|=support
    covered=set();node=g.start;cost=0.;steps=[];counts=Counter();poses=Counter()
    rate=g.agent.time_multiplier/g.agent.speed_m_s
    while covered!=all_tokens:
        distances,_=g._tree(node);choices=[]
        for aid,a in g.actions.items():
            fresh=tokens[aid]-covered;pose=a['task_id']+'|'+a['pose_group_id']
            if not fresh or poses[pose]>=3 or a['node_id'] not in distances:continue
            quote=math.fsum(a['phase_costs'].values())+distances[a['node_id']]*rate
            choices.append((-len(fresh)/quote,aid,quote,fresh))
        if not choices:raise RuntimeError('public reference cannot cover declared supported task tokens')
        _,aid,quote,fresh=min(choices,key=lambda x:(x[0],x[1]));a=g.actions[aid]
        route=g.route(node,aid);assert g.route_is_publicly_clear(route)
        actual=g.nominal_action_costs(aid,node);assert abs(actual['total']-quote)<=1e-9
        cost+=quote;covered|=fresh;poses[a['task_id']+'|'+a['pose_group_id']]+=1;counts[a['task_id']]+=1
        steps.append(dict(action_id=aid,task_id=a['task_id'],from_node=node,to_node=a['node_id'],
            new_tokens=sorted(fresh),quote=actual,cumulative_s=cost,covered_token_count=len(covered)))
        node=a['node_id'];g.clear_route_cache()
    return dict(reference_cost_s=cost,actions=len(steps),task_action_counts=dict(counts),steps=steps,
        supported_task_tokens=len(all_tokens),covered_tokens=len(covered),nominal_success_assumed=True,
        reference_is_not_global_optimum=True,cross_task_count_score_is_only_a_coverage_construction_not_global_risk=True,
        unseen_instance_count_used=False,true_damage_used=False,actual_information_or_completion_guaranteed=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists();a.output.mkdir(parents=True);start=time.process_time()
    g=MixedGeometry();catalog=g.public_catalog();plan=reference_plan(g)
    for cid,old in g.column_geometry.actions.items():
        assert all(g.actions[cid][k]==v for k,v in old.items())
        assert g.quality_rows(cid)==g.column_geometry.quality_rows(cid)
        assert g.nominal_action_costs(cid,g.start)==g.column_geometry.nominal_action_costs(cid,g.start)
    g.clear_route_cache();g.column_geometry.clear_route_cache()
    budget={name:math.ceil(plan['reference_cost_s']*factor) for name,factor in [('tight',.75),('reference',1.),('review_room',1.5)]}
    budget_contract={name:dict(time_budget_s=float(value),max_actions=math.ceil(value/2.8)+1) for name,value in budget.items()}
    summary=dict(status='PASS',worlds_drawn=0,observations_generated=0,posteriors_computed=0,
        task_count=len(g.tasks),action_count=len(g.actions),physical_sample_positions=len(g.patches),
        per_task={tid:dict(actions=len(t['action_ids']),supported=len(t['supported_patch_ids']),
                          unsupported=len(t['unsupported_patch_ids'])) for tid,t in g.tasks.items()},
        old_severe_actions_compatible=804,reference_cost_s=plan['reference_cost_s'],budget_contract=budget_contract,
        budget_basis='ceil({0.75,1,1.5} times the explicit public nominal evidence-coverage construction)',
        budget_is_not_field_duration_or_guaranteed_completion=True,role='functional mixed-task validation, not effectiveness comparison',
        cpu_s=time.process_time()-start)
    save(a.output/'catalog.json',catalog);save(a.output/'reference_plan.json',plan)
    save(a.output/'budget_contract.json',budget_contract);save(a.output/'observation_contract.json',public_observation_contract(MixedWorldConfig()))
    save(a.output/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ('status','task_count','action_count','physical_sample_positions','reference_cost_s','budget_contract','cpu_s')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
