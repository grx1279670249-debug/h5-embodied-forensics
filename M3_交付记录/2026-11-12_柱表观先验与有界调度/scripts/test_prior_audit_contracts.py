"""Small adversarial contract tests: structured fixtures only, no worlds."""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve();ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT/'code'),str(HERE.parent)]
from verify_contracts import reject_private,verify_proposal,digest,file_sha
from audit_prior_episode import verify_priority_table,verify_sidecar_transition,independent_zones
from forensics.inference.h5_column_inventory_priority import build_priority_table


def task_fixture():
    registry={};surfaces={};columns=[]
    for st in ('A0','P1','P2','P3','A4'):
        for k in range(1,5):
            cid=f'{st}_B_G{k}';registry['bearing:'+cid]=dict(component_id=cid,task_kind='bearing')
        if st in ('A0','A4'):continue
        for k in (1,2):
            cid=f'{st}_C{k}';columns.append(cid);sid=cid+':shell'
            patches={cid+':p'+str(i):dict(area_m2=1.,uv_m=[0.,z]) for i,z in enumerate((.5,3.,6.8))}
            surfaces[sid]=dict(kind='cylinder',height_m=7.)
            registry['inventory:'+cid]=dict(task_kind='inventory',component_id=cid,surface_id=sid,
                patches=patches,full_scope_patch_ids=list(patches),quality_min_inclusive=.75)
            registry['severe:'+cid]=dict(task_kind='severe',component_id=cid)
    for cid in ('RAIL_L','RAIL_R'):registry['inventory:'+cid]=dict(task_kind='inventory',component_id=cid)
    tid='inventory:P1_C1';pids=registry[tid]['full_scope_patch_ids']
    return dict(registry=registry,column_component_ids=columns,surfaces=surfaces,
        scheduler_task_order=list(registry),bridge_config=dict(spans_m=[20.,20.,20.,20.]),
        geometry_catalog_sha256='a'*64,actions={'a':dict(task_id=tid,qualified_patch_ids=pids)})


def signed(d):
    d=deepcopy(d);d.pop('sidecar_sha256',None);d['sidecar_sha256']=digest(d);return d


def transition_fixture(arm='N-S',mode='search',success=False):
    task=task_fixture();zones=independent_zones(task);zi=2;zone=zones[zi];tid='inventory:P1_C1'
    columns={k:[] for k,e in task['registry'].items() if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    before=signed(dict(arm=arm,priority_sha256='b'*64,zone_index=zi,visit_index=2,
        accepted_requests_in_visit=0,max_accepted_requests_per_visit=8,next_task_index_by_zone={z['zone_id']:0 for z in zones},
        region_task_order_by_zone={z['zone_id']:z['task_ids'] for z in zones},search_covered_patch_ids_by_task=columns,
        last_accepted_step=0,accepted_requests_total=0,zone_transitions=[],episode_id=None,
        inventory_probability_assessed=False,engineering_completion_assessed=False))
    decision=dict(arm=arm,priority_sha256='b'*64,choose_input_sidecar_sha256=before['sidecar_sha256'],
        zone_index=zi,visit_index=2,accepted_requests_before=0,region_pointer_before=0,
        task_id=tid,action_id='a',request_mode=mode)
    ex=dict(task_id=tid,action_id='a',step_index=1,episode_id='ep_fixture',id='x1',
        processing_completed=success,acquisition_success=success)
    pids=task['actions']['a']['qualified_patch_ids']
    obs=dict(status='completed',execution_id='x1',task_id=tid,coverage=[
        dict(patch_id=pids[0],status='observed',quality=.8),dict(patch_id=pids[1],status='observed',quality=.7),
        dict(patch_id=pids[2],status='not_observed',quality=None)])
    step=dict(execution=ex,snapshot=dict(episode_id='ep_fixture'),observations=[obs] if success else [])
    after=deepcopy(before);after['accepted_requests_in_visit']=1;after['accepted_requests_total']=1
    after['last_accepted_step']=1;after['episode_id']='ep_fixture'
    after['next_task_index_by_zone'][zone['zone_id']]=(zone['task_ids'].index(tid)+1)%len(zone['task_ids'])
    if mode=='search':after['search_covered_patch_ids_by_task'][tid]=sorted(pids if arm[-1]=='S' else [pids[0]] if success else [])
    return task,before,decision,step,signed(after)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    resource.setrlimit(resource.RLIMIT_CPU,(120,resource.getrlimit(resource.RLIMIT_CPU)[1]))
    cpu=time.process_time();results=[]
    def check(name,fn,refuse=False):
        try:
            fn();ok=not refuse;error=None if ok else 'invalid input was accepted'
        except (ValueError,KeyError) as e:
            ok=refuse;error=None if ok else repr(e)
        except Exception as e:ok=False;error=repr(e)
        results.append(dict(name=name,status='PASS' if ok else 'FAIL',error=error))
    check('frozen proposal and original source binding',verify_proposal)
    for value in ({'seed':1},{'truth_id':'t'},{'world_condition':'uniform'},
                  {'id':'ep_aligned_01'},{'id':'ep_2026111201'},{'arbitrary':2026111201}):
        check('private isolation '+str(value),lambda v=value:reject_private(v,(2026111201,)),True)
    check('public scope declarations allowed',lambda:reject_private({'private_condition_disclosed':False,'engineering_ratio':[3,1],'id':'ep_0abc'}))
    task=task_fixture();classes={k:{pid:'external' for pid in e['patches']} for k,e in task['registry'].items()
        if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    table=build_priority_table(task,classes)
    check('independent priority arithmetic',lambda:verify_priority_table(task,table,classes))
    tid=next(iter(table['tasks']));pid=next(iter(table['tasks'][tid]['patches']))
    altered=deepcopy(table);altered['tasks'][tid]['patches'][pid]['pi_P']+=.01
    altered['priority_sha256']=digest({k:v for k,v in altered.items() if k!='priority_sha256'})
    check('rehashed weight corruption rejected',lambda:verify_priority_table(task,altered,classes),True)
    wrong_classes=deepcopy(classes);wrong_classes[tid][pid]='boundary_unknown'
    check('nonpublic geometry class rejected',lambda:verify_priority_table(task,table,wrong_classes),True)
    for arm in ('N-S','P-S','N-F','P-F'):
        for success in (False,True):
            task,before,decision,step,after=transition_fixture(arm,success=success)
            check(arm+f' success={success}',lambda t=task,b=before,d=decision,s=step,z=after,a=arm:verify_sidecar_transition(b,d,s,z,t,a))
            bad=deepcopy(after);bad['search_covered_patch_ids_by_task']['inventory:P1_C2']=['P1_C2:p0'];bad=signed(bad)
            check(arm+' cross-task mask rejected',lambda t=task,b=before,d=decision,s=step,z=bad,a=arm:verify_sidecar_transition(b,d,s,z,t,a),True)
    task,before,decision,step,after=transition_fixture('P-F','review',True)
    check('review does not become search coverage',lambda:verify_sidecar_transition(before,decision,step,after,task,'P-F'))
    bad=deepcopy(after);bad['accepted_requests_in_visit']=9;bad=signed(bad)
    check('visit cap corruption rejected',lambda:verify_sidecar_transition(before,decision,step,bad,task,'P-F'),True)
    bad=deepcopy(after);bad['next_task_index_by_zone']['station:A4']=1;bad=signed(bad)
    check('unselected region pointer rejected',lambda:verify_sidecar_transition(before,decision,step,bad,task,'P-F'),True)
    result=dict(status='PASS' if all(r['status']=='PASS' for r in results) else 'FAIL',checks=len(results),results=results,
        cpu_s=time.process_time()-cpu,new_worlds=0,new_observations=0,new_posteriors=0,
        test_scope='structured public fixtures and negative mutations; no actual simulation',
        sources={str(f.relative_to(ROOT)):file_sha(f) for f in [HERE,HERE.parent/'verify_contracts.py',HERE.parent/'audit_prior_episode.py']})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],checks=len(results),cpu_s=result['cpu_s'],failures=[r for r in results if r['status']!='PASS']),ensure_ascii=False))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
