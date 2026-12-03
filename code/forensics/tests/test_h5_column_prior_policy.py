"""Public archived-state and bounded API tests; no world generation/inference."""
from copy import deepcopy
from pathlib import Path
import gzip,json
import pytest
from forensics.inference.h5_column_inventory_priority import build_priority_table,digest
from forensics.policies.h5_column_prior_policy import ColumnPriorPolicy,search_best
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy

ROOT=Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def public_fixture():
    p=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略/runner_equivalence_v1/R0_delta/start.json.gz'
    with gzip.open(p,'rt') as f:start=json.load(f)
    scope=json.loads((ROOT/'M3_交付记录/2026-11-07_全桥基础环境与范围合同/public_preflight_v2/surface_scope.json').read_text())
    task=start['task'];classes={tid:{pid:r['classification'] for pid,r in scope['tasks'][tid]['samples'].items()}
        for tid,e in task['registry'].items() if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    priority=build_priority_table(task,classes)
    quotes={aid:sum(a['phase_costs'].values())+1. for aid,a in task['actions'].items()}
    return start,priority,quotes


def mechanism_step(snapshot,task,decision,*,success=False,coverage=None):
    """Explicit API fixture, not a physical simulation or a scored episode."""
    s=deepcopy(snapshot);aid=decision['action_id'];a=task['actions'][aid];tid=a['task_id'];n=s['execution']['requests_used']+1
    ex=dict(id='mechanism:execution:'+str(n),episode_id=s['episode_id'],step_index=n,action_id=aid,task_id=tid,
            acquisition_success=success,processing_completed=success)
    s['execution']['requests_used']=n;s['execution']['remaining_requests']-=1;s['execution']['last_task_id']=tid
    pose=a['pose_group_id'];key=tid+'|'+pose
    s['execution']['pose_attempts'][pose]=s['execution']['pose_attempts'].get(pose,0)+1
    s['execution']['task_pose_attempts'][key]=s['execution']['task_pose_attempts'].get(key,0)+1
    obs=[] if not success else [dict(execution_id=ex['id'],task_id=tid,status='completed',coverage=coverage or [])]
    return dict(execution=ex,snapshot=s,observations=obs)


def only_column_policy(fixture,arm):
    start,priority,quotes=fixture;p=ColumnPriorPolicy(start['task'],priority,arm);p._zone=2
    tid='inventory:P1_C1';q={aid:value if a['task_id']==tid else None for aid,value in quotes.items() for a in [start['task']['actions'][aid]]}
    return p,q,tid


def test_neutral_engineering_change_public_search_ranking_and_cost_matters():
    task={'registry':{'t':{'component_id':'c','action_ids':['a','b']}},'actions':{
        'a':dict(pose_group_id='pa',qualified_patch_ids=['middle']),
        'b':dict(pose_group_id='pb',qualified_patch_ids=['hot'])}}
    state={'execution':{'remaining_budget_s':100.,'task_pose_attempts':{}}}
    n={'middle':.5,'hot':.5};p={'middle':.25,'hot':.75}
    assert search_best(task,'t',{'a':2.,'b':3.},state,n,set())[0]['action_id']=='a'
    assert search_best(task,'t',{'a':2.,'b':3.},state,p,set())[0]['action_id']=='b'
    assert search_best(task,'t',{'a':2.,'b':30.},state,p,set())[0]['action_id']=='a'


def test_failed_search_separates_masks_and_rejected_request_does_not_count(public_fixture):
    start,_,_=public_fixture;s=start['snapshot'];out={}
    for arm in ['N-S','N-F']:
        p,q,tid=only_column_policy(public_fixture,arm);before=deepcopy(s)
        d=p.choose(s,q,s['review_state'],[]);assert s==before and d['request_mode']=='search'
        unchanged=p.snapshot();p.observe({'status':'rejected'},d);assert p.snapshot()==unchanged
        d=p.choose(s,q,s['review_state'],[]);st=mechanism_step(s,start['task'],d)
        out[arm]=p.observe(st,d);assert out[arm]['accepted_requests_in_visit']==1
    assert out['N-S']['search_covered_patch_ids_by_task'][tid]
    assert out['N-F']['search_covered_patch_ids_by_task'][tid]==[]


def test_successful_search_masks_equal_and_bad_binding_is_atomic(public_fixture):
    start,_,_=public_fixture;s=start['snapshot'];masks=[]
    for arm in ['P-S','P-F']:
        p,q,tid=only_column_policy(public_fixture,arm);d=p.choose(s,q,s['review_state'],[])
        a=start['task']['actions'][d['action_id']];cov=[dict(patch_id=pid,status='observed',quality=.8) for pid in a['qualified_patch_ids']]
        st=mechanism_step(s,start['task'],d,success=True,coverage=cov)
        if arm=='P-F':
            bad=deepcopy(st);bad['observations'][0]['execution_id']='wrong';before=p.snapshot()
            with pytest.raises(ValueError):p.observe(bad,d)
            assert p.snapshot()==before
        masks.append(p.observe(st,d)['search_covered_patch_ids_by_task'][tid])
    assert masks[0]==masks[1] and masks[0]


def test_review_never_updates_search_mask(public_fixture):
    start,_,_=public_fixture;s=start['snapshot']
    for arm in ['N-S','N-F']:
        p,q,tid=only_column_policy(public_fixture,arm);d=p.choose(s,q,s['review_state'],[])
        # Isolate the observe contract without pretending this is a full review environment.
        d['request_mode']='review';p._pending=deepcopy(d)
        a=start['task']['actions'][d['action_id']];cov=[dict(patch_id=pid,status='observed',quality=.9) for pid in a['qualified_patch_ids']]
        st=mechanism_step(s,start['task'],d,success=True,coverage=cov)
        assert p.observe(st,d)['search_covered_patch_ids_by_task'][tid]==[]


def test_eight_accepted_failures_advance_and_pointer_persists(public_fixture):
    start,priority,q=public_fixture;p=ColumnPriorPolicy(start['task'],priority);s=deepcopy(start['snapshot'])
    p._pointers[0]=1  # a valid nonzero persisted cursor, so a reset-to-zero is detectable
    chosen=[]
    for _ in range(8):
        d=p.choose(s,q,s['review_state'],[]);chosen.append(d);st=mechanism_step(s,start['task'],d)
        p.observe(st,d);s=st['snapshot']
    assert all(d['zone_id']=='station:A0' for d in chosen)
    assert p.snapshot()['accepted_requests_in_visit']==8
    saved=p.snapshot()['next_task_index_by_zone']['station:A0'];assert saved==1
    fact_last=s['execution']['last_task_id']
    d=p.choose(s,q,s['review_state'],[])
    assert d['zone_id']=='rail_span:0' and d['accepted_requests_before']==0
    assert s['execution']['last_task_id']==fact_last and p.snapshot()['next_task_index_by_zone']['station:A0']==saved
    p.observe({'status':'rejected'},d)
    p._zone=0;p._visit_requests=0  # explicit revisit fixture; pointer is not reset.
    d=p.choose(s,q,s['review_state'],[])
    assert d['region_pointer_before']==saved


def test_other_task_rule_and_snapshot_integrity(public_fixture):
    start,priority,q=public_fixture;s=start['snapshot'];p=ColumnPriorPolicy(start['task'],priority,'P-F')
    d=p.choose(s,q,s['review_state'],[])
    masked={aid:v if start['task']['actions'][aid]['task_id'].startswith('bearing:A0_') else None for aid,v in q.items()}
    old=CompiledInventoryReviewPolicy(start['task']).choose(s,masked,s['review_state'],[])
    assert d['action_id']==old['action_id'] and d['selected_score']==old['selected_score']
    export=p.snapshot();export['search_covered_patch_ids_by_task']['inventory:P1_C1'].append('bad')
    assert 'bad' not in p.snapshot()['search_covered_patch_ids_by_task']['inventory:P1_C1']
    assert d['choose_input_sidecar_sha256']==d['sidecar_before_sha256']


def test_private_condition_is_rejected_before_choice(public_fixture):
    start,priority,q=public_fixture;p=ColumnPriorPolicy(start['task'],priority)
    bad=deepcopy(start['snapshot']);bad['location_condition']='matched'
    with pytest.raises(ValueError):p.choose(bad,q,bad['review_state'],[])
    assert p.snapshot()['accepted_requests_total']==0
