"""Known public archive fixtures; no simulation reset, world draw or inference."""
from copy import deepcopy
import gzip,heapq,json,math
from pathlib import Path
import pytest
from forensics.inference.h5_column_inventory_priority import build_priority_table
from forensics.inference.h5_column_location_controls import build_location_controls,digest
from forensics.policies.h5_column_prior_policy import ColumnPriorPolicy,search_best
from forensics.policies.h5_column_location_policy import ColumnLocationPolicy,strip_location_metadata

ROOT=Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def public_fixture():
    p=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略/runner_equivalence_v1/R0_delta/start.json.gz'
    with gzip.open(p,'rt') as f:start=json.load(f)
    scope=json.loads((ROOT/'M3_交付记录/2026-11-07_全桥基础环境与范围合同/public_preflight_v2/surface_scope.json').read_text())
    t=start['task'];classes={tid:{pid:r['classification'] for pid,r in scope['tasks'][tid]['samples'].items()}
        for tid,e in t['registry'].items() if e['task_kind']=='inventory' and e['component_id'] in t['column_component_ids']}
    # Exact public graph costs; do not create an environment or hidden world.
    graph=default_graph(t);dist={start['snapshot']['agent']['node_id']:0.};queue=[(0.,next(iter(dist)))]
    while queue:
        cost,node=heapq.heappop(queue)
        if cost!=dist[node]:continue
        for other,length in graph.get(node,[]):
            n=cost+length
            if n<dist.get(other,math.inf):dist[other]=n;heapq.heappush(queue,(n,other))
    speed=t['execution_parameters']['speed_m_s'];mult=t['execution_parameters']['time_multiplier']
    quotes={aid:sum(a['phase_costs'].values())+dist[a['node_id']]/speed*mult for aid,a in t['actions'].items()}
    return start,build_priority_table(t,classes),build_location_controls(t,classes),quotes


def default_graph(task):
    graph={}
    for e in task['nominal_graph']['edges']:graph.setdefault(e['start'],[]).append((e['end'],e['length_m']))
    return graph


def accepted_failure(snapshot,decision,task):
    # API-level accepted-failure fixture, not a physically scored simulation.
    s=deepcopy(snapshot);a=task['actions'][decision['action_id']];tid=a['task_id'];n=s['execution']['requests_used']+1
    s['execution'].update(requests_used=n,last_task_id=tid,remaining_requests=s['execution']['remaining_requests']-1)
    key=tid+'|'+a['pose_group_id'];s['execution']['task_pose_attempts'][key]=s['execution']['task_pose_attempts'].get(key,0)+1
    s['execution']['pose_attempts'][a['pose_group_id']]=s['execution']['pose_attempts'].get(a['pose_group_id'],0)+1
    return dict(execution=dict(id='accepted-fixture:'+str(n),episode_id=s['episode_id'],action_id=decision['action_id'],task_id=tid,step_index=n,
                              acquisition_success=False,processing_completed=False),snapshot=s,observations=[])


@pytest.mark.parametrize('arm',['N-S','P-S'])
def test_NP_whole_records_equal_legacy_after_only_new_metadata_removed(public_fixture,arm):
    start,legacy,controls,quotes=public_fixture;t=start['task'];s=start['snapshot']
    old=ColumnPriorPolicy(t,legacy,arm);new=ColumnLocationPolicy(t,controls,arm)
    assert strip_location_metadata(new.snapshot())==old.snapshot()
    # Public within-column comparison at the same regional cursor. This fixed
    # selector fixture isolates column scoring; no physical history is claimed.
    for p in (old,new._core):
        p._zone=2;p._pointers[2]=p._zones[2]['task_ids'].index('inventory:P1_C1')
    a=old.choose(s,quotes,s['review_state'],[]);b=new.choose(s,quotes,s['review_state'],[])
    assert a['task_id']=='inventory:P1_C1' and a==strip_location_metadata(b)
    step=accepted_failure(s,a,t)
    assert old.observe(step,a)==strip_location_metadata(new.observe(step,b))
    assert strip_location_metadata(new.snapshot())==old.snapshot()


def test_M_changes_a_fixed_public_column_selection_and_is_not_disguised(public_fixture):
    start,legacy,controls,quotes=public_fixture;t=start['task'];s=start['snapshot'];tid='inventory:P1_C1'
    patches=controls['tasks'][tid]['patches']
    best={v:search_best(t,tid,quotes,s,{pid:r['pi_'+v] for pid,r in patches.items()},set())[0] for v in ['N','P','M']}
    assert best['M']['action_id']!=best['P']['action_id']
    assert best['M']['action_id'] in t['actions'] and t['actions'][best['M']['action_id']]['qualified_patch_ids']
    p=ColumnLocationPolicy(t,controls,'M-S');p._core._zone=2
    p._core._pointers[2]=p._core._zones[2]['task_ids'].index(tid)
    d=p.choose(s,quotes,s['review_state'],[])
    assert d['arm']=='M-S' and d['action_id']==best['M']['action_id']
    assert d['location_control']['variant']=='M' and d['location_control']['controls_sha256']==controls['priority_sha256']
    assert d['location_decision_sha256']==digest({k:v for k,v in d.items() if k!='location_decision_sha256'})
    st=p.observe(accepted_failure(s,d,t),d)
    assert st['arm']=='M-S' and st['coverage_mode']=='requested_nominal_plan'
    assert st['search_covered_patch_ids_by_task'][tid]==sorted(t['actions'][d['action_id']]['qualified_patch_ids'])
    assert st['location_sidecar_sha256']==digest({k:v for k,v in st.items() if k!='location_sidecar_sha256'})


def test_wrapper_binding_and_static_only_guard(public_fixture):
    start,_,controls,quotes=public_fixture;t=start['task'];s=start['snapshot']
    with pytest.raises(ValueError):ColumnLocationPolicy(t,controls,'P-F')
    p=ColumnLocationPolicy(t,controls,'M-S');d=p.choose(s,quotes,s['review_state'],[])
    altered=deepcopy(d);altered['location_control']['variant']='P'
    with pytest.raises(ValueError):p.observe({'status':'rejected'},altered)
    before=p.snapshot();p.observe({'status':'rejected'},d)
    assert p.snapshot()==before
    outside=p.snapshot();outside['location_control']['variant']='P'
    assert p.snapshot()['location_control']['variant']=='M'
