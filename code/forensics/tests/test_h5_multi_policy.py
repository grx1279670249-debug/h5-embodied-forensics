"""Independent arithmetic and shared-budget tests with public-only toy data."""
from copy import deepcopy
from decimal import Decimal as D
from types import SimpleNamespace
import pytest

from forensics.policies.h5_feedback_policy import pose_group_id,PolicyInputError
from forensics.policies.h5_multi_policy import (
    build_catalog,build_public_catalog,CompiledMultiCatalog,public_context,
    CONTEXT_VERSION,POLICIES,
)


def toy_catalog(shared_pose=False,extra_a=0):
    patches={f'{c}:p{i}':dict(component_id=c,area_m2=1.,area_fraction=.25) for c in ('A','B') for i in (0,1)}
    components={c:dict(patch_ids=[f'{c}:p0',f'{c}:p1'],supported_patch_ids=[f'{c}:p0']) for c in ('A','B')}
    rows=[]
    for c in ('A','B'):
        for j in range(1+extra_a if c=='A' else 1):
            point=[0. if c=='A' or shared_pose else 10.,float(j),1.];forward=[1.,0.,0.]
            aid=c+':a'+str(j)
            rows.append(dict(action_id=aid,component_id=c,local_action_id='a'+str(j),node_id=c+':n'+str(j),
                camera_position_m=point,forward=forward,pose_group_id=pose_group_id(point,forward),
                support=[dict(patch_id=c+':p0',quality=.9)]))
    return build_catalog(components,patches,rows)


def context(cat):
    ids=cat['patches'];p={p:(.1 if row['component_id']=='A' else .4) for p,row in ids.items()}
    return dict(schema_version=CONTEXT_VERSION,initial_belief=dict(p),current_belief=p,
        components_ready={'A':True,'B':True},execution_ready=True,illumination=1.,
        remaining_budget_s=1200.,time_budget_s=1200.,max_requests=864,requests_used=0,remaining_requests=864,
        current_node='start',current_position_m=[-2.,0.,1.],
        report_counts=dict.fromkeys(ids,0),informative_report_counts=dict.fromkeys(ids,0),
        cue_report_counts=dict.fromkeys(ids,0),negative_report_counts=dict.fromkeys(ids,0),
        pose_attempts={},action_costs={x['action_id']:5. for x in cat['actions']})


def decimal_gain(p):
    l0=tuple(map(D,('.10','.018','.045','.837')));l1=tuple(map(D,('.10','.810','.045','.045')))
    expected=D(0)
    for a,b in zip(l0,l1):
        mass=(1-p)*a+p*b;post=p*b/mass
        expected+=mass*post*(1-post)
    return p*(1-p)-expected


@pytest.mark.parametrize('policy',POLICIES)
def test_global_scores_match_independent_decimal_objectives(policy):
    cat=toy_catalog();ctx=context(cat);out=CompiledMultiCatalog(cat).choose(ctx,policy)
    for row in out['decision_rows']:
        p=D('.1') if row['component_id']=='A' else D('.4')
        if policy==POLICIES[0]:numerator=D('.25')
        elif policy==POLICIES[1]:numerator=D('.25')*p*(1-p)
        elif policy==POLICIES[2]:numerator=D('.98')*D('.81')*p
        else:numerator=D('.98')*decimal_gain(p)
        assert row['score']==pytest.approx(float(numerator/D(5)),abs=1e-14)
    assert out['action_id']==('A:a0' if policy==POLICIES[0] else 'B:a0')
    assert out['whole_bridge_probability_computed'] is False


def test_cross_component_quote_and_remaining_budget_drive_choice_without_reset():
    cat=toy_catalog();ctx=context(cat);selector=CompiledMultiCatalog(cat)
    assert selector.choose(ctx,'discovery_greedy')['component_id']=='B'
    ctx['action_costs']['B:a0']=100.
    assert selector.choose(ctx,'discovery_greedy')['component_id']=='A'
    ctx['remaining_budget_s']=4.
    out=selector.choose(ctx,'discovery_greedy')
    assert out['status']=='terminated' and out['termination_reason']=='no_feasible_candidate'


def test_exact_world_pose_aliases_share_cap_across_component_names():
    cat=toy_catalog(shared_pose=True);ctx=context(cat);pose=cat['actions'][0]['pose_group_id']
    ctx.update(requests_used=3,remaining_requests=861,pose_attempts={pose:3})
    out=CompiledMultiCatalog(cat).choose(ctx,'discovery_greedy')
    assert out['status']=='terminated'
    assert all('global_pose_request_cap' in r['reasons'] for r in out['decision_rows'])


def test_report_capacity_blocks_all_incident_views_but_keeps_other_column():
    cat=toy_catalog(extra_a=10);ctx=context(cat)
    poses=[a['pose_group_id'] for a in cat['actions'] if a['component_id']=='A']
    ctx.update(requests_used=32,remaining_requests=832,pose_attempts={p:3 for p in poses[:10]})
    ctx['pose_attempts'][poses[10]]=2;ctx['report_counts']['A:p0']=32
    out=CompiledMultiCatalog(cat).choose(ctx,'discovery_greedy')
    assert out['component_id']=='B'
    assert all('per_position_report_cap' in r['reasons'] for r in out['decision_rows'] if r['component_id']=='A')


def test_blocked_column_is_not_given_stale_beliefs_or_allowed_to_block_ready_column():
    cat=toy_catalog();ctx=context(cat)
    ctx['components_ready']['B']=False
    for p in ('B:p0','B:p1'):ctx['current_belief'][p]=None
    selector=CompiledMultiCatalog(cat)
    assert selector.choose(ctx,'discovery_greedy')['component_id']=='A'
    bad=deepcopy(ctx);bad['current_belief']['B:p0']=.4
    with pytest.raises(PolicyInputError):selector.choose(bad,'discovery_greedy')
    ctx['execution_ready']=False
    assert selector.choose(ctx,'discovery_greedy')['status']=='blocked'


def test_discovery_and_risk_treat_prior_negative_information_differently():
    cat=toy_catalog();ctx=context(cat);pose=cat['actions'][1]['pose_group_id']
    ctx.update(requests_used=1,remaining_requests=863,pose_attempts={pose:1})
    for k in ('report_counts','informative_report_counts','negative_report_counts'):ctx[k]['B:p0']=1
    select=CompiledMultiCatalog(cat)
    assert select.choose(ctx,'discovery_greedy')['component_id']=='A'
    assert select.choose(ctx,'search_review_risk_greedy')['component_id']=='B'


@pytest.mark.parametrize('name',['seed','truth','worlds','future_report','reporting_prior'])
def test_selector_rejects_private_or_unregistered_context_fields(name):
    cat=toy_catalog();ctx=context(cat);ctx[name]={}
    with pytest.raises(PolicyInputError):CompiledMultiCatalog(cat).choose(ctx,'discovery_greedy')


def test_global_area_normalization_and_action_ownership_are_checked():
    cat=toy_catalog()
    patches=deepcopy(cat['patches'])
    for row in patches.values():row['area_fraction']=.5
    with pytest.raises(PolicyInputError):build_catalog(cat['components'],patches,cat['actions'])
    actions=deepcopy(cat['actions']);actions[0]['support'][0]['patch_id']='B:p0'
    with pytest.raises(PolicyInputError):build_catalog(cat['components'],cat['patches'],actions)


def snapshot(cat):
    cs={}
    for cid,scope in cat['components'].items():
        cs[cid]=dict(component_id=cid,current=True,status='ready',reports=[],
            report_counts=dict.fromkeys(scope['patch_ids'],0),
            posterior=dict(status='ok',patches={p:dict(event=.1) for p in scope['patch_ids']}))
    return dict(status='ready',current=True,components=cs,agent=dict(node_id='start',actual_position_m=[-2.,0.,1.]),
        execution=dict(time_budget_s=600.,elapsed_s=0.,remaining_budget_s=600.,requests_used=0,
            max_requests=864,remaining_requests=864,pose_attempts={}))


def test_public_projection_preserves_global_counts_costs_and_reuses_compilation():
    cat=toy_catalog();snap=snapshot(cat);p0=dict.fromkeys(cat['patches'],.1)
    geo=SimpleNamespace(nominal_action_costs=lambda aid,node:dict(total=4. if aid.startswith('A') else 14.))
    first=public_context(snap,p0,geometry=geo,catalog=cat)
    second=public_context(snap,p0,geometry=geo,catalog=cat,compiled_catalog=CompiledMultiCatalog(cat))
    assert first==second and first['action_costs']=={'A:a0':4.,'B:a0':14.}
    assert first['max_requests']==864 and first['remaining_budget_s']==600.


def test_duplicate_capture_cannot_inflate_public_counts():
    cat=toy_catalog();snap=snapshot(cat);pose=cat['actions'][0]['pose_group_id']
    report=dict(id='r',component_id='A',patch_id='A:p0',capture_root='cap',source_group='visual_0',
                repeat_group='visual_0:A:p0',modality='visual',quality='.9',qualification=True,outcome='buckling_cue')
    snap['components']['A']['reports']=[report,dict(report,id='alias')]
    snap['components']['A']['report_counts']['A:p0']=2
    snap['execution'].update(requests_used=2,remaining_requests=862,pose_attempts={pose:2})
    geo=SimpleNamespace(nominal_action_costs=lambda aid,node:dict(total=3.2))
    with pytest.raises(PolicyInputError):public_context(snap,dict.fromkeys(cat['patches'],.1),geometry=geo,catalog=cat)
