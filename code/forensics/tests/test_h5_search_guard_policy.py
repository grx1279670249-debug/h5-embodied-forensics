"""Small public-state tests for first-report coverage and its risk mask."""
from copy import deepcopy
import pytest

from forensics.policies.h5_feedback_policy import PolicyInputError,pose_group_id
from forensics.policies.h5_multi_policy import build_catalog,CompiledMultiCatalog,CONTEXT_VERSION,POLICIES as LEGACY
from forensics.policies.h5_search_guard_policy import choose_search_action,POLICIES,VERSION


def catalog(*,dual_support=False,shared_pose=False,extra_a=0):
    areas={'A:p0':1.,'A:p1':2.,'B:p0':8.,'B:p1':16.};total=sum(areas.values())
    patches={p:dict(component_id=p[0],area_m2=a,area_fraction=a/total) for p,a in areas.items()}
    components={cid:dict(patch_ids=[cid+':p0',cid+':p1'],
        supported_patch_ids=[cid+':p0']+([cid+':p1'] if cid=='A' and dual_support else [])) for cid in ('A','B')}
    actions=[]
    for cid in ('A','B'):
        for j in range(1+extra_a if cid=='A' else 1):
            point=[0. if cid=='A' or shared_pose else 10.,float(j),1.];forward=[1.,0.,0.]
            actions.append(dict(action_id=f'{cid}:a{j}',component_id=cid,local_action_id=f'a{j}',node_id=f'{cid}:n{j}',
                camera_position_m=point,forward=forward,pose_group_id=pose_group_id(point,forward),
                support=[dict(patch_id=p,quality=.9) for p in components[cid]['supported_patch_ids']]))
    return build_catalog(components,patches,actions)


def context(cat):
    probabilities={p:(.4 if p[0]=='A' else .01) for p in cat['patches']}
    return dict(schema_version=CONTEXT_VERSION,initial_belief=dict(probabilities),current_belief=probabilities,
        components_ready={'A':True,'B':True},execution_ready=True,illumination=1.,
        remaining_budget_s=1200.,time_budget_s=1200.,remaining_requests=864,requests_used=0,max_requests=864,
        current_node='start',current_position_m=[-1.,0.,1.],
        report_counts=dict.fromkeys(cat['patches'],0),informative_report_counts=dict.fromkeys(cat['patches'],0),
        cue_report_counts=dict.fromkeys(cat['patches'],0),negative_report_counts=dict.fromkeys(cat['patches'],0),
        pose_attempts={},action_costs={a['action_id']:5. for a in cat['actions']})


def delivered(ctx,cat,aid,*,received=True,informative=False):
    action=next(a for a in cat['actions'] if a['action_id']==aid)
    ctx['requests_used']+=1;ctx['remaining_requests']-=1
    ctx['remaining_budget_s']-=ctx['action_costs'][aid]
    pose=action['pose_group_id'];ctx['pose_attempts'][pose]=ctx['pose_attempts'].get(pose,0)+1
    ctx['current_node']=action['node_id'];ctx['current_position_m']=list(action['camera_position_m'])
    if received:
        for row in action['support']:
            pid=row['patch_id'];ctx['report_counts'][pid]+=1
            if informative:
                ctx['informative_report_counts'][pid]+=1;ctx['negative_report_counts'][pid]+=1


def rows(result):return {r['action_id']:r for r in result['decision_rows']}


def test_coverage_counts_new_positions_per_actual_quote_without_prior_or_area_weighting():
    cat=catalog(dual_support=True);ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    ctx['action_costs'].update({'A:a0':10.,'B:a0':4.})
    out=choose_search_action(compiled,ctx,'coverage_count_cost');r=rows(out)
    assert r['A:a0']['numerator']==2 and r['A:a0']['score']==pytest.approx(.2)
    assert r['B:a0']['numerator']==1 and r['B:a0']['score']==pytest.approx(.25)
    assert out['action_id']=='B:a0'
    changed=deepcopy(ctx)
    for p in cat['patches']:
        changed['initial_belief'][p]=0. if p[0]=='A' else 1.
        changed['current_belief'][p]=1. if p[0]=='A' else 0.
    other=choose_search_action(compiled,changed,'coverage_count_cost')
    assert other['action_id']==out['action_id']
    assert [(r['numerator'],r['score']) for r in other['decision_rows']]==[(r['numerator'],r['score']) for r in out['decision_rows']]


def test_guard_masks_high_risk_pure_review_without_changing_admitted_risk_scores():
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    delivered(ctx,cat,'A:a0',informative=True)
    base=compiled.choose(ctx,'search_review_risk_greedy')
    assert base['action_id']=='A:a0'
    out=choose_search_action(compiled,ctx,'first_pass_risk');old,new=rows(base),rows(out)
    assert out['action_id']=='B:a0' and out['first_pass']['phase']=='first_report_risk_mask'
    assert new['A:a0']['base_eligible'] and not new['A:a0']['eligible']
    assert new['A:a0']['first_pass_masked'] and 'first_pass_search_required' in new['A:a0']['reasons']
    for aid in old:
        for key in ('score','numerator','search_numerator','review_numerator'):
            assert new[aid][key]==old[aid][key]
            assert new[aid]['reference_risk_'+key]==old[aid][key]


@pytest.mark.parametrize('policy',POLICIES)
def test_indeterminate_actual_report_satisfies_first_report_but_not_information(policy):
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    delivered(ctx,cat,'A:a0',informative=False)
    assert ctx['informative_report_counts']['A:p0']==0
    out=choose_search_action(compiled,ctx,policy)
    assert out['action_id']=='B:a0'
    assert out['first_pass']['unreported_supported_patch_ids']==['B:p0']
    assert out['first_pass']['reported_is_not_necessarily_informative'] is True
    assert out['engineering_completion_claim'] is False


@pytest.mark.parametrize('policy',POLICIES)
def test_capture_failure_without_report_does_not_mark_position_seen(policy):
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    ctx['action_costs']['A:a0']=3.2;delivered(ctx,cat,'A:a0',received=False)
    out=choose_search_action(compiled,ctx,policy)
    assert out['action_id']=='A:a0'
    assert out['first_pass']['unreported_supported_position_count']==2
    assert rows(out)['A:a0']['first_pass_new_report_patch_ids']==['A:p0']


def test_guard_all_zero_risk_uses_declared_count_cost_without_rewriting_reference_risk():
    cat=catalog(dual_support=True);ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    ctx['current_belief']=dict.fromkeys(cat['patches'],0.)
    ctx['action_costs'].update({'A:a0':10.,'B:a0':4.})
    assert compiled.choose(ctx,'search_review_risk_greedy')['termination_reason']=='no_positive_expected_local_risk_reduction'
    out=choose_search_action(compiled,ctx,'first_pass_risk');r=rows(out)
    assert out['status']=='chosen' and out['action_id']=='B:a0'
    assert out['first_pass']['zero_risk_count_cost_fallback'] is True
    assert out['selected_score']==pytest.approx(.25)
    assert r['A:a0']['reference_risk_score']==r['B:a0']['reference_risk_score']==0.
    assert r['A:a0']['score']==pytest.approx(.2)
    assert out['predicted_reports_are_facts'] is False


def test_zero_risk_fallback_applies_to_first_report_set_even_when_pure_review_has_gain():
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    delivered(ctx,cat,'A:a0');ctx['current_belief']['B:p0']=0.
    base=compiled.choose(ctx,'search_review_risk_greedy')
    assert base['action_id']=='A:a0' and base['selected_score']>0
    out=choose_search_action(compiled,ctx,'first_pass_risk')
    assert out['action_id']=='B:a0' and out['first_pass']['zero_risk_count_cost_fallback']
    assert rows(out)['A:a0']['reference_risk_score']>0 and not rows(out)['A:a0']['eligible']
    assert rows(out)['B:a0']['reference_risk_score']==0 and out['selected_score']==pytest.approx(.2)


def test_coverage_stops_after_supported_first_reports_and_keeps_unsupported_scope_explicit():
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    delivered(ctx,cat,'A:a0');delivered(ctx,cat,'B:a0')
    out=choose_search_action(compiled,ctx,'coverage_count_cost')
    assert out['status']=='terminated' and out['action_id'] is None
    assert out['termination_reason']=='all_supported_scope_has_a_report'
    assert out['first_pass']['first_report_scope_satisfied'] is True
    assert out['first_pass']['unsupported_patch_ids']==['A:p1','B:p1']
    assert out['eligible_candidates']==0 and out['selected_score'] is None and 'tie_break' not in out
    assert out['engineering_completion_claim'] is False
    assert out['first_pass']['physical_or_engineering_completion_guaranteed'] is False


def test_guard_returns_original_risk_behavior_after_supported_scope_has_reports():
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    delivered(ctx,cat,'A:a0');delivered(ctx,cat,'B:a0')
    base=compiled.choose(ctx,'search_review_risk_greedy');out=choose_search_action(compiled,ctx,'first_pass_risk')
    assert out['first_pass']['phase']=='original_risk_fallback'
    assert out['first_pass']['risk_fallback_reason']=='all_supported_scope_has_a_report'
    for key in ('action_id','component_id','selected_score','selected_nominal_cost_s','tie_break','status','termination_reason'):
        assert out[key]==base[key]
    assert all(not r['first_pass_masked'] for r in out['decision_rows'])


def test_budget_unreachable_first_report_is_not_called_coverage_completion_and_guard_keeps_old_risk():
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    delivered(ctx,cat,'A:a0');ctx['remaining_budget_s']=6.;ctx['action_costs']['B:a0']=7.
    pure=choose_search_action(compiled,ctx,'coverage_count_cost')
    assert pure['status']=='terminated' and pure['termination_reason']=='uncovered_scope_has_no_feasible_action'
    assert pure['first_pass']['unreported_supported_patch_ids']==['B:p0']
    assert pure['first_pass']['first_report_scope_satisfied'] is False
    guard=choose_search_action(compiled,ctx,'first_pass_risk');base=compiled.choose(ctx,'search_review_risk_greedy')
    assert guard['action_id']==base['action_id']=='A:a0'
    assert guard['first_pass']['risk_fallback_reason']=='unreported_scope_has_no_currently_feasible_action'
    assert 'global_nominal_budget_exceeded' in rows(guard)['B:a0']['reasons']


@pytest.mark.parametrize('policy',POLICIES)
@pytest.mark.parametrize('gate',('execution','node','request'))
def test_inherited_global_gates_are_never_bypassed(policy,gate):
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    if gate=='execution':ctx['execution_ready']=False;reason='execution_not_ready'
    elif gate=='node':ctx['current_node']=None;reason='no_current_node'
    else:
        ctx.update(max_requests=1,requests_used=1,remaining_requests=0,
            pose_attempts={cat['actions'][0]['pose_group_id']:1});reason='request_cap_reached'
    out=choose_search_action(compiled,ctx,policy)
    assert out['status']==('terminated' if gate=='request' else 'blocked')
    assert out['termination_reason']==reason and out['action_id'] is None
    assert out['first_pass']['phase']=='inherited_execution_gate'


@pytest.mark.parametrize('policy',POLICIES)
def test_shared_pose_cap_still_blocks_all_aliases(policy):
    cat=catalog(shared_pose=True);ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    pose=cat['actions'][0]['pose_group_id'];ctx.update(requests_used=3,remaining_requests=861,pose_attempts={pose:3})
    out=choose_search_action(compiled,ctx,policy)
    assert out['action_id'] is None
    assert out['first_pass']['first_report_scope_satisfied'] is False
    assert all('global_pose_request_cap' in row['reasons'] for row in out['decision_rows'])


@pytest.mark.parametrize('policy',POLICIES)
def test_mixed_support_report_cap_cannot_be_bypassed_to_reach_new_position(policy):
    cat=catalog(dual_support=True,extra_a=11)
    for a in cat['actions']:
        if a['component_id']=='A' and a['action_id']!='A:a0':a['support']=[dict(patch_id='A:p0',quality=.9)]
    cat=build_catalog(cat['components'],cat['patches'],cat['actions']);ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    poses=[a['pose_group_id'] for a in cat['actions'] if a['component_id']=='A' and a['action_id']!='A:a0']
    ctx.update(requests_used=32,remaining_requests=832,pose_attempts={p:3 for p in poses[:10]})
    ctx['pose_attempts'][poses[10]]=2;ctx['report_counts']['A:p0']=32
    out=choose_search_action(compiled,ctx,policy)
    assert out['action_id']=='B:a0'
    assert 'A:p1' in out['first_pass']['unreported_supported_patch_ids']
    assert all('per_position_report_cap' in row['reasons'] for row in out['decision_rows'] if row['component_id']=='A')


@pytest.mark.parametrize('policy',POLICIES)
def test_component_gate_does_not_hide_unreported_scope_or_block_other_component(policy):
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    ctx['components_ready']['A']=False
    for p in ('A:p0','A:p1'):ctx['current_belief'][p]=None
    out=choose_search_action(compiled,ctx,policy)
    assert out['action_id']=='B:a0' and out['first_pass']['blocked_component_ids']==['A']
    assert 'A:p0' in out['first_pass']['unreported_supported_patch_ids']
    ctx['components_ready']['B']=False
    for p in ('B:p0','B:p1'):ctx['current_belief'][p]=None
    out=choose_search_action(compiled,ctx,policy)
    assert out['status']=='blocked' and out['termination_reason']=='no_ready_component'


@pytest.mark.parametrize('policy',POLICIES)
def test_first_pass_ties_use_global_action_id_and_do_not_mutate_inputs(policy):
    cat=catalog();ctx=context(cat);ctx['current_belief']=dict.fromkeys(cat['patches'],.1)
    original_cat,original_ctx=deepcopy(cat),deepcopy(ctx);compiled=CompiledMultiCatalog(cat)
    out=choose_search_action(compiled,ctx,policy)
    assert out['action_id']=='A:a0'
    assert out['tie_break']['candidate_ids']==['A:a0','B:a0']
    assert cat==original_cat and ctx==original_ctx
    assert out['schema_version']==VERSION and out['policy_id']==policy


@pytest.mark.parametrize('legacy',LEGACY)
def test_existing_policy_ids_pass_through_completely_unchanged(legacy):
    cat=catalog();ctx=context(cat);compiled=CompiledMultiCatalog(cat)
    assert choose_search_action(compiled,ctx,legacy)==compiled.choose(ctx,legacy)


@pytest.mark.parametrize('field',('seed','truth','worlds','target_damage_id','future_report'))
@pytest.mark.parametrize('policy',POLICIES)
def test_private_or_unregistered_fields_are_rejected(field,policy):
    cat=catalog();ctx=context(cat);ctx[field]={}
    with pytest.raises(PolicyInputError):choose_search_action(CompiledMultiCatalog(cat),ctx,policy)


def test_undeclared_policy_and_noncompiled_inputs_are_rejected():
    cat=catalog();ctx=context(cat)
    with pytest.raises(PolicyInputError):choose_search_action(CompiledMultiCatalog(cat),ctx,'choose_known_damage')
    with pytest.raises(PolicyInputError):choose_search_action(cat,ctx,'coverage_count_cost')
