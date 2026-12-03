"""Independent one-position Bayes arithmetic and public-only selection checks.

These tests use literal public report fixtures. They do not construct worlds,
invoke inference or execute simulated actions.
"""
from copy import deepcopy
from decimal import Decimal, localcontext
import json
import math

import pytest

from forensics.policies.h5_feedback_policy import PolicyInputError, PolicyNumericalError, pose_group_id
from forensics.policies.h5_reliable_policy import CompiledReliableCatalog
from forensics.policies.h5_time_policy import (
    CONTEXT_VERSION, MAX_REQUESTS, POLICIES, CAPTURE_SUCCESS_PROBABILITY,
    CompiledTimeCatalog, build_catalog, public_context, select_action,
    local_expected_brier_reduction,
)


def action(aid, x, support):
    position, forward = [float(x),0.,1.],[-1.,0.,0.]
    return dict(action_id=aid,node_id='node_'+aid,camera_position_m=position,forward=forward,
                pose_group_id=pose_group_id(position,forward),
                support=[dict(patch_id=pid,quality=.8) for pid in support])


@pytest.fixture
def toy():
    actions=[action('a',1,['x']),action('b',2,['y']),action('c',3,[])]
    catalog=build_catalog({'x':{'area_fraction':.9},'y':{'area_fraction':.1}},actions)
    context=dict(schema_version=CONTEXT_VERSION,initial_belief={'x':.01,'y':.02},
        current_belief={'x':.01,'y':.02},illumination=1.,remaining_budget_s=600.,
        requests_used=0,remaining_requests=MAX_REQUESTS,max_requests=MAX_REQUESTS,
        current_node='start',current_position_m=[0.,0.,1.],report_counts={'x':0,'y':0},
        high_quality_report_counts={'x':0,'y':0},informative_report_counts={'x':0,'y':0},
        cue_report_counts={'x':0,'y':0},negative_report_counts={'x':0,'y':0},
        pose_attempts={},action_costs={'a':3.2,'b':3.2,'c':3.2},snapshot_ready=True)
    return catalog,context


def set_history(context,catalog,pid,*,outcomes):
    result=deepcopy(context)
    used=len(outcomes)
    assert used<=3
    result.update(requests_used=used,remaining_requests=result['max_requests']-used,
                  pose_attempts={catalog['actions'][2]['pose_group_id']:used} if used else {})
    result['report_counts'][pid]=result['high_quality_report_counts'][pid]=used
    result['cue_report_counts'][pid]=outcomes.count('buckling_cue')
    result['negative_report_counts'][pid]=outcomes.count('local_no_detection')
    result['informative_report_counts'][pid]=sum(x in ('buckling_cue','local_no_detection') for x in outcomes)
    return result


def decimal_expected_gain(p):
    with localcontext() as ctx:
        ctx.prec=90
        p=Decimal(str(p))
        b0=tuple(map(Decimal,('.10','.018','.045','.837')))
        b1=tuple(map(Decimal,('.10','.810','.045','.045')))
        posterior_risk=Decimal(0)
        posterior_mean=Decimal(0)
        for a,b in zip(b0,b1):
            mass=(1-p)*a+p*b
            post=p*b/mass
            posterior_risk+=mass*post*(1-post)
            posterior_mean+=mass*post
        assert abs(posterior_mean-p)<Decimal('1e-80')
        return float(p*(1-p)-posterior_risk)


@pytest.mark.parametrize('p',[0.,1e-10,.003,.01,.3,.5,.9,.999999,1.])
def test_expected_gain_matches_independent_decimal_posterior_enumeration(p):
    gain=local_expected_brier_reduction(p)
    assert gain==pytest.approx(decimal_expected_gain(p),rel=1e-10,abs=1e-24)
    assert 0<=gain<=p*(1-p)+1e-14


@pytest.mark.parametrize('bad',[-.01,1.01,float('nan'),True,'0.5'])
def test_expected_gain_rejects_invalid_probability(bad):
    with pytest.raises(PolicyInputError):local_expected_brier_reduction(bad)


def test_expected_gain_positive_underflow_is_not_silently_zero():
    with pytest.raises(PolicyNumericalError):local_expected_brier_reduction(5e-324)


def test_new_objectives_remove_additional_area_and_use_literal_capture_probability(toy):
    catalog,context=toy
    old=select_action(catalog,context,'feedback_belief_greedy')
    discovery=select_action(catalog,context,'discovery_greedy')
    risk=select_action(catalog,context,'search_review_risk_greedy')
    assert old['action_id']=='a'
    assert discovery['action_id']==risk['action_id']=='b'
    b=next(x for x in discovery['decision_rows'] if x['action_id']=='b')
    assert b['numerator']==pytest.approx(float(Decimal('.02')*Decimal('.81')*Decimal('.98')),abs=1e-16)
    assert b['search_numerator']==b['numerator'] and b['review_numerator']==0
    b=next(x for x in risk['decision_rows'] if x['action_id']=='b')
    assert b['numerator']==pytest.approx(decimal_expected_gain(.02)*.98,abs=1e-16)
    assert not risk['global_event_voi'] and not risk['engineering_completion_claim']
    assert risk['predicted_report_is_factual_evidence'] is False


@pytest.mark.parametrize('outcome',['indeterminate','suspected'])
def test_nondistinguishing_history_retains_discovery_target(toy,outcome):
    catalog,context=toy
    advanced=set_history(context,catalog,'y',outcomes=[outcome])
    assert select_action(catalog,advanced,'discovery_greedy')['action_id']=='b'


@pytest.mark.parametrize('outcome',['buckling_cue','local_no_detection'])
def test_discovery_excludes_existing_distinguishing_target_but_risk_can_review(toy,outcome):
    catalog,context=toy
    context['current_belief']={'x':.01,'y':.3}
    advanced=set_history(context,catalog,'y',outcomes=[outcome])
    assert select_action(catalog,advanced,'discovery_greedy')['action_id']=='a'
    chosen=select_action(catalog,advanced,'search_review_risk_greedy')
    assert chosen['action_id']=='b'
    assert chosen['selected_search_numerator']==0 and chosen['selected_review_numerator']>0
    # Existing negative evidence is not hard-excluded from useful re-examination.
    assert chosen['selected_review_numerator']==pytest.approx(decimal_expected_gain(.3)*.98,abs=1e-16)


def test_risk_uses_posterior_value_without_extra_count_discount_or_discovery_bonus(toy):
    catalog,context=toy
    before=select_action(catalog,context,'search_review_risk_greedy')
    advanced=set_history(context,catalog,'y',outcomes=['buckling_cue','local_no_detection','indeterminate'])
    after=select_action(catalog,advanced,'search_review_risk_greedy')
    for aid in ('a','b'):
        b=next(x for x in before['decision_rows'] if x['action_id']==aid)
        a=next(x for x in after['decision_rows'] if x['action_id']==aid)
        assert a['numerator']==b['numerator'] and a['score']==b['score']


def test_old_three_objectives_match_prior_32_request_selector_on_same_valid_state(toy):
    catalog,context=toy
    context['current_belief']={'x':.4,'y':.02}
    old={k:deepcopy(v) for k,v in context.items() if k not in
         ('max_requests','informative_report_counts','cue_report_counts','negative_report_counts')}
    old.update(schema_version='h5.reliable_core.context.v1',remaining_requests=32)
    for policy in POLICIES[:3]:
        a=select_action(catalog,context,policy);b=CompiledReliableCatalog(catalog).choose(old,policy)
        assert a['action_id']==b['action_id']
        assert [(r['action_id'],r['eligible'],r['numerator'],r['score']) for r in a['decision_rows']]==[
            (r['action_id'],r['eligible'],r['numerator'],r['score']) for r in b['decision_rows']]


@pytest.mark.parametrize('used',[32,33,64,200])
@pytest.mark.parametrize('policy',POLICIES)
def test_software_envelope_does_not_stop_at_32_requests(toy,used,policy):
    catalog,context=toy
    actions=[action(f'a{i:03d}',i+1,['x']) for i in range(145)]
    cat=build_catalog(catalog['patches'],actions)
    context.update(requests_used=used,remaining_requests=MAX_REQUESTS-used,
        remaining_budget_s=600-2.8*used,action_costs={a['action_id']:3.2 for a in actions})
    left=used
    for a in actions:
        n=min(left,3)
        if n:context['pose_attempts'][a['pose_group_id']]=n
        left-=n
        if not left:break
    result=select_action(cat,context,policy)
    assert result['status']=='chosen' and result['request_cap']==432


def test_explicit_smaller_envelope_is_frozen_in_public_context(toy):
    catalog,context=toy
    context.update(max_requests=1,requests_used=1,remaining_requests=0,
                   pose_attempts={catalog['actions'][0]['pose_group_id']:1})
    result=select_action(catalog,context,'discovery_greedy')
    assert result['status']=='terminated' and result['termination_reason']=='request_cap_reached'
    assert result['engineering_completion_claim'] is False


@pytest.mark.parametrize('policy',POLICIES)
def test_32_report_gate_includes_collateral_positions_even_when_unscored(toy,policy):
    catalog,context=toy
    actions=[action(f'a{i:03d}',i+1,['x','y'] if i==0 else ['y']) for i in range(13)]
    cat=build_catalog(catalog['patches'],actions)
    context.update(requests_used=32,remaining_requests=400,
                   action_costs={a['action_id']:3.2 for a in actions})
    # Spend requests on other poses, leaving the mixed candidate's pose unused.
    for i in range(1,12):context['pose_attempts'][actions[i]['pose_group_id']]=3 if i<11 else 2
    context['report_counts']['x']=context['high_quality_report_counts']['x']=32
    context['informative_report_counts']['x']=context['negative_report_counts']['x']=32
    context['current_belief']['y']=.8
    result=select_action(cat,context,policy)
    bad=next(r for r in result['decision_rows'] if r['action_id']=='a000')
    assert bad['eligible'] is False and 'per_position_report_cap' in bad['reasons']
    assert bad['report_cap_blocked_patch_ids']==['x'] and result['action_id']=='a011'


@pytest.mark.parametrize('policy',POLICIES)
def test_complete_action_cost_and_pose_failures_still_gate_candidates(toy,policy):
    catalog,context=toy
    context.update(requests_used=3,remaining_requests=429,
                   pose_attempts={catalog['actions'][1]['pose_group_id']:3})
    result=select_action(catalog,context,policy)
    assert result['action_id']=='a'
    context['remaining_budget_s']=3.2-2e-9
    final=select_action(catalog,context,policy)
    assert final['status']=='terminated' and final['action_id'] is None
    assert final['engineering_completion_claim'] is False


@pytest.mark.parametrize('field',['seed','private_B','future_report','world_configuration','prior_variant'])
def test_context_rejects_private_or_control_label_fields(toy,field):
    catalog,context=toy;context[field]=1
    with pytest.raises(PolicyInputError):select_action(catalog,context,'discovery_greedy')


@pytest.mark.parametrize('bad',['cap_overflow','bad_count_sum','info_exceeds_reports','info_not_cue_plus_negative',
                              'report_capacity_overflow','old_schema','light','count_bool'])
def test_invalid_contexts_fail_closed(toy,bad):
    catalog,context=toy
    if bad=='cap_overflow':context.update(max_requests=433,remaining_requests=433)
    elif bad=='bad_count_sum':context['remaining_requests']=431
    elif bad=='info_exceeds_reports':context['informative_report_counts']['x']=context['cue_report_counts']['x']=1
    elif bad=='info_not_cue_plus_negative':context['informative_report_counts']['x']=1
    elif bad=='report_capacity_overflow':context['report_counts']['x']=context['high_quality_report_counts']['x']=33
    elif bad=='old_schema':context['schema_version']='h5.reliable_core.context.v1'
    elif bad=='light':context['illumination']=.6
    else:context['report_counts']['x']=False
    with pytest.raises(PolicyInputError):select_action(catalog,context,'search_review_risk_greedy')


def test_zero_predicted_gain_is_not_an_engineering_completion(toy):
    catalog,context=toy
    context['current_belief']={'x':0.,'y':0.}
    for policy in POLICIES[3:]:
        result=select_action(catalog,context,policy)
        assert result['status']=='terminated' and result['action_id'] is None
        assert result['termination_reason'].startswith('no_positive_expected_')
        assert result['engineering_completion_claim'] is False
    assert select_action(catalog,context,'feedback_belief_greedy')['action_id']=='a'


def test_no_risk_arithmetic_for_infeasible_or_unsupported_positions(toy):
    catalog,context=toy
    context['current_belief']={'x':5e-324,'y':.2}
    context['action_costs']['a']=None
    assert select_action(catalog,context,'search_review_risk_greedy')['action_id']=='b'
    context['remaining_budget_s']=0.
    assert select_action(catalog,context,'search_review_risk_greedy')['status']=='terminated'


class CostGeometry:
    def nominal_action_costs(self,aid,node):return {'total':3.2}


def snapshot(outcomes):
    reports,selected=[],[]
    for i,outcome in enumerate(outcomes):
        report=dict(id='r'+str(i),patch_id='x',source_group='visual_0',modality='visual',
                    quality='.8',qualification=outcome!='indeterminate',outcome=outcome)
        reports.append(report)
        selected.append(dict(report=deepcopy(report),unit=[['capture'+str(i)],'scope','x','buckling_presence']))
    return dict(current=True,status='ready',posterior=dict(status='ok',patches={'x':{'event':.3},'y':{'event':.01}}),
                projection=dict(status='ready',payload={'reports':reports},selected=selected))


def test_context_derives_outcomes_from_actual_deduplicated_public_projection(toy):
    catalog,context=toy;outcomes=['indeterminate','suspected','buckling_cue','local_no_detection']
    poses={catalog['actions'][0]['pose_group_id']:2,catalog['actions'][1]['pose_group_id']:2}
    state=public_context(context['initial_belief'],snapshot(outcomes),geometry=CostGeometry(),catalog=catalog,
        current_node='start',current_position_m=[0.,0.,1.],elapsed_s=12.8,requests_used=4,pose_attempts=poses)
    assert state['report_counts']==state['high_quality_report_counts']=={'x':4,'y':0}
    assert state['informative_report_counts']=={'x':2,'y':0}
    assert state['cue_report_counts']==state['negative_report_counts']=={'x':1,'y':0}
    assert state['remaining_requests']==428 and state['remaining_budget_s']==587.2
    assert state['current_belief']=={'x':.3,'y':.01}


@pytest.mark.parametrize('failure',['duplicate_capture','bad_qualification','low_quality'])
def test_projection_cannot_make_duplicate_or_invalid_evidence_counts(toy,failure):
    catalog,context=toy;s=snapshot(['buckling_cue','suspected'])
    if failure=='duplicate_capture':s['projection']['selected'][1]['unit'][0]=['capture0']
    elif failure=='bad_qualification':
        s['projection']['payload']['reports'][0]['qualification']=False
        s['projection']['selected'][0]['report']['qualification']=False
    else:
        s['projection']['payload']['reports'][0]['quality']='.79'
        s['projection']['selected'][0]['report']['quality']='.79'
    with pytest.raises(PolicyInputError):
        public_context(context['initial_belief'],s,geometry=CostGeometry(),catalog=catalog,
            current_node='start',current_position_m=[0.,0.,1.],elapsed_s=6.4,requests_used=2,
            pose_attempts={catalog['actions'][0]['pose_group_id']:2})


@pytest.mark.parametrize('policy',POLICIES)
def test_reused_compilation_is_byte_identical_and_context_is_not_mutated(toy,policy):
    catalog,context=toy
    kwargs=dict(geometry=CostGeometry(),catalog=catalog,current_node='start',current_position_m=[0.,0.,1.],
                elapsed_s=3.2,requests_used=1,pose_attempts={catalog['actions'][2]['pose_group_id']:1})
    compiled=CompiledTimeCatalog(catalog)
    a=public_context(context['initial_belief'],snapshot(['buckling_cue']),**kwargs)
    b=public_context(context['initial_belief'],snapshot(['buckling_cue']),compiled_catalog=compiled,**kwargs)
    before=deepcopy(b)
    canonical=lambda x:json.dumps(x,sort_keys=True,allow_nan=False)
    assert canonical(a)==canonical(b)
    assert canonical(select_action(catalog,a,policy))==canonical(compiled.choose(b,policy))
    assert b==before


def test_compiled_catalog_binding_rejects_mutation(toy):
    catalog,context=toy;compiled=CompiledTimeCatalog(catalog)
    catalog['actions'][0]['support'].clear()
    with pytest.raises(PolicyInputError):
        public_context(context['initial_belief'],snapshot([]),geometry=CostGeometry(),catalog=catalog,
            current_node='start',current_position_m=[0.,0.,1.],elapsed_s=0.,requests_used=0,
            pose_attempts={},compiled_catalog=compiled)


def test_old_contracts_remain_unchanged():
    from forensics.policies import h5_reliable_policy as old32
    from forensics.policies import h5_feedback_policy as old8
    assert old8.MAX_REQUESTS==8 and old32.MAX_REQUESTS==32 and MAX_REQUESTS==432
    assert CAPTURE_SUCCESS_PROBABILITY==.98
