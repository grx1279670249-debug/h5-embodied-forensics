"""Exact public reference equivalence; no world or inference construction."""
from copy import deepcopy
import json

import pytest

from forensics.policies.h5_feedback_policy import PolicyInputError,json_sha256
from forensics.policies.h5_inventory_review_policy import choose_with_inventory_review
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy,_context_hashes
from forensics.tests.test_h5_mixed_policy import advance,seal
from forensics.tests.test_h5_inventory_review_policy import fixture,opportunities,all_base_gains_zero,TID,TRACK


def exact(task,snap,quotes,review,ops,compiled=None):
    compiled=CompiledInventoryReviewPolicy(task) if compiled is None else compiled
    expected=choose_with_inventory_review(task,snap,quotes,review,ops)
    actual=compiled.choose(snap,quotes,review,ops)
    assert actual==expected
    # Equal numbers alone would permit int/float representation drift. Check
    # complete indented bytes as well, including both recorded context hashes.
    assert json.dumps(actual,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)==json.dumps(
        expected,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)
    return actual


@pytest.mark.parametrize('case',('initial','review','empty_opportunities','zero_base_gain','no_path','budget',
    'blocked_execution','blocked_task','review_limit','review_conflict','partial_template','pose_cap'))
def test_reference_equality_across_functional_branches(case):
    task,snap,quotes,review=fixture()
    if case=='review':
        advance(task,snap,'severe:P2_C1:view0');review['tasks'][TID]['preferred_next_mode']='review'
    if case in ('zero_base_gain','review_limit','review_conflict'):all_base_gains_zero(task,snap)
    if case=='no_path':quotes=dict.fromkeys(quotes)
    if case=='budget':snap['execution'].update(elapsed_s=3995.,remaining_budget_s=5.)
    if case=='blocked_execution':snap['execution_ready']=False;snap['execution_gate']={'status':'pending'}
    if case=='blocked_task':
        snap['blocked_task_ids']=[TID];snap['typed_state']['tasks'][TID].update(current=False,status='pending')
    if case=='review_limit':review['tasks'][TID]['candidates'][TRACK]=dict(actual_review_attempts=2,current=True)
    if case=='review_conflict':review['tasks'][TID]['candidates'][TRACK]=dict(actual_review_attempts=1,current=False)
    if case=='pose_cap':
        for _ in range(3):advance(task,snap,TID+':view0')
    # Freeze before blocking the public task: the old wrapper ignores a current
    # nominal opportunity when that task is unavailable at this prefix.
    source=deepcopy(snap)
    if case=='blocked_task':source['typed_state']['tasks'][TID].update(current=True,status='ready')
    ops=[] if case=='empty_opportunities' else opportunities(task,source)
    if case=='partial_template':
        ops[0]['opportunity']['template_points'][1].update(status='occluded',quality=None)
        ops[0]['opportunity']['template_all_qualified']=False
    exact(task,snap,quotes,review,ops)


def test_repeated_public_prefixes_reuse_task_without_changing_any_output():
    task,snap,quotes,review=fixture();compiled=CompiledInventoryReviewPolicy(task)
    for _ in range(16):
        result=exact(task,snap,quotes,review,opportunities(task,snap),compiled)
        assert result['status']=='chosen'
        advance(task,snap,result['action_id'])


def test_task_is_detached_from_caller_and_decisions_do_not_expose_private_task_references():
    task,snap,quotes,review=fixture();original=deepcopy(task);compiled=CompiledInventoryReviewPolicy(task)
    ops=opportunities(original,snap);first=compiled.choose(snap,quotes,review,ops)
    task['actions'][next(iter(task['actions']))]['phase_costs']['acquisition']=999.
    task['registry'][TID]['full_scope_patch_ids'].clear();task['surfaces'].clear()
    exact(original,snap,quotes,review,ops,compiled)
    first['task_summaries'][1]['best']={'arbitrary':'caller mutation'}
    exact(original,snap,quotes,review,ops,compiled)


def test_integer_quotes_and_unicode_extra_metadata_keep_exact_context_encoding():
    task,snap,quotes,review=fixture()
    task['analysis_description']={'中文':'换行\n与引号"','empty':{},'list':[{},[],None,True,-0.0]};seal(task)
    snap['public_note']='末尾\n中文';quotes={key:int(value) for key,value in quotes.items()}
    exact(task,snap,quotes,review,opportunities(task,snap))


def test_streamed_hash_spans_buffers_and_matches_both_original_outer_dictionaries():
    task={'a':'中文\n'+('x'*70000),'z':[{},[],{'quoted':'"\\'}]}
    snap={'large':list(range(20000)),'empty':{},'unicode':'检查'}
    quotes={'a':1,'b':1.0,'c':None};review={'x':False};ops=[{'nested':[1,2,-0.0]}]
    fragment=json.dumps(task,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False).replace('\n','\n  ').encode()
    first,second=_context_hashes(fragment,snap,quotes,review,ops)
    assert first==json_sha256(dict(task=task,snapshot=snap,action_costs=quotes))
    assert second==json_sha256(dict(task=task,snapshot=snap,action_costs=quotes,review_state=review,review_opportunities=ops))


@pytest.mark.parametrize('bad',('private_task','task_hash','pose','support_union','missing_phase','bearing_reference'))
def test_static_task_contract_is_validated_when_constructed(bad):
    task,snap,quotes,review=fixture()
    if bad=='private_task':task['seed']=3
    elif bad=='task_hash':task['time_budget_s']=5000.
    elif bad=='pose':task['actions'][TID+':view0']['pose_group_id']='wrong'
    elif bad=='support_union':task['registry'][TID]['supported_patch_ids']=[]
    elif bad=='missing_phase':task['actions'][TID+':view0']['phase_costs'].pop('acquisition')
    else:task['actions']['bearing:P2_B_G1:view0']['reference_visibility']['reference_id']='wrong'
    if bad!='task_hash':seal(task)
    with pytest.raises((PolicyInputError,ValueError)):CompiledInventoryReviewPolicy(task)


@pytest.mark.parametrize('bad',('private_snapshot','incomplete_quotes','unpaid_quote','nan_quote','counter_reset','clock_reset','stale_op','private_op'))
def test_dynamic_contract_stays_validated_on_every_choose(bad):
    task,snap,quotes,review=fixture();compiled=CompiledInventoryReviewPolicy(task);ops=opportunities(task,snap)
    if bad=='private_snapshot':snap['hidden']={'truth_id':'private'}
    elif bad=='incomplete_quotes':quotes.pop(next(iter(quotes)))
    elif bad=='unpaid_quote':quotes[next(iter(quotes))]=.1
    elif bad=='nan_quote':quotes[next(iter(quotes))]=float('nan')
    elif bad=='counter_reset':advance(task,snap,'severe:P2_C1:view0');snap['execution']['pose_attempts']={}
    elif bad=='clock_reset':snap['execution']['remaining_budget_s']=3999.
    elif bad=='stale_op':ops[0]['target_snapshot_id']='future_target'
    else:ops[0]['opportunity']['private_bias']=1.
    with pytest.raises(ValueError):compiled.choose(snap,quotes,review,ops)
    with pytest.raises(ValueError):choose_with_inventory_review(task,snap,quotes,review,ops)


def test_choose_does_not_modify_dynamic_inputs():
    task,snap,quotes,review=fixture();ops=opportunities(task,snap);before=deepcopy((snap,quotes,review,ops))
    exact(task,snap,quotes,review,ops)
    assert (snap,quotes,review,ops)==before
