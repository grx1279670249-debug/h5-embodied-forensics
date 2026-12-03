"""Data-flow isolation, gate behavior and real separated-engine integration."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import pytest

from forensics.policies.h5_decision_interface import (
    make_state, reduce_catalog, invoke_once, validate_response, neutral_reports,
    PolicyInputError, rule_response,
)
from forensics.policies.h5_feedback_policy import json_sha256, CompiledCatalog
from forensics.scripts.h5_common_interface_prepare import context_at
from forensics.sim.h5_feedback_driver import build_public_catalog, public_context
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_separated_env import SeparatedModelAEnv
from forensics.scripts.h5_model_a_design import base_payload


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT/'M3_交付记录/2026-10-25_H5观察模型A与多视角接入/执行结果_最终/natural/episode_0000/public/episode.json'


@pytest.fixture(scope='module')
def data():
    geometry=get_geometry()
    full=build_public_catalog(geometry)
    catalog,design=reduce_catalog(full)
    episode=json.loads(ARCHIVE.read_text())
    context,snapshot=context_at(episode,2,catalog,geometry)
    initial=episode['start']['provenance_snapshot']
    return geometry,full,catalog,design,episode,context,snapshot,initial


def test_reduction_retains_best_q_and_fixed8_independently(data):
    _,full,cat,_,*_=data
    assert len(cat['actions'])==255
    assert set(full['fixed8']) <= {a['action_id'] for a in cat['actions']}
    def maxima(c):
        return {p:max([r['quality'] for a in c['actions'] for r in a['support'] if r['patch_id']==p]+[0.])
                for p in c['patches']}
    assert maxima(full)==maxima(cat)
    assert reduce_catalog(full)[0]==cat
    with pytest.raises(PolicyInputError):reduce_catalog(full,1)


def test_snapshot_extra_private_fields_cannot_enter_public_state(data):
    _,_,cat,_,_,context,snapshot,initial=data
    baseline=make_state(cat,context,initial,snapshot)
    poisoned=deepcopy(snapshot)
    poisoned['seed']='CANARY_PRIVATE'
    poisoned['posterior']['private']='CANARY_PRIVATE'
    poisoned['projection']['payload']['seed']='CANARY_PRIVATE'
    for row in poisoned['projection']['selected']:
        row['report_id']='CANARY_PRIVATE'
        row['unit'][0]=['CANARY_PRIVATE_'+row['unit'][0][0]]
        row['report']['id']='CANARY_PRIVATE_'+row['report']['id']
    poisoned['projection']['payload']['reports']=[deepcopy(r['report']) for r in poisoned['projection']['selected']]
    actual=make_state(cat,context,initial,poisoned)
    assert actual==baseline
    assert 'CANARY_PRIVATE' not in json.dumps(actual)


def test_fact_relationships_and_no_input_alias(data):
    _,_,cat,_,_,context,snapshot,initial=data
    saved=deepcopy((cat,context,snapshot,initial))
    state=make_state(cat,context,initial,snapshot)
    selected=snapshot['projection']['selected']
    assert len({r['capture_id'] for r in state['facts']})==len({r['unit'][0][0] for r in selected})
    state['current_belief']['patches'].clear()
    state['candidates'][0]['support'].clear()
    assert (cat,context,snapshot,initial)==saved


@pytest.mark.parametrize('change',['counts','belief','duplicate','stale','nan'])
def test_inconsistent_input_rejected(data,change):
    _,_,cat,_,_,context,snapshot,initial=data
    c,s=deepcopy(context),deepcopy(snapshot)
    pid=next(iter(c['current_belief']))
    if change=='counts':c['report_counts'][pid]=0 if c['report_counts'][pid] else 1
    elif change=='belief':c['current_belief'][pid]=.987654321
    elif change=='stale':s['current']=False
    elif change=='nan':s['posterior']['patches'][pid]['eligible']=float('nan')
    else:
        s['projection']['selected'].append(deepcopy(s['projection']['selected'][0]))
        s['projection']['payload']['reports'].append(deepcopy(s['projection']['payload']['reports'][0]))
    with pytest.raises(PolicyInputError):make_state(cat,c,initial,s)


@pytest.mark.parametrize('gate',['pending','no_path','budget','request_cap'])
def test_closed_gate_never_calls_backend(data,gate):
    _,_,cat,_,_,context,snapshot,initial=data
    c,s=deepcopy(context),deepcopy(snapshot)
    if gate=='pending':
        c['snapshot_ready']=False;c['current_belief']=None;s['current']=False
    elif gate=='no_path':c['action_costs']={a:None for a in c['action_costs']}
    elif gate=='budget':c['remaining_budget_s']=0.
    else:
        c['requests_used']=8;c['remaining_requests']=0
        c['pose_attempts'][next(iter(c['pose_attempts']))]+=6
    state=make_state(cat,c,initial,s)
    calls=[]
    result=invoke_once(state,lambda value:calls.append(value))
    assert result['status']=='blocked' and not calls
    if gate=='pending':assert state['current_belief'] is None and not state['facts']


@pytest.mark.parametrize('response',[{}, {'action_id':'unknown'}, {'action_id':None},
    {'action_id':'unknown','seed':1}])
def test_illegal_responses_rejected(data,response):
    _,_,cat,_,_,context,snapshot,initial=data
    state=make_state(cat,context,initial,snapshot)
    with pytest.raises(PolicyInputError):validate_response(state,response)


def test_valid_minimal_output_and_failure_no_retry(data):
    _,_,cat,_,_,context,snapshot,initial=data
    state=make_state(cat,context,initial,snapshot)
    aid=next(a['action_id'] for a in state['candidates'] if a['eligible'])
    assert validate_response(state,{'action_id':aid})=={'action_id':aid}
    with pytest.raises(PolicyInputError):validate_response(state,{'action_id':aid,'evidence_refs':['not_real']})
    calls=[]
    def failure(public):
        calls.append(1);public.clear();raise TimeoutError()
    saved=deepcopy(state)
    result=invoke_once(state,failure)
    assert len(calls)==1 and result['status']=='failed' and result['actual_api_cost'] is None
    assert state==saved
    state['execution']['remaining_budget_s']=0.
    with pytest.raises(PolicyInputError):invoke_once(state,failure)
    assert len(calls)==1


@pytest.mark.parametrize('policy',['fixed8','static_belief_greedy','feedback_belief_greedy'])
def test_common_input_rule_adapter_preserves_old_choice(data,policy):
    _,_,cat,_,_,context,snapshot,initial=data
    state=make_state(cat,context,initial,snapshot)
    expected=CompiledCatalog(cat).choose(context,policy)
    response=rule_response(state,cat,policy)
    assert response['action_id']==expected['action_id']
    assert expected['status']=='chosen'


def test_real_separated_engine_to_common_state_and_legal_action(data):
    geometry,_,cat,*_=data
    base=base_payload()
    env=SeparatedModelAEnv(world_base_payload=base,agent_base_payload=deepcopy(base),geometry=geometry)
    start=env.reset(9921,episode_id='common-interface-regression',
                    execution_uniform_overrides={1:{'acquisition':.999}})
    initial=start['provenance_snapshot'];snapshot=initial
    beliefs={p:r['event'] for p,r in initial['posterior']['patches'].items()}
    def build_context(snap,node,pos,elapsed,used,attempts):
        return public_context(beliefs,snap,geometry=geometry,catalog=cat,current_node=node,
            current_position_m=pos,elapsed_s=elapsed,requests_used=used,time_budget_s=600.,
            illumination=1.,pose_attempts=attempts)
    c=build_context(snapshot,start['agent']['node_id'],start['agent']['actual_position_m'],0.,0,{})
    state=make_state(cat,c,initial,snapshot)
    aid=cat['fixed8'][0]
    result=invoke_once(state,lambda public:{'action_id':aid})
    assert result['status']=='accepted'
    step=env.step(result['response'])
    group=next(a['pose_group_id'] for a in cat['actions'] if a['action_id']==aid)
    ex=step['execution']
    c=build_context(step['provenance_snapshot'],ex['actual_node'],ex['actual_position_m'],ex['cumulative_s'],1,{group:1})
    after=make_state(cat,c,initial,step['provenance_snapshot'])
    assert after['facts'] and after['current_belief']!=after['initial_belief']
    assert '9921' not in json.dumps(after)
    env.finish()
