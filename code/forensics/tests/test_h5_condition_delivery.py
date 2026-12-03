"""Delivery must fail on unexpected errors and never fill missing pairs."""
import copy
import json
from pathlib import Path

from forensics.scripts.h5_condition_delivery import (
    _plans, run_episode, _scores, TARGETS, _condition_private_paths, _pair_checks, _truth_pair_checks,
)
from forensics.sim.h5_condition_world import ConditionWorld


def base():
    result=json.loads((Path(__file__).resolve().parents[1]/'fixtures/h5_offline_v1/public/case_0001.json').read_text())
    result['reports']=[]
    return result


def test_unexpected_natural_q_error_fails_episode_but_keeps_logs(monkeypatch,tmp_path):
    plan=copy.deepcopy(_plans()['natural'][1])
    plan['reset']={'execution_uniform_overrides':{i:{'route':.999,'acquisition':.999} for i in (1,2)}}
    def faulty(*args,**kwargs):raise RuntimeError('private unexpected error')
    monkeypatch.setattr(ConditionWorld,'observe_condition',faulty)
    summary,episode=run_episode(plan,base(),tmp_path/'delivery')
    assert summary['passed'] is False and summary['end_reason']=='execution_error'
    assert episode['records'][-1]['acquisition']['status']=='captured'
    assert episode['records'][-1]['reports']==[]
    assert (tmp_path/'delivery/public/end.json').exists()
    assert 'private unexpected error' not in (tmp_path/'delivery/public/end.json').read_text()


def test_missing_pair_does_not_get_zero_score_or_twenty_denominator():
    posterior={'patches':{p:{'event':.2,'eligible':.8} for p in TARGETS},'global':{'any_event':.3}}
    example={'end':{'provenance_snapshot':{'status':'ready','posterior':posterior},'simulated_s':5},
             'private':{'world':{'cells':{p:{'b':False,'e':True} for p in TARGETS}}}}
    episodes={f'pair_{i:04d}_{arm}':copy.deepcopy(example) for i in range(20) for arm in ('VV','VQ')}
    episodes['pair_0007_VQ']['end']['provenance_snapshot']={'status':'pending','posterior':None}
    scores=_scores(episodes)
    assert scores['complete_pairs']==19
    assert scores['missing_pairs']==['pair_0007']
    assert scores['summary']=={}
    assert all(row['pair']!='pair_0007' for row in scores['pairs'])
    del episodes['pair_0009_VQ']
    scores=_scores(episodes)
    assert scores['complete_pairs']==18 and scores['missing_pairs']==['pair_0007','pair_0009']
    assert scores['summary']=={}


def test_private_scan_distinguishes_inferred_probability_from_hidden_truth():
    assert _condition_private_paths({'posterior':{'global':{'source_degraded':.1}}})==[]
    assert _condition_private_paths({'posterior':{'global':{'source_degraded':False}}})
    assert _condition_private_paths({'source_degraded':False})


def test_missing_episode_pair_keeps_explicit_failure_for_each_pair():
    result=_pair_checks({})
    assert result['passed'] is False and len(result['checks'])==20
    assert all(row['missing_arms']==['VV','VQ'] for row in result['checks'])


def test_truth_isolation_pair_requires_actual_distinct_private_b():
    world={'cells':{p:{'b':False,'e':False,'m':True} for p in TARGETS},
           'branch':'S','lambda':None,'source_degraded':False}
    episode={'records':[],'end':{'provenance_snapshot':{'posterior':{}}},'private':{'world':world}}
    a,b=copy.deepcopy(episode),copy.deepcopy(episode)
    assert _truth_pair_checks(a,b)['passed'] is False
    for p in TARGETS:b['private']['world']['cells'][p]['b']=True
    assert _truth_pair_checks(a,b)['passed'] is True


def test_frozen_plans_have_expected_counts_no_posterior_adaptation():
    plans=_plans()
    assert len(plans['natural'])==40 and len(plans['fixtures'])==17
    for i in range(20):
        a,b=plans['natural'][2*i:2*i+2]
        assert a['seed']==b['seed']==21000+i
        assert a['reset']==b['reset']=={}
        assert a['actions'][0]==b['actions'][0]=='visual_action_0004'
        assert a['actions'][1]=='visual_action_0004' and b['actions'][1]=='condition_action_0004'
