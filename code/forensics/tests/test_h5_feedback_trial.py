"""Independent policy arithmetic, evaluation boundaries, and engine contracts."""
from copy import deepcopy
from decimal import Decimal as D
import json
import math
from pathlib import Path

import pytest

from forensics.policies.h5_feedback_policy import (
    CompiledCatalog, build_catalog, pose_group_id, choose_action, PolicyInputError,
)
from forensics.evaluation.h5_feedback_evaluation import (
    score_prediction, cost_curves_for_group, EvaluationError, VERSION as SCORE_VERSION,
)
from forensics.scripts.h5_feedback_trial import seeds, POLICIES


@pytest.fixture
def toy():
    patches={'x':{'area_fraction':.5},'y':{'area_fraction':.5}}
    actions=[]
    for aid,node,point,support in [('a','na',[1.,0.,1.],[{'patch_id':'x','quality':.8}]),
        ('b','nb',[2.,0.,1.],[{'patch_id':'y','quality':.8}]),
        ('c','nc',[3.,0.,1.],[{'patch_id':'x','quality':.4},{'patch_id':'y','quality':.4}])]:
        forward=[-1.,0.,0.]
        actions.append(dict(action_id=aid,node_id=node,camera_position_m=point,forward=forward,
                            pose_group_id=pose_group_id(point,forward),support=support))
    catalog=build_catalog(patches,actions,['a','b','a','c','b','c','a','b'])
    context=dict(schema_version='h5.feedback.context.v1',initial_belief={'x':.01,'y':.02},
        current_belief={'x':.4,'y':.01},illumination=1.,remaining_budget_s=600.,remaining_requests=8,
        requests_used=0,current_node='start',current_position_m=[0.,0.,1.],report_counts={},
        pose_attempts={},action_costs={'a':3.2,'b':3.2,'c':3.2},snapshot_ready=True)
    return catalog,context


def test_public_formula_matches_independent_decimal_arithmetic(toy):
    catalog,context=toy
    for policy,p in [('static_belief_greedy',context['initial_belief']),
                     ('feedback_belief_greedy',context['current_belief'])]:
        result=choose_action(context,catalog,policy)
        assert result['status']=='chosen'
        for row in result['decision_rows']:
            action=next(a for a in catalog['actions'] if a['action_id']==row['action_id'])
            total=D(0)
            for support in action['support']:
                pid=support['patch_id'];q=D(str(support['quality']))
                rho=min(D(1),(q-D('.3'))/D('.5'))
                probability=D(str(p[pid]))
                total+=D('.5')*probability*(1-probability)*rho*rho
            assert row['score']==pytest.approx(float(total/D('3.2')),abs=1e-16)
    assert choose_action(context,catalog,'static_belief_greedy')['action_id']=='b'
    assert choose_action(context,catalog,'feedback_belief_greedy')['action_id']=='a'
    assert choose_action(context,catalog,'fixed8')['action_id']=='a'


def test_static_ignores_current_belief_and_compiled_catalog_is_immutable(toy):
    catalog,context=toy;compiled=CompiledCatalog(catalog)
    before=deepcopy(context);original=compiled.choose(context,'static_belief_greedy')
    context['current_belief']={'x':.001,'y':.49}
    changed=compiled.choose(context,'static_belief_greedy')
    assert changed['action_id']==original['action_id']
    assert changed['decision_rows']==original['decision_rows']
    catalog['actions'][0]['support'][0]['quality']=0.
    assert compiled.choose(before,'feedback_belief_greedy')['action_id']=='a'
    with pytest.raises(PolicyInputError):choose_action(before,catalog,'feedback_belief_greedy')


def test_repeat_report_discount_and_failed_request_cap(toy):
    catalog,context=toy
    pose=next(a['pose_group_id'] for a in catalog['actions'] if a['action_id']=='a')
    context.update(requests_used=3,remaining_requests=5,pose_attempts={pose:3},report_counts={})
    result=choose_action(context,catalog,'feedback_belief_greedy')
    a=next(r for r in result['decision_rows'] if r['action_id']=='a')
    assert not a['eligible'] and 'geometry_request_cap' in a['reasons']
    context.update(requests_used=1,remaining_requests=7,pose_attempts={pose:1},report_counts={'x':1})
    result=choose_action(context,catalog,'feedback_belief_greedy')
    a=next(r for r in result['decision_rows'] if r['action_id']=='a')
    assert a['score']==pytest.approx(.5*.4*.6/2/3.2)


def test_pose_aliases_share_attempt_limit(toy):
    catalog,context=toy
    actions=deepcopy(catalog['actions']);alias=deepcopy(actions[0]);alias['action_id']='a_alias';actions.append(alias)
    cat=build_catalog(catalog['patches'],actions,catalog['fixed8'])
    group=actions[0]['pose_group_id']
    context['action_costs']['a_alias']=3.2
    context.update(requests_used=3,remaining_requests=5,pose_attempts={group:3})
    result=choose_action(context,cat,'feedback_belief_greedy')
    assert all('geometry_request_cap' in r['reasons'] for r in result['decision_rows'] if r['action_id'].startswith('a'))


def test_zero_score_tie_no_path_and_fixed_script_no_substitution(toy):
    catalog,context=toy
    context['current_belief']={'x':0.,'y':1.}
    assert choose_action(context,catalog,'feedback_belief_greedy')['action_id']=='a'
    context['action_costs']['a']=None
    assert choose_action(context,catalog,'feedback_belief_greedy')['action_id']=='b'
    assert choose_action(context,catalog,'fixed8')['status']=='terminated'
    context['remaining_budget_s']=3.1
    assert choose_action(context,catalog,'feedback_belief_greedy')['status']=='terminated'


def test_invalid_private_fields_and_blocked_state_rejected(toy):
    catalog,context=toy
    for key in ['seed','base_scene_id','true_b','future_report','world']:
        bad=deepcopy(context);bad[key]='private'
        with pytest.raises(PolicyInputError):choose_action(bad,catalog,'feedback_belief_greedy')
    context.update(snapshot_ready=False,current_belief=None)
    result=choose_action(context,catalog,'feedback_belief_greedy')
    assert result['status']=='blocked' and result['action_id'] is None


def test_full_scope_scoring_not_changed_by_policy_selected_subset():
    posterior={'status':'ok','global':{'any_event':.6},'patches':{'x':{'event':.9},'y':{'event':.2}}}
    truth={'x':{'b':True,'e':True,'m':False},'y':{'b':False,'e':False,'m':False}}
    a=score_prediction(posterior,truth,{'x':1.,'y':3.},['x'])
    b=score_prediction(posterior,truth,{'x':1.,'y':3.},['y'])
    assert a['local']['full_scope']['area_brier']==pytest.approx(.0325)
    assert a['local']['full_scope']==b['local']['full_scope']
    assert a['local']['observed_positions']!=b['local']['observed_positions']
    assert a['global_event']['brier']==pytest.approx(.16)


def curve_score(policy,time,value,blocked=False):
    def point(t,prefix,v,source):
        return dict(time_s=t,prefix=prefix,source=source,status='blocked' if v is None else 'ready',
                    current=v is not None,metrics={'full_scope.area_brier':v,'global_event.brier':v})
    start=point(0,0,.25,'start');action=point(time,1,value,'action')
    end=point(time,1,None if blocked else value,'end')
    return dict(schema_version=SCORE_VERSION,base_scene_id='fixture',illumination='1',policy_id=policy,
                checkpoints=[start,action],terminal=end,total_cost_s=time)


def test_cost_curve_does_not_use_future_or_stale_posterior():
    rows=[curve_score(POLICIES[0],10,.1),curve_score(POLICIES[1],20,.2),curve_score(POLICIES[2],15,.15,True)]
    result=cost_curves_for_group(rows)
    at10=next(r for r in result['curves'] if r['cost_axis_s']==10)
    assert at10['policies'][POLICIES[1]]['metrics']['global_event.brier']==.25
    at20=next(r for r in result['curves'] if r['cost_axis_s']==20)
    assert at20['policies'][POLICIES[0]]['metrics']['global_event.brier']==.1
    assert at20['policies'][POLICIES[2]]['metrics']['global_event.brier'] is None
    assert not at20['policies'][POLICIES[2]]['current']


def test_new_world_ids_are_train_and_disjoint():
    new=seeds('model_a_feedback_v1_',200)
    old=seeds('model_a_dev_',8)+seeds('model_a_gain_',1000)
    assert len({x['seed'] for x in new})==200
    assert not {x['seed'] for x in new}&{x['seed'] for x in old}
    assert all(int(x['name_sha256'][:8],16)%10<6 for x in new)


@pytest.fixture(scope='module')
def engine_catalog():
    from forensics.sim.h5_model_a_geometry import get_geometry
    from forensics.sim.h5_feedback_driver import build_public_catalog
    geometry=get_geometry()
    return geometry,build_public_catalog(geometry)


def episode_spec(policy,**kw):
    return dict(episode_id='contract_fixture',base_scene_id='private_fixture',seed=12345,
                policy_id=policy,illumination='1',**kw)


@pytest.mark.parametrize('policy',POLICIES)
def test_engine_small_budget_has_no_unexecuted_reports(engine_catalog,policy):
    from forensics.sim.h5_feedback_driver import run_episode
    from forensics.evaluation.h5_feedback_evaluation import score_episode
    geometry,catalog=engine_catalog
    result=run_episode(episode_spec(policy,time_budget_s=.1),geometry=geometry,catalog=catalog)
    assert result['status']=='PASS',result['private'].get('technical_failure')
    assert result['public']['actions']==[]
    assert result['public']['end']['completion_claim'] is None
    assert result['validation']['new_refined_inferences']==1
    score=score_episode(result['public'],result['private'])
    assert score['status']=='PASS' and score['total_cost_s']==0


def test_engine_failed_capture_cost_and_count_and_private_no_path(engine_catalog):
    from forensics.sim.h5_feedback_driver import run_episode
    geometry,catalog=engine_catalog
    first=catalog['fixed8'][0]
    controls={'start_node':geometry.actions[first]['node_id'],
              'execution_uniform_overrides':{1:{'acquisition':0.0}}}
    result=run_episode(episode_spec('fixed8',time_budget_s=3.2),geometry=geometry,catalog=catalog,private_controls=controls)
    assert result['status']=='PASS',result['private'].get('technical_failure')
    action=result['public']['actions'][0]
    assert not action['execution']['acquisition_success'] and not action['reports']
    assert action['execution']['elapsed_s']==pytest.approx(2.8)
    after=result['public']['decisions'][-1]['context_before']
    assert after['requests_used']==1 and sum(after['pose_attempts'].values())==1
    assert sum(after['report_counts'].values())==0
    assert result['validation']['new_refined_inferences']==1
    blocked=run_episode(episode_spec('fixed8'),geometry=geometry,catalog=catalog,
                        private_controls={'no_path_action_ids':[first]})
    assert blocked['status']=='PASS'
    assert blocked['public']['actions'][0]['decision']['action_id']==first
    assert blocked['public']['actions'][0]['execution']['failure_reason']=='no_known_path'


def test_engine_pending_cannot_use_old_belief(engine_catalog):
    from forensics.sim.h5_feedback_driver import run_episode
    from forensics.evaluation.h5_feedback_evaluation import score_episode
    geometry,catalog=engine_catalog;first=catalog['fixed8'][0]
    point=geometry.actions[first]['platform_position_m']
    detour=[list(point),[point[0],point[1],point[2]+.5],list(point)]
    controls={'start_node':geometry.actions[first]['node_id'],'route_overrides':{first:detour},
              'execution_uniform_overrides':{1:{'acquisition':.99}}}
    result=run_episode(episode_spec('fixed8',time_budget_s=4.),geometry=geometry,catalog=catalog,private_controls=controls)
    assert result['status']=='PASS',result['private'].get('technical_failure')
    assert result['public']['end']['engine_end_reason']=='processing_pending'
    assert result['public']['end']['provenance_snapshot']['posterior'] is None
    score=score_episode(result['public'],result['private'])
    assert score['status']=='INCOMPLETE' and not score['terminal']['current']


def test_engine_public_counterfactual_reports_change_feedback_action(engine_catalog):
    """Two legal mathematical public histories; no world or true label is read."""
    from forensics.scripts.h5_model_a_design import base_payload
    from forensics.inference.h5_model_a import infer
    geometry,catalog=engine_catalog;first=catalog['fixed8'][0]
    action=next(a for a in catalog['actions'] if a['action_id']==first)
    target=max(action['support'],key=lambda row:(row['quality'],row['patch_id']))['patch_id']
    base=base_payload('1','center');initial=infer(base)
    assert initial['status']=='ok'
    contexts=[]
    for outcome in ('buckling_cue','local_no_detection'):
        data=deepcopy(base)
        for slot in range(3):
            for row in action['support']:
                label=outcome if row['patch_id']==target else 'indeterminate'
                data['reports'].append(dict(id=f"probe_{slot}_{row['patch_id']}",
                    patch_id=row['patch_id'],source_group='visual_0',repeat_group='visual_0:'+row['patch_id'],
                    modality='visual',quality=str(row['quality']),qualification=label!='indeterminate',outcome=label))
        result=infer(data);assert result['status']=='ok'
        contexts.append(dict(schema_version='h5.feedback.context.v1',
            initial_belief={pid:r['event'] for pid,r in initial['patches'].items()},
            current_belief={pid:r['event'] for pid,r in result['patches'].items()},
            illumination=1.,remaining_budget_s=500.,remaining_requests=5,requests_used=3,
            current_node=action['node_id'],current_position_m=action['camera_position_m'],
            report_counts={row['patch_id']:3 for row in action['support']},
            pose_attempts={action['pose_group_id']:3},snapshot_ready=True,
            action_costs={a['action_id']:(lambda q: None if q is None else q['total'])(
                geometry.nominal_action_costs(a['action_id'],action['node_id'])) for a in catalog['actions']}))
    selector=CompiledCatalog(catalog)
    assert selector.choose(contexts[0],'static_belief_greedy')['action_id']==selector.choose(contexts[1],'static_belief_greedy')['action_id']
    assert selector.choose(contexts[0],'feedback_belief_greedy')['action_id']!=selector.choose(contexts[1],'feedback_belief_greedy')['action_id']


def test_engine_lossless_deterministic_storage(tmp_path):
    import gzip,hashlib
    from forensics.sim.h5_feedback_driver import write_episode,canonical
    from forensics.scripts.h5_feedback_trial import read,logical_bytes
    artifacts=dict(status='PASS',public={'episode_id':'storage_fixture','value':[.25,None,True]},
                   private={'meta':{'label':False}},raw_engine={'cost_s':3.2},
                   validation={'passed':True},runtime={'cpu_s':.1})
    a,b=tmp_path/'a',tmp_path/'b'
    first=write_episode(a,artifacts);second=write_episode(b,artifacts)
    assert first==second
    for logical,physical in first['logical_to_physical'].items():
        raw=(a/physical).read_bytes()
        assert raw==(b/physical).read_bytes()
        assert raw[4:8]==b'\x00\x00\x00\x00' and raw[3]&8==0
        assert hashlib.sha256(raw).hexdigest()==first['files'][physical]
        assert hashlib.sha256(gzip.decompress(raw)).hexdigest()==first['logical_content_sha256'][logical]
        assert logical_bytes(a/logical)==gzip.decompress(raw)
        assert canonical(read(a/logical))==gzip.decompress(raw)
