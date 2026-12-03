"""Counterexamples for three-layer semantics, leakage and independent evaluation."""
import ast
import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from forensics.sim.buckling_env import BucklingEnv, BucklingConfig, route_failure_probability
from forensics.sim.buckling_world import WorldConfig, generate_world, observe_cell
from forensics.evidence.buckling_contract import validate_result, replay
from forensics.state.buckling_state import BucklingEvidenceLedger
from forensics.evaluation.buckling_eval import evaluate, aggregate
from forensics.scripts.buckling import run_episode, choose_action
from forensics.scripts.bridge_state import split_for_base


@pytest.fixture(scope='module')
def env():
    return BucklingEnv(BucklingConfig(samples_per_axis=2, max_actions=12, time_budget_s=1200.,
        navigation_failure_per_m=0., acquisition_failure=0.,
        world=WorldConfig(visual_false_positive=0., source_degraded_probability=0.)))


def fixture_cells(env, **values):
    base = dict(buckled=False, exposed=True, internal_damage=False, persistent_mimic=False, contact_ok=True)
    base.update(values)
    return {pid:dict(base) for pid in env._patches}


def visual_actions(env, repeat=1):
    action = next(a for a in env._task['actions'] if a['modality']=='visual' and a['nominal_target_visible'])
    return [{'action_id':action['id']}] * repeat


def ultrasound_action(env, *, contact=True, method='current_local_anomaly'):
    return next(a for a in env._task['actions'] if a['modality']=='ultrasound'
                and a['nominal_contact_available']==contact and a['method']==method)


def test_full_column_scope_does_not_import_completeness_requirements(env):
    start = env.reset(1)
    task = start['task']
    assert len(task['regions'])==16 and len(task['patches'])==64
    assert {r['component_id'] for r in task['regions']}=={'P2_C1'}
    assert sum(r['area_m2'] for r in task['regions']) == pytest.approx(2*math.pi*.6*7)
    assert all('min_qualified_fraction' not in r for r in task['regions'])
    assert task['time_semantics']=='inspection_snapshot_static' and not task['allow_negative_declaration']
    assert not start['observations']


def test_private_label_and_exposure_changes_leave_public_start_identical(env):
    a = env.reset(77, cell_overrides=fixture_cells(env, buckled=False, exposed=False))
    b = env.reset(77, cell_overrides=fixture_cells(env, buckled=True, exposed=True))
    assert a==b
    forbidden = {'seed','buckled','internal_damage','persistent_mimic','contact_ok','source_degraded','prior_condition'}
    def keys(value):
        if isinstance(value,dict):
            return set(value) | set().union(*(keys(v) for v in value.values()))
        if isinstance(value,list):
            return set().union(*(keys(v) for v in value))
        return set()
    assert not keys(a)&forbidden


def test_prior_condition_changes_do_not_change_physical_world(env):
    env.reset(8, prior_mode='informative'); first=env._evaluation_snapshot()
    env.reset(8, prior_mode='miscalibrated'); second=env._evaluation_snapshot()
    assert first['cells']==second['cells'] and first['source_degraded']==second['source_degraded']


def test_uniform_prior_is_fixed_across_scene_seeds(env):
    a=env.reset(8,prior_mode='uniform')['prior']
    b=env.reset(200,prior_mode='uniform')['prior']
    assert a==b


def test_public_prior_is_unchanged_by_exposure_and_sensor_configuration(env):
    task=env._task
    a,p = generate_world(task, 9, WorldConfig())
    b,q = generate_world(task, 9, WorldConfig(exposure_probability=0., source_degraded_probability=1.))
    assert p==q
    assert [c['buckled'] for c in a['cells'].values()]==[c['buckled'] for c in b['cells'].values()]


@pytest.mark.parametrize('buckled,exposed,internal,modality,expected', [
    (True,True,False,'visual','buckling_cue'),
    (True,False,True,'visual','indeterminate'),
    (False,True,True,'ultrasound','internal_abnormality'),
    (True,False,False,'ultrasound','local_no_anomaly'),
])
def test_direct_and_auxiliary_evidence_are_not_copies_of_the_same_label(buckled,exposed,internal,modality,expected):
    cfg=WorldConfig(visual_sensitivity=1.,visual_false_positive=0.,ultrasound_sensitivity=1.,ultrasound_false_positive=0.)
    cell=dict(patch_id='p',buckled=buckled,exposed=exposed,internal_damage=internal,persistent_mimic=False,contact_ok=True)
    outcome,_,_=observe_cell(cell,modality,1.,cfg,False,10,'action',1)
    assert outcome==expected


def test_repeated_false_cue_is_a_shared_error_not_new_truth():
    cell=dict(patch_id='p',buckled=False,exposed=True,internal_damage=False,persistent_mimic=True,contact_ok=True)
    observations=[observe_cell(cell,'visual',1.,WorldConfig(),False,1,f'view{i}',1)[0] for i in range(10)]
    assert observations==['buckling_cue']*10 and not cell['buckled']


def test_visible_true_event_has_actual_valid_support(env):
    result=run_episode(env,10,policy='first_cue',actions=visual_actions(env,3),
        reset_kwargs={'cell_overrides':fixture_cells(env,buckled=True)})
    assert result['metrics']['evidence_qualified_confirmation']
    assert result['metrics']['unresolved_patch_ids']  # existence does not require full survey


def test_concealed_event_keeps_truth_and_undetermined_judgment(env):
    result=run_episode(env,11,actions=visual_actions(env,2),
        reset_kwargs={'cell_overrides':fixture_cells(env,buckled=True,exposed=False)})
    assert result['metrics']['true_buckling'] and result['metrics']['true_positive_unconfirmed']
    assert result['end']['report']['judgment']=='undetermined'
    assert not result['metrics']['whole_column_negative_assessed']
    assert not any(r['eligible'] for rec in result['records'] for o in rec['observations'] for r in o['readings'])


def test_persistent_false_cue_is_penalized_and_preserves_group(env):
    result=run_episode(env,12,actions=visual_actions(env,3),
        reset_kwargs={'cell_overrides':fixture_cells(env,persistent_mimic=True)})
    ledger=BucklingEvidenceLedger(result['start'])
    for rec in result['records']: ledger.apply(rec)
    support=ledger.positive_cue_ids()[:1]
    assert support
    end=dict(result['end'],end_reason='positive_declared',report=ledger.report(support))
    metrics=evaluate(result['start'],result['records'],result['private'],end)
    assert metrics['false_positive_declaration'] and metrics['unsupported_positive_declaration']
    assert max(ledger.report()['repeat_group_counts'].values())==3


def test_true_event_elsewhere_does_not_rescue_false_evidence(env):
    result=run_episode(env,13,policy='first_cue',actions=visual_actions(env),
        reset_kwargs={'cell_overrides':fixture_cells(env,persistent_mimic=True)})
    private=copy.deepcopy(result['private'])
    cited=result['metrics']['invalid_support'][0]['reading_id']
    cited_patch=next(a['patch_id'] for a in private['audits'] if a['reading_id']==cited)
    other=next(p for p in private['cells'] if p!=cited_patch)
    private['cells'][other]['buckled']=True
    metrics=evaluate(result['start'],result['records'],private,result['end'])
    assert metrics['true_buckling'] and not metrics['false_positive_declaration']
    assert metrics['erroneous_declaration'] and not metrics['evidence_qualified_confirmation']


def test_prior_only_or_fabricated_evidence_cannot_pass_evaluation(env):
    result=run_episode(env,14,actions=[],reset_kwargs={'cell_overrides':fixture_cells(env,buckled=True)})
    for ids in ([],['future:reading'],['prediction:reading']):
        end=copy.deepcopy(result['end']); end['end_reason']='positive_declared'
        end['report'].update(judgment='positive_claim',support_reading_ids=ids)
        metrics=evaluate(result['start'],[],result['private'],end)
        assert metrics['unsupported_positive_declaration'] and not metrics['evidence_qualified_confirmation']


def test_ultrasound_contact_and_baseline_are_independent_gates(env):
    for action,reason in [(ultrasound_action(env,contact=False),'assistant_contact_unavailable'),
                          (ultrasound_action(env,method='relative_change'),'matched_baseline_unavailable')]:
        env.reset(15)
        rec=env.step({'action_id':action['id']})
        assert not rec['observations'] and rec['execution']['failure_reason']==reason
        assert rec['execution']['elapsed_s']>0
        assert rec['execution']['cost_s']['acquisition']==0


def test_current_ultrasound_does_not_require_baseline_and_cannot_confirm_buckling(env):
    a=ultrasound_action(env)
    result=run_episode(env,16,actions=[{'action_id':a['id']}],
        reset_kwargs={'cell_overrides':fixture_cells(env,internal_damage=True)})
    obs=result['records'][0]['observations'][0]
    assert obs['method']=='current_local_anomaly' and obs['executor']=='external_assistant'
    assert obs['readings'][0]['outcome'] in {'internal_abnormality','local_no_anomaly'}
    end=copy.deepcopy(result['end']);end['end_reason']='positive_declared'
    end['report'].update(judgment='positive_claim',support_reading_ids=[obs['readings'][0]['id']])
    metrics=evaluate(result['start'],result['records'],result['private'],end)
    assert metrics['unsupported_positive_declaration']
    assert len(result['end']['report']['unresolved_patch_ids'])==len(env._patches)


def test_bad_contact_returns_indeterminate_not_negative(env):
    a=ultrasound_action(env)
    result=run_episode(env,17,actions=[{'action_id':a['id']}],
        reset_kwargs={'cell_overrides':fixture_cells(env,contact_ok=False)})
    reading=result['records'][0]['observations'][0]['readings'][0]
    assert reading['outcome']=='indeterminate' and not reading['eligible']


def test_budget_prevents_acquisition_and_cannot_be_overridden(env):
    tiny=copy.deepcopy(env); tiny.config=replace(env.config,time_budget_s=.1)
    tiny._task['time_budget_s']=.1
    start=tiny.reset(18); rec=tiny.step(visual_actions(tiny)[0])
    assert rec['end_reason']=='budget_exhausted' and not rec['observations']
    ledger=BucklingEvidenceLedger(start);ledger.apply(rec)
    with pytest.raises(ValueError,match='overwrite'):
        tiny.finish('positive_declared',ledger.report(['invented']))
    end=tiny.finish('budget_exhausted',ledger.report())
    assert end['simulated_s']<=.1


def test_failed_capture_does_not_generate_negative_evidence(env):
    failed=copy.deepcopy(env); failed.config=replace(env.config,acquisition_failure=1.)
    result=run_episode(failed,19,actions=visual_actions(failed))
    rec=result['records'][0]
    assert rec['execution']['failure_reason']=='acquisition_failure' and not rec['observations']
    assert rec['execution']['cost_s']['acquisition']>0 and rec['execution']['cost_s']['processing']==0


def test_observation_at_budget_limit_and_end_reason_are_separate(env):
    last=copy.deepcopy(env); last.config=replace(env.config,max_actions=1);last._task['max_actions']=1
    result=run_episode(last,20,policy='first_cue',actions=visual_actions(last),
        reset_kwargs={'cell_overrides':fixture_cells(last,buckled=True)})
    assert result['end']['end_reason']=='budget_exhausted'
    assert result['metrics']['evidence_qualified_confirmation']
    assert not result['metrics']['autonomous_qualified_completion']


def test_same_seed_action_tape_replays_exactly_and_public_objects_are_detached(env):
    actions=visual_actions(env,2)
    a=run_episode(env,21,actions=actions); b=run_episode(env,21,actions=actions)
    assert a==b
    a['start']['task']['patches'].clear()
    assert env.reset(21)['task']['patches']
    summary=replay(b['start'],b['records'])
    assert summary['executions']==2


def test_missing_execution_duplicate_tape_and_ultrasound_relabel_are_rejected(env):
    result=run_episode(env,22,actions=visual_actions(env,2))
    with pytest.raises(ValueError): replay(result['start'],result['records'][1:])
    with pytest.raises(ValueError): replay(result['start'],[result['records'][0]]*2)
    a=ultrasound_action(env)
    start=env.reset(22);rec=env.step({'action_id':a['id']})
    rec['observations'][0]['readings'][0]['outcome']='buckling_cue'
    with pytest.raises(ValueError,match='modality'):
        validate_result(start['task'],rec)


def test_zero_denominator_is_undefined_and_all_episode_cost_is_counted(env):
    result=run_episode(env,23,actions=visual_actions(env),
        reset_kwargs={'cell_overrides':fixture_cells(env,buckled=False)})
    agg=aggregate([result['metrics']])
    assert agg['false_positive_among_declarations']==dict(numerator=0,denominator=0,value=None)
    assert agg['qualified_confirmation_among_true_positives']['value'] is None
    assert agg['mean_cost_all_episodes_s']>0


def test_route_failure_is_invariant_to_edge_subdivision():
    p=route_failure_probability(20.,.01)
    assert p==pytest.approx(1-(1-route_failure_probability(2.,.01))**10)
    assert route_failure_probability(0.,.01)==0


def test_consumer_has_no_simulator_or_private_imports():
    for relative in ('state/buckling_state.py','evidence/buckling_contract.py'):
        tree=ast.parse((Path(__file__).parents[1]/relative).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):
                assert not (node.module or '').startswith(('forensics.sim','forensics.evaluation'))


def test_variants_share_base_split_and_artifacts_re_evaluate(env,tmp_path):
    out=tmp_path/'episode'
    result=run_episode(env,24,actions=visual_actions(env),out=out)
    start=json.loads((out/'public/start.json').read_text())
    records=[json.loads(x) for x in (out/'public/executions.jsonl').read_text().splitlines()]
    private=json.loads((out/'private/truth.json').read_text())
    end=json.loads((out/'public/end.json').read_text())
    assert evaluate(start,records,private,end)==result['metrics']
    metadata=json.loads((out/'private/run_metadata.json').read_text())
    assert metadata['split']==split_for_base(metadata['base_scene_id'])
    with pytest.raises(FileExistsError): run_episode(env,24,out=out)


@pytest.mark.parametrize('kwargs',[{'max_actions':0},{'time_budget_s':float('nan')},
    {'acquisition_failure':1.1},{'assistant_height_m':-1}])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError): BucklingConfig(**kwargs)
