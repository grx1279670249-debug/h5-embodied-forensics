"""Read-only task-state checks over frozen public execution artifacts."""
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from forensics.evidence.h5_condition_provenance import ConditionLedger, VISUAL_PROFILE, CONDITION_PROFILE
from forensics.evidence.task_contract import make_task_bundle, canonical_hash, BASE_FIXTURE_SHA256
from forensics.state.h5_task_state import adapt_task_state, TaskStateError


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / 'M3_交付记录/2026-10-21_条件补证最小比较原型/执行结果_最终'
EPISODES = [str(folder.relative_to(ARCHIVE)) for group in ('natural', 'fixtures')
            for folder in sorted((ARCHIVE / group).iterdir()) if folder.is_dir()]
TARGET = 'P2_C1:shell:r00:s1_1'


def read(path):
    return json.loads(path.read_text())


def _seal(args, *, trust_objects=False):
    if trust_objects:
        args['trusted_checkpoint'] = copy.deepcopy(args['checkpoint'])
        args['trusted_action_history'] = copy.deepcopy(args['action_history'])
    binding = args['source_binding']
    for key, value in [('checkpoint_sha256', args['checkpoint']), ('deliveries_sha256', args['deliveries']),
                       ('action_history_sha256', args['action_history']),
                       ('historical_snapshots_sha256', args['historical_snapshots'])]:
        binding[key] = canonical_hash(value)


def arguments(relative='fixtures/fixture_0000', point='end'):
    directory = ARCHIVE / relative
    start = read(directory / 'public/start.json')
    all_actions = [read(path) for path in sorted((directory / 'public/actions').glob('*.json'))]
    checkpoint = start if point == 'start' else all_actions[point - 1] if isinstance(point, int) else read(directory / 'public/end.json')
    count = checkpoint['provenance_snapshot']['projection']['counts']['deliveries']
    deliveries = read(directory / 'public/provenance_deliveries.json')[:count]
    actions = [row for row in all_actions if row['delivery_range']['last'] <= count]
    history = [] if point == 'start' else [start['provenance_snapshot']] + [row['provenance_snapshot'] for row in actions]
    task = start['task']
    execution = {'executor': 'forensics.sim.h5_condition_env.ConditionSequentialEnv',
                 'version': 'h5.condition_sequential.v1', 'max_actions': task['max_actions'],
                 'time_budget_s': task['time_budget_s'], 'action_ids': start['execution_script'],
                 'allowed_channels': ['V', 'Q'],
                 'processing_profiles': {'V': copy.deepcopy(VISUAL_PROFILE), 'Q': copy.deepcopy(CONDITION_PROFILE)}}
    # Contract fixtures only. File authentication itself belongs to the outer
    # archive loader and is tested separately by the entry-point boundary tests.
    provenance = [{'path': 'public_contract_fixtures/' + role + '.json', 'role': role, 'version': 'test',
                   'sha256': BASE_FIXTURE_SHA256 if role == 'base_visual' else 'a' * 64}
                  for role in ('task_card', 'scope', 'knowledge', 'specification', 'base_visual', 'executor')]
    bundle = make_task_bundle(start['base_payload'], task['condition_model'], execution,
                              provenance=provenance, binding_mode='retrospective_review')
    result = {'bundle': bundle, 'base_visual': copy.deepcopy(start['base_payload']),
              'condition_model': copy.deepcopy(task['condition_model']), 'deliveries': deliveries,
              'checkpoint': checkpoint, 'trusted_checkpoint': copy.deepcopy(checkpoint),
              'action_history': actions, 'trusted_action_history': copy.deepcopy(actions),
              'historical_snapshots': history,
              'source_binding': {'binding_mode': 'retrospective_review',
                                 'trust_basis': 'frozen_archive_manifest', 'trusted_manifest_sha256': 'b' * 64}}
    _seal(result)
    return result


@pytest.mark.parametrize('episode', EPISODES)
def test_all_fifty_seven_frozen_episode_ends(episode):
    args = arguments(episode)
    before = copy.deepcopy(args)
    result = adapt_task_state(**args)
    original = args['checkpoint']['provenance_snapshot']
    assert args == before
    assert result['process']['projection_status'] == original['projection']['status']
    assert result['belief']['posterior'] == (original['posterior'] if original['status'] == 'ready' else None)
    assert result['coverage']['full_scope_patch_count'] == len(result['coverage']['patches']) == 144
    assert result['facts']['known_incurred_cost_s'] == original['projection']['counts']['known_execution_cost_s']
    assert result['sufficiency'] == 'not_assessed' and result['completion_claim'] is None
    assert not result['full_task_complete'] and result['next_action'] is None
    assert all(not old['snapshot']['current'] for old in result['belief']['historical_snapshots'])


@pytest.mark.parametrize('point', ['start', 1, 2, 'end'])
def test_each_successful_prefix_and_complete_model_belief_are_preserved(point):
    args = arguments(point=point)
    result = adapt_task_state(**args)
    assert result['belief']['current'] is True
    assert result['belief']['posterior'] == args['checkpoint']['provenance_snapshot']['posterior']
    assert result['belief']['posterior']['global']['source_degraded'] >= 0
    assert result['coverage']['all_patch_posteriors_do_not_imply_all_patch_observation']
    if point == 'end':
        assert result['facts']['semantic_report_count'] == 4
        assert len(result['coverage']['without_selected_V_report']) == 142
        assert len(result['coverage']['without_selected_Q_report']) == 142
        assert result['facts']['known_incurred_cost_s'] == '16.175'
    codes = {row['code'] for row in result['gaps']['engineering_and_materials']}
    assert {'real_response_not_provided', 'ds_to_b_mapping', 'engineering_sufficiency'} <= codes


def test_pending_budget_preserves_capture_cost_history_and_absence_of_q():
    result = adapt_task_state(**arguments('fixtures/fixture_0012'))
    assert result['process']['projection_status'] == 'pending'
    assert result['belief']['posterior'] is None and result['belief']['current'] is False
    assert result['facts']['known_incurred_cost_s'] == '15.375'
    assert len(result['coverage']['without_selected_Q_report']) == 144
    assert not result['coverage']['patches'][TARGET]['Q']['reported_unresolved']
    assert any(old['snapshot']['posterior'] is not None for old in result['belief']['historical_snapshots'])
    assert result['process']['execution_failures'][0]['reason'] == 'insufficient_time_for_next_phase'


def test_only_q_and_completed_unresolved_are_not_missing_visual_or_missing_q():
    q_only = adapt_task_state(**arguments('fixtures/fixture_0008'))
    assert len(q_only['coverage']['without_selected_V_report']) == 144
    assert len(q_only['coverage']['without_selected_Q_report']) == 142
    unresolved = adapt_task_state(**arguments('fixtures/fixture_0002'))
    row = unresolved['coverage']['patches'][TARGET]['Q']
    assert row['has_selected_report'] and len(row['reported_unresolved']) == 1
    assert unresolved['belief']['current']


def test_rejected_qualification_is_preserved_as_report_not_truth():
    for episode in EPISODES:
        args = arguments(episode)
        reports = args['checkpoint']['provenance_snapshot']['projection']['payload']['visual']['reports']
        rejected = [row for row in reports if not row['qualification']]
        if rejected:
            result = adapt_task_state(**args)
            assert sum(len(row['V']['reported_qualification_rejections'])
                       for row in result['coverage']['patches'].values()) == len(rejected)
            assert result['sufficiency'] == 'not_assessed'
            return
    pytest.fail('frozen public corpus lacks the required R0 probe')


def test_adapter_never_calls_inference_and_has_no_simulator_import(monkeypatch):
    import forensics.inference.h5_condition as main
    import forensics.state.h5_task_state as adapter
    def forbidden(*args, **kwargs):
        raise AssertionError('adapter attempted inference')
    monkeypatch.setattr(main, 'infer', forbidden)
    monkeypatch.setattr(ConditionLedger, 'infer_snapshot', forbidden)
    assert adapt_task_state(**arguments())['belief']['current']
    tree = ast.parse(inspect.getsource(adapter))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or '').startswith('forensics.sim')
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith('forensics.sim') for alias in node.names)


def test_same_projection_id_does_not_authenticate_replaced_posterior():
    args = arguments()
    args['checkpoint']['provenance_snapshot']['posterior']['patches'][TARGET]['event'] = .99
    _seal(args)
    with pytest.raises(TaskStateError, match='independently trusted'):
        adapt_task_state(**args)


def test_trusted_checkpoint_with_stale_prefix_is_rejected():
    args = arguments()
    args['checkpoint']['provenance_snapshot'] = copy.deepcopy(args['action_history'][0]['provenance_snapshot'])
    _seal(args, trust_objects=True)
    with pytest.raises(TaskStateError, match='complete prefix'):
        adapt_task_state(**args)


@pytest.mark.parametrize('field,value', [('source_degraded', False), ('source_degraded', .1), ('seed', 123),
                                         ('lambda', .1), ('b', True), ('world', {}), ('is_hypothetical', True)])
def test_private_or_predicted_inputs_rejected_even_with_self_consistent_hashes(field, value):
    args = arguments()
    args['checkpoint'][field] = value
    _seal(args, trust_objects=True)
    with pytest.raises(TaskStateError):
        adapt_task_state(**args)


def test_boolean_source_truth_is_not_a_posterior_probability():
    args = arguments()
    args['checkpoint']['provenance_snapshot']['posterior']['global']['source_degraded'] = True
    _seal(args, trust_objects=True)
    with pytest.raises(TaskStateError, match='posterior probability'):
        adapt_task_state(**args)


def test_missing_source_binding_does_not_become_trusted_by_default():
    args = arguments(); args['source_binding'] = None
    with pytest.raises(TaskStateError, match='source binding'):
        adapt_task_state(**args)


def test_math_history_cannot_be_renamed_as_acquisition_checkpoint():
    args = arguments(); args['checkpoint']['origin'] = 'enumerated_model_history'
    _seal(args, trust_objects=True)
    with pytest.raises(TaskStateError, match='mathematical histories'):
        adapt_task_state(**args)


def _append_after_last_action(args, record, message_id):
    """Public contract fault fixture; no acquisition or posterior is computed."""
    ledger = ConditionLedger(args['base_visual'], condition_model=args['condition_model'])
    for delivery in args['deliveries']:
        ledger.receive(delivery['message_id'], delivery['record'])
    receipt = ledger.receive(message_id, record)
    args['deliveries'].append({'sequence': receipt['sequence'], 'message_id': message_id,
                               'record': copy.deepcopy(record), 'status': receipt['status']})
    projected = ledger.project()
    previous = args['checkpoint']['provenance_snapshot']
    if projected['status'] == 'ready':
        assert projected['payload'] == previous['projection']['payload']
        current = copy.deepcopy(previous)
        current.update(projection=projected, view_at_delivery_sequence=len(args['deliveries']), cache_hit=True)
    else:
        current = {'status': projected['status'], 'projection': projected, 'posterior': None,
                   'snapshot_id': None, 'current': False, 'needs_review': projected['status'] == 'conflict'}
        args['checkpoint']['end_reason'] = 'analysis_blocked'
    args['checkpoint']['provenance_snapshot'] = current
    _seal(args, trust_objects=True)


@pytest.mark.parametrize('alias', [False, True])
def test_retransmission_and_report_alias_add_no_fact_or_cost(alias):
    args = arguments(); original = adapt_task_state(**args)
    source = next(row for row in args['deliveries'] if row['record']['kind'] == 'report')
    record = copy.deepcopy(source['record']); message = source['message_id']
    if alias:
        record['id'] += ':alias'; message += ':alias'
    _append_after_last_action(args, record, message)
    result = adapt_task_state(**args)
    assert result['facts']['semantic_report_count'] == original['facts']['semantic_report_count']
    assert result['facts']['known_incurred_cost_s'] == original['facts']['known_incurred_cost_s']
    assert result['belief']['posterior'] == original['belief']['posterior']


def test_source_conflict_removes_current_belief_and_marks_affected_history_for_review():
    args = arguments()
    source = next(row for row in args['deliveries'] if row['record']['kind'] == 'report')
    record = copy.deepcopy(source['record']); record['outcome'] = 'buckling_cue'
    _append_after_last_action(args, record, source['message_id'] + ':conflict')
    result = adapt_task_state(**args)
    assert result['process']['projection_status'] == 'conflict'
    assert result['belief']['posterior'] is None
    assert any(row['affected_by_current_source_conflict'] and row['snapshot']['needs_review']
               for row in result['belief']['historical_snapshots'])


def test_output_is_detached_from_original_probability_and_execution_records():
    args = arguments(); saved = copy.deepcopy(args)
    result = adapt_task_state(**args)
    result['belief']['posterior']['patches'][TARGET]['event'] = 1
    result['facts']['actions'][0]['execution']['cost_s']['processing'] = 999
    assert args == saved
