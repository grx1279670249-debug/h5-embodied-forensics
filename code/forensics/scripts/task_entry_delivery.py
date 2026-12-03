"""Approved manual-task entry: two integrations and 57 read-only replays.

No new likelihood, decision rule, parameter search or historical inference.
Only this runner knows the two private, previously approved fixture plans.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from forensics.evidence.h5_condition_provenance import VISUAL_PROFILE, CONDITION_PROFILE
from forensics.evidence.task_archive import (
    TrustedArchive, ArchiveError, file_sha256, OLD_DELIVERY, BASE_REL, OLD_RUNNER_REL,
)
from forensics.evidence.task_contract import (
    canonical_hash, make_task_bundle, freeze_bundle, validate_bundle,
    declaration_catalog, make_material_example, validate_materials,
)
from forensics.state.h5_task_state import adapt_task_state
from forensics.sim.h5_condition_env import ConditionSequentialEnv, ConditionSequentialConfig


DELIVERY_REL = 'M3_交付记录/2026-10-21_人工任务与工程规则入口'
SOURCES_SHA256 = '569abb4f4608d3cfe9729844c31cb31e8e1fd10d90c897239e2ac03f0266a42e'
ORIGINAL_FILES_SHA256 = '05524f5146bda11913134acbeed7f3b61237cc08196946841b4af3354fd7f839'
INTEGRATIONS = {'fixture_0000': 'integration_0000', 'fixture_0012': 'integration_0001'}
NEW_IMPLEMENTATION_FILES = frozenset({
    'code/forensics/evidence/task_contract.py', 'code/forensics/evidence/task_archive.py',
    'code/forensics/state/h5_task_state.py', 'code/forensics/scripts/task_entry_delivery.py',
    'code/forensics/tests/test_task_contract.py', 'code/forensics/tests/test_h5_task_state.py',
    'code/forensics/tests/test_task_entry_boundary.py',
})


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stable artifacts: no wall-clock fields, no NaN, no implicit repr objects.
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')


def execution_contract(actions, *, max_actions=2, time_budget_s=600.0):
    return {'executor': 'forensics.sim.h5_condition_env.ConditionSequentialEnv',
            'version': 'h5.condition_sequential.v1', 'max_actions': max_actions,
            'time_budget_s': time_budget_s, 'action_ids': copy.deepcopy(actions),
            'allowed_channels': ['V', 'Q'],
            'processing_profiles': {'V': copy.deepcopy(VISUAL_PROFILE), 'Q': copy.deepcopy(CONDITION_PROFILE)}}


def contract_from_start(start):
    task = start['task']
    if start['execution_script'] != task['main_script']:
        raise ArchiveError('historical script declarations disagree')
    if task['component_id'] != 'P2_C1' or task['scope_ref'] != 'P2_C1:grid.v1':
        raise ArchiveError('historical task scope changed')
    if task['source_kind'] != 'synthetic_state' or task['position_basis'] != 'ideal_registered_discrete_task_patches':
        raise ArchiveError('unapproved task origin or identity basis')
    if task['completion_rule_enabled'] or task['posterior_feedback_enabled']:
        raise ArchiveError('this delivery has no autonomous decision or completion rule')
    return execution_contract(start['execution_script'], max_actions=task['max_actions'],
                              time_budget_s=task['time_budget_s'])


def verify_source_files(root, bundle):
    root = Path(root).resolve()
    if canonical_hash(bundle['provenance']) != canonical_hash(load_sources(root)):
        raise ArchiveError('manual provenance does not match the approved frozen source list')
    entries = list(bundle['provenance'])
    for material in bundle['engineering_materials']:
        if isinstance(material.get('source'), dict) and 'path' in material['source']:
            entries.append(material['source'])
        value = material.get('value')
        if isinstance(value, dict) and 'time_series_ref' in value:
            entries.append({'path': value['time_series_ref'], 'sha256': value['sha256']})
    for entry in entries:
        path = (root / entry['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ArchiveError('source path missing or outside workspace')
        data = path.read_bytes()
        if file_sha256(data) != entry['sha256']:
            raise ArchiveError('manual material source changed: ' + entry['path'])


def load_sources(root):
    data = (Path(root) / DELIVERY_REL / '冻结材料来源.json').read_bytes()
    if file_sha256(data) != SOURCES_SHA256:
        raise ArchiveError('manual source list differs from approved freeze')
    return json.loads(data)


def base_from_archive(archive):
    result = archive.read_json(BASE_REL)
    result['reports'] = []
    return result


def _binding(bundle, checkpoint, deliveries, actions, histories, *, mode, archive=None, path=None, episode_id=None):
    binding = {'binding_mode': mode, 'bundle_sha256': canonical_hash(bundle),
               'checkpoint_sha256': canonical_hash(checkpoint),
               'deliveries_sha256': canonical_hash(deliveries),
               'action_history_sha256': canonical_hash(actions),
               'historical_snapshots_sha256': canonical_hash(histories)}
    if mode == 'retrospective_review':
        binding.update(trust_basis='frozen_archive_manifest', trusted_manifest_sha256=archive.manifest_sha256,
                       checkpoint_path=path, checkpoint_file_sha256=archive.digest(path))
    else:
        binding.update(trust_basis='owned_live_environment', online_capture_id=episode_id)
    return binding


def _state(bundle, base, model, checkpoint, deliveries, actions, histories, binding):
    # The caller has loaded/checked the trusted bytes, or owns the live env.
    # Separate copies make accidental edits detectable at this API boundary.
    return adapt_task_state(bundle, base_visual=base, condition_model=model,
                            deliveries=copy.deepcopy(deliveries), checkpoint=copy.deepcopy(checkpoint),
                            trusted_checkpoint=copy.deepcopy(checkpoint),
                            action_history=copy.deepcopy(actions), trusted_action_history=copy.deepcopy(actions),
                            historical_snapshots=copy.deepcopy(histories), source_binding=binding)


def _check_live_snapshot(env, checkpoint):
    snapshot = checkpoint['provenance_snapshot']
    projection = env.ledger.project()
    if canonical_hash(snapshot['projection']) != canonical_hash(projection):
        raise ArchiveError('returned projection differs from the owned live ledger')
    if snapshot['status'] == 'ready':
        stored = [s for s in env.ledger.snapshots() if s['snapshot_id'] == snapshot['snapshot_id']]
        if len(stored) != 1 or not stored[0]['current']:
            raise ArchiveError('returned current snapshot absent from owned ledger')
        if canonical_hash(stored[0]['posterior']) != canonical_hash(snapshot['posterior']):
            raise ArchiveError('returned posterior differs from owned ledger')
    elif snapshot['posterior'] is not None or snapshot['current']:
        raise ArchiveError('blocked live projection must not have a current posterior')


def replay_episode(bundle, *, archive, public_dir, output):
    episode = archive.load_episode(public_dir)
    start, end = episode['start'], episode['end']
    base, model = start['base_payload'], start['task']['condition_model']
    frozen = freeze_bundle(bundle, expected_base=base, expected_condition_model=model,
                           expected_execution=contract_from_start(start))
    if frozen.to_dict()['binding_mode'] != 'retrospective_review':
        raise ArchiveError('historical episodes require retrospective binding')
    verify_source_files(archive.root, frozen.to_dict())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'task_bundle.json', frozen.to_dict())
    complete_deliveries = episode['deliveries']
    action_ids = [a['execution']['action_id'] for a in episode['actions']]
    if action_ids != start['execution_script'] or end['actions'] != len(action_ids):
        raise ArchiveError('historical script/count does not match executed actions')
    if episode['audit']['deliveries'] != complete_deliveries:
        raise ArchiveError('archive audit and public deliveries disagree')
    histories, actions, states = [], [], []
    checkpoints = [('start', start, public_dir + '/start.json', 0)]
    checkpoints.extend((f'action_{i:04d}', row, path, row['delivery_range']['last'])
                       for i, (row, path) in enumerate(zip(episode['actions'], episode['action_paths']), 1))
    checkpoints.append(('end', end, public_dir + '/end.json', len(complete_deliveries)))
    for label, checkpoint, path, count in checkpoints:
        if label.startswith('action_'):
            actions.append(copy.deepcopy(checkpoint))
        deliveries = complete_deliveries[:count]
        binding = _binding(frozen.to_dict(), checkpoint, deliveries, actions, histories,
                           mode='retrospective_review', archive=archive, path=path)
        view = _state(frozen.to_dict(), base, model, checkpoint, deliveries, actions, histories, binding)
        write_json(output / 'states' / (label + '.json'), view)
        states.append({'label': label, 'source_status': checkpoint['provenance_snapshot']['status'],
                       'view_sha256': canonical_hash(view), 'delivery_count': count})
        if checkpoint['provenance_snapshot']['posterior'] is not None:
            histories.append(copy.deepcopy(checkpoint['provenance_snapshot']))
    # Final stored snapshots are historical artifacts, not substitutes for
    # checkpoint views. All stored posteriors must have an actual prior source.
    returned = {r['snapshot_id']: r['posterior'] for r in histories}
    for saved in episode['snapshots']:
        if saved['snapshot_id'] not in returned or saved['posterior'] != returned[saved['snapshot_id']]:
            raise ArchiveError('stored history posterior has no matching returned source')
    result = {'episode_id': start['episode_id'], 'binding_mode': 'retrospective_review',
              'passed': True, 'states': states, 'simulated_s': end['simulated_s'],
              'end_reason': end['end_reason'], 'new_acquisitions': 0, 'new_inference_calls': 0,
              'current_posterior_available': end['provenance_snapshot']['posterior'] is not None}
    write_json(output / 'checks.json', result)
    return result


def _restore_plan(archive, fixture_id):
    if fixture_id not in INTEGRATIONS:
        raise ArchiveError('only the two approved functional fixtures are executable')
    archive.read_bytes(OLD_RUNNER_REL)
    path = OLD_DELIVERY + '/执行结果_最终/fixtures/' + fixture_id + '/private/plan.json'
    raw = archive.read_json(path, allow_private=True)
    result = copy.deepcopy(raw)
    for field in ('execution_uniform_overrides', 'observation_uniform_overrides', 'condition_uniform_overrides'):
        if field in result['reset']:
            mapping = result['reset'][field]
            if any(key not in ('1', '2') for key in mapping):
                raise ArchiveError('unexpected serialized action slot')
            result['reset'][field] = {int(key): value for key, value in mapping.items()}
    if json.loads(json.dumps(result)) != raw:
        raise ArchiveError('fixture restoration changed content beyond JSON key type')
    return result


def source_manifest(root):
    root = Path(root)
    return {str(path.relative_to(root)): file_sha256(path.read_bytes())
            for path in sorted((root / 'code/forensics').rglob('*.py'))
            if not set(path.parts) & {'.venv', '__pycache__', 'tests'}}


def verify_original_source(root):
    root = Path(root)
    raw = (root / DELIVERY_REL / '原文件保护哈希.json').read_bytes()
    if file_sha256(raw) != ORIGINAL_FILES_SHA256:
        raise ArchiveError('original source protection manifest changed')
    hashes = json.loads(raw)['sha256']
    for relative, expected in hashes.items():
        if relative.startswith('code/forensics/') and relative.endswith('.py') and relative not in NEW_IMPLEMENTATION_FILES:
            if file_sha256((root / relative).read_bytes()) != expected:
                raise ArchiveError('existing implementation changed before execution: ' + relative)


def run_live(bundle, *, archive, fixture_id, output):
    plan = _restore_plan(archive, fixture_id)
    base, model = base_from_archive(archive), plan['condition_model']
    config = ConditionSequentialConfig(**plan['config'])
    expected = execution_contract(plan['actions'], max_actions=config.max_actions, time_budget_s=config.time_budget_s)
    frozen = freeze_bundle(bundle, expected_base=base, expected_condition_model=model, expected_execution=expected)
    if frozen.to_dict()['binding_mode'] != 'pre_execution':
        raise ArchiveError('new acquisitions require a pre-execution task bundle')
    verify_source_files(archive.root, frozen.to_dict())
    verify_original_source(archive.root)
    # No environment or world has been created before the checks above.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'public/task_bundle.json', frozen.to_dict())
    versions = source_manifest(archive.root)
    write_json(output / 'public/source_versions.json', versions)
    write_json(output / 'public/preflight.json', {'passed': True, 'bundle_sha256': frozen.digest,
               'binding_mode': 'pre_execution', 'validated_before_environment_construction': True,
               'world_started': False, 'source_files_verified': True,
               'source_versions_sha256': canonical_hash(versions)})
    env = ConditionSequentialEnv(copy.deepcopy(base), config=config, condition_model=copy.deepcopy(model))
    original_start_path = OLD_DELIVERY + '/执行结果_最终/fixtures/' + fixture_id + '/public/start.json'
    expected_task = archive.read_json(original_start_path)['task']
    if canonical_hash(env.public_task()) != canonical_hash(expected_task):
        raise ArchiveError('actual public environment task differs from approved fixture')
    episode_id = INTEGRATIONS[fixture_id]
    start = env.reset(plan['seed'], episode_id=episode_id, **copy.deepcopy(plan['reset']))
    start['execution_script'] = copy.deepcopy(plan['actions'])
    start['task']['main_script'] = copy.deepcopy(plan['actions'])
    start['script_basis'] = 'predeclared_runner_protocol_not_posterior_feedback'
    checkpoints, actions, states = [], [], []

    def capture(label, checkpoint):
        _check_live_snapshot(env, checkpoint)
        deliveries = env.deliveries()
        histories = env.ledger.snapshots()
        binding = _binding(frozen.to_dict(), checkpoint, deliveries, actions, histories,
                           mode='pre_execution', episode_id=episode_id)
        binding['source_versions_sha256'] = canonical_hash(versions)
        view = _state(frozen.to_dict(), base, model, checkpoint, deliveries, actions,
                      histories, binding)
        filename = 'actions/' + label.removeprefix('action_') if label.startswith('action_') else label
        write_json(output / 'public' / (filename + '.json'), checkpoint)
        write_json(output / 'states' / (label + '.json'), view)
        checkpoints.append(copy.deepcopy(checkpoint))
        states.append({'label': label, 'source_status': checkpoint['provenance_snapshot']['status'],
                       'view_sha256': canonical_hash(view), 'delivery_count': len(deliveries)})

    capture('start', start)
    for index, action_id in enumerate(frozen.to_dict()['execution_contract']['action_ids'], 1):
        row = env.step({'action_id': action_id})
        actions.append(copy.deepcopy(row))
        capture(f'action_{index:04d}', row)
        if row['ended']:
            break
    end = env.finish()
    capture('end', end)
    write_json(output / 'public/provenance_deliveries.json', env.deliveries())
    write_json(output / 'public/provenance_audit.json', env.ledger.audit())
    write_json(output / 'public/snapshots.json', env.ledger.snapshots())
    write_json(output / 'private/frozen_original_plan.json', plan)
    write_json(output / 'private/world_and_sampler_audit.json', env.private_snapshot())
    write_json(output / 'private/fixture_binding.json', {'original_fixture': fixture_id,
               'new_episode_id': episode_id, 'only_changed_execution_identity': True})
    expected_count = 18 if fixture_id == 'fixture_0000' else 15
    expected_cost = 16.175 if fixture_id == 'fixture_0000' else 15.375
    checks = {'frozen_bundle_unchanged': canonical_hash(frozen.to_dict()) == frozen.digest,
              'exact_planned_actions': [r['execution']['action_id'] for r in actions] == plan['actions'],
              'expected_delivery_count': len(env.deliveries()) == expected_count,
              'expected_actual_cost': abs(end['simulated_s'] - expected_cost) < 1e-12,
              'no_completion_claim': not end['full_task_complete'] and end['completion_claim'] is None}
    if fixture_id == 'fixture_0000':
        checks['successful_vq'] = (end['end_reason'] == 'sequence_exhausted' and
                                   end['provenance_snapshot']['status'] == 'ready' and
                                   [len(r['reports']) for r in actions] == [2, 2])
    else:
        checks['captured_pending_not_unresolved'] = (
            end['end_reason'] == 'budget_exhausted' and actions[-1]['acquisition']['status'] == 'captured'
            and actions[-1]['reports'] == [] and actions[-1]['execution']['cost_s']['processing'] == 0
            and end['provenance_snapshot']['status'] == 'pending' and end['provenance_snapshot']['posterior'] is None)
    result = {'episode_id': episode_id, 'binding_mode': 'pre_execution', 'passed': all(checks.values()),
              'checks': checks, 'states': states, 'simulated_s': end['simulated_s'], 'end_reason': end['end_reason'],
              'actions': len(actions), 'current_posterior_available': end['provenance_snapshot']['posterior'] is not None}
    write_json(output / 'checks.json', result)
    if not result['passed']:
        raise ArchiveError('live integration did not satisfy its fixed contract')
    return result


def run_delivery(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('delivery output must not already exist')
    archive = TrustedArchive(root)
    base, provenance = base_from_archive(archive), load_sources(root)
    # Freeze source bytes and both plans before any live world is started.
    for fixture in INTEGRATIONS:
        _restore_plan(archive, fixture)
    output.mkdir(parents=True)
    write_json(output / 'inputs/source_versions.json', source_manifest(root))
    write_json(output / 'inputs/trust_anchor.json', {'archive_manifest_sha256': archive.manifest_sha256,
               'manual_sources_sha256': SOURCES_SHA256, 'execution_scope': 'two_existing_functional_fixtures'})
    write_json(output / 'inputs/declaration_catalog.json', declaration_catalog())
    write_json(output / 'inputs/material_schema_example.json', make_material_example(
        source_path=DELIVERY_REL + '/冻结材料/格式夹具原始值.json',
        source_sha256=file_sha256((root / DELIVERY_REL / '冻结材料/格式夹具原始值.json').read_bytes())))
    materials = [json.loads((output / 'inputs/material_schema_example.json').read_bytes())]
    write_json(output / 'checks/material_validation.json', validate_materials(materials))
    bundles = {}
    for fixture in INTEGRATIONS:
        plan = _restore_plan(archive, fixture)
        config = ConditionSequentialConfig(**plan['config'])
        contract = execution_contract(plan['actions'], max_actions=config.max_actions, time_budget_s=config.time_budget_s)
        bundle = make_task_bundle(base, plan['condition_model'], contract, provenance=provenance,
                                 binding_mode='pre_execution', engineering_materials=materials)
        verify_source_files(root, bundle)
        bundles[fixture] = freeze_bundle(bundle).to_dict()
        write_json(output / 'inputs' / (INTEGRATIONS[fixture] + '_task_bundle.json'), bundle)
    live = [run_live(bundles[f], archive=archive, fixture_id=f,
                     output=output / 'integrations' / INTEGRATIONS[f]) for f in INTEGRATIONS]
    replays = []
    for entry in archive.public_episodes():
        start = archive.read_json(entry['public_dir'] + '/start.json')
        bundle = make_task_bundle(start['base_payload'], start['task']['condition_model'], contract_from_start(start),
                                 provenance=provenance, binding_mode='retrospective_review', engineering_materials=materials)
        replays.append(replay_episode(bundle, archive=archive, public_dir=entry['public_dir'],
                        output=output / 'replays' / entry['kind'] / entry['episode_id']))
    summary = {'schema_version': 'm3.task_entry_delivery.v1', 'passed': all(r['passed'] for r in live + replays),
               'live_integrations': live, 'historical_replays': replays,
               'counts': {'new_episodes': len(live), 'new_actions': sum(r['actions'] for r in live),
                          'historical_episodes': len(replays),
                          'historical_states': sum(len(r['states']) for r in replays),
                          'historical_current_blocked': sum(not r['current_posterior_available'] for r in replays)},
               'scientific_parameters_changed': False, 'historical_worlds_generated': 0,
               'historical_inference_calls': 0, 'system_two_translator_implemented': False,
               'engineering_sufficiency_assessed': False, 'm3_completed': False}
    write_json(output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run_delivery(args.root, args.output)
    print(json.dumps({'passed': result['passed'], 'counts': result['counts']}, ensure_ascii=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
