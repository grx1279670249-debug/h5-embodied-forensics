"""Independent task-entry boundaries using only the frozen public archive.

No live world is created by these tests. The two authorized live integrations
belong to the delivery runner; these tests prohibit that boundary and replay
all 57 already executed public histories without inference.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from forensics.evidence.task_archive import (
    APPROVED_MANIFEST_SHA256, BASE_REL, MANIFEST_REL, OLD_DELIVERY, ArchiveError, TrustedArchive,
)
from forensics.evidence.task_contract import make_task_bundle, validate_bundle, canonical_hash


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def archive():
    return TrustedArchive(ROOT)


def _runner():
    from forensics.scripts import task_entry_delivery
    return task_entry_delivery


def _bundle(archive, fixture='fixture_0000', *, provenance=None):
    runner = _runner()
    plan = runner._restore_plan(archive, fixture)
    config = runner.ConditionSequentialConfig(**plan['config'])
    return make_task_bundle(
        runner.base_from_archive(archive), plan['condition_model'],
        runner.execution_contract(plan['actions'], max_actions=config.max_actions,
                                  time_budget_s=config.time_budget_s),
        provenance=runner.load_sources(ROOT) if provenance is None else provenance,
        binding_mode='pre_execution')


def _forbidden(*args, **kwargs):
    raise AssertionError('this read-only boundary test must not construct a world, act, or infer')


@pytest.mark.parametrize('change', ['scope', 'budget', 'rule', 'prior', 'private', 'retrospective'])
def test_invalid_new_task_is_rejected_before_environment_construction(archive, monkeypatch, tmp_path, change):
    runner = _runner()
    bundle = _bundle(archive)
    if change == 'scope':
        bundle['task']['component_id'] = 'P2_C2'
    elif change == 'budget':
        bundle['execution_contract']['time_budget_s'] = 100
    elif change == 'rule':
        bundle['rules'][0]['status'] = 'unapproved'
    elif change == 'prior':
        bundle['base_visual']['prior']['mixture_weight'] = '1'
    elif change == 'private':
        bundle['private'] = {'seed': 31000}
    else:
        # Binding mode has no content binding of its own; this remains a
        # valid historical bundle but cannot authorize a new execution.
        bundle['binding_mode'] = 'retrospective_review'
    monkeypatch.setattr(runner, 'ConditionSequentialEnv', _forbidden)
    with pytest.raises(ValueError):
        runner.run_live(bundle, archive=archive, fixture_id='fixture_0000', output=tmp_path / 'forbidden')
    assert not (tmp_path / 'forbidden').exists()


def test_other_approved_budget_is_not_silently_substituted_for_fixture(archive, monkeypatch, tmp_path):
    runner = _runner()
    bundle = _bundle(archive, 'fixture_0000')
    assert validate_bundle(bundle)['valid']
    monkeypatch.setattr(runner, 'ConditionSequentialEnv', _forbidden)
    with pytest.raises(ValueError):
        runner.run_live(bundle, archive=archive, fixture_id='fixture_0012', output=tmp_path / 'wrong_fixture')
    assert not (tmp_path / 'wrong_fixture').exists()


def test_existing_but_unapproved_source_cannot_self_authenticate(archive, monkeypatch, tmp_path):
    runner = _runner()
    sources = copy.deepcopy(runner.load_sources(ROOT))
    specification = next(row for row in sources if row['role'] == 'specification')
    # The bytes and digest are real, but this file is not the approved rule
    # specification. Rebinding every schema hash must not establish trust.
    specification.update(path=BASE_REL, sha256=archive.digest(BASE_REL))
    bundle = _bundle(archive, provenance=sources)
    assert validate_bundle(bundle)['valid']  # Pure schema check is intentionally insufficient.
    monkeypatch.setattr(runner, 'ConditionSequentialEnv', _forbidden)
    with pytest.raises(ArchiveError):
        runner.run_live(bundle, archive=archive, fixture_id='fixture_0000', output=tmp_path / 'self_signed')
    assert not (tmp_path / 'self_signed').exists()


def test_existing_source_protection_accepts_only_the_declared_new_package_files():
    _runner().verify_original_source(ROOT)


def test_changed_existing_executor_is_rejected_before_environment_construction(archive, monkeypatch, tmp_path):
    runner = _runner()
    bundle = _bundle(archive)
    target = (ROOT / 'code/forensics/sim/h5_condition_env.py').resolve()
    original = Path.read_bytes
    def changed(path):
        data = original(path)
        return data + b'\n# altered original implementation\n' if path.resolve() == target else data
    monkeypatch.setattr(Path, 'read_bytes', changed)
    monkeypatch.setattr(runner, 'ConditionSequentialEnv', _forbidden)
    with pytest.raises(ArchiveError, match='existing implementation changed'):
        runner.run_live(bundle, archive=archive, fixture_id='fixture_0000', output=tmp_path / 'changed_executor')
    assert not (tmp_path / 'changed_executor').exists()


def test_valid_package_is_frozen_before_the_environment_constructor_boundary(archive, monkeypatch, tmp_path):
    runner = _runner()
    bundle = _bundle(archive)
    output = tmp_path / 'preflight_only'
    calls = []
    def stopped_constructor(*args, **kwargs):
        calls.append((args, kwargs))
        assert (output / 'public/task_bundle.json').is_file()
        preflight = json.loads((output / 'public/preflight.json').read_bytes())
        assert preflight['validated_before_environment_construction']
        assert preflight['world_started'] is False
        raise AssertionError('deliberately stopped before creating any world')
    monkeypatch.setattr(runner, 'ConditionSequentialEnv', stopped_constructor)
    with pytest.raises(AssertionError, match='before creating any world'):
        runner.run_live(bundle, archive=archive, fixture_id='fixture_0000', output=output)
    assert len(calls) == 1
    assert json.loads((output / 'public/task_bundle.json').read_bytes()) == bundle
    assert not (output / 'public/start.json').exists()


@pytest.mark.parametrize('fixture', ['fixture_0000', 'fixture_0012'])
def test_private_plan_slot_restoration_changes_only_json_key_types(archive, fixture):
    runner = _runner()
    path = OLD_DELIVERY + '/执行结果_最终/fixtures/' + fixture + '/private/plan.json'
    with pytest.raises(ArchiveError, match='private'):
        archive.read_json(path)
    raw = archive.read_json(path, allow_private=True)
    before = copy.deepcopy(raw)
    plan = runner._restore_plan(archive, fixture)
    assert json.loads(json.dumps(plan)) == raw == before
    for name in ('execution_uniform_overrides', 'observation_uniform_overrides', 'condition_uniform_overrides'):
        if name in plan['reset']:
            assert all(type(key) is int and key in (1, 2) for key in plan['reset'][name])
            assert all(type(key) is str for key in raw['reset'][name])
    assert plan['actions'] == ['visual_action_0004', 'condition_action_0004']
    assert plan['seed'] == (31000 if fixture == 'fixture_0000' else 31012)
    assert plan['config'].get('time_budget_s', 600) == (600 if fixture == 'fixture_0000' else 15.775)


def test_other_historical_fixture_cannot_be_executed_by_entry_runner(archive):
    with pytest.raises(ArchiveError, match='two approved'):
        _runner()._restore_plan(archive, 'fixture_0013')


def test_external_manifest_hash_is_required():
    with pytest.raises(ArchiveError, match='external frozen digest'):
        TrustedArchive(ROOT, expected_sha256='0' * 64)


def test_rewritten_manifest_cannot_update_its_own_trust_anchor(monkeypatch):
    manifest_path = (ROOT / MANIFEST_REL).resolve()
    original = Path.read_bytes
    def altered(path):
        data = original(path)
        return data + b' ' if path.resolve() == manifest_path else data
    monkeypatch.setattr(Path, 'read_bytes', altered)
    with pytest.raises(ArchiveError, match='external frozen digest'):
        TrustedArchive(ROOT)


@pytest.mark.parametrize('path', ['../outside.json', '/tmp/outside.json', 'not_in_manifest.json',
                                 'code/forensics/../outside.json', r'..\outside.json'])
def test_non_allowlisted_and_traversal_reads_are_rejected(archive, path):
    with pytest.raises(ArchiveError):
        archive.read_json(path)


def test_resolved_symlink_cannot_escape_archive_root(archive, tmp_path):
    isolated = copy.copy(archive)
    isolated.root = tmp_path.resolve()
    (tmp_path / 'escape').symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ArchiveError, match='symlink outside root'):
        isolated._path('escape/outside.json')


def test_allowed_file_byte_change_is_rejected_before_parsing(archive, monkeypatch):
    target = (ROOT / BASE_REL).resolve()
    original = Path.read_bytes
    def changed(path):
        data = original(path)
        return data + b' ' if path.resolve() == target else data
    monkeypatch.setattr(Path, 'read_bytes', changed)
    with pytest.raises(ArchiveError, match='frozen input bytes changed'):
        archive.read_json(BASE_REL)


def test_json_parser_uses_the_same_checked_bytes_once(archive, monkeypatch):
    target = (ROOT / BASE_REL).resolve()
    original = Path.read_bytes
    count = 0
    def only_once(path):
        nonlocal count
        if path.resolve() == target:
            count += 1
            if count > 1:
                raise AssertionError('a second read could parse different bytes from the checked data')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', only_once)
    assert archive.read_json(BASE_REL)['schema_version'] == 'h5.offline.v1'
    assert count == 1


def test_manual_source_list_hash_cannot_be_self_replaced(monkeypatch):
    runner = _runner()
    target = (ROOT / runner.DELIVERY_REL / '冻结材料来源.json').resolve()
    original = Path.read_bytes
    def changed(path):
        data = original(path)
        return data + b' ' if path.resolve() == target else data
    monkeypatch.setattr(Path, 'read_bytes', changed)
    with pytest.raises(ArchiveError, match='approved freeze'):
        runner.load_sources(ROOT)


def test_unknown_public_episode_is_not_loaded(archive):
    with pytest.raises(ArchiveError, match='unknown public episode'):
        archive.load_episode(OLD_DELIVERY + '/执行结果_最终/natural/not_a_frozen_episode/public')


def test_all_57_public_contracts_replay_without_private_reads_worlds_or_inference(archive, monkeypatch, tmp_path):
    runner = _runner()
    from forensics.evidence.h5_condition_provenance import ConditionLedger
    from forensics.inference import h5_condition, h5_condition_reference, h5_offline, h5_reference
    from forensics.sim.h5_condition_env import ConditionSequentialEnv
    from forensics.sim.h5_condition_world import ConditionWorld
    from forensics.sim.h5_reference_world import ReferenceWorld

    for module, name in ((h5_condition, 'infer'), (h5_condition_reference, 'infer_reference'),
                         (h5_offline, 'infer'), (h5_reference, 'infer_reference')):
        monkeypatch.setattr(module, name, _forbidden)
    monkeypatch.setattr(ConditionLedger, 'infer_snapshot', _forbidden)
    monkeypatch.setattr(ConditionSequentialEnv, '__init__', _forbidden)
    monkeypatch.setattr(ConditionSequentialEnv, 'reset', _forbidden)
    monkeypatch.setattr(ConditionSequentialEnv, 'step', _forbidden)
    monkeypatch.setattr(ConditionWorld, '__init__', _forbidden)
    monkeypatch.setattr(ReferenceWorld, '__init__', _forbidden)
    read_bytes = Path.read_bytes
    def public_only(path):
        if set(path.parts) & {'private', 'private_evaluation'}:
            raise AssertionError('historical replay must not open private data')
        return read_bytes(path)
    monkeypatch.setattr(Path, 'read_bytes', public_only)

    provenance = runner.load_sources(ROOT)
    entries = archive.public_episodes()
    assert len(entries) == 57
    assert sum(row['kind'] == 'natural' for row in entries) == 40
    budgets, scripts, models, statuses = set(), set(), set(), []
    hashes_before = {path: archive.digest(path) for path in archive.paths()
                     if '/public/' in path}
    for entry in entries:
        start = archive.read_json(entry['public_dir'] + '/start.json')
        contract = runner.contract_from_start(start)
        bundle = make_task_bundle(start['base_payload'], start['task']['condition_model'], contract,
                                  provenance=provenance, binding_mode='retrospective_review')
        assert validate_bundle(bundle)['valid']
        result = runner.replay_episode(bundle, archive=archive, public_dir=entry['public_dir'],
                                       output=tmp_path / entry['kind'] / entry['episode_id'])
        assert result['passed'], result
        assert result['new_acquisitions'] == result['new_inference_calls'] == 0
        statuses.append(result['current_posterior_available'])
        budgets.add(contract['time_budget_s'])
        scripts.add(tuple(contract['action_ids']))
        models.add(canonical_hash(start['task']['condition_model']))
    assert sum(not ready for ready in statuses) == 2
    assert budgets == {600.0, 15.775}
    assert len(models) == 4  # Centre, null, h=0, h=1 are distinct historical contracts.
    assert ('visual_action_0004', 'visual_action_0004') in scripts
    assert ('visual_action_0004', 'condition_action_0004') in scripts
    assert ('condition_action_0001',) in scripts
    assert ('condition_action_0004',) in scripts
    assert {path: archive.digest(path) for path in hashes_before} == hashes_before
    assert archive.manifest_sha256 == APPROVED_MANIFEST_SHA256
