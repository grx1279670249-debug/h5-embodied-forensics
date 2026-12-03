"""Recorded fault variants use an executed fixture, never another capture."""

import copy
import json
from pathlib import Path

import pytest

from forensics.inference.h5_condition import CENTRE_CONDITION_MODEL
from forensics.scripts.h5_condition_contract_checks import run_contract_checks
from forensics.sim.h5_condition_env import ConditionSequentialEnv


@pytest.fixture(scope='module')
def source_episode():
    path = Path(__file__).resolve().parents[1] / 'fixtures/h5_offline_v1/public/case_0001.json'
    base = json.loads(path.read_text())
    base['reports'] = []
    env = ConditionSequentialEnv(base)
    start = env.reset(23101, episode_id='contract_checks_fixture',
                      execution_uniform_overrides={slot: {'route': .999, 'acquisition': .999}
                                                   for slot in (1, 2)})
    records = [env.step({'action_id': action})
               for action in ('visual_action_0004', 'condition_action_0004')]
    end = env.finish()
    assert all(row['execution']['acquisition_success'] for row in records)
    assert end['provenance_snapshot']['current']
    return base, {'start': start, 'records': records, 'end': end,
                  'deliveries': env.deliveries(), 'private': env.private_snapshot()}


def test_all_recorded_contract_variants_pass_and_source_is_unchanged(source_episode):
    base, episode = source_episode
    before = copy.deepcopy(episode)
    result = run_contract_checks(base, CENTRE_CONDITION_MODEL, episode)
    assert result['passed'], [(r['name'], r['actual_status'], r['issue_codes'])
                              for r in result['checks'] if not r['passed']]
    assert result['case_count'] == 14
    assert result['source_unchanged']
    assert episode == before
    assert all(row['deliveries'] and row['changed_delivery_sha256'] for row in result['checks'])
    rows = {row['name']: row for row in result['checks']}
    for name in ('retransmission', 'q_report_alias', 'same_capture_reprocessing',
                 'earlier_alternate_does_not_replace_main'):
        assert rows[name]['posterior_unchanged']
        assert rows[name]['payload_unchanged']
        assert rows[name]['execution_cost_unchanged']
    assert rows['same_q_id_conflicting_result']['old_snapshot']['needs_review']
    assert not rows['same_q_id_conflicting_result']['old_snapshot']['current']
    assert 'mixed_capture_channels' in rows['visual_and_q_share_one_capture_root']['issue_codes']


def test_private_world_is_not_an_input_to_fault_checks(source_episode):
    base, source = source_episode
    episode = {key: value for key, value in source.items() if key != 'private'}
    class PrivateMustNotBeRead:
        def __deepcopy__(self, memo):
            raise AssertionError('private world must not be copied or read')
    episode['private'] = PrivateMustNotBeRead()
    result = run_contract_checks(base, CENTRE_CONDITION_MODEL, episode)
    assert result['passed']


def test_incomplete_source_is_rejected_instead_of_skipping_variants(source_episode):
    base, source = source_episode
    episode = copy.deepcopy(source)
    episode['deliveries'] = [d for d in episode['deliveries'] if
                             d['record'].get('property_id') != 'direct_morphology_eligibility']
    with pytest.raises(ValueError, match='successful VQ source'):
        run_contract_checks(base, CENTRE_CONDITION_MODEL, episode)


def test_replay_difference_against_actual_episode_is_a_failed_check(source_episode):
    base, source = source_episode
    episode = copy.deepcopy(source)
    episode['end']['provenance_snapshot']['posterior']['global']['any_event'] = -1
    result = run_contract_checks(base, CENTRE_CONDITION_MODEL, episode)
    assert not result['passed']
    first = result['checks'][0]
    assert first['name'] == 'original_public_replay'
    assert not first['matches_executed_final_posterior']
    assert not first['passed']
