"""Behavioral checks for provenance projection, separate from the H5 model.

All acquisitions here are explicitly synthetic. Tests exercise the public
ledger API and never modify the frozen 15-case inputs or old probability code.
"""

import copy
import itertools
import json

import pytest

from forensics.evidence.h5_provenance import ProvenanceLedger
from forensics.inference import h5_offline


SCOPE = 'P2_C1:grid.v1'
_delivery_ids = itertools.count(1)


def test_completed_candidate_cannot_be_registered_after_its_result():
    ledger = _ledger()
    _send(ledger, *_capture_records())
    first = ledger.infer_snapshot()
    assert first['current']
    _send(ledger, _completed('late-candidate'))
    assert ledger.project()['status'] == 'pending'
    _send(ledger, _request('late-candidate', ['data1'], _profile('v2')))
    projection = ledger.project()
    assert projection['status'] == 'conflict'
    assert any(issue['code'] == 'result_before_request' for issue in projection['issues'])
    assert not ledger.snapshots()[0]['current']


def test_cached_posterior_returns_current_audit_view_without_rewriting_snapshot():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records)
    first = ledger.infer_snapshot()
    created_delivery_count = first['projection']['counts']['deliveries']
    _send(ledger, records[-1])
    current = ledger.infer_snapshot()
    assert current['cache_hit']
    assert current['snapshot_id'] == first['snapshot_id']
    assert current['posterior'] == first['posterior']
    assert current['projection']['counts']['deliveries'] == created_delivery_count + 1
    assert ledger.snapshots()[0]['projection']['counts']['deliveries'] == created_delivery_count


def _profile(version='v1'):
    return {'id': 'synthetic-front-end', 'processor_id': 'test-processor',
            'version': version, 'config_ref': 'synthetic-config-v1',
            'quality_basis': 'declared_reference_quality'}


def _base():
    return {
        'schema_version': 'h5.offline.v1',
        'scope': {'component_id': 'P2_C1', 'patches': [
            {'id': 'p0', 'area_m2': '0.25'}, {'id': 'p1', 'area_m2': '0.75'}]},
        'prior': {'structural_probabilities': {'p0': '0.2', 'p1': '0.375'},
                  'mixture_weight': '0.5', 'gamma_shape': '1', 'gamma_rate': '1'},
        'model': {
            'exposure_probability': '0.55', 'column_mimic_probability': '0.10',
            'source_degraded_probability': '0.10', 'false_admission': '0.05',
            'false_rejection': '0.10', 'joint_mimic_trigger': '0.50',
            'eligible_mimic_trigger': '0.80', 'background': ['0.10', '0.80', '0.10'],
            'visual_table': {
                'normal': {'absent': ['0.02', '0.05', '0.93'], 'present': ['0.90', '0.05', '0.05']},
                'degraded': {'absent': ['0.10', '0.15', '0.75'], 'present': ['0.60', '0.15', '0.25']},
            },
        },
        'reports': [],
    }


def _ledger():
    return ProvenanceLedger(_base(), scope_ref=SCOPE, profile=_profile())


def _send(ledger, *records):
    for record in records:
        ledger.receive(f'delivery-{next(_delivery_ids)}', copy.deepcopy(record))


def _request(pid, inputs, profile=None):
    return {'kind': 'processing_request', 'id': pid, 'inputs': inputs,
            'profile': _profile() if profile is None else profile, 'requested_at': None}


def _selection(pid, patch='p0'):
    return {'kind': 'selection', 'id': f'select:{pid}:{patch}', 'processing_id': pid,
            'scope_ref': SCOPE, 'patch_id': patch, 'property_id': 'buckling_presence'}


def _completed(pid, status='completed'):
    return {'kind': 'processing_result', 'id': f'completion:{pid}',
            'processing_id': pid, 'status': status, 'completed_at': None}


def _report(pid='proc1', patch='p0', outcome='buckling_cue', *, rid=None, quality='0.80'):
    return {'kind': 'report', 'id': rid or f'report:{pid}:{patch}', 'processing_id': pid,
            'scope_ref': SCOPE, 'patch_id': patch, 'property_id': 'buckling_presence',
            'source_group': 'visual_0', 'repeat_group': 'visual_0:' + patch,
            'modality': 'visual', 'quality': quality, 'assessment': 'assessed',
            'qualification': outcome != 'indeterminate', 'outcome': outcome}


def _capture_records(index=1, patches=('p0',), *, outcome='buckling_cue', digest=None, pose=None):
    """One synthetic capture with selections registered before any reports."""
    acquisition, data, processing = f'capture{index}', f'data{index}', f'proc{index}'
    return [
        {'kind': 'execution', 'id': f'execution{index}', 'action_ref': f'synthetic-action-{index}', 'cost_s': '1'},
        {'kind': 'acquisition', 'id': acquisition, 'producer_id': 'synthetic-camera',
         'basis': 'simulated', 'status': 'captured', 'execution_ref': f'execution{index}',
         'captured_at': None, 'pose': pose},
        {'kind': 'data', 'id': data, 'acquisition_id': acquisition, 'parents': [], 'digest': digest},
        _request(processing, [data]),
        *[_selection(processing, patch) for patch in patches],
        _completed(processing),
        *[_report(processing, patch, outcome) for patch in patches],
    ]


def _assert_single_report(ledger, outcome='buckling_cue'):
    projection = ledger.project()
    assert projection['status'] == 'ready', projection
    assert len(projection['payload']['reports']) == 1
    assert projection['payload']['reports'][0]['outcome'] == outcome
    return projection


def test_retransmission_changes_deliveries_but_not_projection_or_actual_posterior():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records)
    before = ledger.infer_snapshot()
    assert before['posterior']['status'] == 'ok', before
    public_before = copy.deepcopy(before['projection']['payload'])
    _send(ledger, *records, records[-1])
    after = ledger.infer_snapshot()
    assert after['posterior']['status'] == 'ok', after
    assert after['projection']['payload'] == public_before
    assert after['posterior'] == before['posterior']
    assert len(after['projection']['payload']['reports']) == 1
    assert len(ledger.audit()['deliveries']) > len(records)
    assert ledger.project()['counts']['known_execution_cost_s'] == '1'


def test_new_capture_with_same_pose_and_hash_keeps_shared_groups_and_adds_one_report():
    ledger = _ledger()
    digest = {'algorithm': 'sha256', 'value': 'a' * 64, 'scope': 'synthetic_pixel_bytes'}
    pose = {'frame_id': 'camera_optical', 'position': [0, 0, 0], 'forward': [0, 0, 1]}
    _send(ledger, *_capture_records(1, digest=digest, pose=pose))
    first = ledger.infer_snapshot()
    _send(ledger, *_capture_records(2, digest=digest, pose=pose))
    second = ledger.infer_snapshot()
    assert first['posterior']['status'] == second['posterior']['status'] == 'ok'
    reports = second['projection']['payload']['reports']
    assert len(reports) == 2
    assert len({r['id'] for r in reports}) == 2
    assert {r['source_group'] for r in reports} == {'visual_0'}
    assert {r['repeat_group'] for r in reports} == {'visual_0:p0'}
    assert second['posterior']['patches']['p0']['event'] > first['posterior']['patches']['p0']['event']


def test_multiple_patches_in_one_image_remain_distinct_target_propositions():
    ledger = _ledger()
    _send(ledger, *_capture_records(patches=('p0', 'p1')))
    projection = ledger.project()
    assert projection['status'] == 'ready', projection
    assert len(projection['payload']['reports']) == 2
    assert {r['patch_id'] for r in projection['payload']['reports']} == {'p0', 'p1'}
    assert {r['source_group'] for r in projection['payload']['reports']} == {'visual_0'}


def test_explicit_target_a_does_not_preempt_or_delay_target_b_on_the_same_capture():
    ledger = _ledger()
    _send(ledger, *_capture_records()[:3])
    for patch in ('p0', 'p1'):
        pid = 'targeted-' + patch
        request = _request(pid, ['data1'])
        request['targets'] = [{'scope_ref': SCOPE, 'patch_id': patch, 'property_id': 'buckling_presence'}]
        _send(ledger, request, _selection(pid, patch), _completed(pid), _report(pid, patch))
    projection = ledger.project()
    assert projection['status'] == 'ready', projection
    assert len(projection['payload']['reports']) == 2
    assert {r['patch_id'] for r in projection['payload']['reports']} == {'p0', 'p1'}


def test_same_report_content_with_new_report_id_is_an_alias_not_new_evidence():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records)
    original = _assert_single_report(ledger)['payload']
    alias = dict(records[-1], id='renamed-report')
    _send(ledger, alias)
    assert _assert_single_report(ledger)['payload'] == original
    assert 'renamed-report' in json.dumps(ledger.audit())


@pytest.mark.parametrize('different_version', [False, True])
def test_same_capture_reprocessing_and_derived_bytes_do_not_add_an_observation(different_version):
    ledger = _ledger()
    _send(ledger, *_capture_records())
    before = _assert_single_report(ledger)['payload']
    derived = {'kind': 'data', 'id': 'cropped-and-reencoded', 'acquisition_id': None,
               'parents': ['data1'], 'digest': {'algorithm': 'sha256', 'value': 'b' * 64, 'scope': 'derived_bytes'}}
    _send(ledger, derived,
          _request('reprocess', ['cropped-and-reencoded'], _profile('v2' if different_version else 'v1')),
          _completed('reprocess'), _report('reprocess', outcome='local_no_detection'))
    assert _assert_single_report(ledger)['payload'] == before
    assert 'cropped-and-reencoded' in json.dumps(ledger.audit())


def test_faster_alternate_positive_does_not_replace_preregistered_main_rejection():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records[:4], _request('alternate', ['data1']), _selection('proc1'))
    _send(ledger, _completed('alternate'), _report('alternate'))
    pending = ledger.project()
    assert pending['status'] == 'pending', pending
    assert pending['payload']['reports'] == []
    assert ledger.infer_snapshot()['posterior'] is None
    _send(ledger, _completed('proc1'), _report('proc1', outcome='indeterminate'))
    projection = _assert_single_report(ledger, 'indeterminate')
    assert projection['payload']['reports'][0]['qualification'] is False


def test_failed_main_is_not_automatically_replaced_by_successful_alternate():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records[:4], _request('alternate', ['data1']), _selection('proc1'),
          _completed('proc1', 'failed'), _completed('alternate'), _report('alternate'))
    projection = ledger.project()
    assert projection['status'] == 'pending', projection
    assert projection['payload']['reports'] == []
    assert ledger.infer_snapshot()['posterior'] is None


def test_main_low_quality_is_out_of_scope_not_a_reason_to_pick_alternate():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records[:4], _request('alternate', ['data1']), _selection('proc1'),
          _completed('alternate'), _report('alternate'), _completed('proc1'),
          _report('proc1', quality='0.55'))
    projection = ledger.project()
    assert projection['status'] == 'out_of_scope', projection
    assert projection['payload']['reports'] == []
    assert ledger.infer_snapshot()['posterior'] is None


def test_selection_cannot_be_registered_after_a_candidate_report_has_arrived():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records[:4], _request('alternate', ['data1']),
          _completed('alternate'), _report('alternate'), _selection('proc1'),
          _completed('proc1'), _report('proc1'))
    projection = ledger.project()
    assert projection['status'] == 'conflict', projection
    assert ledger.infer_snapshot()['posterior'] is None


def test_request_order_not_completion_order_determines_eligible_main_run():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records[:4], _request('later-request', ['data1']), _selection('later-request'),
          _completed('later-request'), _report('later-request'))
    projection = ledger.project()
    assert projection['status'] == 'conflict', projection
    assert ledger.infer_snapshot()['posterior'] is None


def test_missing_parent_is_pending_and_late_provenance_can_resolve_without_new_report():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records[3:])
    unresolved = ledger.project()
    assert unresolved['status'] == 'pending', unresolved
    assert unresolved['payload']['reports'] == []
    assert ledger.infer_snapshot()['posterior'] is None
    _send(ledger, *records[:3])
    _assert_single_report(ledger)


def test_optional_hash_and_pose_are_not_required_to_establish_complete_lineage():
    ledger = _ledger()
    _send(ledger, *_capture_records(digest=None, pose=None))
    _assert_single_report(ledger)


def test_unknown_acquisition_basis_is_not_guessed_to_be_new_measurement():
    ledger = _ledger()
    records = _capture_records()
    records[1]['basis'] = 'unknown'
    _send(ledger, *records)
    projection = ledger.project()
    assert projection['status'] == 'pending', projection
    assert projection['payload']['reports'] == []


@pytest.mark.parametrize('kind', ['report', 'data', 'acquisition'])
def test_identity_conflict_preserves_both_versions_and_marks_used_snapshot_for_review(kind):
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records)
    before = ledger.infer_snapshot()
    assert before['posterior']['status'] == 'ok', before
    saved_posterior = copy.deepcopy(before['posterior'])
    changed = copy.deepcopy(next(r for r in records if r['kind'] == kind))
    if kind == 'report':
        changed['outcome'] = 'local_no_detection'
    elif kind == 'data':
        changed['digest'] = {'algorithm': 'sha256', 'value': 'f' * 64, 'scope': 'different_content'}
    else:
        changed['producer_id'] = 'conflicting-camera'
    _send(ledger, changed)
    projection = ledger.project()
    assert projection['status'] == 'conflict', projection
    assert ledger.infer_snapshot()['posterior'] is None
    previous = next(s for s in ledger.snapshots() if s['snapshot_id'] == before['snapshot_id'])
    assert previous['current'] is False
    assert previous['needs_review'] is True
    assert previous['posterior'] == saved_posterior
    audit = ledger.audit()
    assert audit['conflicts']
    assert changed['id'] in json.dumps(audit)


def test_contradictory_alias_is_a_conflict_even_when_report_ids_are_unique():
    ledger = _ledger()
    _send(ledger, *_capture_records())
    before = ledger.infer_snapshot()
    _send(ledger, _report(rid='different-id-different-outcome', outcome='local_no_detection'))
    projection = ledger.project()
    assert projection['status'] == 'conflict', projection
    old = next(s for s in ledger.snapshots() if s['snapshot_id'] == before['snapshot_id'])
    assert old['current'] is False
    assert old['needs_review'] is True


def test_not_assessed_is_out_of_scope_not_a_false_rejection_reading():
    ledger = _ledger()
    records = _capture_records()
    records[-1].update(assessment='not_assessed', qualification=None, outcome='indeterminate')
    _send(ledger, *records)
    projection = ledger.project()
    assert projection['status'] == 'out_of_scope', projection
    assert projection['payload']['reports'] == []


def test_multiple_capture_inputs_are_preserved_but_not_silently_projected_as_independent_reports():
    ledger = _ledger()
    _send(ledger, *_capture_records(1)[:3], *_capture_records(2)[:3],
          _request('fusion', ['data1', 'data2']), _selection('fusion'),
          _completed('fusion'), _report('fusion'))
    projection = ledger.project()
    assert projection['status'] == 'out_of_scope', projection
    assert projection['payload']['reports'] == []
    audit_text = json.dumps(ledger.audit())
    assert 'data1' in audit_text and 'data2' in audit_text


def test_public_projection_excludes_provenance_internals_and_accessor_mutations_do_not_edit_ledger():
    ledger = _ledger()
    _send(ledger, *_capture_records())
    projection = _assert_single_report(ledger)
    report = projection['payload']['reports'][0]
    assert set(report) == {'id', 'patch_id', 'source_group', 'repeat_group', 'modality',
                           'quality', 'qualification', 'outcome'}
    assert set(projection['payload']) == {'schema_version', 'scope', 'prior', 'model', 'reports'}
    projection['payload']['reports'].clear()
    _assert_single_report(ledger)


def test_cached_numerical_failure_is_not_upgraded_to_a_current_valid_snapshot(monkeypatch):
    ledger = _ledger()
    _send(ledger, *_capture_records())
    monkeypatch.setattr(h5_offline, 'infer', lambda payload: {
        'status': 'numerical_failure', 'log_evidence': None, 'global': None, 'patches': None,
        'diagnostics': {'message': 'controlled numerical failure probe'},
    })
    first = ledger.infer_snapshot()
    assert first['status'] == 'numerical_failure'
    assert first['current'] is False
    assert first['valid_at_creation'] is False
    again = ledger.infer_snapshot()
    assert again['status'] == 'numerical_failure'
    assert again['current'] is False
    assert again['valid_at_creation'] is False


def test_reused_message_id_marks_the_original_used_record_snapshot_for_review():
    ledger = _ledger()
    records = _capture_records()
    _send(ledger, *records[:-1])
    ledger.receive('same-message-id', records[-1])
    before = ledger.infer_snapshot()
    assert before['posterior']['status'] == 'ok', before
    renamed = dict(records[-1], id='different-report-identity')
    received = ledger.receive('same-message-id', renamed)
    assert received['status'] == 'conflict', received
    assert ledger.project()['status'] == 'conflict'
    previous = next(s for s in ledger.snapshots() if s['snapshot_id'] == before['snapshot_id'])
    assert previous['current'] is False
    assert previous['needs_review'] is True
    assert previous['posterior'] == before['posterior']


def test_decimal_identity_normalization_does_not_round_distinct_high_precision_values():
    ledger = _ledger()
    records = _capture_records()
    quality = '0.8000000000000000000000000000000000000001'
    records[-1]['quality'] = quality
    _send(ledger, *records)
    before = ledger.infer_snapshot()
    assert before['posterior']['status'] == 'ok', before
    equivalent = dict(records[-1], quality=quality + '000')
    same = ledger.receive('equal-decimal-text-value', equivalent)
    assert same['status'] == 'duplicate', same
    assert ledger.project()['status'] == 'ready'
    different = dict(records[-1], quality='0.8000000000000000000000000000000000000002')
    changed = ledger.receive('distinct-decimal-text-value', different)
    assert changed['status'] == 'conflict', changed
    assert ledger.project()['status'] == 'conflict'
    previous = next(s for s in ledger.snapshots() if s['snapshot_id'] == before['snapshot_id'])
    assert previous['needs_review'] is True

