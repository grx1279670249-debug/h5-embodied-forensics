"""Typed Q lineage, complete batches and immutable public history checks."""

import copy

import pytest

from forensics.evidence.h5_condition_provenance import (
    CONDITION_PROFILE, CONDITION_PROPERTY, PROPERTY, VISUAL_PROFILE, ConditionLedger,
)
from forensics.evidence.h5_provenance import ProvenanceLedger
from forensics.inference import h5_condition
from forensics.tests.test_h5_provenance import _base


SCOPE = 'P2_C1:grid.v1'


def _ledger():
    return ConditionLedger(_base())


def _send(ledger, *records):
    return [ledger.receive(f'm{len(ledger.audit()["deliveries"])+1}', copy.deepcopy(row))
            for row in records]


def _property(channel):
    return CONDITION_PROPERTY if channel == 'Q' else PROPERTY


def _request(pid, data='data1', channel='Q', patches=('p0',), profile=None):
    return {'kind': 'processing_request', 'id': pid, 'inputs': [data],
            'profile': copy.deepcopy(profile if profile is not None else
                                     CONDITION_PROFILE if channel == 'Q' else VISUAL_PROFILE),
            'requested_at': None,
            'targets': [{'scope_ref': SCOPE, 'patch_id': patch, 'property_id': _property(channel)}
                        for patch in patches]}


def _selection(pid, patch='p0', channel='Q'):
    return {'kind': 'selection', 'id': f'select:{pid}:{patch}', 'processing_id': pid,
            'scope_ref': SCOPE, 'patch_id': patch, 'property_id': _property(channel)}


def _result(pid, status='completed'):
    return {'kind': 'processing_result', 'id': 'completed:' + pid,
            'processing_id': pid, 'status': status, 'completed_at': None}


def _report(pid, patch='p0', channel='Q', outcome=None, **updates):
    report = {'kind': 'report', 'id': f'report:{pid}:{patch}', 'processing_id': pid,
              'scope_ref': SCOPE, 'patch_id': patch, 'property_id': _property(channel),
              'source_group': 'visual_0', 'repeat_group': 'visual_0:' + patch,
              'modality': 'visual_condition' if channel == 'Q' else 'visual',
              'quality': '0.80', 'assessment': 'assessed'}
    if channel == 'Q':
        report['condition_outcome'] = outcome or 'supports_condition'
    else:
        report.update(qualification=outcome != 'indeterminate', outcome=outcome or 'buckling_cue')
    report.update(updates)
    return report


def _capture(index=1, channel='Q', patches=('p0',), outcome=None):
    pid = f'proc{index}'
    return [
        {'kind': 'acquisition', 'id': f'capture{index}', 'producer_id': 'one-source',
         'basis': 'simulated', 'status': 'captured', 'execution_ref': f'exec{index}',
         'captured_at': None, 'pose': None},
        {'kind': 'data', 'id': f'data{index}', 'acquisition_id': f'capture{index}',
         'parents': [], 'digest': None},
        _request(pid, f'data{index}', channel, patches),
        *[_selection(pid, patch, channel) for patch in patches],
        _result(pid),
        *[_report(pid, patch, channel, outcome) for patch in patches],
        {'kind': 'execution', 'id': f'exec{index}', 'action_ref': channel + '-action', 'cost_s': '3.6'},
    ]


def _issues(ledger):
    return {row['code'] for row in ledger.project()['issues']}


@pytest.mark.parametrize('channel', ['V', 'Q'])
def test_final_execution_record_is_required_before_projection_becomes_ready(channel):
    ledger = _ledger()
    records = _capture(channel=channel)
    _send(ledger, *records[:-1])
    assert ledger.project()['status'] == 'pending'
    assert ledger.infer_snapshot()['posterior'] is None
    _send(ledger, records[-1])
    assert ledger.project()['status'] == 'ready'
    assert ledger.project()['counts']['known_execution_cost_s'] == '3.6'


def test_visual_only_projection_matches_frozen_ledger_without_reinterpreting_q():
    records = _capture(channel='V')
    old = ProvenanceLedger(_base(), profile=VISUAL_PROFILE)
    new = _ledger()
    _send(old, *records)
    _send(new, *records)
    assert new.project()['payload']['visual'] == old.project()['payload']
    assert new.project()['payload']['condition_reports'] == []
    assert new.infer_snapshot()['posterior']['global'] == old.infer_snapshot()['posterior']['global']


@pytest.mark.parametrize('outcome', ['supports_condition', 'opposes_condition', 'unresolved'])
def test_q_is_an_independent_typed_report_and_is_not_qualification(outcome):
    ledger = _ledger()
    _send(ledger, *_capture(outcome=outcome))
    payload = ledger.project()['payload']
    assert ledger.project()['status'] == 'ready'
    assert payload['visual']['reports'] == []
    assert payload['condition_reports'][0]['outcome'] == outcome
    assert 'qualification' not in payload['condition_reports'][0]
    assert ledger.infer_snapshot()['posterior']['status'] == 'ok'


def test_joint_v_then_q_replay_uses_one_shared_inference_and_preserves_public_history():
    ledger = _ledger()
    _send(ledger, *_capture(1, 'V', ('p0', 'p1')))
    before = ledger.infer_snapshot()
    _send(ledger, *_capture(2, 'Q', ('p0', 'p1'), 'opposes_condition'))
    after = ledger.infer_snapshot()
    assert before['current'] and after['current']
    assert after['projection']['counts']['projected_visual_reports'] == 2
    assert after['projection']['counts']['projected_condition_reports'] == 2
    assert after['posterior'] == h5_condition.infer(after['projection']['payload'])
    replay = _ledger()
    for delivery in ledger.audit()['deliveries']:
        receipt = replay.receive(delivery['message_id'], delivery['record'])
        assert receipt['status'] == delivery['status']
    assert replay.project() == ledger.project()
    assert replay.infer_snapshot()['posterior'] == after['posterior']


@pytest.mark.parametrize('missing', ['report', 'selection'])
def test_explicit_batch_cannot_publish_when_one_declared_target_is_missing(missing):
    ledger = _ledger()
    records = _capture(patches=('p0', 'p1'))
    _send(ledger, *[r for r in records if not (r['kind'] == missing and r.get('patch_id') == 'p1')])
    assert ledger.project()['status'] == 'pending'
    assert ledger.infer_snapshot()['posterior'] is None
    assert 'main_report_missing' in _issues(ledger) if missing == 'report' else 'declared_target_not_preselected' in _issues(ledger)


def test_whole_q_batch_must_arrive_before_current_joint_snapshot():
    ledger = _ledger()
    rows = _capture(patches=('p0', 'p1'))
    withheld = next(r for r in rows if r['kind'] == 'report' and r['patch_id'] == 'p1')
    _send(ledger, *[r for r in rows if r is not withheld])
    assert ledger.infer_snapshot()['posterior'] is None
    _send(ledger, withheld)
    assert ledger.infer_snapshot()['current']
    assert ledger.project()['counts']['projected_reports'] == 2


def test_retransmission_alias_and_derived_reprocessing_add_no_measurement_or_cost():
    ledger = _ledger()
    records = _capture()
    _send(ledger, *records)
    first = ledger.infer_snapshot()
    report = next(r for r in records if r['kind'] == 'report')
    _send(ledger, *records, dict(report, id='alias'))
    derived = {'kind': 'data', 'id': 'derived', 'acquisition_id': None, 'parents': ['data1'], 'digest': None}
    _send(ledger, derived, _request('redo', 'derived'), _result('redo'),
          _report('redo', outcome='opposes_condition'))
    after = ledger.infer_snapshot()
    assert after['cache_hit']
    assert after['posterior'] == first['posterior']
    assert after['projection']['counts']['projected_reports'] == 1
    assert after['projection']['counts']['known_execution_cost_s'] == '3.6'
    assert after['projection']['counts']['deliveries'] > first['projection']['counts']['deliveries']
    assert ledger.snapshots()[0]['projection']['counts']['deliveries'] == first['projection']['counts']['deliveries']


def test_new_capture_keeps_shared_source_and_repeat_group_but_has_distinct_evidence_unit():
    ledger = _ledger()
    _send(ledger, *_capture(1), *_capture(2))
    reports = ledger.project()['payload']['condition_reports']
    assert ledger.project()['status'] == 'ready'
    assert len(reports) == 2 and len({r['id'] for r in reports}) == 2
    assert {r['repeat_group'] for r in reports} == {'visual_0:p0'}
    assert {r['source_group'] for r in reports} == {'visual_0'}
    assert not ledger.project()['independence_established']


@pytest.mark.parametrize('field,changed', [('quality', '0.79'), ('modality', 'visual'),
                                           ('source_group', 'another-source')])
def test_q_model_scope_is_checked_without_reclassifying_as_v(field, changed):
    ledger = _ledger()
    rows = _capture()
    next(r for r in rows if r['kind'] == 'report')[field] = changed
    _send(ledger, *rows)
    assert ledger.project()['status'] == 'out_of_scope'
    assert ledger.infer_snapshot()['posterior'] is None


def test_unassessed_is_not_unresolved_measurement():
    ledger = _ledger()
    rows = _capture()
    next(r for r in rows if r['kind'] == 'report').update(assessment='not_assessed', condition_outcome=None)
    _send(ledger, *rows)
    assert ledger.project()['status'] == 'out_of_scope'
    assert ledger.project()['payload']['condition_reports'] == []


@pytest.mark.parametrize('extra', [{'qualification': True}, {'outcome': 'buckling_cue'}, {'condition_outcome': 'healthy'}])
def test_q_cannot_smuggle_visual_fields_or_unsupported_result(extra):
    ledger = _ledger()
    row = _report('p')
    row.update(extra)
    assert ledger.receive('invalid', row)['status'] == 'input_error'


def test_same_capture_cannot_supply_visual_and_q_even_at_different_positions():
    ledger = _ledger()
    _send(ledger, *_capture(channel='V'))
    _send(ledger, _request('q', 'data1', 'Q', ('p1',)), _selection('q', 'p1'),
          _result('q'), _report('q', 'p1'))
    assert ledger.project()['status'] == 'out_of_scope'
    assert 'mixed_capture_channels' in _issues(ledger)
    assert ledger.infer_snapshot()['posterior'] is None


def test_report_identity_is_shared_across_v_and_q_and_conflict_invalidates_old_snapshot():
    ledger = _ledger()
    visual = _capture(channel='V')
    _send(ledger, *visual)
    before = ledger.infer_snapshot()
    q = _capture(2)
    next(r for r in q if r['kind'] == 'report')['id'] = next(r for r in visual if r['kind'] == 'report')['id']
    _send(ledger, *q)
    assert ledger.project()['status'] == 'conflict'
    previous = next(r for r in ledger.snapshots() if r['snapshot_id'] == before['snapshot_id'])
    assert not previous['current'] and previous['needs_review']
    assert previous['posterior'] == before['posterior']
    assert ledger.audit()['conflicts'][0]['first']['property_id'] == PROPERTY
    assert ledger.audit()['conflicts'][0]['second']['property_id'] == CONDITION_PROPERTY


@pytest.mark.parametrize('kind', ['report', 'execution', 'data', 'acquisition'])
def test_immutable_conflict_preserves_old_snapshot_and_marks_affected_history(kind):
    ledger = _ledger()
    rows = _capture()
    _send(ledger, *rows)
    first = ledger.infer_snapshot()
    changed = copy.deepcopy(next(r for r in rows if r['kind'] == kind))
    if kind == 'report':
        changed['condition_outcome'] = 'opposes_condition'
    elif kind == 'execution':
        changed['cost_s'] = '4'
    elif kind == 'data':
        changed['digest'] = {'algorithm': 'sha256', 'value': 'a' * 64, 'scope': 'different'}
    else:
        changed['producer_id'] = 'changed-source'
    _send(ledger, changed)
    assert ledger.project()['status'] == 'conflict'
    saved = next(r for r in ledger.snapshots() if r['snapshot_id'] == first['snapshot_id'])
    assert saved['needs_review'] and not saved['current']
    assert saved['posterior'] == first['posterior']


def test_changed_alias_and_message_conflict_are_not_dropped():
    for change_message in (False, True):
        ledger = _ledger()
        records = _capture()
        _send(ledger, *records)
        first = ledger.infer_snapshot()
        report = dict(next(r for r in records if r['kind'] == 'report'), id='alias')
        if change_message:
            message = next(d['message_id'] for d in ledger.audit()['deliveries'] if d['record']['kind'] == 'report')
            ledger.receive(message, report)
        else:
            report['condition_outcome'] = 'opposes_condition'
            _send(ledger, report)
        assert ledger.project()['status'] == 'conflict'
        assert ledger.snapshots()[0]['needs_review']
        assert ledger.snapshots()[0]['posterior'] == first['posterior']


@pytest.mark.parametrize('main_status', ['pending', 'failed'])
def test_successful_alternate_cannot_replace_missing_or_failed_main(main_status):
    ledger = _ledger()
    records = _capture()
    _send(ledger, *records[:3], _request('alternate'), records[3], records[-1])
    if main_status == 'failed':
        _send(ledger, _result('proc1', 'failed'))
    _send(ledger, _result('alternate'), _report('alternate'))
    assert ledger.project()['status'] == 'pending'
    assert ledger.project()['payload']['condition_reports'] == []
    assert ledger.infer_snapshot()['posterior'] is None


def test_late_selection_and_later_main_request_are_conflicts():
    for later_main in (False, True):
        ledger = _ledger()
        records = _capture()
        _send(ledger, *records[:3], records[-1], _request('alternate'))
        if later_main:
            _send(ledger, _selection('alternate'), _result('alternate'), _report('alternate'))
        else:
            _send(ledger, _result('alternate'), _report('alternate'), _selection('proc1'),
                  _result('proc1'), _report('proc1'))
        assert ledger.project()['status'] == 'conflict'


def test_wrong_profile_and_target_are_rejected():
    for wrong_profile in (False, True):
        ledger = _ledger()
        records = _capture()
        if wrong_profile:
            records[2]['profile']['version'] = 'unapproved'
        else:
            next(r for r in records if r['kind'] == 'report')['patch_id'] = 'p1'
        _send(ledger, *records)
        assert ledger.project()['status'] == ('out_of_scope' if wrong_profile else 'conflict')


def test_unknown_parent_can_arrive_later_but_offline_origin_is_not_a_capture():
    ledger = _ledger()
    records = _capture()
    _send(ledger, *records[2:])
    assert ledger.project()['status'] == 'pending'
    _send(ledger, *records[:2])
    assert ledger.project()['status'] == 'ready'
    for basis in ('offline_assumed', 'unknown'):
        ledger = _ledger()
        records = _capture()
        records[0]['basis'] = basis
        _send(ledger, *records)
        assert ledger.project()['status'] == 'pending'


def test_multiple_roots_and_cycles_are_not_new_independent_q_measurements():
    for cycle in (False, True):
        ledger = _ledger()
        _send(ledger, *_capture(1)[:2], _capture(1)[-1], *_capture(2)[:2], _capture(2)[-1])
        parents = ['derived'] if cycle else ['data1', 'data2']
        _send(ledger, {'kind': 'data', 'id': 'derived', 'acquisition_id': None,
                       'parents': parents, 'digest': None}, _request('combined', 'derived'),
              _selection('combined'), _result('combined'), _report('combined'))
        assert ledger.project()['status'] == ('conflict' if cycle else 'out_of_scope')


def test_acquisition_failure_keeps_prior_and_cost_without_condition_report():
    ledger = _ledger()
    initial = ledger.infer_snapshot()
    acquisition, execution = _capture()[0], _capture()[-1]
    acquisition['status'] = 'failed'
    _send(ledger, acquisition, execution)
    after = ledger.infer_snapshot()
    assert after['current'] and after['cache_hit']
    assert after['posterior'] == initial['posterior']
    assert after['projection']['counts']['acquisition_failures'] == 1
    assert after['projection']['counts']['projected_reports'] == 0


def test_decimal_identity_normalization_preserves_full_precision():
    ledger = _ledger()
    records = _capture()
    report = next(r for r in records if r['kind'] == 'report')
    report['quality'] = '0.8000000000000000000000000000000000000001'
    _send(ledger, *records)
    assert ledger.receive('same-value', dict(report, quality=report['quality'] + '00'))['status'] == 'duplicate'
    assert ledger.receive('changed-value', dict(report, quality='0.8000000000000000000000000000000000000002'))['status'] == 'conflict'


def test_public_accessors_and_constructor_arguments_cannot_mutate_ledger():
    base = _base()
    model = copy.deepcopy(h5_condition.CENTRE_CONDITION_MODEL)
    profile = copy.deepcopy(CONDITION_PROFILE)
    ledger = ConditionLedger(base, condition_model=model, condition_profile=profile)
    base['model']['exposure_probability'] = '0'
    model['mimic_trigger'] = '0'
    profile['id'] = 'changed'
    _send(ledger, *_capture())
    before = ledger.project()
    changed = ledger.project()
    changed['payload']['condition_reports'].clear()
    ledger.audit()['deliveries'].clear()
    assert ledger.project() == before
    assert before['payload']['condition_model']['mimic_trigger'] == '0.50'


def test_cached_numerical_failure_stays_invalid(monkeypatch):
    ledger = _ledger()
    _send(ledger, *_capture())
    monkeypatch.setattr(h5_condition, 'infer', lambda payload: {
        'status': 'numerical_failure', 'log_evidence': None, 'global': None, 'patches': None,
        'diagnostics': {'message': 'controlled failure'},
    })
    first = ledger.infer_snapshot()
    again = ledger.infer_snapshot()
    assert first['status'] == again['status'] == 'numerical_failure'
    assert not first['current'] and not again['current']
    assert again['cache_hit'] and not again['valid_at_creation']


def test_union_scope_is_checked_across_visual_and_condition_reports():
    base = _base()
    base['scope']['patches'].append({'id': 'p2', 'area_m2': '0.5'})
    base['prior']['structural_probabilities']['p2'] = '0.1'
    ledger = ConditionLedger(base)
    _send(ledger, *_capture(1, 'V', ('p0', 'p1')), *_capture(2, 'Q', ('p2',)))
    assert ledger.project()['status'] == 'out_of_scope'
    assert 'joint_model_scope' in _issues(ledger)
    assert ledger.infer_snapshot()['posterior'] is None
