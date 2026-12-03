"""Actual provenance invariants for the new low-quality report contract."""
import copy

import pytest

from forensics.evidence.h5_model_a_provenance import ModelALedger, make_profile
from forensics.scripts.h5_model_a_design import base_payload


def records(payload, *, two=True):
    pids = [p['id'] for p in payload['scope']['patches']][:2 if two else 1]
    targets = [dict(scope_ref='P2_C1:grid.v1', patch_id=p,
                    property_id='buckling_presence') for p in pids]
    rows = [dict(kind='execution', id='exec', action_ref='declared', cost_s='3.2'),
            dict(kind='acquisition', id='capture', producer_id='camera', basis='simulated',
                 status='captured', execution_ref='exec', captured_at=None, pose=None),
            dict(kind='data', id='data', acquisition_id='capture', parents=[], digest=None),
            dict(kind='processing_request', id='process', inputs=['data'],
                 profile=make_profile(payload), requested_at=None, targets=targets)]
    rows += [dict(kind='selection', id=f'select{i}', processing_id='process', **t)
             for i, t in enumerate(targets)]
    rows += [dict(kind='processing_result', id='complete', processing_id='process',
                  status='completed', completed_at=None)]
    rows += [dict(kind='report', id=f'report{i}', processing_id='process', **t,
                  source_group='visual_0', repeat_group='visual_0:'+t['patch_id'],
                  modality='visual', quality='0.55', assessment='assessed',
                  qualification=True, outcome='buckling_cue') for i, t in enumerate(targets)]
    return rows


def send(ledger, rows):
    for i, row in enumerate(rows):
        ledger.receive('message'+str(len(ledger.audit()['deliveries'])), row)


def test_low_quality_batch_is_pending_until_all_reports_arrive():
    payload = base_payload('0.60')
    ledger = ModelALedger(payload)
    tape = records(payload)
    send(ledger, tape[:-1])
    assert ledger.project()['status'] == 'pending'
    assert ledger.infer_snapshot()['posterior'] is None
    send(ledger, tape[-1:])
    projection = ledger.project()
    assert projection['status'] == 'ready'
    assert len(projection['payload']['reports']) == 2
    assert projection['payload']['observation_model'] == payload['observation_model']


def test_unselected_frozen_target_is_not_silently_dropped():
    payload = base_payload()
    ledger = ModelALedger(payload)
    tape = [r for r in records(payload) if r['id'] not in {'select1', 'report1'}]
    send(ledger, tape)
    projection = ledger.project()
    assert projection['status'] == 'pending'
    assert any(i['code'] == 'requested_target_not_selected' for i in projection['issues'])


def test_retransmission_and_alias_do_not_add_evidence_or_cost():
    payload = base_payload('0.20')
    ledger = ModelALedger(payload)
    tape = records(payload)
    send(ledger, tape)
    before = ledger.project()
    send(ledger, tape)
    alias = copy.deepcopy(tape[-1]); alias['id'] = 'alias'
    send(ledger, [alias])
    after = ledger.project()
    assert after['status'] == 'ready'
    assert before['payload'] == after['payload']
    assert after['counts']['known_execution_cost_s'] == '3.2'
    assert after['counts']['captured_acquisitions'] == 1


def test_profile_cannot_rebind_noise_or_light_after_a_report():
    original = base_payload('1')
    changed = base_payload('0.20')
    with pytest.raises(ValueError, match='bind'):
        ModelALedger(changed, profile=make_profile(original))
    ledger = ModelALedger(changed)
    send(ledger, records(original))
    assert ledger.project()['status'] == 'out_of_scope'


def test_same_identity_conflict_blocks_current_projection():
    payload = base_payload()
    ledger = ModelALedger(payload)
    tape = records(payload)
    send(ledger, tape)
    changed = copy.deepcopy(tape[-1]); changed['outcome'] = 'local_no_detection'
    send(ledger, [changed])
    assert ledger.project()['status'] == 'conflict'
    assert ledger.infer_snapshot()['current'] is False


def test_nonprimary_same_data_reprocessing_does_not_require_new_selections():
    payload=base_payload()
    ledger=ModelALedger(payload)
    tape=records(payload)
    send(ledger,tape)
    before=ledger.project()
    request=copy.deepcopy(next(r for r in tape if r['kind']=='processing_request'))
    request['id']='second-processing'
    completed=dict(kind='processing_result',id='second-complete',processing_id='second-processing',
                   status='completed',completed_at=None)
    reports=[]
    for row in tape:
        if row['kind']=='report':
            again=copy.deepcopy(row)
            again.update(id='second-'+row['id'],processing_id='second-processing')
            reports.append(again)
    send(ledger,[request,completed,*reports])
    after=ledger.project()
    assert after['status']=='ready'
    assert after['payload']==before['payload']
    assert after['counts']['captured_acquisitions']==1


def test_later_processing_cannot_add_new_targets_after_primary_batch():
    payload=base_payload()
    ledger=ModelALedger(payload)
    tape=records(payload,two=False)
    send(ledger,tape)
    request=copy.deepcopy(next(r for r in tape if r['kind']=='processing_request'))
    request['id']='expanded-processing'
    request['targets'].append(dict(scope_ref='P2_C1:grid.v1',
        patch_id=payload['scope']['patches'][1]['id'],property_id='buckling_presence'))
    send(ledger,[request])
    assert ledger.project()['status']=='conflict'
