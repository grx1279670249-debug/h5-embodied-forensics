"""Recorded lineage variants of an already executed VQ episode.

This helper executes no action and creates no new acquisition. Each variant
replays explicitly altered public delivery records into an isolated ledger.
It never uses the source episode's private world, seed, or sampler paths.
"""
from __future__ import annotations

import copy
import hashlib
import json

from forensics.evidence.h5_condition_provenance import (
    CONDITION_PROPERTY, PROPERTY, ConditionLedger,
)


def _digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _different(outcome):
    return 'opposes_condition' if outcome == 'supports_condition' else 'supports_condition'


def run_contract_checks(base_visual, condition_model, episode):
    """Return finite T07 outcomes; do not write files or mutate source inputs.

    ``episode`` must be a complete successful two-action VQ fixture. The
    runner saves this return value separately from actual execution results.
    Wrong source episodes raise ValueError instead of silently skipping tests.
    """
    original = copy.deepcopy(episode['deliveries'])
    if not original or any(not isinstance(d, dict) or 'record' not in d or 'message_id' not in d for d in original):
        raise ValueError('complete recorded delivery list required')
    original_hash = _digest(original)
    records = [d['record'] for d in original]
    q_reports = [r for r in records if r['kind'] == 'report' and r.get('property_id') == CONDITION_PROPERTY]
    v_reports = [r for r in records if r['kind'] == 'report' and r.get('property_id') == PROPERTY]
    q_pids = {r['processing_id'] for r in q_reports}
    if len(q_reports) != 2 or len(v_reports) != 2 or len(q_pids) != 1:
        raise ValueError('a successful VQ source with two reports per action is required')
    q_pid = next(iter(q_pids))
    q_request = next(r for r in records if r['kind'] == 'processing_request' and r['id'] == q_pid)
    q_result = next(r for r in records if r['kind'] == 'processing_result' and r['processing_id'] == q_pid)
    q_selections = [r for r in records if r['kind'] == 'selection' and r['processing_id'] == q_pid]
    if len(q_selections) != 2 or q_result['status'] != 'completed' or len(q_request['inputs']) != 1:
        raise ValueError('source Q must have one captured input and two preregistered targets')
    q_data = next(r for r in records if r['kind'] == 'data' and r['id'] == q_request['inputs'][0])
    if q_data['parents'] or q_data['acquisition_id'] is None:
        raise ValueError('source fixture must use its captured Q root directly')
    v_pid = v_reports[0]['processing_id']
    v_request = next(r for r in records if r['kind'] == 'processing_request' and r['id'] == v_pid)
    v_data = next(r for r in records if r['kind'] == 'data' and r['id'] == v_request['inputs'][0])
    scope_ref = q_reports[0]['scope_ref']

    def ledger():
        return ConditionLedger(copy.deepcopy(base_visual), condition_model=copy.deepcopy(condition_model),
                               scope_ref=scope_ref)

    def extra(record, suffix):
        return {'message_id': 'contract-variant:' + suffix, 'record': copy.deepcopy(record)}

    baseline = ledger()
    for delivery in original:
        baseline.receive(delivery['message_id'], delivery['record'])
    baseline_snapshot = baseline.infer_snapshot()
    if baseline_snapshot['status'] != 'ready' or not baseline_snapshot['current']:
        raise ValueError('source delivery history must be fully usable before fault variants')
    baseline_payload = baseline_snapshot['projection']['payload']
    baseline_posterior = baseline_snapshot['posterior']
    source_posterior = episode['end']['provenance_snapshot']['posterior']
    checks = []

    def check(name, deliveries, expected, *, unchanged=False, before_append=None,
              expect_old_review=False, main_must_remain=False):
        current = ledger()
        before = None
        receipts = []
        for index, delivery in enumerate(deliveries):
            if before_append is not None and index == before_append:
                before = current.infer_snapshot()
            receipts.append(current.receive(delivery['message_id'], delivery['record'])['status'])
        snapshot = current.infer_snapshot()
        projection = snapshot['projection']
        payload_same = projection['payload'] == baseline_payload
        posterior_same = snapshot['posterior'] == baseline_posterior
        costs_same = projection['counts']['known_execution_cost_s'] == baseline_snapshot['projection']['counts']['known_execution_cost_s']
        passed = snapshot['status'] == expected
        if expected != 'ready':
            passed &= snapshot['posterior'] is None and not snapshot['current']
        else:
            passed &= snapshot['current']
        if unchanged:
            passed &= payload_same and posterior_same and costs_same
        previous = None
        if expect_old_review:
            if before is None:
                raise ValueError('review check needs a pre-variant snapshot')
            previous = next(s for s in current.snapshots() if s['snapshot_id'] == before['snapshot_id'])
            passed &= previous['needs_review'] and not previous['current'] and previous['posterior'] == before['posterior']
        primary_preserved = all(row['processing_id'] == q_pid for row in projection['selected']
                                if row['property_id'] == CONDITION_PROPERTY)
        if main_must_remain:
            passed &= primary_preserved and projection['counts']['projected_condition_reports'] == 2
        row = {
            'name': name, 'origin': 'explicit_public_contract_variant_no_new_acquisition',
            'expected_status': expected, 'actual_status': snapshot['status'], 'passed': bool(passed),
            'posterior_available': snapshot['posterior'] is not None,
            'projection_id': projection['projection_id'], 'payload_sha256': _digest(projection['payload']),
            'issue_codes': sorted({issue['code'] for issue in projection['issues']}),
            'counts': projection['counts'], 'receipt_statuses': receipts,
            'payload_unchanged': payload_same, 'posterior_unchanged': posterior_same,
            'execution_cost_unchanged': costs_same, 'main_q_processing_preserved': primary_preserved,
            'changed_delivery_sha256': _digest(deliveries),
            # Save actual altered public records, not merely a success flag.
            'deliveries': copy.deepcopy(deliveries),
        }
        if previous is not None:
            row['old_snapshot'] = {'snapshot_id': previous['snapshot_id'], 'current': previous['current'],
                                   'needs_review': previous['needs_review'],
                                   'historical_posterior_preserved': previous['posterior'] == before['posterior']}
        checks.append(row)
        return row

    replay = check('original_public_replay', original, 'ready', unchanged=True)
    replay['matches_executed_final_posterior'] = baseline_posterior == source_posterior
    replay['passed'] &= replay['matches_executed_final_posterior']
    check('retransmission', original + copy.deepcopy(original), 'ready', unchanged=True,
          before_append=len(original))
    alias = dict(q_reports[0], id=q_reports[0]['id'] + ':alias')
    check('q_report_alias', original + [extra(alias, 'alias')], 'ready', unchanged=True,
          before_append=len(original))

    alternate_pid = q_pid + ':alternate'
    alternate_request = copy.deepcopy(q_request)
    alternate_request['id'] = alternate_pid
    alternate_result = copy.deepcopy(q_result)
    alternate_result.update(id=alternate_pid + ':result', processing_id=alternate_pid)
    alternate_reports = []
    for index, report in enumerate(q_reports):
        alternate = copy.deepcopy(report)
        alternate.update(id=alternate_pid + f':report{index}', processing_id=alternate_pid,
                         condition_outcome=_different(report['condition_outcome']))
        alternate_reports.append(alternate)
    processing_rows = [extra(alternate_request, 'alternate-request'), extra(alternate_result, 'alternate-result')]
    processing_rows += [extra(row, f'alternate-report-{i}') for i, row in enumerate(alternate_reports)]
    check('same_capture_reprocessing', original + processing_rows, 'ready', unchanged=True,
          before_append=len(original), main_must_remain=True)

    early_alternate = []
    selections_seen = 0
    for delivery in original:
        early_alternate.append(copy.deepcopy(delivery))
        row = delivery['record']
        if row['kind'] == 'processing_request' and row['id'] == q_pid:
            early_alternate.append(extra(alternate_request, 'early-request'))
        if row['kind'] == 'selection' and row['processing_id'] == q_pid:
            selections_seen += 1
            if selections_seen == len(q_selections):
                early_alternate.append(extra(alternate_result, 'early-result'))
                early_alternate.extend(extra(r, f'early-report-{i}') for i, r in enumerate(alternate_reports))
    check('earlier_alternate_does_not_replace_main', early_alternate, 'ready', unchanged=True,
          main_must_remain=True)

    failed_main = []
    for delivery in early_alternate:
        item = copy.deepcopy(delivery)
        row = item['record']
        if row['kind'] == 'report' and row['processing_id'] == q_pid:
            continue
        if row['kind'] == 'processing_result' and row['processing_id'] == q_pid:
            row['status'] = 'failed'
        failed_main.append(item)
    check('main_failure_no_alternate_fallback', failed_main, 'pending')

    for name, missing in [('missing_q_report', q_reports[0]), ('missing_q_selection', q_selections[0])]:
        variant = [copy.deepcopy(d) for d in original if not
                   (d['record']['kind'] == missing['kind'] and d['record']['id'] == missing['id'])]
        check(name, variant, 'pending')

    late = [copy.deepcopy(d) for d in original if not
            (d['record']['kind'] == 'selection' and d['record']['id'] == q_selections[0]['id'])]
    late.append(extra(q_selections[0], 'late-selection'))
    check('late_q_selection', late, 'conflict')

    unused_patch = next(row['id'] for row in base_visual['scope']['patches']
                        if row['id'] not in {r['patch_id'] for r in q_reports})
    for name, edits, status in [
        ('q_wrong_target', {'patch_id': unused_patch, 'repeat_group': 'visual_0:' + unused_patch}, 'conflict'),
        ('q_low_quality', {'quality': '0.79'}, 'out_of_scope'),
        ('q_not_assessed', {'assessment': 'not_assessed', 'condition_outcome': None}, 'out_of_scope'),
    ]:
        variant = copy.deepcopy(original)
        next(d['record'] for d in variant if d['record']['kind'] == 'report'
             and d['record']['id'] == q_reports[0]['id']).update(edits)
        check(name, variant, status)

    conflicting = copy.deepcopy(q_reports[0])
    conflicting['condition_outcome'] = _different(conflicting['condition_outcome'])
    check('same_q_id_conflicting_result', original + [extra(conflicting, 'conflicting-report')],
          'conflict', before_append=len(original), expect_old_review=True)

    mixed_root = copy.deepcopy(original)
    next(d['record'] for d in mixed_root if d['record']['kind'] == 'data'
         and d['record']['id'] == q_data['id'])['acquisition_id'] = v_data['acquisition_id']
    check('visual_and_q_share_one_capture_root', mixed_root, 'out_of_scope')

    unchanged_source = original_hash == _digest(episode['deliveries'])
    return {
        'schema_version': 'h5.condition_contract_checks.v1',
        'origin': 'fault_injection_on_existing_public_records_not_new_execution',
        'source_deliveries_sha256': original_hash, 'source_unchanged': unchanged_source,
        'source_visual_report_count': len(v_reports), 'source_condition_report_count': len(q_reports),
        'case_count': len(checks), 'checks': checks,
        'passed': unchanged_source and all(row['passed'] for row in checks),
    }
