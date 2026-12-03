"""Independent event and actual supporting-evidence evaluation.

Truth and acquisition audits are runner-only inputs. Evidence and budget tape
are checked independently of the consumer's summary or proposed conclusion.
"""
import math
from forensics.evidence.buckling_contract import replay, END_REASONS


def evaluate(start, records, private, end):
    tape = replay(start, records)
    if private['episode_id'] != start['episode_id'] or end['episode_id'] != start['episode_id']:
        raise ValueError('cross-episode evaluation is invalid')
    if end['end_reason'] not in END_REASONS or end['actions'] != tape['executions'] or not math.isclose(
            end['simulated_s'], tape['simulated_s'], abs_tol=1e-7):
        raise ValueError('end record does not agree with executed history')
    if records and records[-1]['ended'] and end['end_reason'] != records[-1]['end_reason']:
        raise ValueError('cannot replace actual budget termination with a declaration')
    patch_ids = {p['id'] for p in start['task']['patches']}
    if set(private['cells']) != patch_ids:
        raise ValueError('private truth must cover the complete fixed scope')
    true_positive = any(c['buckled'] for c in private['cells'].values())
    potential = set(private['nominal_direct_opportunity_patch_ids'])
    no_opportunity = true_positive and not any(c['buckled'] and pid in potential for pid,c in private['cells'].items())
    acquired = {r['id']:(obs, r) for rec in records for obs in rec['observations'] for r in obs['readings']}
    audits = {a['reading_id']:a for a in private['audits']}
    report = end['report']; support = report.get('support_reading_ids', [])
    if report.get('judgment') not in {'positive_claim', 'undetermined'}:
        raise ValueError('unsupported judgment')
    claimed = report['judgment'] == 'positive_claim'
    if end['end_reason']=='positive_declared' and not claimed:
        raise ValueError('declaration termination requires a positive judgment')
    invalid = []; valid = []
    for rid in support:
        pair, audit = acquired.get(rid), audits.get(rid)
        if pair is None or audit is None:
            invalid.append(dict(reading_id=rid, reason='no_actual_acquisition')); continue
        obs, reading = pair
        if (obs['component_id'] != 'P2_C1' or audit['component_id'] != 'P2_C1' or
                reading['patch_id'] != audit['patch_id'] or
                reading['outcome'] != audit['outcome'] or obs['execution_id'] != audit['execution_id'] or
                obs['source_record_id'] != audit['source_record_id']):
            invalid.append(dict(reading_id=rid, reason='provenance_or_object_mismatch'))
        elif not (obs['modality']=='visual' and reading['eligible'] and reading['outcome']=='buckling_cue'
                  and audit['direct_support']):
            invalid.append(dict(reading_id=rid, reason='not_valid_direct_buckling_support'))
        else:
            valid.append(rid)
    if len(set(support)) != len(support):
        invalid.append(dict(reading_id=None, reason='duplicate_support_reference'))
    scope_ok = report.get('component_id')=='P2_C1' and report.get('statement')=='buckling_presence'
    evidence_ok = scope_ok and bool(valid) and not invalid
    qualified = claimed and true_positive and evidence_ok
    # Only actual acquired local direct evidence, never the ledger's gap score.
    checked = {r['patch_id'] for obs,r in acquired.values() if obs['modality']=='visual' and r['eligible']}
    return dict(schema_version='buckling_evaluation.v1', episode_id=start['episode_id'],
        true_buckling=true_positive, positive_declared=claimed, evidence_qualified_confirmation=qualified,
        autonomous_qualified_completion=qualified and end['end_reason']=='positive_declared',
        false_positive_declaration=claimed and not true_positive,
        unsupported_positive_declaration=claimed and not evidence_ok,
        erroneous_declaration=claimed and not qualified,
        true_positive_unconfirmed=true_positive and not qualified,
        valid_support_reading_ids=valid, invalid_support=invalid,
        unresolved_patch_ids=sorted(patch_ids-checked),
        internally_abnormal_without_buckling=any(c['internal_damage'] and not c['buckled'] for c in private['cells'].values()),
        concealed_buckling=any(c['buckled'] and not c['exposed'] for c in private['cells'].values()),
        true_buckling_without_nominal_direct_opportunity=no_opportunity,
        end_reason=end['end_reason'], simulated_s=tape['simulated_s'], actions=tape['executions'],
        whole_column_negative_assessed=False, calibrated_risk_assessed=False)


def aggregate(results):
    if not results:
        raise ValueError('nonempty independent episode set required')
    n = len(results); claims = sum(r['positive_declared'] for r in results)
    positives = sum(r['true_buckling'] for r in results); negatives = n-positives
    def rate(num, den):
        return dict(numerator=num, denominator=den, value=None if den==0 else num/den)
    fp = sum(r['false_positive_declaration'] for r in results)
    qualified = sum(r['evidence_qualified_confirmation'] for r in results)
    without = [r for r in results if r['true_buckling_without_nominal_direct_opportunity']]
    with_opportunity = [r for r in results if r['true_buckling'] and not r['true_buckling_without_nominal_direct_opportunity']]
    return dict(episodes=n,
        false_positive_among_declarations=rate(fp, claims), false_positive_among_true_negatives=rate(fp, negatives),
        erroneous_among_declarations=rate(sum(r['erroneous_declaration'] for r in results), claims),
        qualified_confirmation_among_true_positives=rate(qualified, positives),
        unconfirmed_among_true_positives=rate(sum(r['true_positive_unconfirmed'] for r in results), positives),
        autonomous_qualified_completion=rate(sum(r['autonomous_qualified_completion'] for r in results), n),
        transferred=rate(sum(r['end_reason']=='transferred' for r in results), n),
        budget_exhausted=rate(sum(r['end_reason']=='budget_exhausted' for r in results), n),
        execution_error=rate(sum(r['end_reason']=='execution_error' for r in results), n),
        positive_scenes_without_nominal_direct_opportunity=len(without),
        qualified_confirmation_with_nominal_direct_opportunity=rate(
            sum(r['evidence_qualified_confirmation'] for r in with_opportunity),len(with_opportunity)),
        unconfirmed_without_nominal_direct_opportunity=rate(
            sum(r['true_positive_unconfirmed'] for r in without),len(without)),
        mean_cost_all_episodes_s=sum(r['simulated_s'] for r in results)/n,
        mean_cost_qualified_s=None if qualified==0 else sum(r['simulated_s'] for r in results if r['evidence_qualified_confirmation'])/qualified,
        statistical_unit='episode; dependent variants must be grouped by base_scene_id',
        calibrated=False, interpretation='engineering_diagnostics_not_H5_or_H6_effectiveness')
