"""Public high-quality-area / cost baseline for the unchanged H5 action set.

U(a) = sum_i area_fraction[i] * 1[q_nominal(a,i) >= .8]
                  / (1 + received_high_quality_capture_count[i]) / cost(a).

This deliberately does not use damage/condition/mimic/source beliefs, report
outcomes, hidden states or future observations. It is a declared geometric
heuristic, not expected information gain or a calibrated stopping rule.
Distinct capture counts are not a claim of statistical independence.

The original catalog and context schemas remain unchanged. High-quality
counts have a separate versioned input; ordinary report_counts are never
silently reinterpreted as high-quality counts. The production runner must
enforce the frozen 144-patch / 402-action contract; small complete catalogs
are permitted for deterministic unit fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math

from forensics.policies.h5_feedback_policy import (
    CompiledCatalog, MAX_POSE_REQUESTS, MAX_REQUESTS, TIME_TOLERANCE_S,
    PolicyInputError, PolicyNumericalError, json_sha256,
    _integer, _json, _keys, _require,
)


POLICY_ID = 'high_quality_area_cost_greedy'
COUNTS_VERSION = 'h5.high_quality_report_counts.v1'
DECISION_VERSION = 'h5.high_quality_decision.v1'
QUALITY_THRESHOLD = .80


def high_quality_counts_from_snapshot(snapshot, patch_ids):
    """Project counts from a trusted ready public provenance snapshot.

    Count one actual q>=.8 report per validated capture root / patch / source.
    A qualification rejection is still a received geometric-quality report.
    Retransmission is handled by the ledger; a duplicate in its supposedly
    deduplicated projection fails closed rather than being counted twice.
    """
    _json(snapshot, 'snapshot')
    _require(type(patch_ids) in (list, tuple) and 1 <= len(patch_ids) <= 144
             and all(type(pid) is str and pid for pid in patch_ids)
             and len(set(patch_ids)) == len(patch_ids), 'complete distinct patch IDs required')
    _require(type(snapshot) is dict and snapshot.get('current') is True
             and snapshot.get('status') == 'ready' and not snapshot.get('execution_gate')
             and type(snapshot.get('posterior')) is dict
             and snapshot['posterior'].get('status') == 'ok', 'current ready snapshot required')
    projection = snapshot.get('projection')
    _require(type(projection) is dict and projection.get('status') == 'ready'
             and type(projection.get('payload')) is dict, 'ready provenance projection required')
    selected, reports = projection.get('selected'), projection['payload'].get('reports')
    _require(type(selected) is list and type(reports) is list and len(selected) == len(reports),
             'selected/projected report cardinality differs')
    counts = {pid: 0 for pid in sorted(patch_ids)}
    seen_reports, seen_units = set(), set()
    for item, report in zip(selected, reports):
        _require(type(item) is dict and item.get('report') == report and type(report) is dict,
                 'selected report content or order differs from projection')
        rid, pid = report.get('id'), report.get('patch_id')
        _require(type(rid) is str and rid and rid not in seen_reports,
                 'invalid or duplicate projected report identity')
        seen_reports.add(rid)
        _require(type(pid) is str and pid in counts and report.get('source_group') == 'visual_0'
                 and report.get('modality') == 'visual', 'unsupported report scope/source')
        unit = item.get('unit')
        _require(type(unit) is list and len(unit) == 4 and type(unit[0]) is list
                 and len(unit[0]) == 1 and type(unit[0][0]) is str and bool(unit[0][0])
                 and unit[2] == pid and unit[3] == 'buckling_presence',
                 'one validated acquisition root / patch proposition required')
        key = unit[0][0], pid, report['source_group']
        _require(key not in seen_units, 'duplicate capture / patch / source projection')
        seen_units.add(key)
        raw = report.get('quality')
        _require(type(raw) in (str, float, int), 'finite reported quality required')
        try:
            q = Decimal(str(raw))
        except (InvalidOperation, ValueError) as exc:
            raise PolicyInputError('invalid reported quality') from exc
        _require(q.is_finite() and Decimal('.30') < q <= 1, 'reported quality outside Model A support')
        # R/Y are deliberately unused, but validate their public relation so a
        # malformed report cannot become an apparently valid capture count.
        qualification = report.get('qualification')
        _require(type(qualification) is bool, 'qualification must be a reported Boolean')
        allowed = ('buckling_cue', 'suspected', 'local_no_detection') if qualification else ('indeterminate',)
        _require(report.get('outcome') in allowed, 'inconsistent qualification / outcome')
        if q >= Decimal('.80'):
            counts[pid] += 1
    return dict(schema_version=COUNTS_VERSION, quality_threshold=QUALITY_THRESHOLD, counts=counts)


@dataclass(frozen=True, slots=True, init=False)
class CompiledQualityCatalog:
    """Immutable public catalog wrapper; no mutable episode state is retained."""
    catalog: CompiledCatalog
    high_support: tuple

    def __init__(self, catalog):
        compiled = CompiledCatalog(catalog)
        index = {pid: i for i, pid in enumerate(compiled.patch_ids)}
        source = {action['action_id']: action for action in catalog['actions']}
        high = tuple(tuple(sorted(index[row['patch_id']] for row in source[action.action_id]['support']
                                 if row['quality'] >= QUALITY_THRESHOLD))
                     for action in compiled.actions)
        object.__setattr__(self, 'catalog', compiled)
        object.__setattr__(self, 'high_support', high)

    def _counts(self, raw, state):
        _json(raw, 'high-quality counts')
        _keys(raw, ('schema_version', 'quality_threshold', 'counts'), 'high-quality counts')
        _require(raw['schema_version'] == COUNTS_VERSION, 'unsupported high-quality count schema')
        _require(type(raw['quality_threshold']) in (int, float)
                 and raw['quality_threshold'] == QUALITY_THRESHOLD, 'fixed q>=.8 threshold required')
        counts = raw['counts']
        _require(type(counts) is dict and set(counts) == set(self.catalog.patch_ids),
                 'high-quality counts must cover the complete patch scope')
        result = []
        for i, pid in enumerate(self.catalog.patch_ids):
            count = _integer(counts[pid], 'high-quality capture count', maximum=state['used'])
            _require(count <= state['counts'][i], 'high-quality count exceeds all received reports')
            result.append(count)
        return tuple(result)

    def choose(self, context, high_quality_report_counts):
        """Use shared public feasibility, but rank with geometry and counts only."""
        state = self.catalog._context(context)
        counts = self._counts(high_quality_report_counts, state)
        rows = []
        result = dict(schema_version=DECISION_VERSION, policy_id=POLICY_ID,
            catalog_sha256=self.catalog.catalog_sha256, context_sha256=json_sha256(context),
            high_quality_counts_sha256=json_sha256(high_quality_report_counts),
            status=None, action_id=None, pose_group_id=None, termination_reason=None,
            decision_rows=rows, tie_break=None, selected_score=None, selected_nominal_cost_s=None,
            belief_used='none', quality_threshold=QUALITY_THRESHOLD,
            score_interpretation='declared_high_quality_area_repetition_cost_heuristic_not_information_gain',
            counts_interpretation='received_capture_roots_not_independent_evidence',
            request_cap=MAX_REQUESTS, pose_request_cap=MAX_POSE_REQUESTS,
            time_tolerance_s=TIME_TOLERANCE_S, engineering_completion_claim=False)
        early = ('belief_not_ready' if not state['ready'] else 'no_current_node' if state['node'] is None
                 else 'request_cap_reached' if state['remaining'] == 0 else None)
        for action, high in zip(self.catalog.actions, self.high_support):
            cost = state['costs'][action.action_id]
            attempts = state['attempts'].get(action.pose_group_id, 0)
            reasons = []
            if early:
                reasons.append(early)
            if cost is None:
                reasons.append('no_public_path')
            if not action.support:
                reasons.append('no_nominal_support')
            if attempts >= MAX_POSE_REQUESTS:
                reasons.append('geometry_request_cap')
            if cost is not None and cost > state['budget'] + TIME_TOLERANCE_S:
                reasons.append('nominal_budget_exceeded')
            row = dict(action_id=action.action_id, pose_group_id=action.pose_group_id,
                node_id=action.node_id, eligible=not reasons, reasons=reasons,
                nominal_cost_s=cost, nominal_support_count=len(action.support),
                high_quality_support_count=len(high), pose_requests_used=attempts,
                numerator=None, score=None)
            if row['eligible']:
                terms = []
                for i in high:
                    term = self.catalog.area_fractions[i]/(1+counts[i])
                    if not math.isfinite(term) or term <= 0:
                        raise PolicyNumericalError('positive high-quality area contribution underflowed')
                    terms.append(term)
                numerator = math.fsum(terms)
                score = numerator/cost
                if not math.isfinite(score) or score < 0 or (numerator > 0 and score == 0):
                    raise PolicyNumericalError('high-quality score cannot be reliably represented')
                row.update(numerator=numerator, score=score)
            rows.append(row)
        feasible = [row for row in rows if row['eligible']]
        result['eligible_candidates'] = len(feasible)
        if early:
            result.update(status='terminated' if early == 'request_cap_reached' else 'blocked',
                          termination_reason=early)
            return result
        if not feasible:
            result.update(status='terminated', termination_reason='no_feasible_candidate')
            return result
        best = max(row['score'] for row in feasible)
        if best == 0:
            cheapest = min(row['nominal_cost_s'] for row in feasible)
            tied = [row for row in feasible if row['nominal_cost_s'] == cheapest]
            rule = 'all_zero_min_nominal_cost_then_lexicographic_action_id'
        else:
            tied = [row for row in feasible if row['score'] == best]
            rule = 'max_score_then_lexicographic_action_id'
        chosen = min(tied, key=lambda row: row['action_id'])
        result['tie_break'] = dict(rule=rule, candidate_ids=sorted(row['action_id'] for row in tied),
                                  fallback=best == 0)
        result.update(status='chosen', action_id=chosen['action_id'], pose_group_id=chosen['pose_group_id'],
                      selected_score=chosen['score'], selected_nominal_cost_s=chosen['nominal_cost_s'])
        return result


def choose_quality_action(context, catalog, high_quality_report_counts):
    return CompiledQualityCatalog(catalog).choose(context, high_quality_report_counts)
