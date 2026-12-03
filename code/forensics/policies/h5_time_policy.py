"""Public-only time-budget policies for the engineering-prior development task.

The legacy three objectives are preserved with a 432-request software envelope
and the unchanged 32-report numerical capacity. Discovery ranks expected new
true-damage cues only at positions without a likelihood-distinguishing report.
Search/review ranks the sum of exact *single-position* expected Brier reductions
from a new normal-core capture, with no additional area or repeat multiplier.
Its search/review components describe the existing public evidence, not two
incommensurate utilities or a hidden-truth threshold. This additive heuristic
does not include cross-position posterior effects and is not global-event VOI.

The module never imports a simulator or inference engine. Predictions remain
decision diagnostics; only the runner's executed reports enter the ledger.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math

from forensics.policies.h5_feedback_policy import (
    PolicyInputError, PolicyNumericalError, json_sha256,
    _identifier, _json, _keys, _number, _require, _vector,
)
from forensics.policies.h5_quality_policy import high_quality_counts_from_snapshot
from forensics.policies.h5_reliable_policy import (
    CATALOG_VERSION, CompiledReliableCatalog,
    build_catalog, build_public_catalog,
)


CONTEXT_VERSION = 'h5.time_budget.context.v1'
DECISION_VERSION = 'h5.time_budget.decision.v1'
POLICIES = ('high_quality_area_cost_greedy', 'static_belief_greedy',
            'feedback_belief_greedy', 'discovery_greedy', 'search_review_risk_greedy')
MAX_REQUESTS = 432
MAX_BUDGET_S = 600.
MAX_POSE_REQUESTS = 3
MAX_REPORTS_PER_POSITION = 32
QUALITY_THRESHOLD = .8
TIME_TOLERANCE_S = 1e-9
MIN_COMPLETE_COST_S = 3.2
CAPTURE_SUCCESS_PROBABILITY = .98
# Joint qualification / outcome kernel conditional on successful capture.
REPORT_OUTCOMES = ('indeterminate', 'buckling_cue', 'suspected', 'local_no_detection')
LIKELIHOOD_B0 = (.10, .018, .045, .837)
LIKELIHOOD_B1 = (.10, .810, .045, .045)


def _integer(value, name, maximum=MAX_REQUESTS, minimum=0):
    _require(type(value) is int and minimum <= value <= maximum, name+': bounded integer required')
    return value


def _copy(value):
    _json(value)
    return json.loads(json.dumps(value, allow_nan=False))


def local_expected_brier_reduction(probability):
    """Variance of a one-position posterior after a successful core capture.

    Algebraically p(1-p)-E[p_Y(1-p_Y)], evaluated as a sum of nonnegative
    terms to avoid cancellation. Conditional on B, the new core report has
    the frozen normal likelihood and is independent of prior captures. The
    returned value is before the common 0.98 capture-success multiplier.
    """
    p = _number(probability, 'current damage probability', 0., 1.)
    if p == 0. or p == 1.:
        return 0.
    pq = p*(1-p)
    terms = []
    for b0, b1 in zip(LIKELIHOOD_B0, LIKELIHOOD_B1):
        difference = b1-b0
        if difference == 0:
            continue
        mass = (1-p)*b0+p*b1
        shift_numerator = pq*difference
        term = shift_numerator*(shift_numerator/mass)
        if not math.isfinite(term) or term < 0 or term == 0:
            raise PolicyNumericalError('positive expected-risk reduction cannot be represented')
        terms.append(term)
    gain = math.fsum(terms)
    if not math.isfinite(gain) or gain <= 0 or gain > pq+1e-14:
        raise PolicyNumericalError('expected-risk reduction violates binary Bayes-risk bounds')
    return gain


@dataclass(frozen=True, slots=True, init=False)
class CompiledTimeCatalog:
    """Immutable existing geometry catalog with a separately versioned context."""
    catalog: CompiledReliableCatalog

    def __init__(self, catalog):
        object.__setattr__(self, 'catalog', CompiledReliableCatalog(catalog))

    @property
    def catalog_sha256(self):
        return self.catalog.catalog_sha256

    @property
    def patch_ids(self):
        return self.catalog.patch_ids

    def _context(self, context):
        _json(context, 'context')
        _keys(context, ('schema_version', 'initial_belief', 'current_belief', 'illumination',
            'remaining_budget_s', 'remaining_requests', 'requests_used', 'max_requests',
            'current_node', 'current_position_m', 'report_counts', 'high_quality_report_counts',
            'informative_report_counts', 'cue_report_counts', 'negative_report_counts',
            'pose_attempts', 'action_costs', 'snapshot_ready'), 'context')
        _require(context['schema_version'] == CONTEXT_VERSION, 'unsupported time-budget context')
        cap = _integer(context['max_requests'], 'request envelope', minimum=1)
        used = _integer(context['requests_used'], 'requests used', cap)
        remaining = _integer(context['remaining_requests'], 'remaining requests', cap)
        _require(used+remaining == cap, 'request counts differ from the declared software envelope')
        budget = _number(context['remaining_budget_s'], 'remaining budget', -TIME_TOLERANCE_S,
                         MAX_BUDGET_S+TIME_TOLERANCE_S)
        _require(_number(context['illumination'], 'illumination') == 1., 'known reliable core g=1 required')
        _require(type(context['snapshot_ready']) is bool, 'Boolean snapshot readiness required')
        node = context['current_node']
        if node is not None:
            _identifier(node, 'current node')
        _vector(context['current_position_m'], 'current position')
        pids = self.catalog.patch_ids

        def belief(raw, label, nullable=False):
            if nullable and raw is None:
                return None
            _require(type(raw) is dict and set(raw) == set(pids), label+': complete scope required')
            return tuple(_number(raw[pid], label, 0., 1.) for pid in pids)

        initial = belief(context['initial_belief'], 'initial belief')
        current = belief(context['current_belief'], 'current belief', nullable=not context['snapshot_ready'])
        counters = {}
        for field in ('report_counts', 'high_quality_report_counts', 'informative_report_counts',
                      'cue_report_counts', 'negative_report_counts'):
            raw = context[field]
            _require(type(raw) is dict and set(raw) == set(pids), field+': complete scope required')
            counters[field] = tuple(_integer(raw[pid], field, min(used, MAX_REPORTS_PER_POSITION)) for pid in pids)
        counts, high = counters['report_counts'], counters['high_quality_report_counts']
        information, cues, negatives = (counters[k] for k in
            ('informative_report_counts', 'cue_report_counts', 'negative_report_counts'))
        _require(counts == high, 'reliable channel cannot contain a low-quality projected report')
        for count, info, cue, negative in zip(counts, information, cues, negatives):
            _require(cue+negative == info <= count, 'inconsistent public report outcome counts')
        attempts = context['pose_attempts']
        _require(type(attempts) is dict and set(attempts) <= self.catalog.pose_groups, 'unknown pose group')
        for count in attempts.values():
            _integer(count, 'pose requests', min(used, MAX_POSE_REQUESTS))
        _require(sum(attempts.values()) == used, 'all requests including failures must count once')
        raw_costs = context['action_costs']
        _require(type(raw_costs) is dict and set(raw_costs) == set(self.catalog._action_lookup),
                 'complete nominal action costs required')
        costs = {aid: None if cost is None else _number(cost, 'nominal complete cost', MIN_COMPLETE_COST_S)
                 for aid, cost in raw_costs.items()}
        return dict(cap=cap, used=used, remaining=remaining, budget=budget,
            ready=context['snapshot_ready'], node=node, initial=initial, current=current,
            counts=counts, high_counts=high, information=information, cues=cues, negatives=negatives,
            attempts=dict(attempts), costs=costs)

    def choose(self, context, policy):
        _require(type(policy) is str and policy in POLICIES, 'undeclared time-budget policy')
        state = self._context(context)
        high = policy == POLICIES[0]
        discovery = policy == 'discovery_greedy'
        risk = policy == 'search_review_risk_greedy'
        belief_name = 'none' if high else 'initial' if policy == POLICIES[1] else 'current'
        probabilities = state['initial'] if policy == POLICIES[1] else state['current']
        rows = []
        interpretations = {
            POLICIES[0]: 'high_quality_area_received_count_cost_heuristic',
            POLICIES[1]: 'initial_area_uncertainty_received_count_cost_heuristic',
            POLICIES[2]: 'current_area_uncertainty_received_count_cost_heuristic',
            POLICIES[3]: 'expected_new_true_damage_cue_count_at_positions_without_distinguishing_report_per_cost',
            POLICIES[4]: 'additive_single_position_expected_brier_reduction_per_cost_not_global_event_voi',
        }
        result = dict(schema_version=DECISION_VERSION, policy_id=policy,
            catalog_sha256=self.catalog_sha256, context_sha256=json_sha256(context),
            status=None, action_id=None, pose_group_id=None, termination_reason=None,
            decision_rows=rows, tie_break=None, selected_score=None, selected_nominal_cost_s=None,
            belief_used=belief_name, request_cap=state['cap'], pose_request_cap=MAX_POSE_REQUESTS,
            per_position_report_cap=MAX_REPORTS_PER_POSITION, quality_threshold=QUALITY_THRESHOLD,
            time_tolerance_s=TIME_TOLERANCE_S, score_interpretation=interpretations[policy],
            capture_success_probability=CAPTURE_SUCCESS_PROBABILITY,
            report_kernel={'outcomes':list(REPORT_OUTCOMES),'B0':list(LIKELIHOOD_B0),'B1':list(LIKELIHOOD_B1)},
            counts_interpretation='received_capture_roots_not_independent_evidence',
            search_review_split='no_distinguishing_history_vs_existing_distinguishing_history',
            engineering_completion_claim=False, global_event_voi=False,
            predicted_report_is_factual_evidence=False)
        early = ('belief_not_ready' if not state['ready'] else 'no_current_node' if state['node'] is None
                 else 'request_cap_reached' if state['remaining'] == 0 else None)
        # Memoize only positions in feasible candidates: an irrelevant unsupported
        # position or an exhausted budget must not trigger a numerical computation.
        gains = {}
        for action in self.catalog.actions:
            cost = state['costs'][action.action_id]
            attempts = state['attempts'].get(action.pose_group_id, 0)
            exhausted = [self.patch_ids[i] for i in action.support if state['counts'][i] >= MAX_REPORTS_PER_POSITION]
            reasons = []
            if early:reasons.append(early)
            if cost is None:reasons.append('no_public_path')
            if not action.support:reasons.append('no_qualified_nominal_support')
            if attempts >= MAX_POSE_REQUESTS:reasons.append('geometry_request_cap')
            if exhausted:reasons.append('per_position_report_cap')
            if cost is not None and cost > state['budget']+TIME_TOLERANCE_S:
                reasons.append('nominal_budget_exceeded')
            row = dict(action_id=action.action_id, pose_group_id=action.pose_group_id, node_id=action.node_id,
                eligible=not reasons, reasons=reasons, nominal_cost_s=cost,
                nominal_support_count=len(action.support), pose_requests_used=attempts,
                report_cap_blocked_patch_ids=exhausted, numerator=None, score=None,
                search_numerator=None, review_numerator=None,
                new_information_position_count=sum(state['information'][i] == 0 for i in action.support),
                previously_informative_position_count=sum(state['information'][i] > 0 for i in action.support))
            if row['eligible']:
                terms, search_terms, review_terms = [], [], []
                for i in action.support:
                    if discovery:
                        term = (probabilities[i]*LIKELIHOOD_B1[1]*CAPTURE_SUCCESS_PROBABILITY
                                if state['information'][i] == 0 else 0.)
                    elif risk:
                        if i not in gains:
                            gains[i] = local_expected_brier_reduction(probabilities[i])*CAPTURE_SUCCESS_PROBABILITY
                        term = gains[i]
                    else:
                        multiplier = 1. if high else probabilities[i]*(1-probabilities[i])
                        count = state['high_counts'][i] if high else state['counts'][i]
                        term = self.catalog.area_fractions[i]*multiplier/(1+count)
                        if multiplier > 0 and term == 0:
                            raise PolicyNumericalError('positive legacy objective term underflowed')
                    if not math.isfinite(term) or term < 0:
                        raise PolicyNumericalError('nonfinite or negative objective term')
                    if discovery and state['information'][i] == 0 and probabilities[i] > 0 and term == 0:
                        raise PolicyNumericalError('positive expected-discovery term underflowed')
                    terms.append(term)
                    if discovery or risk:
                        (search_terms if state['information'][i] == 0 else review_terms).append(term)
                numerator = math.fsum(terms)
                score = numerator/cost
                if not math.isfinite(score) or score < 0 or (numerator > 0 and score == 0):
                    raise PolicyNumericalError('objective score cannot be reliably represented')
                row.update(numerator=numerator,score=score)
                if discovery or risk:
                    row.update(search_numerator=math.fsum(search_terms),review_numerator=math.fsum(review_terms))
            rows.append(row)
        feasible = [row for row in rows if row['eligible']]
        result['eligible_candidates'] = len(feasible)
        if early:
            result.update(status='terminated' if early == 'request_cap_reached' else 'blocked',termination_reason=early)
            return result
        if not feasible:
            result.update(status='terminated',termination_reason='no_feasible_candidate')
            return result
        best = max(row['score'] for row in feasible)
        if best == 0 and (discovery or risk):
            result.update(status='terminated',termination_reason=(
                'no_positive_expected_discovery_gain' if discovery else 'no_positive_expected_local_risk_reduction'))
            return result
        if best == 0:
            cheapest = min(row['nominal_cost_s'] for row in feasible)
            tied = [row for row in feasible if row['nominal_cost_s'] == cheapest]
            rule = 'all_zero_min_nominal_cost_then_lexicographic_action_id'
        else:
            tied = [row for row in feasible if row['score'] == best]
            rule = 'max_score_then_lexicographic_action_id'
        chosen = min(tied,key=lambda row:row['action_id'])
        result['tie_break'] = dict(rule=rule,candidate_ids=sorted(row['action_id'] for row in tied),fallback=best==0)
        result.update(status='chosen',action_id=chosen['action_id'],pose_group_id=chosen['pose_group_id'],
            selected_score=chosen['score'],selected_nominal_cost_s=chosen['nominal_cost_s'],
            selected_search_numerator=chosen['search_numerator'],selected_review_numerator=chosen['review_numerator'])
        return result


def public_context(initial_belief, snapshot, *, geometry, catalog, current_node,
                   current_position_m, elapsed_s, requests_used, time_budget_s=600.,
                   illumination=1., pose_attempts, max_requests=MAX_REQUESTS, compiled_catalog=None):
    """Derive strict selector state only from completed public reports and beliefs."""
    if compiled_catalog is None:
        compiled_catalog = CompiledTimeCatalog(catalog)
    else:
        _require(type(compiled_catalog) is CompiledTimeCatalog,'compiled time-budget catalog required')
        _keys(catalog,('schema_version','patches','actions','catalog_sha256'),'catalog')
        _require(catalog['schema_version'] == CATALOG_VERSION,'unsupported reliable catalog schema')
        unsigned = {key:value for key,value in catalog.items() if key != 'catalog_sha256'}
        _require(catalog['catalog_sha256'] == compiled_catalog.catalog_sha256
                 and json_sha256(unsigned) == compiled_catalog.catalog_sha256,'catalog binding changed')
    cap = _integer(max_requests,'request envelope',minimum=1)
    _integer(requests_used,'requests used',cap)
    budget = _number(time_budget_s,'time budget',0.,MAX_BUDGET_S)
    _require(budget > 0,'positive time budget required')
    elapsed = _number(elapsed_s,'elapsed simulated time',0.,budget+TIME_TOLERANCE_S)
    _json(snapshot,'public snapshot')
    pids = sorted(catalog['patches'])
    ready = (type(snapshot) is dict and snapshot.get('current') is True and snapshot.get('status') == 'ready'
             and snapshot.get('projection',{}).get('status') == 'ready' and not snapshot.get('execution_gate')
             and type(snapshot.get('posterior')) is dict and snapshot['posterior'].get('status') == 'ok')
    current = None
    reports,high,informative,cues,negatives = (dict.fromkeys(pids,0) for _ in range(5))
    if ready:
        rows = snapshot['posterior'].get('patches')
        _require(type(rows) is dict and set(rows) == set(pids),'posterior omitted scope')
        current = {pid:rows[pid]['event'] for pid in pids}
        high = high_quality_counts_from_snapshot(snapshot,pids)['counts']
        raw = snapshot['projection']['payload']['reports']
        report_counter = Counter(r['patch_id'] for r in raw)
        cue_counter = Counter(r['patch_id'] for r in raw if r['outcome'] == 'buckling_cue')
        negative_counter = Counter(r['patch_id'] for r in raw if r['outcome'] == 'local_no_detection')
        reports = {pid:report_counter[pid] for pid in pids}
        cues = {pid:cue_counter[pid] for pid in pids}
        negatives = {pid:negative_counter[pid] for pid in pids}
        informative = {pid:cues[pid]+negatives[pid] for pid in pids}
        _require(reports == high,'time-budget context cannot admit low-quality reports')
    costs = {}
    for action in catalog['actions']:
        quote = geometry.nominal_action_costs(action['action_id'],current_node) if current_node is not None else None
        costs[action['action_id']] = None if quote is None else quote['total']
    state = _copy(dict(schema_version=CONTEXT_VERSION,initial_belief=initial_belief,current_belief=current,
        illumination=illumination,remaining_budget_s=max(0.,budget-elapsed),remaining_requests=cap-requests_used,
        requests_used=requests_used,max_requests=cap,current_node=current_node,current_position_m=list(current_position_m),
        report_counts=reports,high_quality_report_counts=high,informative_report_counts=informative,
        cue_report_counts=cues,negative_report_counts=negatives,pose_attempts=dict(pose_attempts),
        action_costs=costs,snapshot_ready=ready))
    compiled_catalog._context(state)
    return state


def select_action(catalog,context,policy):
    return CompiledTimeCatalog(catalog).choose(context,policy)


choose_action = select_action
