"""Versioned 32-request policies for the reliable-core development comparison.

The selector accepts only a strict public JSON catalog and context. Three
unchanged heuristic objectives share feasibility: geometric high-quality
coverage, initial-B uncertainty, or current-B uncertainty, each discounted by
received capture roots and divided by nominal complete action cost. They are
not information-gain estimators or calibrated stopping rules.

The public adapters below copy nominal geometry and completed ledger fields;
they never reset a world, invoke inference, inspect private truth or query a
future report. The legacy eight-request policies and their constants remain
untouched. In this new channel every report has q>=.8 and rho=1, but the two
capture-count fields remain explicit and their equality is checked.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from types import MappingProxyType

from forensics.policies.h5_feedback_policy import (
    PolicyInputError, PolicyNumericalError, json_sha256, pose_group_id,
    _identifier, _json, _keys, _number, _require, _vector,
)
from forensics.policies.h5_quality_policy import high_quality_counts_from_snapshot


CATALOG_VERSION = 'h5.reliable_core.catalog.v1'
CONTEXT_VERSION = 'h5.reliable_core.context.v1'
DECISION_VERSION = 'h5.reliable_core.decision.v1'
POLICIES = ('high_quality_area_cost_greedy', 'static_belief_greedy', 'feedback_belief_greedy')
MAX_REQUESTS = 32
MAX_BUDGET_S = 600.
MAX_POSE_REQUESTS = 3
QUALITY_THRESHOLD = .8
TIME_TOLERANCE_S = 1e-9
MIN_COMPLETE_COST_S = 3.2


def _integer(value, name, maximum=MAX_REQUESTS):
    _require(type(value) is int and 0 <= value <= maximum, name+': bounded integer required')
    return value


def _copy(value):
    _json(value)
    return json.loads(json.dumps(value, allow_nan=False))


@dataclass(frozen=True, slots=True)
class _Action:
    action_id: str
    pose_group_id: str
    node_id: str
    support: tuple


def build_catalog(patches, actions):
    """Build a detached full-scope catalog; small catalogs support unit fixtures."""
    value = _copy(dict(schema_version=CATALOG_VERSION, patches=patches, actions=actions))
    _require(type(value['actions']) is list, 'actions must be a list')
    for action in value['actions']:
        _require(type(action) is dict and type(action.get('support')) is list,
                 'complete action support required')
        _identifier(action.get('action_id'), 'action ID')
        for row in action['support']:
            _require(type(row) is dict, 'support row must be a dictionary')
            _identifier(row.get('patch_id'), 'patch ID')
        action['support'].sort(key=lambda row: row['patch_id'])
    value['actions'].sort(key=lambda row: row['action_id'])
    value['catalog_sha256'] = json_sha256(value)
    CompiledReliableCatalog(value)
    return value


@dataclass(frozen=True, slots=True, init=False)
class CompiledReliableCatalog:
    catalog_sha256: str
    patch_ids: tuple
    area_fractions: tuple
    actions: tuple
    pose_groups: frozenset
    _action_lookup: MappingProxyType

    def __init__(self, catalog):
        _json(catalog, 'catalog')
        _keys(catalog, ('schema_version', 'patches', 'actions', 'catalog_sha256'), 'catalog')
        _require(catalog['schema_version'] == CATALOG_VERSION, 'unsupported reliable catalog schema')
        unsigned = {k: v for k, v in catalog.items() if k != 'catalog_sha256'}
        _require(catalog['catalog_sha256'] == json_sha256(unsigned), 'catalog SHA256 differs')
        patches = catalog['patches']
        _require(type(patches) is dict and 1 <= len(patches) <= 144, 'one to 144 complete-scope patches required')
        ids, areas = tuple(sorted(patches)), []
        for pid in ids:
            _identifier(pid, 'patch ID')
            _keys(patches[pid], ('area_fraction',), 'patch')
            area = _number(patches[pid]['area_fraction'], 'area fraction', maximum=1.)
            _require(area > 0, 'area fraction must be positive')
            areas.append(area)
        _require(abs(math.fsum(areas)-1.) <= 1e-12, 'full-scope area fractions must sum to one')
        index = {pid: i for i, pid in enumerate(ids)}
        source = catalog['actions']
        _require(type(source) is list and 1 <= len(source) <= 402, 'one to 402 actions required')
        actions, aids, groups = [], set(), set()
        for action in source:
            _keys(action, ('action_id', 'pose_group_id', 'node_id', 'camera_position_m', 'forward', 'support'), 'action')
            aid = _identifier(action['action_id'], 'action ID')
            _require(aid not in aids, 'duplicate action ID')
            aids.add(aid)
            node = _identifier(action['node_id'], 'node ID')
            group = pose_group_id(action['camera_position_m'], action['forward'])
            _require(action['pose_group_id'] == group, 'pose binding differs')
            groups.add(group)
            _require(type(action['support']) is list, 'support must be a list')
            support, seen = [], set()
            for row in action['support']:
                _keys(row, ('patch_id', 'quality'), 'support row')
                pid = row['patch_id']
                _require(type(pid) is str and pid in index and pid not in seen, 'unknown or repeated support patch')
                seen.add(pid)
                _number(row['quality'], 'reliable support quality', QUALITY_THRESHOLD, 1.)
                support.append(index[pid])
            actions.append(_Action(aid, group, node, tuple(sorted(support))))
        actions = tuple(sorted(actions, key=lambda a: a.action_id))
        for key, value in dict(catalog_sha256=catalog['catalog_sha256'], patch_ids=ids,
                area_fractions=tuple(areas), actions=actions, pose_groups=frozenset(groups),
                _action_lookup=MappingProxyType({a.action_id: a for a in actions})).items():
            object.__setattr__(self, key, value)

    def _context(self, context):
        _json(context, 'context')
        _keys(context, ('schema_version', 'initial_belief', 'current_belief', 'illumination',
            'remaining_budget_s', 'remaining_requests', 'requests_used', 'current_node', 'current_position_m',
            'report_counts', 'high_quality_report_counts', 'pose_attempts', 'action_costs', 'snapshot_ready'), 'context')
        _require(context['schema_version'] == CONTEXT_VERSION, 'unsupported reliable context schema')
        used = _integer(context['requests_used'], 'requests used')
        remaining = _integer(context['remaining_requests'], 'remaining requests')
        _require(used+remaining == MAX_REQUESTS, 'request counters must sum to 32')
        budget = _number(context['remaining_budget_s'], 'remaining budget', -TIME_TOLERANCE_S,
                         MAX_BUDGET_S+TIME_TOLERANCE_S)
        light = _number(context['illumination'], 'illumination')
        _require(light == 1., 'reliable core requires public illumination=1')
        _require(type(context['snapshot_ready']) is bool, 'snapshot readiness must be Boolean')
        node = context['current_node']
        if node is not None:
            _identifier(node, 'current node')
        _vector(context['current_position_m'], 'current position')

        def belief(raw, label, nullable=False):
            if nullable and raw is None:
                return None
            _require(type(raw) is dict and set(raw) == set(self.patch_ids), label+': complete scope required')
            return tuple(_number(raw[pid], label, 0., 1.) for pid in self.patch_ids)

        initial = belief(context['initial_belief'], 'initial belief')
        current = belief(context['current_belief'], 'current belief', nullable=not context['snapshot_ready'])
        counts = []
        for field in ('report_counts', 'high_quality_report_counts'):
            raw = context[field]
            _require(type(raw) is dict and set(raw) == set(self.patch_ids), field+': complete scope required')
            counts.append(tuple(_integer(raw[pid], field, used) for pid in self.patch_ids))
        _require(counts[0] == counts[1], 'reliable core cannot contain a low-quality admitted report')
        attempts = context['pose_attempts']
        _require(type(attempts) is dict and set(attempts) <= self.pose_groups, 'unknown pose group')
        for count in attempts.values():
            _integer(count, 'pose request count', min(used, MAX_POSE_REQUESTS))
        _require(sum(attempts.values()) == used, 'every request, including failures, must count once')
        raw_costs = context['action_costs']
        _require(type(raw_costs) is dict and set(raw_costs) == set(self._action_lookup), 'complete action costs required')
        costs = {aid: None if v is None else _number(v, 'nominal complete cost', MIN_COMPLETE_COST_S)
                 for aid, v in raw_costs.items()}
        return dict(used=used, remaining=remaining, budget=budget, ready=context['snapshot_ready'],
                    node=node, initial=initial, current=current, counts=counts[0], high_counts=counts[1],
                    attempts=dict(attempts), costs=costs)

    def choose(self, context, policy):
        """Deterministic public-only ranking, with all candidates auditable."""
        _require(type(policy) is str and policy in POLICIES, 'undeclared reliable policy')
        state = self._context(context)
        high = policy == POLICIES[0]
        belief_name = 'none' if high else 'initial' if policy == POLICIES[1] else 'current'
        probabilities = state['initial'] if policy == POLICIES[1] else state['current']
        counts = state['high_counts'] if high else state['counts']
        rows = []
        result = dict(schema_version=DECISION_VERSION, policy_id=policy,
            catalog_sha256=self.catalog_sha256, context_sha256=json_sha256(context),
            status=None, action_id=None, pose_group_id=None, termination_reason=None,
            decision_rows=rows, tie_break=None, selected_score=None, selected_nominal_cost_s=None,
            belief_used=belief_name, request_cap=MAX_REQUESTS, pose_request_cap=MAX_POSE_REQUESTS,
            quality_threshold=QUALITY_THRESHOLD, time_tolerance_s=TIME_TOLERANCE_S,
            score_interpretation=('declared_high_quality_area_repetition_cost_heuristic_not_information_gain'
                if high else 'declared_uncertainty_repetition_cost_heuristic_at_rho_one_not_information_gain'),
            counts_interpretation='received_capture_roots_not_independent_evidence',
            engineering_completion_claim=False)
        early = ('belief_not_ready' if not state['ready'] else 'no_current_node' if state['node'] is None
                 else 'request_cap_reached' if state['remaining'] == 0 else None)
        for action in self.actions:
            cost = state['costs'][action.action_id]
            attempts = state['attempts'].get(action.pose_group_id, 0)
            reasons = []
            if early:
                reasons.append(early)
            if cost is None:
                reasons.append('no_public_path')
            if not action.support:
                reasons.append('no_qualified_nominal_support')
            if attempts >= MAX_POSE_REQUESTS:
                reasons.append('geometry_request_cap')
            if cost is not None and cost > state['budget']+TIME_TOLERANCE_S:
                reasons.append('nominal_budget_exceeded')
            row = dict(action_id=action.action_id, pose_group_id=action.pose_group_id, node_id=action.node_id,
                eligible=not reasons, reasons=reasons, nominal_cost_s=cost,
                nominal_support_count=len(action.support), pose_requests_used=attempts,
                numerator=None, score=None)
            if row['eligible']:
                terms = []
                for index in action.support:
                    multiplier = 1. if high else probabilities[index]*(1-probabilities[index])
                    term = self.area_fractions[index]*multiplier/(1+counts[index])
                    if not math.isfinite(term) or term < 0 or (multiplier > 0 and term == 0):
                        raise PolicyNumericalError('score term cannot be reliably represented')
                    terms.append(term)
                numerator = math.fsum(terms)
                score = numerator/cost
                if not math.isfinite(score) or score < 0 or (numerator > 0 and score == 0):
                    raise PolicyNumericalError('score cannot be reliably represented')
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
        result['tie_break'] = dict(rule=rule, candidate_ids=sorted(row['action_id'] for row in tied), fallback=best == 0)
        result.update(status='chosen', action_id=chosen['action_id'], pose_group_id=chosen['pose_group_id'],
                      selected_score=chosen['score'], selected_nominal_cost_s=chosen['nominal_cost_s'])
        return result


def build_public_catalog(geometry):
    """Copy only nominal geometry from the versioned reliable geometry adapter."""
    declaration = geometry.public_task_geometry()
    _require(declaration.get('schema_version') == 'h5.reliable_core_geometry.v1'
             and declaration.get('model_quality_min_inclusive') == QUALITY_THRESHOLD,
             'ReliableCoreGeometry is required; legacy q>.3 catalog is invalid here')
    _require(len(geometry.actions) == 402 and len(geometry.patches) == 144, 'complete 402-action/144-position scope required')
    total = math.fsum(float(row['area_m2']) for row in geometry.patches.values())
    _require(math.isfinite(total) and total > 0, 'positive full scope area required')
    patches = {pid: dict(area_fraction=float(row['area_m2'])/total) for pid, row in geometry.patches.items()}
    actions = []
    for aid, candidate in sorted(geometry.actions.items()):
        quality = geometry.quality_rows(aid)
        _require(len(quality) == 144 and {r['patch_id'] for r in quality} == set(patches), 'quality rows omitted scope')
        support = [dict(patch_id=r['patch_id'], quality=r['quality_proxy']) for r in quality if r['model_scope_supported']]
        position, forward = list(candidate['camera_position_m']), list(candidate['forward'])
        actions.append(dict(action_id=aid, node_id=candidate['node_id'], camera_position_m=position,
            forward=forward, pose_group_id=pose_group_id(position, forward), support=support))
    catalog = build_catalog(patches, actions)
    supported = {r['patch_id'] for a in catalog['actions'] for r in a['support']}
    _require(len(supported) == 132, 'reliable core qualified opportunity scope changed')
    return catalog


def public_context(initial_belief, snapshot, *, geometry, catalog, current_node,
                   current_position_m, elapsed_s, requests_used, time_budget_s=600.,
                   illumination=1., pose_attempts, compiled_catalog=None):
    """Project current public engine state, without passing the engine to selectors.

    An already-compiled immutable selector can be reused across requests. The
    complete catalog content hash is still checked on every call, so mutation
    cannot bypass its original structural/pose validation. Reuse changes only
    public validation work, never the context, ranking, reports or inference.
    """
    if compiled_catalog is None:
        compiled_catalog = CompiledReliableCatalog(catalog)
    else:
        _require(type(compiled_catalog) is CompiledReliableCatalog, 'compiled reliable catalog required')
        _keys(catalog, ('schema_version', 'patches', 'actions', 'catalog_sha256'), 'catalog')
        _require(catalog['schema_version'] == CATALOG_VERSION, 'unsupported reliable catalog schema')
        unsigned = {key: value for key, value in catalog.items() if key != 'catalog_sha256'}
        _require(catalog['catalog_sha256'] == compiled_catalog.catalog_sha256
                 and json_sha256(unsigned) == compiled_catalog.catalog_sha256,
                 'catalog content differs from compiled selector binding')
    _integer(requests_used, 'requests used')
    budget = _number(time_budget_s, 'time budget', 0., MAX_BUDGET_S)
    elapsed = _number(elapsed_s, 'elapsed simulated time', 0., budget+TIME_TOLERANCE_S)
    _require(budget > 0, 'positive time budget required')
    _json(snapshot, 'public snapshot')
    patch_ids = sorted(catalog['patches'])
    ready = (type(snapshot) is dict and snapshot.get('current') is True and snapshot.get('status') == 'ready'
             and snapshot.get('projection', {}).get('status') == 'ready' and not snapshot.get('execution_gate')
             and type(snapshot.get('posterior')) is dict and snapshot['posterior'].get('status') == 'ok')
    current, reports, high = None, dict.fromkeys(patch_ids, 0), dict.fromkeys(patch_ids, 0)
    if ready:
        rows = snapshot['posterior'].get('patches')
        _require(type(rows) is dict and set(rows) == set(patch_ids), 'posterior omitted scope')
        current = {pid: rows[pid]['event'] for pid in patch_ids}
        high = high_quality_counts_from_snapshot(snapshot, patch_ids)['counts']
        counter = Counter(r['patch_id'] for r in snapshot['projection']['payload']['reports'])
        reports = {pid: counter.get(pid, 0) for pid in patch_ids}
        _require(reports == high, 'reliable context cannot admit low-q reports')
    costs = {}
    for action in catalog['actions']:
        quote = geometry.nominal_action_costs(action['action_id'], current_node) if current_node is not None else None
        costs[action['action_id']] = None if quote is None else quote['total']
    state = _copy(dict(schema_version=CONTEXT_VERSION, initial_belief=initial_belief, current_belief=current,
        illumination=illumination, remaining_budget_s=max(0., budget-elapsed),
        remaining_requests=MAX_REQUESTS-requests_used, requests_used=requests_used, current_node=current_node,
        current_position_m=list(current_position_m), report_counts=reports, high_quality_report_counts=high,
        pose_attempts=dict(pose_attempts), action_costs=costs, snapshot_ready=ready))
    compiled_catalog._context(state)
    return state


def select_action(catalog, context, policy):
    return CompiledReliableCatalog(catalog).choose(context, policy)


choose_action = select_action
