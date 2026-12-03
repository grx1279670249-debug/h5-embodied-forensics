"""Offline common decision contract. No simulator, inference, IO or model client.

Snapshots are trusted public ledger outputs, not arbitrary backend data. Only
explicitly projected numeric beliefs and neutralized selected reports leave
this boundary. Raw snapshots/configuration/hashes never reach a backend.
"""
from __future__ import annotations

import copy
import math
import time

from forensics.policies.h5_feedback_policy import (
    CompiledCatalog, build_catalog, json_sha256, PolicyInputError,
)


VERSION = 'h5.common_decision.v1'


def require(ok, message):
    if not ok:
        raise PolicyInputError(message)


def probability(value):
    require(type(value) in (int, float) and math.isfinite(value)
            and 0 <= value <= 1, 'invalid probability')
    return value


def belief_view(snapshot, patch_ids):
    require(snapshot.get('current') is True and snapshot.get('status') == 'ready'
            and not snapshot.get('execution_gate')
            and snapshot.get('projection', {}).get('status') == 'ready',
            'current ready snapshot required')
    posterior = snapshot['posterior']
    require(posterior.get('status') == 'ok', 'posterior not ready')
    require(set(posterior['patches']) == set(patch_ids), 'incomplete belief scope')
    g = posterior['global']
    return dict(patches={p: {k: probability(posterior['patches'][p][k])
                            for k in ('event', 'eligible', 'mimic')}
                         for p in sorted(patch_ids)},
                global_probabilities={k: probability(g[k]) for k in
                    ('any_event', 'branch_structural', 'source_degraded')},
                branch_source={k: probability(g['branch_source'][k]) for k in
                    ('S_normal', 'S_degraded', 'F_normal', 'F_degraded')})


def neutral_reports(snapshot, patch_ids):
    """Preserve capture/patch/source dependence, never expose source identities."""
    projection = snapshot['projection']
    selected, reports = projection['selected'], projection['payload']['reports']
    require(len(selected) == len(reports), 'projection cardinality mismatch')
    require([x['report'] for x in selected] == reports, 'projection order/content mismatch')
    captures, output, seen = {}, [], set()
    for item in selected:
        row, unit = item['report'], item['unit']
        require(len(unit) == 4 and len(unit[0]) == 1 and unit[2] == row['patch_id'],
                'unsupported capture/patch relation')
        require(row['patch_id'] in patch_ids and row['source_group'] == 'visual_0'
                and row['modality'] == 'visual', 'unsupported scope/source')
        root = unit[0][0]
        require((root, row['patch_id']) not in seen, 'duplicate capture/patch evidence')
        seen.add((root, row['patch_id']))
        capture = captures.setdefault(root, 'capture_%04d' % (len(captures)+1))
        require(type(row['qualification']) is bool, 'invalid qualification')
        allowed = ('buckling_cue', 'suspected', 'local_no_detection') if row['qualification'] else ('indeterminate',)
        require(row['outcome'] in allowed, 'invalid report outcome')
        q = float(row['quality'])
        probability(q)
        output.append(dict(report_id='report_%05d' % (len(output)+1),
                           capture_id=capture, source_id='visual_0',
                           patch_id=row['patch_id'], quality=q,
                           qualification=row['qualification'], outcome=row['outcome']))
    return output


def reduce_catalog(catalog, limit=255):
    """Geometry-only proposal: fixed8, per-patch best q, then pose diversity.

    Ties use stable action IDs. No world, observation or belief participates.
    This is a proposal for inspection, not a replacement of historical actions.
    """
    CompiledCatalog(catalog)
    require(type(limit) is int and 1 <= limit <= 402, 'invalid candidate limit')
    actions = {a['action_id']: a for a in catalog['actions']}
    selected = set(catalog['fixed8'])
    for pid in sorted(catalog['patches']):
        opportunities = [(r['quality'], a['action_id']) for a in actions.values()
                         for r in a['support'] if r['patch_id'] == pid and r['quality'] > .30]
        if opportunities:
            best = max(q for q, _ in opportunities)
            selected.add(min(aid for q, aid in opportunities if q == best))
    require(len(selected) <= limit, 'limit cannot retain fixed8 and best-q representatives')
    mandatory = sorted(selected)
    while len(selected) < min(limit, len(actions)):
        def rank(aid):
            p = actions[aid]['camera_position_m']
            distance = min(math.dist(p, actions[s]['camera_position_m']) for s in selected)
            return (-distance, aid)
        selected.add(min(set(actions)-selected, key=rank))
    reduced = build_catalog(catalog['patches'], [actions[a] for a in sorted(selected)], catalog['fixed8'])
    return reduced, dict(algorithm='fixed8_best_quality_farthest_position_v1',
                         mandatory_action_ids=mandatory, limit=limit,
                         source_catalog_sha256=catalog['catalog_sha256'],
                         reduced_catalog_sha256=reduced['catalog_sha256'],
                         selection_uses='public_geometry_only')


def make_state(catalog, context, initial_snapshot, snapshot):
    """Build shared rich input from current public engine/ledger records.

    The old strict context validator supplies execution gate semantics. Pending
    inputs publish no stale posterior/report projection and cannot call models.
    """
    selector = CompiledCatalog(catalog)
    gate = selector.choose(context, 'feedback_belief_greedy')
    initial = belief_view(initial_snapshot, catalog['patches'])
    require({p: r['event'] for p, r in initial['patches'].items()} == context['initial_belief'],
            'initial context/snapshot mismatch')
    ready = context['snapshot_ready']
    current = belief_view(snapshot, catalog['patches']) if ready else None
    if ready:
        require({p: r['event'] for p, r in current['patches'].items()} == context['current_belief'],
                'current context/snapshot mismatch')
    facts = neutral_reports(snapshot, catalog['patches']) if ready else []
    if ready:
        counts = {p: 0 for p in catalog['patches']}
        for r in facts:
            counts[r['patch_id']] += 1
        require(counts == {p: context['report_counts'].get(p, 0) for p in counts},
                'capture counts do not match fact history')
    rows = {r['action_id']: r for r in gate['decision_rows']}
    candidates = []
    for a in catalog['actions']:
        r = rows[a['action_id']]
        candidates.append(dict(action_id=a['action_id'], node_id=a['node_id'],
            camera_position_m=copy.deepcopy(a['camera_position_m']), forward=copy.deepcopy(a['forward']),
            support=copy.deepcopy(a['support']), nominal_cost_s=r['nominal_cost_s'],
            eligible=r['eligible'], exclusion_reasons=list(r['reasons']),
            pose_requests_used=r['pose_requests_used']))
    state = dict(schema_version=VERSION, catalog_sha256=catalog['catalog_sha256'],
        task=dict(component_id='P2_C1', completion_rule_enabled=False,
                  patch_areas=copy.deepcopy(catalog['patches'])),
        execution={k: copy.deepcopy(context[k]) for k in ('current_node','current_position_m',
            'remaining_budget_s','requests_used','remaining_requests','illumination')},
        initial_belief=initial, current_belief=current, facts=facts, candidates=candidates,
        gate=dict(call_allowed=gate['status']=='chosen', reason=gate['termination_reason']),
        semantics=dict(quality='nominal geometry is not acquired evidence',
                       captures='distinct captures are not necessarily independent',
                       belief='inferred probabilities, not physical truth',
                       pending='no stale posterior or projection supplied'))
    state['state_sha256'] = json_sha256(state)
    return state


def validate_state(state):
    unsigned = {k: v for k, v in state.items() if k != 'state_sha256'}
    require(state.get('schema_version') == VERSION
            and state.get('state_sha256') == json_sha256(unsigned), 'state identity mismatch')


def validate_response(state, response):
    validate_state(state)
    require(state['gate']['call_allowed'], 'decision gate is closed')
    require(type(response) is dict and 'action_id' in response
            and set(response) <= {'action_id','reason','evidence_refs'}, 'invalid response fields')
    legal = {r['action_id'] for r in state['candidates'] if r['eligible']}
    require(type(response['action_id']) is str and response['action_id'] in legal, 'illegal action')
    if 'reason' in response:
        require(type(response['reason']) is str and len(response['reason']) <= 4096, 'invalid optional reason')
    if 'evidence_refs' in response:
        refs = response['evidence_refs']
        known = {r['report_id'] for r in state['facts']}
        require(type(refs) is list and all(type(r) is str and r in known for r in refs),
                'unknown evidence citation')
    return copy.deepcopy(response)


def rule_response(state, catalog, policy='feedback_belief_greedy'):
    """Existing rule baseline through the same rich state as future backends.

    Extra E/M/C/global fields remain available but are deliberately unused by
    this unchanged B-only heuristic. Selecting with full/reduced catalogs is
    explicit; no historical baseline is silently relabeled.
    """
    validate_state(state)
    require(state['catalog_sha256'] == catalog['catalog_sha256'], 'rule catalog mismatch')
    require(state['gate']['call_allowed'], 'decision gate is closed')
    rows = {r['action_id']: r for r in state['candidates']}
    require(set(rows) == {a['action_id'] for a in catalog['actions']}, 'candidate scope mismatch')
    attempts = {}
    for action in catalog['actions']:
        count = rows[action['action_id']]['pose_requests_used']
        group = action['pose_group_id']
        require(group not in attempts or attempts[group] == count, 'inconsistent repeated-pose counts')
        attempts[group] = count
    counts = {p: 0 for p in catalog['patches']}
    for report in state['facts']:
        counts[report['patch_id']] += 1
    context = dict(schema_version='h5.feedback.context.v1',
        initial_belief={p:r['event'] for p,r in state['initial_belief']['patches'].items()},
        current_belief={p:r['event'] for p,r in state['current_belief']['patches'].items()},
        report_counts=counts, pose_attempts=attempts,
        action_costs={aid:r['nominal_cost_s'] for aid,r in rows.items()}, snapshot_ready=True,
        **copy.deepcopy(state['execution']))
    decision = CompiledCatalog(catalog).choose(context, policy)
    if decision['status'] != 'chosen':
        # In particular fixed8 can stop when its next action is infeasible even
        # though another action is affordable. Do not invent a fallback.
        return dict(status=decision['status'], action_id=None, reason=decision['termination_reason'])
    return validate_response(state, {'action_id':decision['action_id']})


def invoke_once(state, backend):
    """Transport-neutral one attempt, no retries/fallback/execution.

    Backend must enforce its own timeout/cost cap and retain service receipts.
    This local adapter cannot infer API spend; zero is never fabricated.
    """
    validate_state(state)
    if not state['gate']['call_allowed']:
        return dict(status='blocked', backend_called=False, action_id=None,
                    reason=state['gate']['reason'], actual_api_cost=None)
    started = time.perf_counter()
    try:
        response = validate_response(state, backend(copy.deepcopy(state)))
        return dict(status='accepted', backend_called=True, response=response,
                    actual_api_cost=None, latency_s=time.perf_counter()-started)
    except Exception as exc:
        return dict(status='failed', backend_called=True, action_id=None,
                    error_type=type(exc).__name__, actual_api_cost=None,
                    latency_s=time.perf_counter()-started)
