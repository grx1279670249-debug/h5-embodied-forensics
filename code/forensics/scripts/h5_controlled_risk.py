"""Exact finite-history risk aggregation under one fixed true model G.

This module runs no inference or acquisitions. It scores supplied posteriors
against all 128 supplied true states and uses the same G weights for I0, IM
and IC. Decimal arithmetic, full-state tables and algebraic checks make the
scoring convention inspectable; model-internal risks are not stopping risks.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
import itertools


PROFILES = ('I0', 'IM', 'IC')
SCHEMES = ('empty', 'V', 'VV', 'VQ')
COUNTS = {'empty': 1, 'V': 16, 'VV': 256, 'VQ': 144}
BITS = ('b1', 'e1', 'm1', 'b2', 'e2', 'm2', 'c')
VARIABLES = {'B': ('event', ('b1', 'b2')), 'E': ('eligible', ('e1', 'e2'))}
ZERO = Decimal(0)
ONE = Decimal(1)
TWO = Decimal(2)


def _decimal(value, name, *, probability=False, positive=False):
    if not isinstance(value, (str, Decimal)):
        raise ValueError(name + ': Decimal or decimal text required')
    try:
        result = Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(name + ': invalid decimal') from exc
    if not result.is_finite():
        raise ValueError(name + ': finite value required')
    if probability and not ZERO <= result <= ONE:
        raise ValueError(name + ': probability outside [0,1]')
    if positive and result <= ZERO:
        raise ValueError(name + ': positive value required; no state or history may be dropped')
    return result


def _unique(rows, label):
    if not isinstance(rows, list):
        raise ValueError(label + ': ordered list required')
    answer = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'] or row['id'] in answer:
            raise ValueError(label + ': missing or duplicate identity')
        answer[row['id']] = row
    return answer


def _target_ids(histories, explicit):
    if explicit is None:
        try:
            first = next(h for h in histories if h['scheme'] == 'V')
            explicit = tuple(r['patch_id'] for r in first['payload']['visual']['reports'])
        except (StopIteration, KeyError, TypeError) as exc:
            raise ValueError('provide target_ids in b1/b2 order') from exc
    if not isinstance(explicit, (list, tuple)) or len(explicit) != 2 or any(
            not isinstance(pid, str) or not pid for pid in explicit) or explicit[0] == explicit[1]:
        raise ValueError('exactly two distinct target IDs in b1/b2 order required')
    return tuple(explicit)


def calculate_risks(states, histories, likelihoods, posteriors, *, target_ids=None,
                    precision=80, tolerance='1e-30'):
    """Aggregate all approved finite risks and return JSON-compatible strings.

    Structural incompleteness or invalid probabilities raise ValueError.
    Numerical identity failures remain in the result with ``passed=False``;
    they are never repaired by clipping, renormalizing or dropping records.
    Extra metadata in each posterior is ignored, including profile-specific
    weights: only ``states[*].weight`` and ``likelihoods`` define true G.
    """
    if type(precision) is not int or precision < 30:
        raise ValueError('precision must be an integer of at least 30 digits')
    limit = _decimal(tolerance, 'tolerance', positive=True)
    if limit >= ONE:
        raise ValueError('tolerance must be smaller than one')
    with localcontext() as context:
        context.prec = precision
        return _calculate(states, histories, likelihoods, posteriors,
                          _target_ids(histories, target_ids), precision, limit)


def _calculate(states, histories, likelihoods, posteriors, targets, precision, limit):
    state_map = _unique(states, 'states')
    history_map = _unique(histories, 'histories')
    if len(state_map) != 128 or len(history_map) != 417:
        raise ValueError('complete design requires 128 states and 417 unique histories')
    weights = {}
    patterns = set()
    for sid, state in state_map.items():
        if any(type(state.get(bit)) not in (int, bool) or state[bit] not in (0, 1) for bit in BITS):
            raise ValueError('state must contain all seven binary variables')
        pattern = tuple(int(state[bit]) for bit in BITS)
        if pattern in patterns:
            raise ValueError('duplicate true-state bit pattern')
        patterns.add(pattern)
        weights[sid] = _decimal(state.get('weight'), 'state weight', probability=True, positive=True)
    if patterns != set(itertools.product((0, 1), repeat=7)):
        raise ValueError('all 128 true-state patterns are required')
    if abs(sum(weights.values(), ZERO) - ONE) > limit:
        raise ValueError('true G state weights do not sum to one')

    groups = {scheme: [] for scheme in SCHEMES}
    for hid, history in history_map.items():
        if history.get('scheme') not in groups or 'first_id' not in history or not isinstance(history.get('payload'), dict):
            raise ValueError('history requires known scheme, first_id and public payload')
        groups[history['scheme']].append(hid)
    if {key: len(rows) for key, rows in groups.items()} != COUNTS:
        raise ValueError('history counts must be empty=1, V=16, VV=256, VQ=144')
    empty_id = groups['empty'][0]
    if history_map[empty_id]['first_id'] is not None:
        raise ValueError('empty history has no first V')
    for hid in groups['V']:
        if history_map[hid]['first_id'] not in (None, hid):
            raise ValueError('a first-V history may refer only to itself')
    children = {scheme: {hid: [] for hid in groups['V']} for scheme in ('VV', 'VQ')}
    for scheme in children:
        for hid in groups[scheme]:
            first_id = history_map[hid]['first_id']
            if first_id not in children[scheme]:
                raise ValueError('complete history requires its actual first-V prefix')
            children[scheme][first_id].append(hid)
        expected = 16 if scheme == 'VV' else 9
        if any(len(rows) != expected for rows in children[scheme].values()):
            raise ValueError('each first V must have all VV/VQ extensions')

    if not isinstance(likelihoods, dict) or set(likelihoods) != set(history_map):
        raise ValueError('true G likelihoods must contain every and only declared history')
    probabilities = {}
    for hid, values in likelihoods.items():
        if not isinstance(values, dict) or set(values) != set(state_map):
            raise ValueError('each history requires all 128 true-state likelihoods')
        probabilities[hid] = {sid: _decimal(value, 'true history probability', probability=True, positive=True)
                              for sid, value in values.items()}
    for sid in state_map:
        for scheme, hids in groups.items():
            if abs(sum((probabilities[hid][sid] for hid in hids), ZERO) - ONE) > limit:
                raise ValueError('true history distribution is not normalized within its scheme')
        for scheme in children:
            for first, hids in children[scheme].items():
                if abs(sum((probabilities[hid][sid] for hid in hids), ZERO) - probabilities[first][sid]) > limit:
                    raise ValueError('true complete histories do not marginalize to their first-V prefix')

    if not isinstance(posteriors, dict) or set(posteriors) != set(PROFILES):
        raise ValueError('exactly I0, IM and IC posterior sets are required')
    predictions = {}
    for model in PROFILES:
        rows = posteriors[model]
        if not isinstance(rows, dict) or set(rows) != set(history_map):
            raise ValueError('each posterior model must contain all 417 histories')
        predictions[model] = {}
        for hid, result in rows.items():
            if not isinstance(result, dict) or ('status' in result and result['status'] != 'ok'):
                raise ValueError('failed posterior cannot be scored')
            values = result.get('targets')
            if not isinstance(values, dict) or set(values) != set(targets):
                raise ValueError('posterior must contain exactly both declared targets')
            for pid in targets:
                if not isinstance(values[pid], dict) or not {'event', 'eligible', 'mimic'} <= set(values[pid]):
                    raise ValueError('target posterior queries are incomplete')
                for query in ('event', 'eligible', 'mimic'):
                    _decimal(values[pid][query], 'target posterior ' + query, probability=True)
            predictions[model][hid] = {
                variable: tuple(_decimal(values[pid][query], 'target posterior', probability=True) for pid in targets)
                for variable, (query, _) in VARIABLES.items()}

    evidence = {hid: sum((weights[sid] * probabilities[hid][sid] for sid in state_map), ZERO)
                for hid in history_map}
    state_risks = {}
    total_risks = {}
    for model in PROFILES:
        # Precompute both truth-specific squared losses without using any
        # model-specific state weights or evidence probabilities.
        losses = {hid: {variable: tuple(((p - ZERO) ** 2, (p - ONE) ** 2) for p in values)
                         for variable, values in queries.items()}
                  for hid, queries in predictions[model].items()}
        state_risks[model] = {}
        for sid, state in state_map.items():
            state_risks[model][sid] = {}
            for scheme, hids in groups.items():
                state_risks[model][sid][scheme] = {}
                for variable, (_, truth_bits) in VARIABLES.items():
                    state_risks[model][sid][scheme][variable] = tuple(
                        sum((probabilities[hid][sid] * losses[hid][variable][index][int(state[bit])]
                             for hid in hids), ZERO)
                        for index, bit in enumerate(truth_bits))
        total_risks[model] = {scheme: {variable: tuple(
            sum((weights[sid] * state_risks[model][sid][scheme][variable][i] for sid in state_map), ZERO)
            for i in range(2)) for variable in VARIABLES} for scheme in SCHEMES}

    def pack(values):
        return {'targets': {pid: str(value) for pid, value in zip(targets, values)},
                'mean': str(sum(values, ZERO) / TWO)}

    def pack_schemes(schemes):
        return {scheme: {variable: pack(values) for variable, values in rows.items()}
                for scheme, rows in schemes.items()}

    checks = []
    def identity(name, actual, expected, **metadata):
        residual = actual - expected
        checks.append({'name': name, **metadata, 'actual': str(actual), 'expected': str(expected),
                       'residual': str(residual), 'passed': abs(residual) <= limit})

    def query_identities(name, actual, expected, **metadata):
        for pid, a, b in zip(targets, actual, expected):
            identity(name, a, b, target=pid, **metadata)
        identity(name, sum(actual, ZERO) / TWO, sum(expected, ZERO) / TWO,
                 target='two_target_mean', **metadata)

    for scheme, hids in groups.items():
        for variable in VARIABLES:
            variance = tuple(sum((evidence[hid] * predictions['I0'][hid][variable][i] *
                                  (ONE - predictions['I0'][hid][variable][i]) for hid in hids), ZERO)
                             for i in range(2))
            query_identities('I0_risk_equals_true_posterior_variance', total_risks['I0'][scheme][variable],
                             variance, profile='I0', scheme=scheme, variable=variable)
            for model in ('IM', 'IC'):
                actual = tuple(total_risks[model][scheme][variable][i] - total_risks['I0'][scheme][variable][i]
                               for i in range(2))
                expected = tuple(sum((evidence[hid] * (predictions[model][hid][variable][i] -
                                                       predictions['I0'][hid][variable][i]) ** 2
                                      for hid in hids), ZERO) for i in range(2))
                query_identities('misspecified_excess_risk_equals_squared_posterior_difference', actual, expected,
                                 profile=model, scheme=scheme, variable=variable)
    for prefix, final in (('empty', 'V'), ('V', 'VV'), ('V', 'VQ')):
        for variable in VARIABLES:
            actual = tuple(total_risks['I0'][final][variable][i] - total_risks['I0'][prefix][variable][i]
                           for i in range(2))
            expected = tuple(-sum((evidence[hid] * (predictions['I0'][hid][variable][i] -
                                    predictions['I0'][empty_id if prefix == 'empty' else
                                                       history_map[hid]['first_id']][variable][i]) ** 2
                                   for hid in groups[final]), ZERO) for i in range(2))
            query_identities('I0_prefix_risk_change_equals_negative_squared_update', actual, expected,
                             profile='I0', prefix=prefix, scheme=final, variable=variable)

    profiles = {}
    for model in PROFILES:
        first_target = []
        for pattern in itertools.product((0, 1), repeat=4):
            bits = dict(zip(('b1', 'e1', 'm1', 'c'), pattern))
            sids = [sid for sid, state in state_map.items() if all(state[bit] == value for bit, value in bits.items())]
            mass = sum((weights[sid] for sid in sids), ZERO)
            risks = {scheme: {variable: tuple(
                sum((weights[sid] * state_risks[model][sid][scheme][variable][i] for sid in sids), ZERO) / mass
                for i in range(2)) for variable in VARIABLES} for scheme in SCHEMES}
            first_target.append({**bits, 'true_weight': str(mass), 'state_ids': sids,
                                 'risks': pack_schemes(risks)})
        decomposition = {}
        for scheme in SCHEMES:
            decomposition[scheme] = {}
            for variable, (_, truth_bits) in VARIABLES.items():
                decomposition[scheme][variable] = {}
                for i, (pid, bit) in enumerate(zip(targets, truth_bits)):
                    parts = {}
                    for truth in (0, 1):
                        sids = [sid for sid, state in state_map.items() if state[bit] == truth]
                        mass = sum((weights[sid] for sid in sids), ZERO)
                        contribution = sum((weights[sid] * state_risks[model][sid][scheme][variable][i]
                                            for sid in sids), ZERO)
                        parts[str(truth)] = {'true_weight': str(mass),
                                             'squared_loss': 'p_squared' if truth == 0 else 'one_minus_p_squared',
                                             'conditional_risk': str(contribution / mass),
                                             'weighted_contribution': str(contribution)}
                    decomposition[scheme][variable][pid] = parts
                    identity('truth_decomposition_recovers_target_risk',
                             sum((_decimal(part['weighted_contribution'], 'contribution') for part in parts.values()), ZERO),
                             total_risks[model][scheme][variable][i], profile=model, scheme=scheme,
                             variable=variable, target=pid)
        profiles[model] = {
            'state_risks': [{'state_id': sid, **{bit: int(state[bit]) for bit in BITS},
                             'true_weight': str(weights[sid]), 'risks': pack_schemes(state_risks[model][sid])}
                            for sid, state in state_map.items()],
            'total_risks': pack_schemes(total_risks[model]),
            'first_target_state_summary': first_target,
            'truth_decomposition': decomposition,
        }

    acquisition = {variable: pack(tuple(total_risks['I0']['VQ'][variable][i] -
                                        total_risks['I0']['VV'][variable][i] for i in range(2)))
                   for variable in VARIABLES}
    acquisition_states = [{'state_id': sid, 'true_weight': str(weights[sid]),
                           'difference': {variable: pack(tuple(state_risks['I0'][sid]['VQ'][variable][i] -
                                                               state_risks['I0'][sid]['VV'][variable][i]
                                                               for i in range(2))) for variable in VARIABLES}}
                          for sid in state_map]
    omissions = {}
    for model in ('IM', 'IC'):
        totals = {scheme: {variable: tuple(total_risks[model][scheme][variable][i] -
                                           total_risks['I0'][scheme][variable][i] for i in range(2))
                           for variable in VARIABLES} for scheme in SCHEMES}
        states_out = []
        for sid in state_map:
            differences = {scheme: {variable: tuple(state_risks[model][sid][scheme][variable][i] -
                                                     state_risks['I0'][sid][scheme][variable][i] for i in range(2))
                                     for variable in VARIABLES} for scheme in SCHEMES}
            states_out.append({'state_id': sid, 'true_weight': str(weights[sid]),
                               'difference': pack_schemes(differences)})
        omissions[model] = {'minus': 'I0', 'total_difference': pack_schemes(totals),
                            'state_differences': states_out}
    max_residual = max((abs(_decimal(check['residual'], 'residual')) for check in checks), default=ZERO)
    return {
        'schema_version': 'h5.controlled_risk.v1', 'precision': precision, 'tolerance': str(limit),
        'target_ids': list(targets), 'weighting': 'same_true_G_state_and_history_weights_for_all_profiles',
        'action_executed': False, 'counts': {'states': 128, 'histories': 417, 'profiles': 3,
                                           'by_scheme': {k: len(v) for k, v in groups.items()}},
        'true_state_weight_sum': str(sum(weights.values(), ZERO)),
        'true_history_evidence': {hid: str(value) for hid, value in evidence.items()},
        'profiles': profiles,
        'comparisons': {'I0_acquisition_VQ_minus_VV': {'total_difference': acquisition,
                                                     'state_differences': acquisition_states},
                        'omission_minus_I0': omissions},
        'checks': checks, 'maximum_identity_residual': str(max_residual),
        'passed': all(check['passed'] for check in checks),
        'interpretation': 'finite_success_conditioned_model_risk_not_error_rates_or_stopping_guarantees',
    }
