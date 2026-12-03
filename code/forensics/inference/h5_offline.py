"""H5 offline inference: local finite sums and adaptive Gamma integration.

Only public, supplied reports are consumed. No actions are executed, no private
fixture is read, and posterior probabilities are not stopping decisions.
"""
from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad, IntegrationWarning
from scipy.special import logsumexp

from .h5_contract import InputError, OutOfScope, decimal_value, validate_payload


@dataclass(frozen=True)
class IntegrationSettings:
    epsabs: float
    epsrel: float
    limit: int


PRIMARY = IntegrationSettings(1e-12, 1e-10, 200)
REFINED = IntegrationSettings(1e-13, 1e-11, 400)
OUTCOMES = ('buckling_cue', 'suspected', 'local_no_detection')


class NumericalFailure(ArithmeticError):
    pass


def _number(value):
    exact = decimal_value(value)
    number = float(exact)
    if not math.isfinite(number) or (exact != 0 and number == 0):
        raise NumericalFailure('input is not representable as a finite nonzero float')
    if 0 < exact < 1 and number == 1:
        raise NumericalFailure('input rounding erased positive complement support')
    return number


def _model_numbers(model):
    return {k: ([_number(v) for v in value] if k == 'background' else
                {c: {b: [_number(v) for v in row] for b, row in states.items()}
                 for c, states in value.items()} if k == 'visual_table' else _number(value))
            for k, value in model.items()}


def _joint(model, b, e, m, c, qualification, outcome):
    if e:
        reject = model['false_rejection']
        if not qualification:
            return reject
        base = model['visual_table'][('normal', 'degraded')[c]][('absent', 'present')[b]][OUTCOMES.index(outcome)]
        trigger = m * model['eligible_mimic_trigger']
        return (1 - reject) * (trigger * (outcome == 'buckling_cue') + (1 - trigger) * base)
    trigger = m * model['joint_mimic_trigger']
    u = model['false_admission']
    if not qualification:
        return (1 - trigger) * (1 - u)
    return trigger * (outcome == 'buckling_cue') + (1 - trigger) * u * model['background'][OUTCOMES.index(outcome)]


def joint_report_probability(model, *, b, e, m, c, qualification, outcome):
    """Public helper for checking the joint R/Y table at reference quality."""
    return _checked_joint(_model_numbers(model), b, e, m, c, qualification, outcome)


def _checked_joint(model, b, e, m, c, qualification, outcome):
    """Keep analytic positive support separate from floating products."""
    if e:
        v = model['false_rejection']
        h = m * model['eligible_mimic_trigger']
        if not qualification:
            positive_support = v > 0
        else:
            base = model['visual_table'][('normal','degraded')[c]][('absent','present')[b]][OUTCOMES.index(outcome)]
            positive_support = v < 1 and ((h > 0 and outcome == 'buckling_cue') or (h < 1 and base > 0))
    else:
        k = m * model['joint_mimic_trigger']
        u = model['false_admission']
        if not qualification:
            positive_support = k < 1 and u < 1
        else:
            positive_support = (k > 0 and outcome == 'buckling_cue') or (k < 1 and u > 0 and model['background'][OUTCOMES.index(outcome)] > 0)
    value = _joint(model, b, e, m, c, qualification, outcome)
    if value == 0 and positive_support:
        raise NumericalFailure('positive joint report probability underflowed to zero')
    return value


def _log(value):
    return math.log(value) if value > 0 else -math.inf


def _report_logs(report, model):
    values = np.empty((2, 2, 2, 2), dtype=float)  # C, B, E, M
    for c, b, e, m in np.ndindex(values.shape):
        probability = _checked_joint(model, b, e, m, c, report['qualification'], report['outcome'])
        values[c, b, e, m] = _log(probability)
    return values


def _history_logs(payload, model):
    history = {}
    for report in payload['reports']:
        pid = report['patch_id']
        history.setdefault(pid, np.zeros((2, 2, 2, 2), dtype=float))
        history[pid] += _report_logs(report, model)
    return history


def _failure(status, message, payload):
    reports = payload.get('reports') if isinstance(payload, dict) else None
    return {'status': status, 'log_evidence': None, 'global': None, 'patches': None,
            'diagnostics': {'message': message,
                            'report_count': len(reports) if isinstance(reports, list) else None}}


def _calculate(payload, history, refined):
    model = _model_numbers(payload['model'])
    rows = payload['scope']['patches']
    ids = [r['id'] for r in rows]
    areas = np.array([_number(r['area_m2']) for r in rows])
    area_sum = math.fsum(areas)
    if not math.isfinite(area_sum) or area_sum <= 0:
        raise NumericalFailure('invalid floating point total area')
    a = areas / area_sum
    if np.any(a <= 0):
        raise NumericalFailure('area normalization lost positive support')
    s = np.array([_number(payload['prior']['structural_probabilities'][pid]) for pid in ids])
    pi = _number(payload['prior']['mixture_weight'])
    beta = _number(payload['prior']['gamma_rate'])
    pc = np.array([1-model['source_degraded_probability'], model['source_degraded_probability']])
    pe = np.array([1-model['exposure_probability'], model['exposure_probability']])
    r_m = model['column_mimic_probability']
    mu = np.ones(len(ids)) if r_m == 1 else -np.expm1(math.log1p(-r_m) * a)
    if 0 < r_m < 1 and (np.any(mu == 0) or np.any(mu == 1)):
        raise NumericalFailure('floating arithmetic erased a positive local mimic prior or complement')
    observed = [i for i, pid in enumerate(ids) if pid in history]
    raw = np.zeros((len(ids), 2, 2))  # position,C,B
    restricted = {}  # position -> E=1 / M=1 local likelihoods
    for i in observed:
        log_prior = np.array([[_log(pe[e]) + _log((1-mu[i], mu[i])[m]) for m in range(2)] for e in range(2)])
        terms = history[ids[i]] + log_prior[np.newaxis, np.newaxis, :, :]
        raw[i] = logsumexp(terms, axis=(2, 3))
        restricted[i] = (logsumexp(terms[:, :, 1, :], axis=2),
                         logsumexp(terms[:, :, :, 1], axis=2))
    # Support is decided before exponentiating the scaled likelihoods.
    support = False
    for c in range(2):
        if pc[c] == 0:
            continue
        fallback = (1-pi) > 0 and all(np.isfinite(raw[i, c]).any() for i in observed)
        structural = pi > 0 and all(any(np.isfinite(raw[i, c, b]) and (s[i] if b else 1-s[i]) > 0
                                       for b in range(2)) for i in observed)
        support |= fallback or structural
    if not support:
        return _failure('model_unsupported', 'all prior-supported explanations have zero joint likelihood', payload)
    scales = np.max(raw, axis=(1, 2))
    if not np.all(np.isfinite(scales)):
        raise NumericalFailure('non-finite common local scale despite supported history')
    local = np.exp(raw - scales[:, None, None])
    local_queries = {i: tuple(np.exp(r-scales[i]) for r in restricted[i]) for i in observed}
    settings = REFINED if refined else PRIMARY
    integrations = []
    cache = {}

    def integrate(c, replacements=(), extra_event_area=None):
        # All factors are nonnegative; no alternating expansion in main path.
        pairs = {i: tuple(local[i, c]) for i in observed}
        for i, pair in replacements:
            pairs[i] = tuple(pair)
        key = (c, tuple(sorted(pairs.items())), extra_event_area)
        if key in cache:
            return cache[key]
        factors = [(a[i], pair[0], pair[1]) for i, pair in pairs.items()]
        if any(l0 == 0 and l1 == 0 for _, l0, l1 in factors):
            cache[key] = (0., 0.)
            return cache[key]

        def density(x):
            log_value = -x
            lam = x / beta
            for share, l0, l1 in factors:
                decay = math.exp(-share * lam)
                positive = -math.expm1(-share * lam)
                f = l0 * decay + l1 * positive
                if f == 0:
                    return 0.
                log_value += math.log(f)
            if extra_event_area is not None:
                event = -math.expm1(-extra_event_area * lam)
                if event == 0:
                    return 0.
                log_value += math.log(event)
            return math.exp(log_value)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', IntegrationWarning)
            answer = quad(density, 0., np.inf, epsabs=settings.epsabs, epsrel=settings.epsrel,
                          limit=settings.limit, full_output=1)
        value, error, info = answer[:3]
        message = str(answer[3]) if len(answer) > 3 else ''
        record = {'source_state': c, 'value_scaled': value, 'absolute_error_estimate_scaled': error,
                  'neval': int(info.get('neval', 0)), 'subintervals': int(info.get('last', 0)),
                  'message': message, 'warnings': [str(w.message) for w in caught]}
        integrations.append(record)
        if message or caught or not math.isfinite(value) or not math.isfinite(error) or error < 0 or value <= 0:
            raise NumericalFailure(f'integration failed: {record}')
        cache[key] = (value, error)
        return cache[key]

    def structural(c, replacements=()):
        overrides = dict(replacements)
        values = []
        for i in observed if not overrides else sorted(set(observed) | set(overrides)):
            l0, l1 = overrides.get(i, local[i, c])
            values.append((1-s[i])*l0 + s[i]*l1)
        return math.prod(values)

    hs, hf, errf = [], [], []
    for c in range(2):
        hs.append(structural(c))
        value, error = integrate(c) if pc[c] > 0 and pi < 1 else (0., 0.)
        hf.append(value)
        errf.append(error)
    components = np.array([pi*pc[0]*hs[0], pi*pc[1]*hs[1], (1-pi)*pc[0]*hf[0], (1-pi)*pc[1]*hf[1]])
    denominator = math.fsum(components)
    if denominator <= 0 or not math.isfinite(denominator):
        raise NumericalFailure('positive mathematical support but invalid numerical normalizer')
    denominator_error = (1-pi)*float(np.dot(pc, errf))
    weights = components / denominator
    n0s, n0f = [], []
    for c in range(2):
        likelihood_zero = math.prod(local[i, c, 0] for i in observed)
        n0s.append(math.prod(1-s) * likelihood_zero)
        n0f.append(beta/(beta+1) * likelihood_zero)
    no_event = float(np.dot(pc, pi*np.array(n0s)+(1-pi)*np.array(n0f))) / denominator
    global_out = {'any_event': 1-no_event, 'branch_structural': float(weights[0]+weights[1]),
                  'source_degraded': float(weights[1]+weights[3]),
                  'branch_source': dict(zip(('S_normal','S_degraded','F_normal','F_degraded'), map(float,weights)))}
    patches = {}
    max_ratio_error = 0.
    for i, pid in enumerate(ids):
        ns, nf, ef = [], [], []
        for c in range(2):
            # Setting l0=0 restricts this location to B=1 in both branches.
            event_pair = (0., local[i,c,1])
            ns.append(structural(c, ((i, event_pair),)))
            if pc[c] == 0 or pi == 1:
                value, error = 0., 0.
            elif i in observed:
                value, error = integrate(c, ((i, event_pair),))
            else:
                value, error = integrate(c, extra_event_area=float(a[i]))
            nf.append(value); ef.append(error)
        numerator = float(np.dot(pc, pi*np.array(ns)+(1-pi)*np.array(nf)))
        p = numerator/denominator
        numerator_error = (1-pi)*float(np.dot(pc, ef))
        max_ratio_error = max(max_ratio_error, (numerator_error+abs(p)*denominator_error)/denominator)
        result = {'event':p}
        for name, j, unobserved_prior in (('eligible', 0, pe[1]), ('mimic', 1, mu[i])):
            if i not in observed:
                result[name] = float(unobserved_prior)
                continue
            ns, nf, ef = [], [], []
            for c in range(2):
                pair = tuple(local_queries[i][j][c])
                ns.append(structural(c, ((i, pair),)))
                value,error=integrate(c,((i,pair),)) if pc[c] > 0 and pi < 1 else (0.,0.)
                nf.append(value);ef.append(error)
            numerator=float(np.dot(pc,pi*np.array(ns)+(1-pi)*np.array(nf)))
            p=numerator/denominator
            result[name]=p
            err=(1-pi)*float(np.dot(pc,ef))
            max_ratio_error=max(max_ratio_error,(err+abs(p)*denominator_error)/denominator)
        patches[pid]=result
    probabilities = [global_out[k] for k in ('any_event','branch_structural','source_degraded')]
    probabilities += list(global_out['branch_source'].values())
    probabilities += [p for row in patches.values() for p in row.values()]
    if not all(math.isfinite(p) and -1e-12 <= p <= 1+1e-12 for p in probabilities):
        raise NumericalFailure('posterior is non-finite or materially outside [0,1]')
    # Tiny floating-point deviations are retained, never silently clipped.
    return {'status':'ok', 'log_evidence': float(math.fsum(scales)+math.log(denominator)),
            'global':global_out, 'patches':patches,
            'diagnostics': {'report_count':len(payload['reports']), 'observed_locations':len(observed),
                'settings':vars(settings), 'common_log_scale':float(math.fsum(scales)),
                'scaled_evidence':denominator, 'scaled_evidence_error_estimate':denominator_error,
                'max_first_order_posterior_error_estimate':max_ratio_error,
                'error_estimate_is_rigorous_bound':False, 'integration_calls':integrations,
                'underflowed_local_likelihoods':int(np.sum(np.isfinite(raw)&(local==0))),
                'roundoff_outside_unit_interval_count':sum(p<0 or p>1 for p in probabilities)}}


def infer(payload, *, refined=False):
    """Recompute from the complete supplied public history."""
    try:
        validate_payload(payload)
        model = _model_numbers(payload['model'])
        return _calculate(payload, _history_logs(payload, model), refined)
    except OutOfScope as exc:
        return _failure('out_of_scope', str(exc), payload)
    except InputError as exc:
        return _failure('input_error', str(exc), payload)
    except (ArithmeticError, FloatingPointError, ValueError) as exc:
        return _failure('numerical_failure', str(exc), payload)


class OfflineUpdater:
    """Append-only offline history with cached conditional log likelihoods.

    Invalid/out-of-scope attempts remain in the supplied history and block
    subsequent results; there is no silent prefix drop or recovery policy.
    """
    def __init__(self, payload):
        self.payload = copy.deepcopy(payload)
        self._cached = {}
        self._error = None
        try:
            validate_payload(self.payload)
            self._model = _model_numbers(self.payload['model'])
            self._cached = _history_logs(self.payload, self._model)
        except (InputError, OutOfScope, ArithmeticError, ValueError) as exc:
            self._error = exc

    def append(self, report):
        self.payload['reports'].append(copy.deepcopy(report))
        if self._error is None:
            try:
                validate_payload(self.payload)
                pid = report['patch_id']
                self._cached.setdefault(pid, np.zeros((2,2,2,2)))
                self._cached[pid] += _report_logs(report,self._model)
            except (InputError,OutOfScope,ArithmeticError,ValueError) as exc:
                self._error=exc
        return self.result()

    def result(self, *, refined=False):
        if self._error is not None:
            status='out_of_scope' if isinstance(self._error,OutOfScope) else 'input_error' if isinstance(self._error,InputError) else 'numerical_failure'
            return _failure(status,str(self._error),self.payload)
        try:
            return _calculate(self.payload,self._cached,refined)
        except (ArithmeticError,FloatingPointError,ValueError) as exc:
            return _failure('numerical_failure',str(exc),self.payload)
