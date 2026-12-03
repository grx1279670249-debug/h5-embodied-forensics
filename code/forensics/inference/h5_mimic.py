"""Approved fixed-history M-prior sensitivity, independent of capture admission.

The nine scenarios change only the complete spatial prior of M.  Physical
areas, both B-prior branches, all conditional observation probabilities, and
the shared E/M/C states remain those in the original public payload.  This
module never reads files, private labels, or acquisition metadata.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import warnings
from collections import Counter
from decimal import Decimal, localcontext

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import logsumexp

from .h5_contract import InputError, OutOfScope, decimal_value, validate_payload
from .h5_offline import (
    NumericalFailure, PRIMARY, REFINED, _failure, _history_logs, _log,
    _model_numbers, _number, infer,
)


SCENARIO_SCHEMA = "h5.mimic.scenario.v1"
ORIGIN = "offline_assumed_reports"
GEOMETRY_SHA256 = "7d313da868a2d3572c85ca09b366365cbd2cc7da317af57019a3d79b0f472ee1"
GEOMETRY_PAYLOAD_SHA256 = "1430a4bf85d6044229b972183de96ac0f48f8624ea0bf0a38fab0fb366980502"
PROFILES = ("area", "priority_tilt", "inverse_priority_tilt")
_COLUMN_PROBABILITIES = {Decimal("0.01"), Decimal("0.10"), Decimal("0.30")}
_SCENARIO_FIELDS = {
    "schema_version", "origin", "public_input_sha256", "public_payload_sha256",
    "geometry_sha256", "geometry_payload_sha256", "geometry",
    "column_mimic_probability", "profile", "weights", "extra_residual_correlation",
}


def canonical_payload_sha256(payload):
    """Hash canonical JSON; the runner separately verifies original file bytes."""
    try:
        encoded = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InputError("input cannot be represented by canonical JSON") from exc
    return hashlib.sha256(encoded).hexdigest()


def _pilot_scope(payload, *, complete_geometry=True):
    """Validate full public history before selecting an inference prefix."""
    validate_payload(payload)
    if complete_geometry and len(payload["scope"]["patches"]) != 144:
        raise OutOfScope("the sensitivity pilot requires the complete 144-patch scope")
    counts = Counter(report["patch_id"] for report in payload["reports"])
    if len(counts) > 2 or any(value > 3 for value in counts.values()):
        raise OutOfScope("the pilot supports at most two observed locations and three reports per location")
    if any(decimal_value(report["quality"]) != Decimal("0.80")
           for report in payload["reports"]):
        raise OutOfScope("the sensitivity pilot requires quality exactly 0.80")


def validate_scenario(payload, scenario):
    """Validate the full public payload and sidecar, returning effective priors.

    Full-history content and the approved public geometry content are bound
    here.  The raw original-file digest is checked for syntax only because
    this function has no file access.  The delivery runner must verify it.
    Returned decimal diagnostics are computed at precision 80 independently
    of the floating-point ``expm1`` probabilities used by the main inference.
    """
    _pilot_scope(payload)
    if not isinstance(scenario, dict) or set(scenario) != _SCENARIO_FIELDS:
        raise InputError("scenario sidecar has unexpected or missing fields")
    if scenario["schema_version"] != SCENARIO_SCHEMA:
        raise InputError("unsupported M-prior scenario schema")
    if scenario["origin"] != ORIGIN:
        raise OutOfScope("the M-prior pilot accepts offline_assumed_reports only")
    if scenario["profile"] not in PROFILES:
        raise OutOfScope("unsupported M-prior spatial profile")
    if decimal_value(scenario["extra_residual_correlation"]) != 0:
        raise OutOfScope("this pilot keeps extra residual correlation exactly zero")
    if decimal_value(payload["model"]["column_mimic_probability"]) != Decimal("0.10"):
        raise OutOfScope("the original payload must retain its 0.10 reference M prior")
    column = decimal_value(scenario["column_mimic_probability"])
    if not 0 <= column <= 1:
        raise InputError("column M probability must be in [0,1]")
    if column not in _COLUMN_PROBABILITIES:
        raise OutOfScope("the approved column M-probability grid is 0.01, 0.10, 0.30")
    for name in ("public_input_sha256", "public_payload_sha256",
                 "geometry_sha256", "geometry_payload_sha256"):
        if not isinstance(scenario[name], str) or re.fullmatch(r"[0-9a-f]{64}", scenario[name]) is None:
            raise InputError(f"{name} must be a lowercase SHA-256 digest")
    if scenario["public_payload_sha256"] != canonical_payload_sha256(payload):
        raise InputError("scenario canonical payload hash does not match the complete input")
    if scenario["geometry_sha256"] != GEOMETRY_SHA256:
        raise InputError("scenario must bind the approved original public geometry file")
    geometry = scenario["geometry"]
    if not isinstance(geometry, list) or len(geometry) != 144:
        raise InputError("geometry must contain the complete 144-patch list")
    geometry_ids = []
    for row in geometry:
        if not isinstance(row, dict) or set(row) != {"id", "area_m2", "priority_overlap"}:
            raise InputError("geometry row has unexpected or missing fields")
        if not isinstance(row["id"], str) or not row["id"]:
            raise InputError("geometry ID must be a nonempty string")
        if decimal_value(row["area_m2"]) <= 0:
            raise InputError("geometry areas must be positive")
        overlap = decimal_value(row["priority_overlap"])
        if not 0 <= overlap <= 1:
            raise InputError("geometry overlap must be in [0,1]")
        geometry_ids.append(row["id"])
    if geometry_ids != sorted(set(geometry_ids)):
        raise InputError("geometry IDs must be unique and sorted")
    geometry_digest = canonical_payload_sha256(geometry)
    if (scenario["geometry_payload_sha256"] != geometry_digest
            or geometry_digest != GEOMETRY_PAYLOAD_SHA256):
        raise InputError("geometry content does not match the approved public geometry")
    areas = {row["id"]: row["area_m2"] for row in geometry}
    if {row["id"]: row["area_m2"] for row in payload["scope"]["patches"]} != areas:
        raise InputError("public scope IDs and original area text must match the approved geometry")
    supplied = scenario["weights"]
    if not isinstance(supplied, dict) or set(supplied) != set(areas):
        raise InputError("M weights must cover the complete public partition exactly")
    with localcontext() as context:
        context.prec = 80
        weights = {pid: decimal_value(value, "M weight") for pid, value in supplied.items()}
        if any(not 0 < value < 1 for value in weights.values()):
            raise InputError("all M weights must have positive nonunit support")
        unnormalized = {}
        for row in geometry:
            area, overlap = Decimal(row["area_m2"]), Decimal(row["priority_overlap"])
            factor = 1 + overlap
            unnormalized[row["id"]] = (
                area if scenario["profile"] == "area"
                else area * factor if scenario["profile"] == "priority_tilt"
                else area / factor
            )
        total = sum(unnormalized.values(), Decimal(0))
        if abs(sum(weights.values(), Decimal(0)) - 1) > Decimal("1e-75"):
            raise InputError("M weights must sum to one within the declared Decimal tolerance")
        if any(abs(weights[pid] - mass / total) > Decimal("1e-75")
               for pid, mass in unnormalized.items()):
            raise InputError("M weights do not match the declared public-geometry profile")
        log_zero = (1 - column).ln()
        decimal_mu = {pid: 1 - (log_zero * weight).exp() for pid, weight in weights.items()}
        no_event = Decimal(1)
        for value in decimal_mu.values():
            no_event *= 1 - value
        exactly_one = no_event * sum((value / (1 - value) for value in decimal_mu.values()), Decimal(0))
        decimal_stats = {
            "weight_sum": str(sum(weights.values(), Decimal(0))),
            "reconstructed_column_probability": str(1 - no_event),
            "expected_mimic_count": str(sum(decimal_mu.values(), Decimal(0))),
            "exactly_one_probability": str(exactly_one),
            "at_least_two_probability": str(1 - no_event - exactly_one),
        }
    floating_mu = {
        pid: float(-np.expm1(math.log1p(-float(column)) * _number(supplied[pid])))
        for pid in areas
    }
    if any(not math.isfinite(value) or not 0 < value < 1 for value in floating_mu.values()):
        raise NumericalFailure("floating M-prior calculation erased positive support")
    no_event_float = math.prod(1 - value for value in floating_mu.values())
    exactly_one_float = no_event_float * math.fsum(
        value / (1 - value) for value in floating_mu.values()
    )
    return {
        "column_mimic_probability": str(column),
        "profile": scenario["profile"],
        "weights": dict(supplied),
        "local_probabilities": floating_mu,
        "decimal_local_probabilities": {pid: str(value) for pid, value in decimal_mu.items()},
        "reconstructed_column_probability": 1 - no_event_float,
        "expected_mimic_count": math.fsum(floating_mu.values()),
        "exactly_one_probability": exactly_one_float,
        "at_least_two_probability": 1 - no_event_float - exactly_one_float,
        "weight_sum": math.fsum(float(value) for value in weights.values()),
        "decimal_statistics": decimal_stats,
        "decimal_precision": 80,
        "physical_areas_preserved": True,
        "weights_validated_against_public_geometry": True,
    }


def calculate_with_mimic_probabilities(payload, mimic_probabilities, *, refined=False):
    """Internal mathematical probe with explicit full-scope positive M priors.

    This does not authorize new experimental configurations or provenance
    admission.  It is used for the approved unobserved-weight invariance and
    numerical-support probes.  A smaller complete partition is also allowed
    here for independent full-state enumeration tests, never as a scenario.
    Inputs are decimal text or Decimal values.
    """
    try:
        _pilot_scope(payload, complete_geometry=False)
        if decimal_value(payload["model"]["column_mimic_probability"]) != Decimal("0.10"):
            raise OutOfScope("the original payload must retain its 0.10 reference M prior")
        if type(refined) is not bool:
            raise InputError("refined must be a boolean")
        ids = [row["id"] for row in payload["scope"]["patches"]]
        if not isinstance(mimic_probabilities, dict) or set(mimic_probabilities) != set(ids):
            raise InputError("mathematical M priors must cover the full scope exactly")
        numbers = []
        for pid in ids:
            value = mimic_probabilities[pid]
            if isinstance(value, Decimal):
                value = str(value)
            exact = decimal_value(value, "local M prior")
            if not 0 < exact < 1:
                raise InputError("mathematical M priors must have positive probability and complement")
            numbers.append(_number(value))
        model = _model_numbers(payload["model"])
        result = _calculate_with_mimic(
            payload, _history_logs(payload, model), refined, np.array(numbers, dtype=float),
        )
        if result["diagnostics"].get("underflowed_local_likelihoods", 0):
            raise NumericalFailure("positive local likelihood support was erased during scaling")
    except OutOfScope as exc:
        result = _failure("out_of_scope", str(exc), payload)
    except InputError as exc:
        result = _failure("input_error", str(exc), payload)
    except (ArithmeticError, FloatingPointError, ValueError) as exc:
        result = _failure("numerical_failure", str(exc), payload)
    result["diagnostics"]["mathematical_probe_only"] = True
    result["diagnostics"]["provenance_acceptance"] = False
    return result


def infer_mimic(payload, scenario, *, prefix_length=None, refined=False):
    """Infer an approved M-prior scenario after binding the entire input history."""
    full_count = (len(payload["reports"]) if isinstance(payload, dict)
                  and isinstance(payload.get("reports"), list) else None)
    sensitivity = {
        "origin": scenario.get("origin") if isinstance(scenario, dict) else None,
        "prefix_length": prefix_length,
        "full_report_count": full_count,
        "full_history_validated": False,
        "raw_file_hash_verified_by_inference": False,
        "provenance_acceptance": False,
        "extra_residual_correlation": "0",
    }
    effective = None
    try:
        effective = validate_scenario(payload, scenario)
        if type(refined) is not bool:
            raise InputError("refined must be a boolean")
        length = full_count if prefix_length is None else prefix_length
        if type(length) is not int or not 0 <= length <= full_count:
            raise InputError("prefix_length must be an integer within the full history")
        active_payload = copy.deepcopy(payload)
        active_payload["reports"] = active_payload["reports"][:length]
        centre = (Decimal(scenario["column_mimic_probability"]) == Decimal("0.10")
                  and scenario["profile"] == "area")
        sensitivity.update({
            "prefix_length": length,
            "full_history_validated": True,
            "public_input_sha256": scenario["public_input_sha256"],
            "public_payload_sha256": scenario["public_payload_sha256"],
            "geometry_sha256": scenario["geometry_sha256"],
            "geometry_payload_sha256": scenario["geometry_payload_sha256"],
            "method": "exact_existing_baseline" if centre else "explicit_M_prior_adaptive_gamma",
        })
        if centre:
            result = infer(active_payload, refined=refined)
            # Record the actual baseline arithmetic, whose area normalization
            # uses the untouched original floating physical-area vector.
            rows = active_payload["scope"]["patches"]
            area_values = np.array([_number(row["area_m2"]) for row in rows])
            shares = area_values / math.fsum(area_values)
            baseline_mu = -np.expm1(math.log1p(-0.10) * shares)
            effective["local_probabilities"] = {
                row["id"]: float(value) for row, value in zip(rows, baseline_mu)
            }
            actual_no_event = math.prod(1 - float(value) for value in baseline_mu)
            actual_one = actual_no_event * math.fsum(
                float(value) / (1 - float(value)) for value in baseline_mu
            )
            effective.update({
                "reconstructed_column_probability": 1 - actual_no_event,
                "expected_mimic_count": math.fsum(baseline_mu),
                "exactly_one_probability": actual_one,
                "at_least_two_probability": 1 - actual_no_event - actual_one,
            })
        else:
            model = _model_numbers(active_payload["model"])
            probabilities = np.array([
                effective["local_probabilities"][row["id"]]
                for row in active_payload["scope"]["patches"]
            ], dtype=float)
            result = _calculate_with_mimic(
                active_payload, _history_logs(active_payload, model), refined, probabilities,
            )
            if result["diagnostics"].get("underflowed_local_likelihoods", 0):
                raise NumericalFailure("positive local likelihood support was erased during scaling")
    except OutOfScope as exc:
        result = _failure("out_of_scope", str(exc), payload)
    except InputError as exc:
        result = _failure("input_error", str(exc), payload)
    except (ArithmeticError, FloatingPointError, ValueError) as exc:
        result = _failure("numerical_failure", str(exc), payload)
    result["diagnostics"]["mimic_sensitivity"] = sensitivity
    if effective is not None:
        result["diagnostics"]["effective_mimic_prior"] = effective
    return result


# Adapted from h5_offline._calculate: the sole probabilistic change is the
# explicit M-prior vector above. All integrations and posterior queries match.
def _calculate_with_mimic(payload, history, refined, mu):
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
    # M has its own prior field; the physical area vector `a` above remains
    # untouched and still controls the Gamma branch of B exactly as before.
    if len(mu) != len(ids) or np.any(~np.isfinite(mu)) or np.any(mu <= 0) or np.any(mu >= 1):
        raise NumericalFailure('explicit local M prior lost positive probability or complement')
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

