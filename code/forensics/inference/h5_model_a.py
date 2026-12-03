"""CPU float inference for visual Model A, with shared static latent states.

Local histories stay in log space. Each shared-C Gamma branch is integrated as
one nonnegative vector after a branch-specific density rescaling; branch
normalization and final mixing also stay in log space. A displayed float tail
may round to zero only with its finite log probability, positive-support flag
and smallest-subnormal upper bound recorded. Such display values are NEVER
fed back into inference: every call consumes the original complete history.
Loss of integral/normalizer support is instead a numerical failure. Integration
error estimates are diagnostics, not rigorous bounds or calibrated risks.
"""
from __future__ import annotations

import copy
import math
import warnings
from decimal import Decimal, localcontext

import numpy as np
from scipy.integrate import IntegrationWarning, quad_vec
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .h5_contract import InputError, OutOfScope
from .h5_offline import (NumericalFailure, PRIMARY, REFINED, _checked_joint,
                         _model_numbers, _number)
from .h5_model_a_contract import (NOISE_DISTRIBUTIONS, adapt_payload,
                                  probability, quality_fraction,
                                  validate_observation_model, validate_payload)

JOINT_OUTCOMES = ((False, "indeterminate"), (True, "buckling_cue"),
                  (True, "suspected"), (True, "local_no_detection"))
_NEG_INF = -math.inf
_SMALLEST_SUBNORMAL = "4.940656458412465441765687928682213723650598026143247644255856825e-324"


def _log(value):
    return math.log(value) if value > 0 else _NEG_INF


def _rho(quality, illumination):
    f = quality_fraction(quality)
    g = probability(illumination, "illumination")
    with localcontext() as context:
        context.prec = max(100, len(f.as_tuple().digits) + len(g.as_tuple().digits) + 8)
        exact = f * g
    return _number(str(exact))


def _noise(noise):
    if isinstance(noise, str):
        if noise not in NOISE_DISTRIBUTIONS:
            raise InputError("unknown Model A noise setting")
        noise = NOISE_DISTRIBUTIONS[noise]
    if not isinstance(noise, (list, tuple)) or len(noise) != 4:
        raise InputError("four joint noise probabilities required")
    values = [probability(value, "noise probability") for value in noise]
    with localcontext() as context:
        context.prec = max(100, sum(len(value.as_tuple().digits) for value in values) + 4)
        if sum(values) != 1:
            raise InputError("joint noise probabilities must sum exactly to one")
    return np.array([_number(str(value)) for value in values])


def joint_report_probability(model, *, b, e, m, c, qualification, outcome,
                             quality, illumination="1", noise="center"):
    """Check a single complete R/Y kernel; g=0 is mathematical-only."""
    if any(type(bit) not in (bool, int) or bit not in (0, 1) for bit in (b, e, m, c)):
        raise InputError("B/E/M/C must be 0/1")
    if type(qualification) is not bool or (qualification, outcome) not in JOINT_OUTCOMES:
        raise InputError("inconsistent joint report")
    values = _model_numbers(model)
    rho = _rho(quality, illumination)
    background = _noise(noise)[JOINT_OUTCOMES.index((qualification, outcome))]
    reference = _checked_joint(values, int(b), int(e), int(m), int(c), qualification, outcome)
    result = rho * reference + (1 - rho) * background
    if result == 0 and ((rho > 0 and reference > 0) or (rho < 1 and background > 0)):
        raise NumericalFailure("positive Model A kernel lost float support")
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise NumericalFailure("invalid Model A kernel probability")
    return result


def _prepare(payload):
    rows = payload["scope"]["patches"]
    ids = [row["id"] for row in rows]
    index = {key: i for i, key in enumerate(ids)}
    area_values = np.array([_number(row["area_m2"]) for row in rows])
    area = area_values / math.fsum(area_values)
    if not np.all(np.isfinite(area)) or np.any(area <= 0):
        raise NumericalFailure("positive area support lost during normalization")
    structural = np.array([_number(payload["prior"]["structural_probabilities"][key]) for key in ids])
    model = _model_numbers(payload["model"])
    exposure = model["exposure_probability"]
    rate = model["column_mimic_probability"]
    mimic = np.full(len(ids), rate) if rate in (0, 1) else -np.expm1(math.log1p(-rate) * area)
    if 0 < rate < 1 and (np.any(mimic <= 0) or np.any(mimic >= 1)):
        raise NumericalFailure("local mimic prior lost support")
    observed = np.zeros(len(ids), dtype=bool)
    history = np.zeros((len(ids), 2, 2, 2, 2))  # position,C,B,E,M
    obs_model = payload["observation_model"]
    noise = _noise(obs_model["noise_distribution"])
    for report in payload["reports"]:
        i = index[report["patch_id"]]
        observed[i] = True
        category = JOINT_OUTCOMES.index((report["qualification"], report["outcome"]))
        rho = _rho(report["quality"], obs_model["illumination"])
        for c, b, e, m in np.ndindex((2, 2, 2, 2)):
            p_ref = _checked_joint(model, b, e, m, c, report["qualification"], report["outcome"])
            value = rho * p_ref + (1 - rho) * noise[category]
            if value == 0 and ((rho > 0 and p_ref > 0) or (rho < 1 and noise[category] > 0)):
                raise NumericalFailure("positive report kernel lost float support")
            history[i, c, b, e, m] += _log(value)
    raw = np.empty((len(ids), 2, 2))
    eligible = np.empty_like(raw)
    mimic_mass = np.empty_like(raw)
    ineligible = np.empty_like(raw)
    nonmimic_mass = np.empty_like(raw)
    for i in range(len(ids)):
        log_prior = np.array([[_log((1-exposure, exposure)[e]) + _log((1-mimic[i], mimic[i])[m])
                               for m in range(2)] for e in range(2)])
        terms = history[i] + log_prior[None, None, :, :]
        raw[i] = logsumexp(terms, axis=(2, 3))
        eligible[i] = logsumexp(terms[:, :, 1, :], axis=2)
        mimic_mass[i] = logsumexp(terms[:, :, :, 1], axis=2)
        ineligible[i] = logsumexp(terms[:, :, 0, :], axis=2)
        nonmimic_mass[i] = logsumexp(terms[:, :, :, 0], axis=2)
    return ids, area, structural, model, observed, raw, eligible, mimic_mass, mimic, ineligible, nonmimic_mass


def _binary_log_probabilities(log_yes, log_no):
    """Normalize two nonnegative masses without subtracting a large log Z.

Both complements are computed independently; this is a reformulation of the
normalizer, never clipping a probability or adding support. In particular a
near-certain event cannot become 1+epsilon after large log-evidence offsets.
"""
    difference = np.asarray(log_no) - np.asarray(log_yes)
    if np.any(np.isnan(difference)):
        raise NumericalFailure("binary conditional has no positive support")
    return -np.logaddexp(0., difference), -np.logaddexp(0., -difference)


def _query_pairs(log_absent, log_present, raw, eligible, mimic, ineligible, nonmimic):
    yes = np.concatenate((log_present + raw[:, 1],
                          np.logaddexp(log_absent + eligible[:, 0], log_present + eligible[:, 1]),
                          np.logaddexp(log_absent + mimic[:, 0], log_present + mimic[:, 1])))
    no = np.concatenate((log_absent + raw[:, 0],
                         np.logaddexp(log_absent + ineligible[:, 0], log_present + ineligible[:, 1]),
                         np.logaddexp(log_absent + nonmimic[:, 0], log_present + nonmimic[:, 1])))
    positive, negative = _binary_log_probabilities(yes, no)
    log_none = math.fsum(negative[:len(raw)])
    any_probability = -math.expm1(log_none)
    return (np.append(positive, _log(any_probability)),
            np.append(negative, log_none))


def _source_branches(c, area, structural, observed, raw_all, eligible_all,
                     mimic_all, ineligible_all, nonmimic_all, settings):
    """Return log evidence and conditional query vectors for one shared C."""
    n = len(area)
    raw = raw_all[:, c].copy()
    eligible = eligible_all[:, c].copy()
    mimic = mimic_all[:, c].copy()
    ineligible = ineligible_all[:, c].copy()
    nonmimic = nonmimic_all[:, c].copy()
    offsets = np.max(raw, axis=1)
    if np.any(~np.isfinite(offsets)):
        return None
    raw -= offsets[:, None]
    eligible -= offsets[:, None]
    mimic -= offsets[:, None]
    ineligible -= offsets[:, None]
    nonmimic -= offsets[:, None]
    offset = math.fsum(offsets[observed])
    with np.errstate(divide="ignore"):
        log_s = np.log(structural)
        log_not_s = np.log1p(-structural)
    log_ds = np.logaddexp(log_not_s + raw[:, 0], log_s + raw[:, 1])
    if np.all(np.isfinite(log_ds[observed])):
        log_structural = offset + math.fsum(log_ds[observed])
        log_queries_s, log_complements_s = _query_pairs(log_not_s, log_s, raw, eligible, mimic,
                                                       ineligible, nonmimic)
    else:
        log_structural = _NEG_INF
        log_queries_s = log_complements_s = np.full(3*n+1, _NEG_INF)

    def parts(x):
        log_absent = -area * x
        with np.errstate(divide="ignore"):
            log_present = np.log(-np.expm1(log_absent))
        log_d = np.logaddexp(log_absent + raw[:, 0], log_present + raw[:, 1])
        log_density = -x + math.fsum(log_d[observed])
        return log_absent, log_present, log_d, log_density

    # For alpha=rate=1, the density derivative is <= -1+k/x; all
    # interior maxima lie in [0,k], where k is observed position count.
    # A deterministic grid plus bounded refinements supplies only a scaling
    # value, never an approximation to the integral or a latent-state choice.
    k = int(np.sum(observed))
    grid = np.linspace(0., float(max(k, 1)), max(17, 2*k+1))
    grid_logs = [parts(float(x))[3] for x in grid]
    candidates = [(value, float(x)) for value, x in zip(grid_logs, grid) if math.isfinite(value)]
    for j in range(1, len(grid)-1):
        if grid_logs[j] >= grid_logs[j-1] and grid_logs[j] >= grid_logs[j+1]:
            optimum = minimize_scalar(lambda x: -parts(float(x))[3], bounds=(grid[j-1], grid[j+1]),
                                      method="bounded", options={"xatol": 1e-10})
            if optimum.success and math.isfinite(optimum.fun):
                candidates.append((-float(optimum.fun), float(optimum.x)))
    if not candidates:
        raise NumericalFailure("no finite density scale despite positive Gamma support")
    scale, mode = max(candidates)

    def integrand(x):
        log_absent, log_present, log_d, log_density = parts(float(x))
        if not math.isfinite(log_density):
            return np.zeros(3+6*n)
        density = math.exp(log_density-scale)
        if density == 0:
            return np.zeros(3+6*n)
        log_queries, log_complements = _query_pairs(log_absent, log_present, raw, eligible, mimic,
                                                    ineligible, nonmimic)
        result = np.empty(3+6*n)
        result[0] = density
        result[1:] = density * np.exp(np.concatenate((log_queries,log_complements)))
        if not np.all(np.isfinite(result)):
            raise NumericalFailure("nonfinite vector integrand")
        return result

    boundaries = [0.] + ([mode] if mode > 1e-12 else []) + [max(mode, 0.)+32., math.inf]
    total = np.zeros(3+6*n)
    error = 0.
    calls = []
    for left, right in zip(boundaries, boundaries[1:]):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IntegrationWarning)
            values, estimate, info = quad_vec(integrand, left, right, epsabs=settings.epsabs,
                                              epsrel=settings.epsrel, norm="max", limit=settings.limit,
                                              full_output=True)
        if not info.success or caught or not math.isfinite(estimate) or estimate < 0:
            raise NumericalFailure(f"vector integration failed: {info.message}")
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise NumericalFailure("invalid nonnegative integral")
        total += values
        error += float(estimate)
        calls.append({"lower":left, "upper":None if math.isinf(right) else right,
                      "neval":int(info.neval), "error_estimate_scaled":float(estimate),
                      "message":str(info.message)})
    if not math.isfinite(total[0]) or total[0] <= 0:
        raise NumericalFailure("positive Gamma evidence lost support")
    event_possible = np.isfinite(raw[:, 1])
    none_possible = np.isfinite(raw[:, 0])
    possible = np.concatenate((event_possible,
                               np.isfinite(eligible).any(axis=1),
                               np.isfinite(mimic).any(axis=1), [event_possible.any()],
                               none_possible,
                               np.isfinite(ineligible).any(axis=1),
                               np.isfinite(nonmimic).any(axis=1), [False]))
    if np.any(possible & (total[1:] <= 0)):
        raise NumericalFailure("positive Gamma query integral lost support")
    with np.errstate(divide="ignore"):
        log_queries_f, log_complements_f = _binary_log_probabilities(
            np.log(total[1:3*n+2]), np.log(total[3*n+2:]))
    # The whole-column no-event tail can be far below the smallest float
    # even when every local tail is representable. Its Gamma(shape=rate=1)
    # mass is analytic: E[exp(-lambda)] * product_i L_i(B=0) = product/2.
    # Preserve this positive mass in log space instead of declaring the
    # underflowed vector display an impossible event or clipping its value.
    log_f_evidence = offset + scale + math.log(total[0])
    log_f_any_mass = offset + scale + _log(total[3*n+1])
    log_f_none_mass = offset + math.fsum(raw[observed,0]) - math.log(2.)
    log_queries_f[-1], log_complements_f[-1] = _binary_log_probabilities(log_f_any_mass,log_f_none_mass)
    pair_sums = total[1:3*n+2] + total[3*n+2:]
    closure_error = float(np.max(np.abs(pair_sums-total[0])) / total[0])
    if not math.isfinite(closure_error) or closure_error > 1e-10:
        raise NumericalFailure("event/complement integrals do not recover their evidence")
    return {"S": (log_structural, log_queries_s, log_complements_s),
            "F": (log_f_evidence, log_queries_f, log_complements_f),
            "zero_log_likelihood": offset + math.fsum(raw[observed, 0]),
            "diagnostics": {"source_state":c, "local_log_offset":offset,
                            "density_log_scale":scale, "density_scale_location":mode,
                            "scaled_evidence":float(total[0]),
                            "event_complement_relative_closure_error":closure_error,
                            "whole_no_event_evaluation":"analytic_log_Laplace_mass_not_float_tail",
                            "absolute_error_estimate_scaled":error,
                            "relative_error_estimate":error/float(total[0]), "calls":calls}}


def _calculate(payload, refined):
    ids, area, structural, model, observed, raw, eligible, mimic_mass, mimic, ineligible, nonmimic = _prepare(payload)
    n = len(ids)
    pi = _number(payload["prior"]["mixture_weight"])
    pc = (1-model["source_degraded_probability"], model["source_degraded_probability"])
    settings = REFINED if refined else PRIMARY
    source_results = [_source_branches(c, area, structural, observed, raw, eligible, mimic_mass,
                                       ineligible, nonmimic, settings)
                      if pc[c] > 0 else None for c in range(2)]
    names = ("S_normal", "S_degraded", "F_normal", "F_degraded")
    branch_logs, branch_queries, branch_complements = [], [], []
    for branch in ("S", "F"):
        for c in range(2):
            result = source_results[c]
            weight = pi if branch == "S" else 1-pi
            log_evidence, queries, complements = result[branch] if result else (
                _NEG_INF, np.full(3*n+1, _NEG_INF), np.full(3*n+1, _NEG_INF))
            branch_logs.append(_log(weight) + _log(pc[c]) + log_evidence)
            branch_queries.append(queries)
            branch_complements.append(complements)
    branch_logs = np.array(branch_logs)
    log_z = float(logsumexp(branch_logs))
    if not math.isfinite(log_z):
        return _failure("model_unsupported", "no positive-prior explanation supports this history", payload)
    log_weights = np.array([float(_binary_log_probabilities(value,logsumexp(np.delete(branch_logs,i)))[0])
                            for i,value in enumerate(branch_logs)])
    log_queries, log_query_complements = _binary_log_probabilities(
        logsumexp(branch_logs[:, None] + np.array(branch_queries), axis=0),
        logsumexp(branch_logs[:, None] + np.array(branch_complements), axis=0))
    output_underflows = []

    def display(log_value, path):
        if math.isnan(log_value) or log_value > 0:
            raise NumericalFailure("invalid final log probability")
        value = math.exp(log_value)
        if value == 0 and math.isfinite(log_value):
            output_underflows.append({"path":path, "log_probability":float(log_value),
                                      "positive_support":True,
                                      "absolute_rounding_error_upper_bound":_SMALLEST_SUBNORMAL})
        return value

    joint = {name:display(float(value), "global.branch_source."+name) for name, value in zip(names, log_weights)}
    log_no_event = float(log_query_complements[3*n])
    any_event = display(float(log_queries[3*n]), "global.any_event")
    log_structural = float(_binary_log_probabilities(logsumexp(branch_logs[:2]),logsumexp(branch_logs[2:]))[0])
    log_degraded = float(_binary_log_probabilities(logsumexp(branch_logs[[1,3]]),logsumexp(branch_logs[[0,2]]))[0])
    global_out = {"any_event":any_event,
                  "branch_structural":display(log_structural, "global.branch_structural"),
                  "source_degraded":display(log_degraded, "global.source_degraded"),
                  "branch_source":joint}
    patches = {}
    for i, key in enumerate(ids):
        patches[key] = {"event":display(float(log_queries[i]), f"patches.{key}.event"),
                        "eligible":display(float(log_queries[n+i]), f"patches.{key}.eligible"),
                        "mimic":display(float(log_queries[2*n+i]), f"patches.{key}.mimic")}
        if not observed[i]:
            # These local latent variables have no observation and no shared
            # prior; only B can update indirectly through the global branch.
            patches[key]["eligible"] = model["exposure_probability"]
            patches[key]["mimic"] = float(mimic[i])
    values = [any_event, global_out["branch_structural"], global_out["source_degraded"], *joint.values()]
    values += [p for row in patches.values() for p in row.values()]
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in values):
        raise NumericalFailure("nonfinite or materially invalid posterior")
    branch_evidence = {name:None if not math.isfinite(value) else float(value)
                       for name, value in zip(names, branch_logs)}
    branch_posteriors = {name:None if not math.isfinite(value) else float(value)
                         for name, value in zip(names, log_weights)}
    return {"status":"ok", "log_evidence":log_z, "global":global_out, "patches":patches,
            "diagnostics": {"report_count":len(payload["reports"]), "observed_locations":int(observed.sum()),
                            "scope_positions":n, "settings":vars(settings),
                            "positive_support":True, "log_no_event":None if not math.isfinite(log_no_event) else log_no_event,
                            "branch_log_evidence_with_prior":branch_evidence,
                            "branch_log_posterior":branch_posteriors,
                            "output_underflows":output_underflows,
                            "output_underflow_count":len(output_underflows),
                            "output_rounding_upper_bound_per_entry":_SMALLEST_SUBNORMAL,
                            "output_underflows_never_reused":True,
                            "normalization":"paired_event_complement_log_masses_no_clipping",
                            "error_estimate_is_rigorous_bound":False,
                            "integration_calls":[result["diagnostics"] for result in source_results if result],
                            "roundoff_outside_unit_interval_count":sum(p<0 or p>1 for p in values)}}


def _failure(status, message, payload):
    reports = payload.get("reports") if isinstance(payload, dict) else None
    return {"status":status, "log_evidence":None, "global":None, "patches":None,
            "diagnostics":{"message":str(message), "report_count":len(reports) if isinstance(reports,list) else None}}


def infer(payload, *, refined=False):
    """Recompute the complete public visual history, never private states."""
    try:
        if type(refined) is not bool:
            raise InputError("refined must be boolean")
        validate_payload(payload)
        return _calculate(payload, refined)
    except OutOfScope as exc:
        return _failure("out_of_scope", exc, payload)
    except InputError as exc:
        return _failure("input_error", exc, payload)
    except (ArithmeticError, FloatingPointError, ValueError) as exc:
        return _failure("numerical_failure", exc, payload)


class OfflineUpdater:
    """Append-only original-history holder; no displayed posterior feedback."""
    def __init__(self, payload):
        self.payload = copy.deepcopy(payload)

    def append(self, report):
        self.payload["reports"].append(copy.deepcopy(report))
        return self.result()

    def append_batch(self, reports):
        self.payload["reports"].extend(copy.deepcopy(list(reports)))
        return self.result()

    def result(self, *, refined=False):
        return infer(self.payload, refined=refined)
