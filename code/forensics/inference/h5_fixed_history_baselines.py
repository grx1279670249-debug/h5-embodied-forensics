"""Fixed-history B-only comparators for the frozen visual Model A contract.

All methods retain the complete structural/Gamma-mixture *joint* damage prior.
``independent`` marginalizes E/M/C separately for each report. ``source_mean``
uses the geometric mean of those report likelihoods within each (patch, source)
group; it is a generalized posterior, not a probability model for a history.
``prior`` ignores valid reports and returns the original joint-prior marginals.

No world, observation, private label, stopping rule or old implementation is
modified. Source-ledger deduplication must precede this public input interface.
There is deliberately no persistent E/M/C posterior in the output.
"""
from __future__ import annotations

import math
import warnings
from collections import Counter

import numpy as np
from scipy.integrate import IntegrationWarning, quad_vec
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .h5_contract import InputError, OutOfScope
from .h5_offline import (NumericalFailure, PRIMARY, REFINED, _checked_joint,
                         _model_numbers, _number)
from .h5_model_a import (JOINT_OUTCOMES, _binary_log_probabilities, _noise, _rho)
from .h5_model_a_contract import validate_payload


VERSION = "h5.fixed_history_damage_baseline.v1"
METHODS = ("independent", "source_mean", "prior")
NEG_INF = -math.inf
SMALLEST_SUBNORMAL = "4.940656458412465441765687928682213723650598026143247644255856825e-324"


def _log(x):
    return math.log(x) if x > 0 else NEG_INF


def _validate_method(method):
    if not isinstance(method, str) or method not in METHODS:
        raise InputError("method must be independent, source_mean or prior")


def _prior(payload):
    rows = payload["scope"]["patches"]
    ids = [row["id"] for row in rows]
    values = np.asarray([_number(row["area_m2"]) for row in rows])
    total = math.fsum(values)
    if not math.isfinite(total) or total <= 0:
        raise NumericalFailure("invalid complete-scope area")
    area = values / total
    if np.any(~np.isfinite(area)) or np.any(area <= 0):
        raise NumericalFailure("area normalization lost positive support")
    s = np.asarray([_number(payload["prior"]["structural_probabilities"][pid]) for pid in ids])
    pi = _number(payload["prior"]["mixture_weight"])
    model = _model_numbers(payload["model"])
    rate = model["column_mimic_probability"]
    mu = (np.full(len(ids), rate) if rate in (0, 1)
          else -np.expm1(math.log1p(-rate) * area))
    if 0 < rate < 1 and (np.any(mu <= 0) or np.any(mu >= 1)):
        raise NumericalFailure("local mimic prior lost positive support")
    return ids, area, s, pi, model, mu


def _local_logs(payload, method, ids, model, mimic):
    logs = np.zeros((len(ids), 2))
    if method == "prior":
        return logs
    lookup = {pid: i for i, pid in enumerate(ids)}
    counts = Counter((r["patch_id"], r["source_group"]) for r in payload["reports"])
    pe, pc = model["exposure_probability"], model["source_degraded_probability"]
    observation = payload["observation_model"]
    noise = _noise(observation["noise_distribution"])
    marginal_cache = {}
    terms = [[] for _ in ids]
    for report in payload["reports"]:
        i = lookup[report["patch_id"]]
        category = JOINT_OUTCOMES.index((report["qualification"], report["outcome"]))
        key = (i, category)
        if key not in marginal_cache:
            weights, kernels = [], [[], []]
            for e, m, c in np.ndindex((2, 2, 2)):
                log_weight = (_log((1-pe, pe)[e]) + _log((1-mimic[i], mimic[i])[m])
                              + _log((1-pc, pc)[c]))
                weights.append(log_weight)
                for b in (0, 1):
                    probability = _checked_joint(model, b, e, m, c,
                                                  report["qualification"], report["outcome"])
                    kernels[b].append(log_weight + _log(probability))
            # Normalize the declared nuisance distribution in log arithmetic;
            # this does not condition its weights on the observation.
            log_weight_sum = float(logsumexp(weights))
            marginal_cache[key] = tuple(float(logsumexp(k))-log_weight_sum for k in kernels)
        rho = _rho(report["quality"], observation["illumination"])
        report_logs = tuple(float(np.logaddexp(_log(rho)+reference,
                                               _log(1-rho)+_log(noise[category])))
                            for reference in marginal_cache[key])
        weight = 1 / counts[(report["patch_id"], report["source_group"])] if method == "source_mean" else 1.
        terms[i].append(tuple(weight*x for x in report_logs))
    for i, values in enumerate(terms):
        for b in (0, 1):
            selected = [value[b] for value in values]
            logs[i, b] = NEG_INF if any(x == NEG_INF for x in selected) else math.fsum(selected)
    return logs


def local_log_likelihoods(payload, method="independent"):
    """Return {patch_id: (log L(B=0), log L(B=1))} for all public patches.

Validation errors are raised here. ``infer`` instead returns an explicit status.
Unobserved locations and the prior-only method have the pair (0., 0.).
For source_mean these are weighted potentials, not history likelihoods.
"""
    _validate_method(method)
    validate_payload(payload)
    ids, _, _, _, model, mimic = _prior(payload)
    values = _local_logs(payload, method, ids, model, mimic)
    return {pid: tuple(map(float, values[i])) for i, pid in enumerate(ids)}


def _queries(log_absent, log_present, raw):
    yes, no = _binary_log_probabilities(log_present+raw[:, 1], log_absent+raw[:, 0])
    # Disjoint first-positive events avoid subtracting a near-one no-event
    # probability and preserve very small positive union probabilities.
    prefix = np.empty(len(raw))
    prefix[0] = 0.
    prefix[1:] = np.cumsum(no[:-1])
    any_yes = float(logsumexp(yes+prefix))
    all_no = math.fsum(no)
    any_yes, all_no = _binary_log_probabilities(any_yes, all_no)
    return np.append(yes, any_yes), np.append(no, all_no)


def _structural(s, raw, offset):
    with np.errstate(divide="ignore"):
        log_s, log_not_s = np.log(s), np.log1p(-s)
    factors = np.logaddexp(log_not_s+raw[:, 0], log_s+raw[:, 1])
    if not np.all(np.isfinite(factors)):
        return None
    yes, no = _queries(log_not_s, log_s, raw)
    return offset+math.fsum(factors), yes, no


def _gamma(area, raw, observed, offset, settings):
    n = len(area)

    def parts(x):
        absent = -area*x
        with np.errstate(divide="ignore"):
            present = np.log(-np.expm1(absent))
        factors = np.logaddexp(absent+raw[:, 0], present+raw[:, 1])
        density = -x+math.fsum(factors[observed])
        return absent, present, density

    k = int(observed.sum())
    grid = np.linspace(0., float(max(k, 1)), max(17, 2*k+1))
    heights = [parts(float(x))[2] for x in grid]
    candidates = [(v, float(x)) for v, x in zip(heights, grid) if math.isfinite(v)]
    for j in range(1, len(grid)-1):
        if heights[j] >= heights[j-1] and heights[j] >= heights[j+1]:
            optimum = minimize_scalar(lambda x: -parts(float(x))[2],
                                      bounds=(grid[j-1], grid[j+1]), method="bounded",
                                      options={"xatol": 1e-10})
            if optimum.success and math.isfinite(optimum.fun):
                candidates.append((-float(optimum.fun), float(optimum.x)))
    if not candidates:
        raise NumericalFailure("no finite Gamma density scale")
    scale, mode = max(candidates)
    # The change of variable puts a remote mode near y=1. It is exact and
    # permits one positive vector integral for every B marginal and complement.
    length = max(mode, 1.)

    def integrand(y):
        absent, present, log_density = parts(float(y)*length)
        if not math.isfinite(log_density):
            return np.zeros(2*n+3)
        density = math.exp(log_density-scale)*length
        if density == 0:
            return np.zeros(2*n+3)
        yes, no = _queries(absent, present, raw)
        result = np.concatenate(([density], density*np.exp(yes), density*np.exp(no)))
        if np.any(~np.isfinite(result)):
            raise NumericalFailure("nonfinite Gamma vector integrand")
        return result

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IntegrationWarning)
        total, error, info = quad_vec(integrand, 0., math.inf, epsabs=settings.epsabs,
                                     epsrel=settings.epsrel, norm="max", limit=settings.limit,
                                     full_output=True)
    if not info.success or caught or not math.isfinite(error) or error < 0:
        raise NumericalFailure("Gamma vector integral failed: "+str(info.message))
    if np.any(~np.isfinite(total)) or np.any(total < 0) or total[0] <= 0:
        raise NumericalFailure("invalid nonnegative Gamma integral")
    positive, negative = total[1:n+2], total[n+2:]
    event_possible, absent_possible = np.isfinite(raw[:, 1]), np.isfinite(raw[:, 0])
    if (np.any(event_possible & (positive[:n] <= 0))
            or np.any(absent_possible & (negative[:n] <= 0))
            or (event_possible.any() and positive[n] <= 0)):
        raise NumericalFailure("positive Gamma query support lost in integration")
    closure = float(np.max(np.abs(positive+negative-total[0]))/total[0])
    if not math.isfinite(closure) or closure > 1e-10:
        raise NumericalFailure("Gamma event/complement integrals do not close")
    with np.errstate(divide="ignore"):
        yes, no = _binary_log_probabilities(np.log(positive), np.log(negative))
    log_evidence = offset+scale+math.log(total[0])
    log_any_mass = offset+scale+_log(positive[n])
    # The complete normalized scope has sum(a_i)=1, so the all-zero B prior
    # mass in Gamma(1,1) is E[exp(-lambda)] = 1/2, including unseen locations.
    log_none_mass = offset+math.fsum(raw[:, 0])-math.log(2.)
    yes[-1], no[-1] = _binary_log_probabilities(log_any_mass, log_none_mass)
    return (log_evidence, yes, no), {
        "density_log_scale":scale, "density_scale_location":mode,
        "integration_variable_scale":length, "vector_integrals":1,
        "neval":int(info.neval), "message":str(info.message),
        "scaled_evidence":float(total[0]), "absolute_error_estimate_scaled":float(error),
        "relative_error_estimate":float(error)/float(total[0]),
        "event_complement_relative_closure_error":closure,
        "whole_no_event_evaluation":"analytic_log_Laplace_mass",
    }


def _prior_result(area, s, pi):
    with np.errstate(divide="ignore"):
        log_s, log_not_s = np.log(s), np.log1p(-s)
    s_yes, s_no = _queries(log_not_s, log_s, np.zeros((len(s), 2)))
    fallback_yes = np.append(np.log(area)-np.log1p(area), -math.log(2.))
    fallback_no = np.append(-np.log1p(area), -math.log(2.))
    yes, no = _binary_log_probabilities(
        np.logaddexp(_log(pi)+s_yes, _log(1-pi)+fallback_yes),
        np.logaddexp(_log(pi)+s_no, _log(1-pi)+fallback_no))
    return yes, no, _log(pi), _log(1-pi)


def _result(payload, method, refined):
    ids, area, s, pi, model, mimic = _prior(payload)
    n = len(ids)
    settings = REFINED if refined else PRIMARY
    local = _local_logs(payload, method, ids, model, mimic)
    groups = Counter((r["patch_id"], r["source_group"]) for r in payload["reports"])
    observed = np.asarray([any(pid == key[0] for key in groups) for pid in ids])
    integration = None
    if method == "prior" or not payload["reports"]:
        yes, no, log_s, log_f = _prior_result(area, s, pi)
        log_z, offset = 0., 0.
    else:
        offsets = np.max(local, axis=1)
        if np.any(~np.isfinite(offsets)):
            return _failure("model_unsupported", "a report history has no supported damage state", payload, method)
        raw = local-offsets[:, None]
        offset = math.fsum(offsets)
        structural = _structural(s, raw, offset) if pi > 0 else None
        fallback, integration = _gamma(area, raw, observed, offset, settings) if pi < 1 else (None, None)
        branches = (structural, fallback)
        log_weights = np.asarray([_log(weight)+branch[0] if weight > 0 and branch else NEG_INF
                                  for weight, branch in zip((pi, 1-pi), branches)])
        if not np.isfinite(log_weights).any():
            return _failure("model_unsupported", "no positive-prior branch supports the history", payload, method)
        log_z = float(logsumexp(log_weights))
        branch_yes = np.asarray([branch[1] if branch else np.full(n+1, NEG_INF) for branch in branches])
        branch_no = np.asarray([branch[2] if branch else np.full(n+1, NEG_INF) for branch in branches])
        yes, no = _binary_log_probabilities(logsumexp(log_weights[:, None]+branch_yes, axis=0),
                                             logsumexp(log_weights[:, None]+branch_no, axis=0))
        log_s, log_f = _binary_log_probabilities(*log_weights)
    underflows = []

    def display(value, path):
        value = float(value)
        if math.isnan(value) or value > 0:
            raise NumericalFailure("invalid normalized log probability")
        result = math.exp(value)
        if result == 0 and math.isfinite(value):
            underflows.append({"path":path, "log_probability":value, "positive_support":True,
                               "absolute_rounding_error_upper_bound":SMALLEST_SUBNORMAL})
        return result

    def serialized_log(value):
        return float(value) if math.isfinite(value) else None

    patches = {pid:{"event":display(yes[i], f"patches.{pid}.event")} for i, pid in enumerate(ids)}
    logs = {"global":{"any_event":serialized_log(yes[n]), "no_event":serialized_log(no[n]),
                       "branch_structural":serialized_log(log_s), "branch_fallback":serialized_log(log_f)},
            "patches":{pid:{"event":serialized_log(yes[i]), "no_event":serialized_log(no[i])}
                       for i, pid in enumerate(ids)}}
    semantics = {"independent":"independent_report_marginal_likelihood",
                 "source_mean":"group_geometric_mean_potential_not_history_evidence",
                 "prior":"prior_only_no_report_likelihood"}[method]
    return {"schema_version":VERSION, "method":method, "status":"ok",
            "global":{"any_event":display(yes[n], "global.any_event"),
                      "branch_structural":display(log_s, "global.branch_structural")},
            "patches":patches,
            "log_evidence":log_z if method == "independent" else None,
            "diagnostics":{"report_count":len(payload["reports"]), "scope_positions":n,
                "observed_locations":int(observed.sum()), "nuisance_marginalization":"E/M/C separately for each report",
                "persistent_nuisance_posterior":False, "joint_damage_prior_preserved":True,
                "likelihood_semantics":semantics, "log_normalizer":log_z,
                "local_log_offset":offset, "log_probabilities":logs, "zero_probability_log_encoding":None,
                "group_counts":[{"patch_id":pid, "source_group":source, "count":count,
                                  "report_weight":1/count if method == "source_mean" else (0. if method == "prior" else 1.)}
                                 for (pid, source), count in sorted(groups.items())],
                "settings":vars(settings), "integration":integration,
                "normalization":"paired_log_masses_no_clipping", "output_underflows":underflows,
                "output_underflows_never_reused":True, "error_estimate_is_rigorous_bound":False}}


def _failure(status, message, payload, method):
    reports = payload.get("reports") if isinstance(payload, dict) else None
    return {"schema_version":VERSION, "method":method, "status":status, "global":None,
            "patches":None, "log_evidence":None,
            "diagnostics":{"message":str(message), "report_count":len(reports) if isinstance(reports,list) else None}}


def infer(payload, method="independent", refined=False):
    """Compute B marginals from one complete validated, public Model A history."""
    try:
        _validate_method(method)
        if type(refined) is not bool:
            raise InputError("refined must be boolean")
        validate_payload(payload)
        return _result(payload, method, refined)
    except OutOfScope as exc:
        return _failure("out_of_scope", exc, payload, method)
    except InputError as exc:
        return _failure("input_error", exc, payload, method)
    except (ArithmeticError, FloatingPointError, ValueError) as exc:
        return _failure("numerical_failure", exc, payload, method)
