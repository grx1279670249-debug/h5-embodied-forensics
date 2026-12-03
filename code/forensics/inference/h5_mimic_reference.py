"""Independent Decimal reference for the H5 mimic-prior sensitivity pilot.

No production mimic-prior calculation or quadrature is imported.  Geometry
weights are independently recomputed from the bound source decimals at the
requested precision.  The existing Decimal local enumeration and alpha=1
Gamma Laplace transform are reused without changing their source modules.

The public entry point checks the complete payload and scenario before any
prefix is selected.  Sidecars describe offline assumed reports, not a new
capture or a waiver of the existing provenance gate.  All outputs remain
Decimal strings; this module never clips a posterior or adds epsilon.
"""

from collections import Counter
from decimal import Decimal, DecimalException, localcontext
import hashlib
import json
import re

from .h5_reference import (
    ONE, SOURCE_NAMES, ZERO, _InputError, _ScopeError, _failure,
    _history_has_support, _integral, _keys, _local, _number, _parse, _product,
)


_GEOMETRY_FILE_SHA256 = "7d313da868a2d3572c85ca09b366365cbd2cc7da317af57019a3d79b0f472ee1"
_GEOMETRY_PAYLOAD_SHA256 = "1430a4bf85d6044229b972183de96ac0f48f8624ea0bf0a38fab0fb366980502"
_RATES = frozenset((Decimal("0.01"), Decimal("0.10"), Decimal("0.30")))
_PROFILES = ("area", "priority_tilt", "inverse_priority_tilt")
_SCENARIO_KEYS = {
    "schema_version", "origin", "public_input_sha256", "public_payload_sha256",
    "geometry_sha256", "geometry_payload_sha256", "geometry",
    "column_mimic_probability", "profile", "weights", "extra_residual_correlation",
}
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _canonical_digest(value):
    try:
        encoded = json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise _InputError("value cannot be canonically serialized") from exc
    return hashlib.sha256(encoded).hexdigest()


def _validate_payload(payload, *, complete_geometry=True):
    """Parse all reports even if a caller will request the empty prefix."""
    _keys(payload, {"schema_version", "scope", "prior", "model", "reports"}, "payload")
    if payload["schema_version"] != "h5.offline.v1":
        raise _InputError("unsupported public-payload schema")
    parsed = _parse(payload)
    if complete_geometry and len(parsed[0]) != 144:
        raise _ScopeError("the mimic pilot requires the complete 144-position scope")
    if parsed[4]["column_mimic_probability"] != Decimal("0.10"):
        raise _ScopeError("the source payload must retain column_mimic_probability=0.10")
    if any(_number(report["quality"], "quality") != Decimal("0.80")
           for report in payload["reports"]):
        raise _ScopeError("the mimic pilot requires quality exactly 0.80")
    if any(count > 3 for count in Counter(
            report["patch_id"] for report in payload["reports"]).values()):
        raise _ScopeError("the mimic pilot supports at most three reports per observed position")
    return parsed


def _geometry_weights(rows, profile):
    """Compute from source decimal geometry in the caller's active context."""
    strengths = {}
    for row in rows:
        area = _number(row["area_m2"], "geometry.area_m2")
        overlap = _number(row["priority_overlap"], "geometry.priority_overlap", probability=True)
        multiplier = ONE + overlap
        if profile == "area":
            strength = area
        elif profile == "priority_tilt":
            strength = area * multiplier
        else:
            strength = area / multiplier
        strengths[row["id"]] = strength
    total = sum(strengths.values(), ZERO)
    return {key: value / total for key, value in strengths.items()}


def _validate_scenario(payload, scenario, prefix_length):
    _keys(scenario, _SCENARIO_KEYS, "scenario")
    if scenario["schema_version"] != "h5.mimic.scenario.v1":
        raise _InputError("unsupported mimic scenario schema")
    if scenario["origin"] != "offline_assumed_reports":
        raise _ScopeError("this entry point is restricted to offline_assumed_reports")
    for field in ("public_input_sha256", "public_payload_sha256",
                  "geometry_sha256", "geometry_payload_sha256"):
        if not isinstance(scenario[field], str) or _DIGEST.fullmatch(scenario[field]) is None:
            raise _InputError(f"{field}: expected a lowercase SHA-256 digest")
    if _canonical_digest(payload) != scenario["public_payload_sha256"]:
        raise _InputError("scenario public_payload_sha256 does not match the full payload")
    if scenario["geometry_sha256"] != _GEOMETRY_FILE_SHA256:
        raise _InputError("scenario geometry_sha256 is not the approved source digest")
    if scenario["geometry_payload_sha256"] != _GEOMETRY_PAYLOAD_SHA256:
        raise _InputError("scenario geometry_payload_sha256 is not the approved content digest")
    rate = _number(scenario["column_mimic_probability"], "column_mimic_probability", probability=True)
    if rate not in _RATES:
        raise _ScopeError("the mimic pilot supports column rates 0.01, 0.10, 0.30 only")
    profile = scenario["profile"]
    if profile not in _PROFILES:
        raise _ScopeError("the mimic pilot supports area, priority_tilt, inverse_priority_tilt only")
    if _number(scenario["extra_residual_correlation"], "extra_residual_correlation") != ZERO:
        raise _ScopeError("the mimic pilot fixes extra_residual_correlation=0")

    rows = scenario["geometry"]
    if not isinstance(rows, list) or len(rows) != 144:
        raise _InputError("geometry must contain the complete 144 source rows")
    source_areas = {patch["id"]: patch["area_m2"] for patch in payload["scope"]["patches"]}
    seen = set()
    for row in rows:
        _keys(row, {"id", "area_m2", "priority_overlap"}, "geometry row")
        key = row["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise _InputError("geometry IDs must be nonempty and unique")
        seen.add(key)
        area = _number(row["area_m2"], "geometry.area_m2")
        _number(row["priority_overlap"], "geometry.priority_overlap", probability=True)
        if area <= ZERO or key not in source_areas or row["area_m2"] != source_areas[key]:
            raise _InputError("geometry IDs and original area text must match the complete public scope")
    if seen != set(source_areas) or [row["id"] for row in rows] != sorted(seen):
        raise _InputError("geometry must have exactly the full scope, sorted by ID")
    if _canonical_digest(rows) != _GEOMETRY_PAYLOAD_SHA256:
        raise _InputError("geometry content does not match the approved source decimals")

    supplied = scenario["weights"]
    if not isinstance(supplied, dict) or set(supplied) != seen:
        raise _InputError("weights must cover exactly the complete geometry scope")
    # The serialized sidecar is an 80-digit audit artifact.  Validate it in a
    # separate fixed context, then independently recompute at 60 or 80 below.
    # Reusing its rounded values would weaken the precision comparison.
    with localcontext() as context:
        context.prec = 80
        expected = _geometry_weights(rows, profile)
        supplied_values = {}
        for key in expected:
            value = _number(supplied[key], f"weights.{key}")
            if not ZERO < value < ONE:
                raise _InputError("all complete-scope weights must lie strictly between zero and one")
            if abs(value - expected[key]) > Decimal("1e-75"):
                raise _InputError("serialized weight does not match the declared geometry profile")
            supplied_values[key] = value
        if abs(sum(supplied_values.values(), ZERO) - ONE) > Decimal("1e-75"):
            raise _InputError("serialized complete-scope weights do not sum to one")
    if prefix_length is None:
        prefix_length = len(payload["reports"])
    if type(prefix_length) is not int or not 0 <= prefix_length <= len(payload["reports"]):
        raise _InputError("prefix_length must be an integer between zero and the full report count")
    return rate, rows, profile, prefix_length


def _calculate(payload, mimic_prior, precision):
    areas, structural, pi, beta, model, histories = _parse(payload)
    degraded = model["source_degraded_probability"]
    source_prior = {"normal": ONE - degraded, "degraded": degraded}
    local = {
        source: {key: _local(history, mimic_prior[key], source, model)
                 for key, history in histories.items()}
        for source in SOURCE_NAMES
    }
    # Every custom local prior is strictly between zero and one, so its
    # Boolean support equals that of the original positive column prior.
    if not _history_has_support(histories, structural, pi, source_prior, model):
        return _failure("model_unsupported", "no positive-prior state supports the history", precision)
    branch_evidence, factors, s_factors = {}, {}, {}
    for source in SOURCE_NAMES:
        factors[source] = [(areas[key], *values[0]) for key, values in local[source].items()]
        s_factors[source] = {
            key: (ONE - structural[key]) * values[0][0] + structural[key] * values[0][1]
            for key, values in local[source].items()
        }
        branch_evidence[("S", source)] = _product(s_factors[source].values())
        branch_evidence[("F", source)] = _integral(factors[source], beta)
    if any(value < ZERO or not value.is_finite() for value in branch_evidence.values()):
        return _failure("numerical_failure", "invalid signed-expansion branch evidence", precision)
    weights = {
        (branch, source): (pi if branch == "S" else ONE - pi)
        * source_prior[source] * branch_evidence[(branch, source)]
        for branch in ("S", "F") for source in SOURCE_NAMES
    }
    evidence = sum(weights.values(), ZERO)
    if not evidence.is_finite() or evidence <= ZERO:
        return _failure("numerical_failure", "positive support but nonpositive or nonfinite evidence", precision)

    def combine(s_values, f_values):
        return sum((source_prior[source] * (pi * s_values[source]
                    + (ONE - pi) * f_values[source])
                    for source in SOURCE_NAMES), ZERO) / evidence

    prior_s_zero = _product(ONE - value for value in structural.values())
    s_zero, f_zero = {}, {}
    for source in SOURCE_NAMES:
        absent_likelihood = _product(values[0][0] for values in local[source].values())
        s_zero[source] = prior_s_zero * absent_likelihood
        # Complete scope always has total area one, including patches
        # with no report. It is not the observed-area subtotal.
        f_zero[source] = beta / (beta + ONE) * absent_likelihood
    joint = {f"{branch}_{source}": value / evidence for (branch, source), value in weights.items()}
    global_result = {
        "any_event": ONE - combine(s_zero, f_zero),
        "branch_structural": joint["S_normal"] + joint["S_degraded"],
        "source_degraded": joint["S_degraded"] + joint["F_degraded"],
    }
    patch_results = {}
    for key, area in areas.items():
        s_event, f_event = {}, {}
        s_eligible, f_eligible, s_mimic, f_mimic = {}, {}, {}, {}
        for source in SOURCE_NAMES:
            other_factors = [(areas[other], *values[0])
                             for other, values in local[source].items() if other != key]
            other_s = _product(value for other, value in s_factors[source].items() if other != key)
            if key in histories:
                totals, eligible, mimic = local[source][key]
                s_event[source] = structural[key] * totals[1] * other_s
                f_event[source] = totals[1] * _integral(other_factors, beta, event_area=area)
                for restricted, s_query, f_query in (
                    (eligible, s_eligible, f_eligible), (mimic, s_mimic, f_mimic)
                ):
                    s_query[source] = ((ONE - structural[key]) * restricted[0]
                                       + structural[key] * restricted[1]) * other_s
                    f_query[source] = _integral(other_factors + [(area, *restricted)], beta)
            else:
                s_event[source] = structural[key] * branch_evidence[("S", source)]
                f_event[source] = _integral(factors[source], beta, event_area=area)
        patch_results[key] = {
            "event": combine(s_event, f_event),
            "eligible": combine(s_eligible, f_eligible) if key in histories else model["exposure_probability"],
            "mimic": combine(s_mimic, f_mimic) if key in histories else mimic_prior[key],
        }
    all_probabilities = list(global_result.values()) + list(joint.values())
    all_probabilities.extend(value for result in patch_results.values() for value in result.values())
    if any(not value.is_finite() or not ZERO <= value <= ONE for value in all_probabilities):
        return _failure("numerical_failure", "nonfinite or out-of-range posterior; no clipping applied", precision)
    return {
        "status": "ok",
        "log_evidence": str(evidence.ln()),
        "global": {**{key: str(value) for key, value in global_result.items()},
                   "branch_source": {key: str(value) for key, value in joint.items()}},
        "patches": {key: {name: str(value) for name, value in result.items()}
                    for key, result in patch_results.items()},
        "diagnostics": {"precision": precision, "observed_positions": len(histories),
                        "report_count": len(payload["reports"]),
                        "method": "independent_decimal_mimic_laplace_alpha1"},
    }


def infer_mimic_reference(payload, scenario, *, prefix_length=None, precision=80):
    """Compute one approved offline M-prior sensitivity posterior.

    The raw public-file hash is syntax checked here; the delivery runner
    checks it against the source bytes.  Both canonical payload and reduced
    geometry content hashes are verified by this API itself.
    """
    if type(precision) is not int or precision < 28:
        return _failure("input_error", "precision must be an integer >= 28", precision)
    try:
        with localcontext() as context:
            context.prec = precision
            _validate_payload(payload)
            rate, rows, profile, length = _validate_scenario(payload, scenario, prefix_length)
            weights = _geometry_weights(rows, profile)
            log_absent = (ONE - rate).ln()
            mimic_prior = {key: ONE - (weight * log_absent).exp()
                           for key, weight in weights.items()}
            if any(not ZERO < value < ONE for value in mimic_prior.values()):
                return _failure("numerical_failure", "positive mimic support lost at active precision", precision)
            active_payload = {**payload, "reports": payload["reports"][:length]}
            result = _calculate(active_payload, mimic_prior, precision)
            result["diagnostics"].update({
                "origin": "offline_assumed_reports",
                "full_report_count": len(payload["reports"]),
                "profile": profile,
                "source_column_mimic_probability": payload["model"]["column_mimic_probability"],
                "effective_column_mimic_probability": str(rate),
                "extra_residual_correlation": "0",
                "public_input_sha256": scenario["public_input_sha256"],
                "public_payload_sha256": scenario["public_payload_sha256"],
                "geometry_sha256": _GEOMETRY_FILE_SHA256,
                "geometry_payload_sha256": _GEOMETRY_PAYLOAD_SHA256,
            })
            return result
    except _InputError as exc:
        return _failure("input_error", str(exc), precision)
    except _ScopeError as exc:
        return _failure("out_of_scope", str(exc), precision)
    except (DecimalException, ArithmeticError) as exc:
        return _failure("numerical_failure", f"{type(exc).__name__}: {exc}", precision)


def calculate_reference_with_mimic_probabilities(payload, mimic_probabilities, *, precision=80):
    """Internal algebra probe with a complete strictly positive local M map.

    This is a mathematical test helper, not a scenario/provenance entry
    point.  Decimal objects and original decimal strings are accepted;
    binary floats and missing positions are rejected.  All original area
    fractions and B/E/C priors remain intact.
    """
    if type(precision) is not int or precision < 28:
        return _failure("input_error", "precision must be an integer >= 28", precision)
    try:
        with localcontext() as context:
            context.prec = precision
            areas, _, _, _, _, _ = _validate_payload(payload, complete_geometry=False)
            if not isinstance(mimic_probabilities, dict) or set(mimic_probabilities) != set(areas):
                raise _InputError("mimic_probabilities must cover exactly the complete public scope")
            parsed = {}
            for key, raw in mimic_probabilities.items():
                if not isinstance(raw, (str, Decimal)):
                    raise _InputError("mimic probabilities must be Decimal objects or original decimal strings")
                value = _number(str(raw), f"mimic_probabilities.{key}", probability=True)
                if not ZERO < value < ONE:
                    raise _InputError("all probe mimic probabilities must lie strictly between zero and one")
                parsed[key] = value
            result = _calculate(payload, parsed, precision)
            result["diagnostics"]["origin"] = "internal_algebra_probe"
            return result
    except _InputError as exc:
        return _failure("input_error", str(exc), precision)
    except _ScopeError as exc:
        return _failure("out_of_scope", str(exc), precision)
    except (DecimalException, ArithmeticError) as exc:
        return _failure("numerical_failure", f"{type(exc).__name__}: {exc}", precision)
