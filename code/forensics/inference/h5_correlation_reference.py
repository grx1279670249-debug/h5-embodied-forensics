"""Independent Decimal reference for the bounded H5 correlation pilot.

This module does not import the production correlated likelihood or numerical
integrator.  Group likelihoods use category counts and finite rising
factorials, while the production implementation uses sequential log
prediction.  The original independent Decimal parser, single-report model,
Boolean support check and Gamma(shape=1) Laplace transform are reused.

Only the approved r grid, the explicitly assumed q=0.80 condition, at most
two observed positions, and at most three reports in a full declared group
are supported.  A sidecar identifies an offline mathematical comparison; it
does not establish capture provenance or statistical independence.
"""

from collections import Counter
from decimal import Decimal, DecimalException, localcontext
import hashlib
import json
import re

from .h5_reference import (
    ONE,
    OUTCOMES,
    SOURCE_NAMES,
    ZERO,
    _InputError,
    _ScopeError,
    _failure,
    _history_has_support,
    _integral,
    _joint_report,
    _keys,
    _number,
    _parse,
    _product,
)


_GRID = frozenset((ZERO, Decimal("0.2"), Decimal("0.5"), Decimal("0.8")))
_GROUPING_KEYS = {
    "schema_version",
    "origin",
    "public_input_sha256",
    "public_payload_sha256",
    "view",
    "reference_condition",
    "report_groups",
}
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _correlation(value):
    number = _number(value, "r", probability=True)
    if number == ONE:
        raise _InputError("residual correlation r must be in [0, 1)")
    if number not in _GRID:
        raise _ScopeError("the pilot supports r in {0, 0.2, 0.5, 0.8} only")
    return number


def _validate_grouping(payload, grouping, prefix_length):
    """Validate the complete sidecar, without reading outcomes to form groups."""
    _keys(grouping, _GROUPING_KEYS, "grouping")
    if grouping["schema_version"] != "h5.correlation.grouping.v1":
        raise _InputError("unsupported correlation grouping schema")
    if grouping["origin"] != "offline_assumed_reports":
        raise _ScopeError("this entry point is restricted to offline_assumed_reports")
    if grouping["reference_condition"] != "offline_reference_q80":
        raise _ScopeError("the pilot supports offline_reference_q80 only")
    if grouping["view"] not in ("same_condition", "singleton"):
        raise _InputError("unsupported grouping view")
    for field in ("public_input_sha256", "public_payload_sha256"):
        if not isinstance(grouping[field], str) or _DIGEST.fullmatch(grouping[field]) is None:
            raise _InputError(f"{field}: expected a lowercase SHA-256 digest")
    try:
        canonical = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise _InputError("payload cannot be canonically serialized") from exc
    if hashlib.sha256(canonical).hexdigest() != grouping["public_payload_sha256"]:
        raise _InputError("grouping public_payload_sha256 does not match the full payload")

    reports = payload["reports"]
    mapping = grouping["report_groups"]
    if not isinstance(mapping, dict) or set(mapping) != {report["id"] for report in reports}:
        raise _InputError("report_groups must map exactly every full-payload report ID")
    if any(not isinstance(group, str) or not group.strip() for group in mapping.values()):
        raise _InputError("group IDs must be nonempty strings")
    if any(Decimal(report["quality"]) != Decimal("0.80") for report in reports):
        raise _ScopeError("offline_reference_q80 requires quality exactly 0.80")

    # The two directions enforce equivalence, not merely that no group crosses
    # a position.  In same_condition, splitting one source/patch is invalid.
    group_to_condition = {}
    condition_to_group = {}
    group_sizes = Counter()
    for report in reports:
        group = mapping[report["id"]]
        condition = (report["source_group"], report["patch_id"])
        if group in group_to_condition and group_to_condition[group] != condition:
            raise _InputError("a residual group cannot cross sources or positions")
        group_to_condition[group] = condition
        group_sizes[group] += 1
        if grouping["view"] == "same_condition":
            if condition in condition_to_group and condition_to_group[condition] != group:
                raise _InputError("same_condition must combine every report of one source/position")
            condition_to_group[condition] = group
        elif group_sizes[group] != 1:
            raise _InputError("singleton view requires a separate group for each report")
    if any(size > 3 for size in group_sizes.values()):
        raise _ScopeError("the pilot supports at most three reports per full declared group")

    if prefix_length is None:
        prefix_length = len(reports)
    if type(prefix_length) is not int or not 0 <= prefix_length <= len(reports):
        raise _InputError("prefix_length must be an integer between zero and the full report count")
    return mapping, prefix_length


def _count_likelihood(probabilities, categories, correlation):
    """Probability of one ordered sequence; no arrangement-count factor."""
    counts = Counter(categories)
    if not categories:
        return ONE
    if len(categories) == 1:
        return probabilities[categories[0]]
    if any(probabilities[category] == ZERO for category in counts):
        return ZERO
    if correlation == ZERO:
        return _product(probabilities[category] ** count for category, count in sorted(counts.items()))
    tau = (ONE - correlation) / correlation
    numerator = ONE
    for category, count in sorted(counts.items()):
        concentration = tau * probabilities[category]
        numerator *= _product(concentration + offset for offset in range(count))
    denominator = _product(tau + offset for offset in range(len(categories)))
    return numerator / denominator


def local_likelihood_reference(probabilities, categories, r, *, precision=80):
    """Return a Decimal ordered-sequence likelihood from four probabilities.

    Decimal objects and decimal text preserve their original precision.
    Numeric scalar inputs are converted through their decimal text, never by
    Decimal(float).  Float callers therefore check the stated float inputs,
    not an unavailable higher-precision version of those inputs.
    """
    if type(precision) is not int or precision < 28:
        raise _InputError("precision must be an integer >= 28")
    with localcontext() as context:
        context.prec = precision
        correlation = _correlation(r)
        if not isinstance(probabilities, (list, tuple)) or len(probabilities) != 4:
            raise _InputError("four joint-report probabilities are required")
        parsed = []
        for value in probabilities:
            if isinstance(value, bool):
                raise _InputError("joint-report probability cannot be a boolean")
            text = str(value) if not isinstance(value, str) else value
            parsed.append(_number(text, "joint-report probability", probability=True))
        if sum(parsed, ZERO) != ONE:
            raise _InputError("joint-report probabilities must sum to one")
        if not isinstance(categories, (list, tuple)):
            raise _InputError("categories must be an ordered list or tuple")
        if any(type(category) is not int or category not in range(4) for category in categories):
            raise _InputError("categories must be integer indices 0 through 3")
        if len(categories) > 3:
            raise _ScopeError("the pilot kernel supports histories of length at most three")
        return _count_likelihood(tuple(parsed), tuple(categories), correlation)


def _grouped_histories(reports, mapping):
    histories = {}
    for report in reports:
        category = 0 if not report["qualification"] else 1 + OUTCOMES.index(report["outcome"])
        groups = histories.setdefault(report["patch_id"], {})
        groups.setdefault(mapping[report["id"]], []).append(category)
    return histories


def _local_correlated(groups, mimic_probability, source, model, correlation):
    """Sum static E/M only after multiplying all group likelihoods."""
    totals, eligible, mimic = [ZERO, ZERO], [ZERO, ZERO], [ZERO, ZERO]
    exposure = model["exposure_probability"]
    for b in (0, 1):
        for e in (0, 1):
            for m in (0, 1):
                mass = (exposure if e else ONE - exposure)
                mass *= mimic_probability if m else ONE - mimic_probability
                probabilities = (
                    _joint_report(False, "indeterminate", b, e, m, source, model),
                    *(_joint_report(True, outcome, b, e, m, source, model) for outcome in OUTCOMES),
                )
                for categories in groups.values():
                    mass *= _count_likelihood(probabilities, categories, correlation)
                totals[b] += mass
                if e:
                    eligible[b] += mass
                if m:
                    mimic[b] += mass
    return totals, eligible, mimic


def infer_correlated_reference(payload, grouping, *, r="0", prefix_length=None, precision=80):
    """Compute a bounded offline posterior using independent Decimal counts.

    Full input hash, mapping, quality, and group scope are checked before
    prefix truncation.  The sidecar's raw-file digest is syntax checked here;
    the delivery runner checks it against the original source file.
    """
    if type(precision) is not int or precision < 28:
        return _failure("input_error", "precision must be an integer >= 28", precision)
    try:
        with localcontext() as context:
            context.prec = precision
            # Parse the full input first: a prefix never hides invalid input.
            _keys(payload, {"schema_version", "scope", "prior", "model", "reports"}, "payload")
            if payload["schema_version"] != "h5.offline.v1":
                raise _InputError("unsupported public-payload schema")
            areas, structural, pi, beta, model, _ = _parse(payload)
            correlation = _correlation(r)
            mapping, length = _validate_grouping(payload, grouping, prefix_length)
            active_payload = {**payload, "reports": payload["reports"][:length]}
            _, _, _, _, _, histories = _parse(active_payload)
            grouped_histories = _grouped_histories(active_payload["reports"], mapping)

            mimic_rate = model["column_mimic_probability"]
            if mimic_rate in (ZERO, ONE):
                mimic_prior = {key: mimic_rate for key in areas}
            else:
                log_absent = (ONE - mimic_rate).ln()
                mimic_prior = {key: ONE - (area * log_absent).exp() for key, area in areas.items()}
            degraded = model["source_degraded_probability"]
            source_prior = {"normal": ONE - degraded, "degraded": degraded}
            local = {
                source: {
                    key: _local_correlated(groups, mimic_prior[key], source, model, correlation)
                    for key, groups in grouped_histories.items()
                }
                for source in SOURCE_NAMES
            }
            # For the approved finite positive tau, Dirichlet integration
            # preserves the original support on each simplex face exactly.
            if not _history_has_support(histories, structural, pi, source_prior, model):
                return _failure(
                    "model_unsupported", "no positive-prior state supports the history", precision
                )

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
                return _failure(
                    "numerical_failure", "positive support but nonpositive or nonfinite evidence", precision
                )

            def combine(s_values, f_values):
                return sum(
                    (source_prior[source] * (pi * s_values[source] + (ONE - pi) * f_values[source])
                     for source in SOURCE_NAMES), ZERO
                ) / evidence

            prior_s_zero = _product(ONE - value for value in structural.values())
            s_zero, f_zero = {}, {}
            for source in SOURCE_NAMES:
                absent_likelihood = _product(values[0][0] for values in local[source].values())
                s_zero[source] = prior_s_zero * absent_likelihood
                f_zero[source] = beta / (beta + ONE) * absent_likelihood
            joint = {
                f"{branch}_{source}": value / evidence
                for (branch, source), value in weights.items()
            }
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
                    other_factors = [
                        (areas[other], *values[0])
                        for other, values in local[source].items() if other != key
                    ]
                    other_s = _product(
                        value for other, value in s_factors[source].items() if other != key
                    )
                    if key in histories:
                        totals, eligible, mimic = local[source][key]
                        s_event[source] = structural[key] * totals[1] * other_s
                        f_event[source] = totals[1] * _integral(other_factors, beta, event_area=area)
                        for restricted, s_query, f_query in (
                            (eligible, s_eligible, f_eligible), (mimic, s_mimic, f_mimic)
                        ):
                            s_query[source] = (
                                (ONE - structural[key]) * restricted[0]
                                + structural[key] * restricted[1]
                            ) * other_s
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
            all_probabilities.extend(
                value for result in patch_results.values() for value in result.values()
            )
            if any(not value.is_finite() or not ZERO <= value <= ONE for value in all_probabilities):
                return _failure(
                    "numerical_failure", "nonfinite or out-of-range posterior; no clipping applied", precision
                )
            return {
                "status": "ok",
                "log_evidence": str(evidence.ln()),
                "global": {
                    **{key: str(value) for key, value in global_result.items()},
                    "branch_source": {key: str(value) for key, value in joint.items()},
                },
                "patches": {
                    key: {name: str(value) for name, value in result.items()}
                    for key, result in patch_results.items()
                },
                "diagnostics": {
                    "precision": precision,
                    "observed_positions": len(histories),
                    "report_count": length,
                    "full_report_count": len(payload["reports"]),
                    "method": "independent_decimal_count_laplace_alpha1",
                    "origin": "offline_assumed_reports",
                    "grouping_view": grouping["view"],
                    "r": str(correlation),
                    "residual_group_count": len({mapping[report["id"]] for report in active_payload["reports"]}),
                },
            }
    except _InputError as exc:
        return _failure("input_error", str(exc), precision)
    except _ScopeError as exc:
        return _failure("out_of_scope", str(exc), precision)
    except (DecimalException, ArithmeticError) as exc:
        return _failure("numerical_failure", f"{type(exc).__name__}: {exc}", precision)
