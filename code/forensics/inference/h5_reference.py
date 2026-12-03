"""Independent Decimal reference for the approved H5 offline model.

This module uses no production likelihood or aggregation implementation.  It
enumerates local static B/E/M states and integrates the alpha=1 Gamma branch by
its Laplace transform.  At most two distinct positions may have reports.
All numeric inputs are decimal strings; all reported probabilities and the
log evidence remain strings so 60/80-digit checks do not pass through float.
These calculations are an offline numerical reference, not calibrated claims.
"""

from decimal import Decimal, DecimalException, localcontext


ZERO = Decimal(0)
ONE = Decimal(1)
OUTCOMES = ("buckling_cue", "suspected", "local_no_detection")
SOURCE_NAMES = ("normal", "degraded")


class _InputError(ValueError):
    pass


class _ScopeError(ValueError):
    pass


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise _InputError(f"{label}: fields must be {sorted(expected)}")


def _number(value, label, *, probability=False):
    if not isinstance(value, str):
        raise _InputError(f"{label}: expected an original decimal string")
    try:
        result = Decimal(value)
    except DecimalException as exc:
        raise _InputError(f"{label}: invalid decimal") from exc
    if not result.is_finite():
        raise _InputError(f"{label}: decimal must be finite")
    if probability and not ZERO <= result <= ONE:
        raise _InputError(f"{label}: probability outside [0, 1]")
    return result


def _row(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise _InputError(f"{label}: expected three probabilities")
    row = tuple(_number(v, label, probability=True) for v in value)
    if sum(row, ZERO) != ONE:
        raise _InputError(f"{label}: probabilities must sum to one")
    return row


def _parse(payload):
    _keys(payload, {"schema_version", "scope", "prior", "model", "reports"}, "payload")
    if payload["schema_version"] != "h5.offline.v1":
        raise _ScopeError("unsupported schema_version")
    scope = payload["scope"]
    _keys(scope, {"component_id", "patches"}, "scope")
    if scope["component_id"] != "P2_C1":
        raise _ScopeError("reference scope is P2_C1")
    if not isinstance(scope["patches"], list) or not scope["patches"]:
        raise _InputError("scope.patches must be a nonempty list")
    areas = {}
    for patch in scope["patches"]:
        _keys(patch, {"id", "area_m2"}, "patch")
        key = patch["id"]
        if not isinstance(key, str) or not key or key in areas:
            raise _InputError("patch IDs must be nonempty and unique")
        area = _number(patch["area_m2"], f"{key}.area_m2")
        if area <= ZERO:
            raise _InputError("patch areas must be positive")
        areas[key] = area
    total_area = sum(areas.values(), ZERO)
    areas = {key: value / total_area for key, value in areas.items()}

    prior = payload["prior"]
    _keys(prior, {"structural_probabilities", "mixture_weight", "gamma_shape", "gamma_rate"}, "prior")
    raw_s = prior["structural_probabilities"]
    if not isinstance(raw_s, dict) or set(raw_s) != set(areas):
        raise _InputError("structural probabilities must cover exactly the declared scope")
    structural = {key: _number(raw_s[key], f"prior.{key}", probability=True) for key in areas}
    pi = _number(prior["mixture_weight"], "mixture_weight", probability=True)
    alpha = _number(prior["gamma_shape"], "gamma_shape")
    beta = _number(prior["gamma_rate"], "gamma_rate")
    if alpha <= ZERO or beta <= ZERO:
        raise _InputError("Gamma shape and rate must be positive")
    if alpha != ONE:
        raise _ScopeError("Decimal reference supports gamma_shape=1 only")

    model = payload["model"]
    scalar_names = {
        "exposure_probability", "column_mimic_probability", "source_degraded_probability",
        "false_admission", "false_rejection", "joint_mimic_trigger", "eligible_mimic_trigger",
    }
    _keys(model, scalar_names | {"visual_table", "background"}, "model")
    parsed_model = {key: _number(model[key], key, probability=True) for key in scalar_names}
    parsed_model["background"] = _row(model["background"], "background")
    _keys(model["visual_table"], set(SOURCE_NAMES), "visual_table")
    tables = {}
    for source in SOURCE_NAMES:
        _keys(model["visual_table"][source], {"absent", "present"}, f"visual_table.{source}")
        tables[source] = tuple(
            _row(model["visual_table"][source][state], f"visual_table.{source}.{state}")
            for state in ("absent", "present")
        )
    parsed_model["visual_table"] = tables

    if not isinstance(payload["reports"], list):
        raise _InputError("reports must be a list")
    histories = {}
    report_ids = set()
    for report in payload["reports"]:
        _keys(report, {"id", "patch_id", "source_group", "repeat_group", "modality", "quality", "qualification", "outcome"}, "report")
        rid, key = report["id"], report["patch_id"]
        if not isinstance(rid, str) or not rid or rid in report_ids:
            raise _InputError("report IDs must be nonempty and unique")
        report_ids.add(rid)
        if not isinstance(key, str) or key not in areas:
            raise _InputError("report patch_id is outside declared scope")
        if report["source_group"] != "visual_0" or report["modality"] != "visual":
            raise _ScopeError("reference supports one visual_0 source only")
        if report["repeat_group"] != "visual_0:" + key:
            raise _InputError("repeat_group does not match source and patch")
        quality = _number(report["quality"], "quality", probability=True)
        if quality < Decimal("0.80"):
            raise _ScopeError("qualification model is defined here only for quality >= 0.80")
        if type(report["qualification"]) is not bool:
            raise _InputError("qualification must be a boolean")
        outcome = report["outcome"]
        if report["qualification"]:
            if outcome not in OUTCOMES:
                raise _InputError("admitted report must have a classification outcome")
        elif outcome != "indeterminate":
            raise _InputError("rejected report must be indeterminate")
        histories.setdefault(key, []).append((report["qualification"], outcome))
    if len(histories) > 2:
        raise _ScopeError("closed-form reference supports at most two observed positions")
    return areas, structural, pi, beta, parsed_model, histories


def _product(values):
    result = ONE
    for value in values:
        result *= value
    return result


def _joint_report(admitted, outcome, b, e, m, source, model):
    """Independent construction of one joint (R,Y) likelihood."""
    if e:
        if not admitted:
            return model["false_rejection"]
        index = OUTCOMES.index(outcome)
        extra = model["eligible_mimic_trigger"] if m else ZERO
        base = model["visual_table"][source][b][index]
        classification = (ONE - extra) * base + (extra if index == 0 else ZERO)
        return (ONE - model["false_rejection"]) * classification
    trigger = model["joint_mimic_trigger"] if m else ZERO
    if not admitted:
        return (ONE - trigger) * (ONE - model["false_admission"])
    index = OUTCOMES.index(outcome)
    return ((trigger if index == 0 else ZERO)
            + (ONE - trigger) * model["false_admission"] * model["background"][index])


def _local(history, mimic_probability, source, model):
    """Return L_b, E=1 mass, M=1 mass, summing only after the full history."""
    totals, eligible, mimic = [ZERO, ZERO], [ZERO, ZERO], [ZERO, ZERO]
    exposure = model["exposure_probability"]
    for b in (0, 1):
        for e in (0, 1):
            for m in (0, 1):
                mass = (exposure if e else ONE - exposure)
                mass *= mimic_probability if m else ONE - mimic_probability
                for admitted, outcome in history:
                    mass *= _joint_report(admitted, outcome, b, e, m, source, model)
                totals[b] += mass
                if e:
                    eligible[b] += mass
                if m:
                    mimic[b] += mass
    return totals, eligible, mimic


def _report_has_support(admitted, outcome, b, e, m, source, model):
    """Boolean support, without multiplying possibly tiny probabilities."""
    if e:
        if not admitted:
            return model["false_rejection"] > ZERO
        if model["false_rejection"] == ONE:
            return False
        index = OUTCOMES.index(outcome)
        trigger = model["eligible_mimic_trigger"] if m else ZERO
        return ((trigger > ZERO and index == 0)
                or (trigger < ONE and model["visual_table"][source][b][index] > ZERO))
    trigger = model["joint_mimic_trigger"] if m else ZERO
    if not admitted:
        return trigger < ONE and model["false_admission"] < ONE
    index = OUTCOMES.index(outcome)
    return ((trigger > ZERO and index == 0)
            or (trigger < ONE and model["false_admission"] > ZERO
                and model["background"][index] > ZERO))


def _history_has_support(histories, structural, pi, source_prior, model):
    exposure = model["exposure_probability"]
    column_mimic = model["column_mimic_probability"]
    for source in SOURCE_NAMES:
        if source_prior[source] <= ZERO:
            continue
        supported_b = {}
        for key, history in histories.items():
            supported_b[key] = set()
            for b in (0, 1):
                for e in (0, 1):
                    if not (exposure > ZERO if e else exposure < ONE):
                        continue
                    for m in (0, 1):
                        # Every declared area is positive: the local mimic
                        # prior has exactly the support of the column rate.
                        if not (column_mimic > ZERO if m else column_mimic < ONE):
                            continue
                        if all(_report_has_support(r, y, b, e, m, source, model)
                               for r, y in history):
                            supported_b[key].add(b)
        if pi > ZERO and all(
            (0 in states and structural[key] < ONE)
            or (1 in states and structural[key] > ZERO)
            for key, states in supported_b.items()
        ):
            return True
        if pi < ONE and all(supported_b.values()):
            return True
    return False


def _integral(factors, beta, *, event_area=None):
    """Signed Laplace expansion, optionally with a positive event factor.

    G(t)-G(t+a) is evaluated as beta*a/((beta+t)*(beta+t+a))
    to avoid subtracting two close Laplace values for a queried patch.
    """
    terms = [(ONE, ZERO)]
    for area, l0, l1 in factors:
        expanded = []
        for coefficient, shift in terms:
            if l1:
                expanded.append((coefficient * l1, shift))
            if l0 != l1:
                expanded.append((coefficient * (l0 - l1), shift + area))
        terms = expanded
    result = ZERO
    for coefficient, shift in terms:
        denominator = beta + shift
        transform = beta / denominator if event_area is None else (
            beta * event_area / (denominator * (denominator + event_area))
        )
        result += coefficient * transform
    return result


def _failure(status, message, precision):
    return {"status": status, "log_evidence": None,
            "diagnostics": {"precision": precision, "message": message}}


def infer_reference(payload: dict, *, precision=80) -> dict:
    """Compute the independent alpha=1, k<=2 offline posterior.

    Model parameters and report tables come solely from the public payload.
    A true zero-support history has no posterior. Numerical cancellation is
    reported separately and is never repaired by clipping or adding epsilon.
    """
    if type(precision) is not int or precision < 28:
        return _failure("input_error", "precision must be an integer >= 28", precision)
    try:
        with localcontext() as context:
            context.prec = precision
            areas, structural, pi, beta, model, histories = _parse(payload)
            mimic_rate = model["column_mimic_probability"]
            if mimic_rate in (ZERO, ONE):
                mimic_prior = {key: mimic_rate for key in areas}
            else:
                log_absent = (ONE - mimic_rate).ln()
                mimic_prior = {key: ONE - (area * log_absent).exp() for key, area in areas.items()}
            degraded = model["source_degraded_probability"]
            source_prior = {"normal": ONE - degraded, "degraded": degraded}
            local = {
                source: {key: _local(history, mimic_prior[key], source, model)
                         for key, history in histories.items()}
                for source in SOURCE_NAMES
            }

            # A single shared source must explain every observed patch. Use
            # Boolean support, not a rounded or cancelled integral value.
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
                                "method": "independent_decimal_laplace_alpha1"},
            }
    except _InputError as exc:
        return _failure("input_error", str(exc), precision)
    except _ScopeError as exc:
        return _failure("out_of_scope", str(exc), precision)
    except (DecimalException, ArithmeticError) as exc:
        return _failure("numerical_failure", f"{type(exc).__name__}: {exc}", precision)
