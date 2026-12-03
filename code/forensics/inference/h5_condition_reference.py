"""Independent Decimal reference for joint visual and condition reports.

Q is parsed here and contributes a separate factor on the same E/M/C states.
No production condition likelihood or aggregation implementation is imported.
The original independent V formula and Gamma(shape=1) Laplace helpers are
reused; all output probabilities and log evidence retain Decimal text.
"""

from decimal import Decimal, DecimalException, Inexact, localcontext

from .h5_reference import (
    ONE, ZERO, SOURCE_NAMES, _InputError, _ScopeError, _failure, _integral,
    _joint_report, _keys, _number, _parse, _product, _report_has_support,
)

Q_OUTCOMES = ("supports_condition", "opposes_condition", "unresolved")


def _parse_condition_model(raw):
    _keys(raw, {"base_table", "mimic_trigger"}, "condition_model")
    trigger = _number(raw["mimic_trigger"], "condition mimic trigger", probability=True)
    _keys(raw["base_table"], set(SOURCE_NAMES), "condition base table")
    table = {}
    for source in SOURCE_NAMES:
        _keys(raw["base_table"][source], {"eligible", "ineligible"}, "condition source row")
        rows = []
        for state in ("ineligible", "eligible"):
            raw_row = raw["base_table"][source][state]
            if not isinstance(raw_row, list) or len(raw_row) != 3:
                raise _InputError("condition rows require three probabilities")
            row = tuple(_number(value, "condition probability", probability=True) for value in raw_row)
            with localcontext() as validation:
                validation.prec = max(100, sum(len(value.as_tuple().digits) for value in row) + 3)
                validation.traps[Inexact] = True
                try:
                    normalized = sum(row, ZERO) == ONE
                except Inexact:
                    normalized = False
            if not normalized:
                raise _InputError("condition probabilities must sum exactly to one")
            rows.append(row)
        table[source] = tuple(rows)
    return {"base_table": table, "mimic_trigger": trigger}


def _condition_probability(outcome, e, m, source, model):
    index = Q_OUTCOMES.index(outcome)
    trigger = model["mimic_trigger"] if m else ZERO
    return ((ONE - trigger) * model["base_table"][source][e][index]
            + (trigger if index == 0 else ZERO))


def _condition_has_support(outcome, e, m, source, model):
    index = Q_OUTCOMES.index(outcome)
    trigger = model["mimic_trigger"] if m else ZERO
    return ((trigger > ZERO and index == 0)
            or (trigger < ONE and model["base_table"][source][e][index] > ZERO))


def _parse_joint(payload):
    _keys(payload, {"schema_version", "visual", "condition_model", "condition_reports"}, "joint input")
    if payload["schema_version"] != "h5.condition_joint.v1":
        raise _InputError("unsupported joint input schema")
    visual = payload["visual"]
    _keys(visual, {"schema_version", "scope", "prior", "model", "reports"}, "visual input")
    if visual["schema_version"] != "h5.offline.v1":
        raise _InputError("unsupported visual input schema")
    areas, structural, pi, beta, v_model, v_histories = _parse(visual)
    q_model = _parse_condition_model(payload["condition_model"])
    if not isinstance(payload["condition_reports"], list):
        raise _InputError("condition_reports must be a list")
    ids = {report["id"] for report in visual["reports"]}
    q_histories = {}
    for report in payload["condition_reports"]:
        _keys(report, {"id", "patch_id", "source_group", "repeat_group", "modality", "quality", "outcome"}, "condition report")
        rid, key = report["id"], report["patch_id"]
        if not isinstance(rid, str) or not rid.strip() or rid in ids:
            raise _InputError("V/Q report IDs must be nonempty and globally unique")
        ids.add(rid)
        if not isinstance(key, str) or key not in areas:
            raise _InputError("condition report patch is outside the declared scope")
        if not isinstance(report["source_group"], str) or not report["source_group"]:
            raise _InputError("condition source group must be nonempty text")
        if report["source_group"] != "visual_0":
            raise _ScopeError("the prototype uses the shared visual_0 source")
        if report["repeat_group"] != "visual_0:" + key:
            raise _InputError("condition repeat_group must identify the same source and patch")
        if report["modality"] != "visual_condition":
            raise _ScopeError("condition reports require visual_condition modality")
        if _number(report["quality"], "condition quality", probability=True) < Decimal("0.80"):
            raise _ScopeError("condition quality must be at least 0.80")
        if report["outcome"] not in Q_OUTCOMES:
            raise _InputError("unknown condition outcome")
        q_histories.setdefault(key, []).append(report["outcome"])
    observed = set(v_histories) | set(q_histories)
    if len(observed) > 2:
        raise _ScopeError("at most two positions in the V/Q union are supported")
    return areas, structural, pi, beta, v_model, q_model, v_histories, q_histories


def _joint_support(observed, v_histories, q_histories, structural, pi, source_prior, v_model, q_model):
    exposure = v_model["exposure_probability"]
    column_mimic = v_model["column_mimic_probability"]
    for source in SOURCE_NAMES:
        if source_prior[source] <= ZERO:
            continue
        supported_b = {}
        for key in observed:
            supported_b[key] = set()
            for b in (0, 1):
                for e in (0, 1):
                    if not (exposure > ZERO if e else exposure < ONE):
                        continue
                    for m in (0, 1):
                        if not (column_mimic > ZERO if m else column_mimic < ONE):
                            continue
                        v_support = all(_report_has_support(r, y, b, e, m, source, v_model)
                                        for r, y in v_histories.get(key, ()))
                        q_support = all(_condition_has_support(q, e, m, source, q_model)
                                        for q in q_histories.get(key, ()))
                        if v_support and q_support:
                            supported_b[key].add(b)
        if pi > ZERO and all((0 in states and structural[key] < ONE)
                             or (1 in states and structural[key] > ZERO)
                             for key, states in supported_b.items()):
            return True
        if pi < ONE and all(supported_b.values()):
            return True
    return False


def _local_joint(v_history, q_history, mimic_probability, source, v_model, q_model):
    totals, eligible, mimic = [ZERO, ZERO], [ZERO, ZERO], [ZERO, ZERO]
    exposure = v_model["exposure_probability"]
    for b in (0, 1):
        for e in (0, 1):
            for m in (0, 1):
                mass = (exposure if e else ONE - exposure)
                mass *= mimic_probability if m else ONE - mimic_probability
                for admitted, outcome in v_history:
                    mass *= _joint_report(admitted, outcome, b, e, m, source, v_model)
                for outcome in q_history:
                    mass *= _condition_probability(outcome, e, m, source, q_model)
                totals[b] += mass
                if e:
                    eligible[b] += mass
                if m:
                    mimic[b] += mass
    return totals, eligible, mimic


def infer_reference(payload, *, precision=80):
    """Return the joint public-input posterior using Decimal finite sums."""
    if type(precision) is not int or precision < 28:
        return _failure("input_error", "precision must be an integer >= 28", precision)
    try:
        with localcontext() as context:
            context.prec = precision
            (areas, structural, pi, beta, model, q_model,
             v_histories, q_histories) = _parse_joint(payload)
            observed = set(v_histories) | set(q_histories)
            # Use scope order, not set order, for reproducible Decimal sums.
            histories = {key: None for key in areas if key in observed}
            mimic_rate = model["column_mimic_probability"]
            if mimic_rate in (ZERO, ONE):
                mimic_prior = {key: mimic_rate for key in areas}
            else:
                log_absent = (ONE - mimic_rate).ln()
                mimic_prior = {key: ONE - (area * log_absent).exp() for key, area in areas.items()}
            degraded = model["source_degraded_probability"]
            source_prior = {"normal": ONE - degraded, "degraded": degraded}
            if not _joint_support(histories, v_histories, q_histories, structural,
                                  pi, source_prior, model, q_model):
                return _failure("model_unsupported", "no prior-supported state supports both V and Q", precision)
            local = {
                source: {key: _local_joint(v_histories.get(key, ()), q_histories.get(key, ()),
                                          mimic_prior[key], source, model, q_model)
                         for key in histories}
                for source in SOURCE_NAMES
            }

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
                return _failure("numerical_failure", "positive support but invalid numerical evidence", precision)

            def combine(s_values, f_values):
                return sum((source_prior[source] * (pi * s_values[source]
                            + (ONE - pi) * f_values[source])
                            for source in SOURCE_NAMES), ZERO) / evidence

            prior_s_zero = _product(ONE - value for value in structural.values())
            s_zero, f_zero = {}, {}
            for source in SOURCE_NAMES:
                absent_likelihood = _product(values[0][0] for values in local[source].values())
                s_zero[source] = prior_s_zero * absent_likelihood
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
            probabilities = list(global_result.values()) + list(joint.values())
            probabilities.extend(value for row in patch_results.values() for value in row.values())
            if any(not value.is_finite() or not ZERO <= value <= ONE for value in probabilities):
                return _failure("numerical_failure", "invalid posterior; no clipping applied", precision)
            return {
                "status": "ok", "log_evidence": str(evidence.ln()),
                "global": {**{key: str(value) for key, value in global_result.items()},
                           "branch_source": {key: str(value) for key, value in joint.items()}},
                "patches": {key: {name: str(value) for name, value in row.items()}
                            for key, row in patch_results.items()},
                "diagnostics": {"precision": precision, "observed_positions": len(histories),
                                "visual_report_count": len(payload["visual"]["reports"]),
                                "condition_report_count": len(payload["condition_reports"]),
                                "report_count": len(payload["visual"]["reports"]) + len(payload["condition_reports"]),
                                "method": "independent_decimal_joint_condition_laplace_alpha1"},
            }
    except _InputError as exc:
        return _failure("input_error", str(exc), precision)
    except _ScopeError as exc:
        return _failure("out_of_scope", str(exc), precision)
    except (DecimalException, ArithmeticError) as exc:
        return _failure("numerical_failure", f"{type(exc).__name__}: {exc}", precision)
