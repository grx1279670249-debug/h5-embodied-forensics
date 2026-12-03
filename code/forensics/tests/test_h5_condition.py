"""Finite-scene and information-boundary checks for the joint V/Q updater."""
import copy
import itertools
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from forensics.inference import h5_condition, h5_offline
from forensics.inference.h5_contract import InputError, OutOfScope


_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/h5_offline_v1/public/case_0001.json"
_VISUAL_MODEL = json.loads(_FIXTURE.read_text())["model"]
_Q_ROWS = {
    (1, 0, 0): (0.80, 0.10, 0.10),
    (0, 0, 0): (0.10, 0.80, 0.10),
    (1, 0, 1): (0.60, 0.20, 0.20),
    (0, 0, 1): (0.20, 0.60, 0.20),
    (1, 1, 0): (0.90, 0.05, 0.05),
    (0, 1, 0): (0.55, 0.40, 0.05),
    (1, 1, 1): (0.80, 0.10, 0.10),
    (0, 1, 1): (0.60, 0.30, 0.10),
}


def _vreport(index, pid="p0", category=1):
    return {
        "id": f"v{index}", "patch_id": pid, "source_group": "visual_0",
        "repeat_group": "visual_0:" + pid, "modality": "visual", "quality": "0.80",
        "qualification": category != 0,
        "outcome": ("indeterminate", "buckling_cue", "suspected", "local_no_detection")[category],
    }


def _qreport(index, pid="p0", category=0):
    return {
        "id": f"q{index}", "patch_id": pid, "source_group": "visual_0",
        "repeat_group": "visual_0:" + pid, "modality": "visual_condition", "quality": "0.80",
        "outcome": h5_condition.Q_OUTCOMES[category],
    }


def _payload(v=(), q=(), n=2):
    areas = ["1"] if n == 1 else ["0.25", "0.75"] if n == 2 else ["1"] * n
    structural = ["0.5"] if n == 1 else ["0.2", "0.375"] if n == 2 else ["0.1"] * n
    return {
        "schema_version": "h5.condition_joint.v1",
        "visual": {
            "schema_version": "h5.offline.v1",
            "scope": {"component_id": "P2_C1", "patches": [
                {"id": f"p{i}", "area_m2": area} for i, area in enumerate(areas)]},
            "prior": {
                "structural_probabilities": {f"p{i}": p for i, p in enumerate(structural)},
                "mixture_weight": "0.5", "gamma_shape": "1", "gamma_rate": "1",
            },
            "model": copy.deepcopy(_VISUAL_MODEL),
            "reports": [_vreport(j, f"p{i}", category)
                        for j, (i, category) in enumerate(v)],
        },
        "condition_model": copy.deepcopy(h5_condition.CENTRE_CONDITION_MODEL),
        "condition_reports": [_qreport(j, f"p{i}", category)
                              for j, (i, category) in enumerate(q)],
    }


def _probability_queries(result):
    assert result["status"] == "ok", result
    values = {"global." + key: value for key, value in result["global"].items()
              if key != "branch_source"}
    values.update({"branch." + key: value for key, value in result["global"]["branch_source"].items()})
    values.update({f"{pid}.{key}": value for pid, row in result["patches"].items()
                   for key, value in row.items()})
    return values


def _oracle(v, q):
    """Enumerate all scene states, with an analytic integrated B prior.

    These independent explicit tables do not call either updater's local
    likelihood, history aggregation, finite-sum or integration helpers.
    """
    areas, structural = (0.25, 0.75), (0.2, 0.375)
    vtable = (((0.02, 0.05, 0.93), (0.90, 0.05, 0.05)),
              ((0.10, 0.15, 0.75), (0.60, 0.15, 0.25)))
    mimic = [1 - 0.9 ** a for a in areas]
    numerators = {"global.any_event": 0., "global.branch_structural": 0.,
                  "global.source_degraded": 0.}
    numerators.update({"branch." + z + "_" + c: 0.
                       for z in ("S", "F") for c in ("normal", "degraded")})
    numerators.update({f"p{i}.{name}": 0. for i in range(2)
                       for name in ("event", "eligible", "mimic")})
    denominator = 0.
    for branch, source in itertools.product((0, 1), repeat=2):
        for bs, es, ms in itertools.product(itertools.product((0, 1), repeat=2), repeat=3):
            if branch == 0:
                pb = math.prod(p if b else 1 - p for p, b in zip(structural, bs))
            else:
                absent = sum(a for a, b in zip(areas, bs) if not b)
                present = [a for a, b in zip(areas, bs) if b]
                pb = sum((-1) ** sum(bits) / (1 + absent + sum(
                    a for a, take in zip(present, bits) if take))
                    for bits in itertools.product((0, 1), repeat=len(present)))
            weight = 0.5 * (0.1 if source else 0.9) * pb
            weight *= math.prod(0.55 if e else 0.45 for e in es)
            weight *= math.prod(p if m else 1 - p for p, m in zip(mimic, ms))
            for i, category in v:
                if es[i]:
                    if category == 0:
                        likelihood = 0.1
                    else:
                        row = vtable[source][bs[i]]
                        likelihood = 0.9 * ((0.8 * (category == 1) + 0.2 * row[category - 1])
                                            if ms[i] else row[category - 1])
                else:
                    trigger = 0.5 if ms[i] else 0.
                    likelihood = ((1 - trigger) * 0.95 if category == 0 else
                                  trigger * (category == 1) +
                                  (1 - trigger) * 0.05 * (0.1, 0.8, 0.1)[category - 1])
                weight *= likelihood
            for i, category in q:
                weight *= _Q_ROWS[es[i], ms[i], source][category]
            denominator += weight
            numerators["global.any_event"] += weight * any(bs)
            numerators["global.branch_structural"] += weight * (branch == 0)
            numerators["global.source_degraded"] += weight * source
            numerators["branch." + ("S", "F")[branch] + "_" + ("normal", "degraded")[source]] += weight
            for i in range(2):
                for name, state in (("event", bs[i]), ("eligible", es[i]), ("mimic", ms[i])):
                    numerators[f"p{i}.{name}"] += weight * state
    return math.log(denominator), {key: value / denominator for key, value in numerators.items()}


@pytest.mark.parametrize("state,row", _Q_ROWS.items())
def test_complete_centre_table_has_approved_rows_and_no_b_argument(state, row):
    e, m, c = state
    actual = [h5_condition.condition_probability(h5_condition.CENTRE_CONDITION_MODEL,
                                                 e=e, m=m, c=c, outcome=y)
              for y in h5_condition.Q_OUTCOMES]
    assert actual == pytest.approx(row, rel=0, abs=1e-15)
    assert math.fsum(actual) == pytest.approx(1, rel=0, abs=1e-15)


@pytest.mark.parametrize("h", ("0", "1"))
def test_trigger_endpoints_preserve_zero_support(h):
    model = copy.deepcopy(h5_condition.CENTRE_CONDITION_MODEL)
    model["mimic_trigger"] = h
    for e, m, c in itertools.product((0, 1), repeat=3):
        actual = [h5_condition.condition_probability(model, e=e, m=m, c=c, outcome=y)
                  for y in h5_condition.Q_OUTCOMES]
        base = _Q_ROWS[e, 0, c]
        assert actual == pytest.approx((1., 0., 0.) if h == "1" and m else base, rel=0, abs=1e-15)


@pytest.mark.parametrize("v,q", (
    (((0, 1),), ((0, 0),)),
    (((0, 0),), ((0, 1),)),
    (((0, 3),), ((1, 2),)),
    (((0, 1), (1, 1)), ((0, 1), (1, 0))),
    ((), ((0, 0), (1, 2))),
))
def test_joint_inference_matches_independent_complete_state_enumeration(v, q):
    payload = _payload(v, q)
    before = copy.deepcopy(payload)
    expected_log, expected_queries = _oracle(v, q)
    for refined in (False, True):
        result = h5_condition.infer(payload, refined=refined)
        assert _probability_queries(result) == pytest.approx(expected_queries, rel=0, abs=1e-10)
        assert result["log_evidence"] == pytest.approx(expected_log, rel=0, abs=1e-10)
        assert result["diagnostics"]["report_count"] == len(v) + len(q)
        assert result["diagnostics"]["visual_report_count"] == len(v)
        assert result["diagnostics"]["condition_report_count"] == len(q)
        assert result["diagnostics"]["observed_locations"] == len({i for i, _ in (*v, *q)})
    assert payload == before


@pytest.mark.parametrize("v", ((), ((0, 1),), ((0, 1), (1, 3))))
def test_no_q_uses_exact_old_numerical_path(v):
    payload = _payload(v)
    for refined in (False, True):
        old = h5_offline.infer(payload["visual"], refined=refined)
        new = h5_condition.infer(payload, refined=refined)
        for key in ("status", "global", "patches", "log_evidence"):
            assert new[key] == old[key]
        assert new["diagnostics"]["condition_report_count"] == 0


def test_q_only_preserves_every_event_and_branch_prior_but_can_update_shared_states():
    empty = _payload(n=2)
    before = h5_condition.infer(empty)
    payload = _payload(q=((0, 0), (1, 2)), n=2)
    after = h5_condition.infer(payload)
    assert after["status"] == "ok", after
    for pid in before["patches"]:
        assert after["patches"][pid]["event"] == pytest.approx(before["patches"][pid]["event"], abs=1e-12)
    for key in ("any_event", "branch_structural"):
        assert after["global"][key] == pytest.approx(before["global"][key], abs=1e-12)
    assert after["patches"]["p0"]["eligible"] != pytest.approx(before["patches"]["p0"]["eligible"])
    assert after["global"]["source_degraded"] != pytest.approx(before["global"]["source_degraded"])


def test_q_outcomes_restore_old_evidence_and_query_numerators_not_average_posteriors():
    payload = _payload(v=((0, 1), (1, 3)))
    before = h5_condition.infer(payload)
    results = []
    for cats in itertools.product(range(3), repeat=2):
        trial = copy.deepcopy(payload)
        trial["condition_reports"] = [_qreport(i, f"p{i}", cat) for i, cat in enumerate(cats)]
        results.append(h5_condition.infer(trial))
    evidence = math.fsum(math.exp(row["log_evidence"]) for row in results)
    assert math.log(evidence) == pytest.approx(before["log_evidence"], abs=1e-12)
    before_queries = _probability_queries(before)
    result_queries = [_probability_queries(row) for row in results]
    for key, expected in before_queries.items():
        numerator = math.fsum(math.exp(row["log_evidence"]) * queries[key]
                             for row, queries in zip(results, result_queries))
        assert numerator / evidence == pytest.approx(expected, rel=0, abs=1e-12)


def test_no_information_channel_preserves_posteriors_and_known_evidence_shift():
    payload = _payload(v=((0, 1), (1, 0)), q=((0, 0), (1, 2)))
    before_payload = copy.deepcopy(payload)
    before_payload["condition_reports"] = []
    before = h5_condition.infer(before_payload)
    payload["condition_model"]["mimic_trigger"] = "0"
    for rows in payload["condition_model"]["base_table"].values():
        for state in rows:
            rows[state] = ["0.80", "0.10", "0.10"]
    after = h5_condition.infer(payload)
    assert _probability_queries(after) == pytest.approx(_probability_queries(before), rel=0, abs=1e-12)
    assert after["log_evidence"] - math.log(0.8 * 0.1) == pytest.approx(before["log_evidence"], abs=1e-12)


def test_equal_rows_remain_indistinguishable_for_q_histories():
    for sequence in itertools.product(h5_condition.Q_OUTCOMES, repeat=3):
        likelihoods = []
        for e, m, c in ((1, 0, 0), (1, 1, 1)):
            likelihoods.append(math.prod(h5_condition.condition_probability(
                h5_condition.CENTRE_CONDITION_MODEL, e=e, m=m, c=c, outcome=y) for y in sequence))
        assert likelihoods[0] == likelihoods[1]


def test_support_is_checked_jointly_not_separately_for_v_and_q():
    payload = _payload(v=((0, 0),), q=((0, 0),), n=1)
    payload["visual"]["model"].update(false_rejection="0", false_admission="0",
                                      joint_mimic_trigger="0", column_mimic_probability="0")
    payload["condition_model"]["mimic_trigger"] = "0"
    for rows in payload["condition_model"]["base_table"].values():
        rows.update(eligible=["1", "0", "0"], ineligible=["0", "1", "0"])
    v_only, q_only = copy.deepcopy(payload), copy.deepcopy(payload)
    v_only["condition_reports"] = []
    q_only["visual"]["reports"] = []
    assert h5_condition.infer(v_only)["status"] == "ok"
    assert h5_condition.infer(q_only)["status"] == "ok"
    result = h5_condition.infer(payload)
    assert result["status"] == "model_unsupported", result
    assert result["log_evidence"] is None
    assert result["diagnostics"]["report_count"] == 2


def test_global_zero_support_is_not_silently_treated_as_uninformative():
    payload = _payload(q=((0, 2),))
    payload["condition_model"]["mimic_trigger"] = "0"
    for rows in payload["condition_model"]["base_table"].values():
        for state in rows:
            rows[state] = ["1", "0", "0"]
    result = h5_condition.infer(payload)
    assert result["status"] == "model_unsupported", result
    assert result["global"] is None
    assert result["diagnostics"]["condition_report_count"] == 1


def test_trigger_one_excludes_mimic_explanations_for_non_supporting_q():
    payload = _payload(q=((0, 1),))
    payload["condition_model"]["mimic_trigger"] = "1"
    result = h5_condition.infer(payload)
    assert result["status"] == "ok", result
    assert result["patches"]["p0"]["mimic"] == 0


def test_positive_product_underflow_is_a_numerical_failure_not_model_unsupported():
    payload = _payload(q=((0, 1),), n=1)
    model = payload["condition_model"]
    model["mimic_trigger"] = "0.9"
    with localcontext() as context:
        context.prec = 400
        complement = str(Decimal("0.5") - Decimal("1e-323"))
    model["base_table"]["normal"]["eligible"] = ["0.5", "1e-323", complement]
    h5_condition.validate_payload(payload)
    with pytest.raises(h5_offline.NumericalFailure, match="underflow"):
        h5_condition.condition_probability(model, e=1, m=1, c=0, outcome="opposes_condition")
    result = h5_condition.infer(payload)
    assert result["status"] == "numerical_failure", result
    assert result["log_evidence"] is None


def test_positive_complement_lost_in_mixture_is_reported():
    model = copy.deepcopy(h5_condition.CENTRE_CONDITION_MODEL)
    model["mimic_trigger"] = "0.9999999999999999"
    with pytest.raises(h5_offline.NumericalFailure, match="complement"):
        h5_condition.condition_probability(model, e=1, m=1, c=0, outcome="supports_condition")


def test_exact_simplex_validation_does_not_round_away_an_extra_positive_term():
    payload = _payload(q=((0, 0),))
    payload["condition_model"]["base_table"]["normal"]["eligible"] = ["1", "1e-400", "0"]
    with pytest.raises(InputError, match="sum exactly"):
        h5_condition.validate_payload(payload)
    assert h5_condition.infer(payload)["status"] == "input_error"


@pytest.mark.parametrize("field,value,status", (
    ("quality", "0.79", "out_of_scope"),
    ("quality", "1.01", "input_error"),
    ("quality", 0.8, "input_error"),
    ("quality", "NaN", "input_error"),
    ("patch_id", "unknown", "input_error"),
    ("source_group", "visual_1", "out_of_scope"),
    ("repeat_group", "visual_0:other", "input_error"),
    ("modality", "visual", "out_of_scope"),
    ("outcome", "failed", "input_error"),
    ("id", "", "input_error"),
    ("id", "   ", "input_error"),
))
def test_q_contract_rejects_invalid_or_out_of_scope_reports(field, value, status):
    payload = _payload(q=((0, 0),))
    payload["condition_reports"][0][field] = value
    result = h5_condition.infer(payload)
    assert result["status"] == status, result
    assert result["log_evidence"] is None


@pytest.mark.parametrize("location", ("joint", "visual", "report", "model"))
def test_extra_fields_cannot_smuggle_private_states_or_unsupported_metadata(location):
    payload = _payload(q=((0, 0),))
    target = {"joint": payload, "visual": payload["visual"],
              "report": payload["condition_reports"][0], "model": payload["condition_model"]}[location]
    target["private_e"] = True
    assert h5_condition.infer(payload)["status"] == "input_error"


def test_cross_channel_and_condition_duplicate_ids_are_rejected():
    payload = _payload(v=((0, 1),), q=((0, 0),))
    payload["condition_reports"][0]["id"] = payload["visual"]["reports"][0]["id"]
    assert h5_condition.infer(payload)["status"] == "input_error"
    payload = _payload(q=((0, 0),))
    payload["condition_reports"].append(copy.deepcopy(payload["condition_reports"][0]))
    assert h5_condition.infer(payload)["status"] == "input_error"


def test_observed_union_constraint_includes_q_only_positions():
    payload = _payload(v=((0, 1), (1, 3)), q=((2, 0),), n=3)
    with pytest.raises(OutOfScope, match="two observed"):
        h5_condition.validate_payload(payload)
    assert h5_condition.infer(payload)["status"] == "out_of_scope"


@pytest.mark.parametrize("payload", (None, [], {}, {"visual": None, "condition_reports": [None]}))
def test_malformed_top_level_is_a_diagnostic_not_an_unhandled_exception(payload):
    result = h5_condition.infer(payload)
    assert result["status"] == "input_error"
    assert result["patches"] is None


def test_schema_model_and_refinement_flags_are_not_silently_coerced():
    payload = _payload()
    assert h5_condition.infer(payload, refined="yes")["status"] == "input_error"
    payload["condition_model"]["mimic_trigger"] = 0.5
    assert h5_condition.infer(payload)["status"] == "input_error"
    payload = _payload()
    payload["schema_version"] = "h5.offline.v1"
    assert h5_condition.infer(payload)["status"] == "input_error"


@pytest.mark.parametrize("state", ((2, 0, 0), (1.0, 0, 0), (1, "0", 0), (1, 0, None)))
def test_probability_helper_validates_state_bits(state):
    with pytest.raises(InputError):
        h5_condition.condition_probability(h5_condition.CENTRE_CONDITION_MODEL,
                                           e=state[0], m=state[1], c=state[2],
                                           outcome="supports_condition")
