"""Independent two-target finite oracle checks; no controlled batch execution."""
import copy
from decimal import Decimal, ROUND_UP, localcontext
import json
from pathlib import Path

import pytest

from forensics.inference.h5_controlled_oracle import TARGETS, infer_finite
from forensics.inference.h5_condition_reference import infer_reference


Q = ("supports_condition", "opposes_condition", "unresolved")
V = ((False, "indeterminate"), (True, "buckling_cue"),
     (True, "suspected"), (True, "local_no_detection"))
MODEL = {
    "base_table": {
        "normal": {"eligible": ["0.80", "0.10", "0.10"],
                   "ineligible": ["0.10", "0.80", "0.10"]},
        "degraded": {"eligible": ["0.60", "0.20", "0.20"],
                     "ineligible": ["0.20", "0.60", "0.20"]},
    }, "mimic_trigger": "0.50",
}


def _payload(visual_sequences=(), q_sequence=None, setting="I0"):
    path = Path(__file__).resolve().parents[1] / "fixtures/h5_offline_v1/public/case_0001.json"
    visual = json.loads(path.read_text())
    visual["reports"] = []
    for capture, sequence in enumerate(visual_sequences):
        for index, category in enumerate(sequence):
            qualification, outcome = V[category]
            key = TARGETS[index]
            visual["reports"].append({
                "id": f"oracle:v:{capture}:{index}", "patch_id": key,
                "source_group": "visual_0", "repeat_group": "visual_0:" + key,
                "modality": "visual", "quality": "0.8077297746318891",
                "qualification": qualification, "outcome": outcome,
            })
    if setting == "IM":
        visual["model"]["column_mimic_probability"] = "0"
    elif setting == "IC":
        visual["model"]["source_degraded_probability"] = "0"
    conditions = []
    if q_sequence is not None:
        for index, category in enumerate(q_sequence):
            key = TARGETS[index]
            conditions.append({
                "id": f"oracle:q:{index}", "patch_id": key,
                "source_group": "visual_0", "repeat_group": "visual_0:" + key,
                "modality": "visual_condition", "quality": "0.8141190964215076",
                "outcome": Q[category],
            })
    return {"schema_version": "h5.condition_joint.v1", "visual": visual,
            "condition_model": copy.deepcopy(MODEL), "condition_reports": conditions}


def _compare(finite, full, tolerance="1e-65"):
    assert finite["status"] == full["status"] == "ok", (finite, full)
    differences = [abs(Decimal(finite["log_evidence"]) - Decimal(full["log_evidence"])),
                   abs(Decimal(finite["source_degraded"]) - Decimal(full["global"]["source_degraded"]))]
    for key in TARGETS:
        for name in ("event", "eligible", "mimic"):
            differences.append(abs(Decimal(finite["targets"][key][name]) - Decimal(full["patches"][key][name])))
    assert max(differences) <= Decimal(tolerance), max(differences)


@pytest.mark.parametrize("setting", ["I0", "IM", "IC"])
@pytest.mark.parametrize("visual,q", [
    ((), None), (((0, 0),), None), (((1, 2),), None),
    (((1, 1), (2, 3)), None), (((0, 2), (1, 0)), None),
    (((1, 1),), (0, 0)), (((0, 3),), (1, 2)), (((2, 1),), (2, 1)),
])
def test_finite_matches_full_scope_reference(setting, visual, q):
    payload = _payload(visual, q, setting)
    finite = infer_finite(payload)
    _compare(finite, infer_reference(payload))
    assert finite["diagnostics"]["state_count"] == 128
    assert finite["diagnostics"]["positive_prior_states"] == {"I0": 128, "IM": 32, "IC": 64}[setting]
    assert finite["diagnostics"]["gamma_integration_performed"] is False


def test_joint_b_prior_uses_full_scope_and_positive_formulas():
    payload = _payload()
    result = infer_finite(payload)
    assert result["status"] == "ok"
    with localcontext() as ctx:
        ctx.prec = 90
        raw = {row["id"]: Decimal(row["area_m2"]) for row in payload["visual"]["scope"]["patches"]}
        areas = [raw[key] / sum(raw.values()) for key in TARGETS]
        assert sum(areas) < Decimal(".01")  # Renormalizing just two targets would sum to 1.
        beta = Decimal(payload["visual"]["prior"]["gamma_rate"])
        f = {key: Decimal(value) for key, value in result["diagnostics"]["fallback_joint_b_prior"].items()}
        prior = {key: Decimal(value) for key, value in result["diagnostics"]["target_joint_b_prior"].items()}
        f00 = beta / (beta + sum(areas))
        independently_subtracted = {
            "00": f00,
            "10": beta / (beta + areas[1]) - f00,
            "01": beta / (beta + areas[0]) - f00,
            "11": 1 - beta / (beta + areas[0]) - beta / (beta + areas[1]) + f00,
        }
        assert max(abs(f[key] - value) for key, value in independently_subtracted.items()) < Decimal("1e-75")
        assert abs(sum(f.values()) - 1) < Decimal("1e-75")
        assert abs(sum(prior.values()) - 1) < Decimal("1e-75")
        marginals = (prior["10"] + prior["11"], prior["01"] + prior["11"])
        for index, key in enumerate(TARGETS):
            s = Decimal(payload["visual"]["prior"]["structural_probabilities"][key])
            expected = (s + areas[index] / (beta + areas[index])) / 2
            assert abs(marginals[index] - expected) < Decimal("1e-75")
            assert abs(Decimal(result["targets"][key]["event"]) - expected) < Decimal("1e-75")
            assert abs(Decimal(result["diagnostics"]["target_area_shares"][key]) - areas[index]) < Decimal("1e-75")
        # The two-target prior is not the product of its B marginals.
        assert prior["11"] > marginals[0] * marginals[1]


def test_source_is_one_shared_state_for_all_reports():
    payload = _payload(((1, 1),), (0, 2))
    shared = infer_finite(payload)
    conditional = []
    for source_probability in ("0", "1"):
        fixed = copy.deepcopy(payload)
        fixed["visual"]["model"]["source_degraded_probability"] = source_probability
        conditional.append(infer_finite(fixed))
    assert all(row["status"] == "ok" for row in [shared, *conditional])
    with localcontext() as ctx:
        ctx.prec = 90
        weights = [Decimal(".9") * Decimal(conditional[0]["log_evidence"]).exp(),
                   Decimal(".1") * Decimal(conditional[1]["log_evidence"]).exp()]
        evidence = sum(weights)
        expected_c = weights[1] / evidence
        assert abs(Decimal(shared["source_degraded"]) - expected_c) < Decimal("1e-70")
        for key in TARGETS:
            for field in ("event", "eligible", "mimic"):
                expected = sum(weight * Decimal(row["targets"][key][field])
                               for weight, row in zip(weights, conditional)) / evidence
                assert abs(Decimal(shared["targets"][key][field]) - expected) < Decimal("1e-70")


def test_global_exclusions_and_initial_damage_priors():
    results = {setting: infer_finite(_payload(setting=setting)) for setting in ("I0", "IM", "IC")}
    for key in TARGETS:
        for field in ("event", "eligible"):
            values = [Decimal(result["targets"][key][field]) for result in results.values()]
            assert max(values) - min(values) < Decimal("1e-75")
        assert Decimal(results["IM"]["targets"][key]["mimic"]) == 0
    assert Decimal(results["IC"]["source_degraded"]) == 0
    assert all(set(result["targets"]) == set(TARGETS) for result in results.values())


def test_decimal_precision_and_caller_context_are_isolated():
    payload = _payload(((3, 1),), (2, 1))
    reference80 = infer_finite(payload)
    reference60 = infer_finite(payload, precision=60)
    assert reference80["status"] == reference60["status"] == "ok"
    with localcontext() as caller:
        caller.prec = 6
        caller.rounding = ROUND_UP
        assert infer_finite(payload) == reference80
    values = [(reference60["log_evidence"], reference80["log_evidence"]),
              (reference60["source_degraded"], reference80["source_degraded"])]
    for key in TARGETS:
        values.extend((reference60["targets"][key][name], reference80["targets"][key][name])
                      for name in ("event", "eligible", "mimic"))
    assert max(abs(Decimal(a) - Decimal(b)) for a, b in values) < Decimal("1e-50")


def test_oracle_never_calls_integrator_or_production_kernels(monkeypatch):
    import forensics.inference.h5_reference as old_reference
    import forensics.inference.h5_condition as main
    import forensics.inference.h5_condition_reference as full_reference
    def forbidden(*args, **kwargs):
        raise AssertionError("forbidden shared computation")
    monkeypatch.setattr(old_reference, "_integral", forbidden)
    monkeypatch.setattr(full_reference, "_integral", forbidden)
    monkeypatch.setattr(full_reference, "_joint_report", forbidden)
    monkeypatch.setattr(full_reference, "_condition_probability", forbidden)
    monkeypatch.setattr(main, "condition_probability", forbidden)
    monkeypatch.setattr(main, "infer", forbidden)
    assert infer_finite(_payload(((1, 2),), (0, 1)))["status"] == "ok"


def test_zero_support_is_not_a_numerical_failure():
    payload = _payload(q_sequence=(2, 2))
    payload["condition_model"] = {"mimic_trigger": "0", "base_table": {
        source: {state: ["1", "0", "0"] for state in ("eligible", "ineligible")}
        for source in ("normal", "degraded")}}
    result = infer_finite(payload)
    assert result["status"] == "model_unsupported"
    assert result["log_evidence"] is None


def test_no_input_mutation():
    payload = _payload(((1, 3),), (2, 0))
    saved = copy.deepcopy(payload)
    assert infer_finite(payload)["status"] == "ok"
    assert payload == saved


@pytest.mark.parametrize("fault,status", [
    ("partial_scope", "out_of_scope"), ("other_target", "out_of_scope"),
    ("too_many_reports", "out_of_scope"), ("private_label", "input_error"),
    ("duplicate_report", "input_error"),
])
def test_bounded_public_input_contract(fault, status):
    payload = _payload(((1, 1),), (0, 0))
    if fault == "partial_scope":
        row = payload["visual"]["scope"]["patches"].pop()
        payload["visual"]["prior"]["structural_probabilities"].pop(row["id"])
    elif fault == "other_target":
        key = next(row["id"] for row in payload["visual"]["scope"]["patches"] if row["id"] not in TARGETS)
        payload["condition_reports"] = []
        payload["visual"]["reports"][0].update(patch_id=key, repeat_group="visual_0:" + key)
    elif fault == "too_many_reports":
        payload["visual"]["reports"] += [
            {**copy.deepcopy(row), "id": row["id"] + ":extra"}
            for row in payload["visual"]["reports"]]
    elif fault == "private_label":
        payload["private_state"] = {"B": True}
    elif fault == "duplicate_report":
        payload["condition_reports"][0]["id"] = payload["visual"]["reports"][0]["id"]
    assert infer_finite(payload)["status"] == status


@pytest.mark.parametrize("precision", [None, True, 20, "80"])
def test_invalid_precision(precision):
    assert infer_finite(_payload(), precision=precision)["status"] == "input_error"
