"""Independent finite-state and analytic checks for the new V/Q reference."""
import copy
from decimal import Decimal, localcontext
import itertools
import json
from pathlib import Path

import pytest

from forensics.inference.h5_condition import infer
from forensics.inference.h5_condition_reference import infer_reference
from forensics.inference.h5_reference import infer_reference as old_reference
from forensics.scripts.h5_condition_math_checks import run_math_checks


Q = ("supports_condition", "opposes_condition", "unresolved")
V = ("buckling_cue", "suspected", "local_no_detection")
MODEL = {
    "base_table": {
        "normal": {"eligible": [".8", ".1", ".1"], "ineligible": [".1", ".8", ".1"]},
        "degraded": {"eligible": [".6", ".2", ".2"], "ineligible": [".2", ".6", ".2"]},
    }, "mimic_trigger": ".5",
}


def _base(n=2):
    path = Path(__file__).resolve().parents[1] / "fixtures/h5_offline_v1/public/case_0001.json"
    base = json.loads(path.read_text())
    base["reports"] = []
    base["scope"]["patches"] = [{"id": f"p{i}", "area_m2": "1" if i == 0 else "3"}
                                 for i in range(n)]
    base["prior"]["structural_probabilities"] = {
        f"p{i}": ".2" if i == 0 else ".375" for i in range(n)}
    return base


def _v(index=0, category=0, rid="v0"):
    return {"id": rid, "patch_id": f"p{index}", "source_group": "visual_0",
            "repeat_group": f"visual_0:p{index}", "modality": "visual", "quality": ".81",
            "qualification": category >= 0,
            "outcome": V[category] if category >= 0 else "indeterminate"}


def _q(index=0, category=0, rid="q0"):
    return {"id": rid, "patch_id": f"p{index}", "source_group": "visual_0",
            "repeat_group": f"visual_0:p{index}", "modality": "visual_condition",
            "quality": ".82", "outcome": Q[category]}


def _payload(v_reports=(), q_reports=(), n=2):
    base = _base(n)
    base["reports"] = copy.deepcopy(list(v_reports))
    return {"schema_version": "h5.condition_joint.v1", "visual": base,
            "condition_model": copy.deepcopy(MODEL), "condition_reports": copy.deepcopy(list(q_reports))}


def _flatten(result):
    output = {"log_evidence": Decimal(str(result["log_evidence"]))}
    def walk(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, path + "/" + key)
        else:
            output[path] = Decimal(str(value))
    walk(result["global"], "global")
    walk(result["patches"], "patches")
    return output


def _finite_state_oracle(payload):
    """Enumerate complete two-patch worlds; integrate their B prior first.

    This does not call either inference implementation or a likelihood helper.
    The F prior on each complete B assignment is an inclusion-exclusion sum
    of Gamma Laplace values; all E/M/C/V/Q terms are then direct finite sums.
    """
    with localcontext() as ctx:
        ctx.prec = 90
        d = Decimal
        visual = payload["visual"]
        ids = [row["id"] for row in visual["scope"]["patches"]]
        assert len(ids) == 2
        raw_areas = [d(row["area_m2"]) for row in visual["scope"]["patches"]]
        areas = [area / sum(raw_areas) for area in raw_areas]
        structural = [d(visual["prior"]["structural_probabilities"][key]) for key in ids]
        pi, beta = d(visual["prior"]["mixture_weight"]), d(visual["prior"]["gamma_rate"])
        model = visual["model"]
        pe, pc = d(model["exposure_probability"]), d(model["source_degraded_probability"])
        mu = [1 - ((1 - d(model["column_mimic_probability"])).ln() * area).exp() for area in areas]
        evidence = d(0)
        queries = {"global/any_event": d(0), "global/branch_structural": d(0),
                   "global/source_degraded": d(0)}
        for z, source in itertools.product(("S", "F"), ("normal", "degraded")):
            queries[f"global/branch_source/{z}_{source}"] = d(0)
        for key in ids:
            for name in ("event", "eligible", "mimic"):
                queries[f"patches/{key}/{name}"] = d(0)
        for z, c, bs, es, ms in itertools.product(range(2), range(2),
                itertools.product(range(2), repeat=2), itertools.product(range(2), repeat=2),
                itertools.product(range(2), repeat=2)):
            source = ("normal", "degraded")[c]
            if z == 0:
                b_prior = (structural[0] if bs[0] else 1 - structural[0])
                b_prior *= structural[1] if bs[1] else 1 - structural[1]
            else:
                zero_area = sum((areas[i] for i, b in enumerate(bs) if not b), d(0))
                ones = [i for i, b in enumerate(bs) if b]
                b_prior = d(0)
                for subset in itertools.product((0, 1), repeat=len(ones)):
                    shift = zero_area + sum((areas[i] for i, include in zip(ones, subset) if include), d(0))
                    b_prior += (-1) ** sum(subset) * beta / (beta + shift)
            mass = (pi if z == 0 else 1 - pi) * (pc if c else 1 - pc) * b_prior
            for i in range(2):
                mass *= pe if es[i] else 1 - pe
                mass *= mu[i] if ms[i] else 1 - mu[i]
            for report in visual["reports"]:
                i = ids.index(report["patch_id"])
                if es[i]:
                    if not report["qualification"]:
                        probability = d(model["false_rejection"])
                    else:
                        j = V.index(report["outcome"])
                        h = d(model["eligible_mimic_trigger"]) if ms[i] else d(0)
                        row = model["visual_table"][source]["present" if bs[i] else "absent"]
                        probability = (1 - d(model["false_rejection"])) * ((1 - h) * d(row[j]) + (h if j == 0 else 0))
                else:
                    h = d(model["joint_mimic_trigger"]) if ms[i] else d(0)
                    if report["qualification"]:
                        j = V.index(report["outcome"])
                        probability = ((h if j == 0 else 0) +
                                       (1 - h) * d(model["false_admission"]) * d(model["background"][j]))
                    else:
                        probability = (1 - h) * (1 - d(model["false_admission"]))
                mass *= probability
            for report in payload["condition_reports"]:
                i, j = ids.index(report["patch_id"]), Q.index(report["outcome"])
                qm = payload["condition_model"]
                row = qm["base_table"][source]["eligible" if es[i] else "ineligible"]
                h = d(qm["mimic_trigger"]) if ms[i] else d(0)
                mass *= (1 - h) * d(row[j]) + (h if j == 0 else 0)
            evidence += mass
            if any(bs):
                queries["global/any_event"] += mass
            if z == 0:
                queries["global/branch_structural"] += mass
            if c:
                queries["global/source_degraded"] += mass
            queries[f"global/branch_source/{('S', 'F')[z]}_{source}"] += mass
            for i, key in enumerate(ids):
                for name, state in (("event", bs[i]), ("eligible", es[i]), ("mimic", ms[i])):
                    if state:
                        queries[f"patches/{key}/{name}"] += mass
        return {"log_evidence": evidence.ln(), **{key: value / evidence for key, value in queries.items()}}


@pytest.mark.parametrize("v_reports,q_reports", [
    ([], []), ([], [_q()]), ([], [_q(0, 1), _q(1, 2, "q1")]),
    ([_v()], [_q()]), ([_v()], [_q(1, 1)]),
    ([_v(0, 0), _v(1, -1, "v1")], [_q(0, 2), _q(1, 0, "q1")]),
    ([_v(1, 1)], [_q(0, 1), _q(1, 1, "q1")]),
])
def test_reference_matches_complete_two_patch_enumeration(v_reports, q_reports):
    payload = _payload(v_reports, q_reports)
    result = infer_reference(payload)
    assert result["status"] == "ok", result
    oracle = _finite_state_oracle(payload)
    assert set(_flatten(result)) == set(oracle)
    assert max(abs(_flatten(result)[key] - value) for key, value in oracle.items()) < Decimal("1e-65")


@pytest.mark.parametrize("precision", [60, 80])
def test_visual_only_matches_original_reference(precision):
    payload = _payload([_v(0, 0), _v(1, -1, "v1")])
    actual = infer_reference(payload, precision=precision)
    expected = old_reference(payload["visual"], precision=precision)
    assert actual["status"] == expected["status"] == "ok"
    assert max(abs(_flatten(actual)[key] - value) for key, value in _flatten(expected).items()) < Decimal("1e-50")


def test_shared_support_requires_one_state_to_explain_both_channels():
    payload = _payload([_v(0, -1)], [_q()])
    payload["visual"]["model"].update(false_rejection="1", false_admission="1", joint_mimic_trigger="0")
    payload["condition_model"] = {"mimic_trigger": "0", "base_table": {
        source: {"eligible": ["0", "1", "0"], "ineligible": ["1", "0", "0"]}
        for source in ("normal", "degraded")}}
    # V rejection can arise only at E=1; Q support only at E=0.
    for function in (infer_reference, infer):
        assert function(payload)["status"] == "model_unsupported"
        v_only = copy.deepcopy(payload)
        v_only["condition_reports"] = []
        assert function(v_only)["status"] == "ok"
        q_only = copy.deepcopy(payload)
        q_only["visual"]["reports"] = []
        assert function(q_only)["status"] == "ok"


def test_condition_rows_reject_hidden_extra_probability():
    payload = _payload(q_reports=[_q()])
    payload["condition_model"]["base_table"]["normal"]["eligible"] = ["1", "1e-400", "0"]
    assert infer_reference(payload)["status"] == infer(payload)["status"] == "input_error"


@pytest.mark.parametrize("change,status", [
    (lambda p: p.update(private_truth={}), "input_error"),
    (lambda p: p.update(schema_version="other"), "input_error"),
    (lambda p: p["condition_reports"][0].update(E=True), "input_error"),
    (lambda p: p["condition_reports"][0].update(id=""), "input_error"),
    (lambda p: p["condition_reports"][0].update(id="v0"), "input_error"),
    (lambda p: p["condition_reports"].append(copy.deepcopy(p["condition_reports"][0])), "input_error"),
    (lambda p: p["condition_reports"][0].update(patch_id="unknown"), "input_error"),
    (lambda p: p["condition_reports"][0].update(source_group=""), "input_error"),
    (lambda p: p["condition_reports"][0].update(source_group="other"), "out_of_scope"),
    (lambda p: p["condition_reports"][0].update(repeat_group="other"), "input_error"),
    (lambda p: p["condition_reports"][0].update(modality="visual"), "out_of_scope"),
    (lambda p: p["condition_reports"][0].update(quality=".79"), "out_of_scope"),
    (lambda p: p["condition_reports"][0].update(outcome="failed"), "input_error"),
    (lambda p: p["condition_model"].update(mimic_trigger="NaN"), "input_error"),
    (lambda p: p["condition_model"]["base_table"]["normal"].update(eligible=[".8", ".1", "0"]), "input_error"),
])
def test_reference_and_main_reject_malformed_joint_inputs(change, status):
    payload = _payload([_v()], [_q()])
    change(payload)
    assert infer_reference(payload)["status"] == infer(payload)["status"] == status


def test_position_limit_uses_visual_condition_union():
    payload = _payload([_v(0), _v(1, 1, "v1")], [_q(2)], n=3)
    assert infer_reference(payload)["status"] == infer(payload)["status"] == "out_of_scope"


def test_empty_and_noisy_reports_do_not_mutate_input():
    payload = _payload([_v()], [_q(0, 2)])
    original = copy.deepcopy(payload)
    result = infer_reference(payload)
    assert result["status"] == "ok"
    assert payload == original
    assert result["diagnostics"]["report_count"] == 2
    assert result["diagnostics"]["visual_report_count"] == result["diagnostics"]["condition_report_count"] == 1


def test_complete_finite_math_check_suite():
    result = run_math_checks(_base())
    assert result["passed"], result["failed_checks"][:8]
    assert all(row["passed"] for row in result["counts"].values())
    assert result["counts"]["local_combination_checks"]["actual"] == 1792
    assert result["counts"]["marginal_identity_checks"]["actual"] == 24
    assert result["counts"]["q_only_checks"]["actual"] == 144
    assert result["counts"]["null_information_checks"]["actual"] == 36
    json.dumps(result, allow_nan=False)


def test_math_check_kernel_exception_is_explicit_failure(monkeypatch):
    import forensics.inference.h5_condition as main
    def broken(*args, **kwargs):
        raise RuntimeError("injected kernel failure")
    monkeypatch.setattr(main, "condition_probability", broken)
    result = run_math_checks(_base())
    assert result["passed"] is False
    assert result["failed_checks"][0]["exception_type"] == "RuntimeError"
    assert "injected kernel failure" in result["failed_checks"][0]["error"]
