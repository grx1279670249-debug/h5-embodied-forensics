"""Targeted mathematical and boundary tests for the new Model A float path."""
import copy
import json
import math
from decimal import Decimal
from pathlib import Path

import pytest

from forensics.inference import h5_model_a
from forensics.inference.h5_model_a_contract import (NOISE_DISTRIBUTIONS, adapt_payload,
                                                    quality_fraction, validate_payload)
from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.inference.h5_offline import infer as old_infer
from forensics.inference.h5_reference import infer_reference as old_reference
from forensics.inference.h5_condition import validate_payload as validate_condition, CENTRE_CONDITION_MODEL


def base():
    filename = Path(__file__).parents[1] / "fixtures/h5_offline_v1/public/case_0001.json"
    payload = json.loads(filename.read_text())
    payload["reports"] = []
    return payload


def report(payload, index=0, category=1, quality="0.80", rid="r0"):
    key = payload["scope"]["patches"][index]["id"]
    qualification, outcome = h5_model_a.JOINT_OUTCOMES[category]
    return {"id":rid, "patch_id":key, "source_group":"visual_0", "repeat_group":"visual_0:"+key,
            "modality":"visual", "quality":quality, "qualification":qualification, "outcome":outcome}


def leaves(result):
    assert result["status"] == "ok", result.get('diagnostics')
    values = [result["global"][key] for key in ("any_event", "branch_structural", "source_degraded")]
    values.extend(result["global"]["branch_source"].values())
    values.extend(value for row in result["patches"].values() for value in row.values())
    return values


def assert_equal(left, right, tolerance=1e-8, log_shift=0):
    first, second = leaves(left), leaves(right)
    assert len(first) == len(second)
    assert max(abs(float(a)-float(b)) for a,b in zip(first,second)) <= tolerance
    assert abs(float(left["log_evidence"])-float(right["log_evidence"])-log_shift) <= tolerance


@pytest.mark.parametrize("q, expected", [("0.300001", "0.000002"), ("0.40", "0.2"),
                                         ("0.55", "0.5"), ("0.70", "0.8"), ("0.80", "1"), ("1", "1")])
def test_quality_fraction(q, expected):
    assert quality_fraction(q) == Decimal(expected)


@pytest.mark.parametrize("q", ["0", "0.30", "-0.1", "1.01", "NaN", None, 0.8])
def test_invalid_quality(q):
    with pytest.raises((InputError, OutOfScope)):
        quality_fraction(q)


def test_adapter_no_mutation_and_old_quality_gate():
    original = base()
    original["reports"] = [report(original, quality="0.55")]
    before = copy.deepcopy(original)
    payload = adapt_payload(original, illumination="0.60")
    assert original == before
    validate_payload(payload)
    assert old_infer(original)["status"] == "out_of_scope"


@pytest.mark.parametrize("noise", list(NOISE_DISTRIBUTIONS))
@pytest.mark.parametrize("g", ["0", "0.20", "0.60", "1"])
def test_kernel_normalization_and_independent_mixture(noise, g):
    model = base()["model"]
    for b in (0,1):
        for e in (0,1):
            for m in (0,1):
                for c in (0,1):
                    row = [h5_model_a.joint_report_probability(model, b=b,e=e,m=m,c=c,
                           qualification=r,outcome=y,quality="0.55",illumination=g,noise=noise)
                           for r,y in h5_model_a.JOINT_OUTCOMES]
                    assert min(row) >= 0
                    assert abs(sum(row)-1) < 1e-14
                    if g == "0":
                        assert row == [float(v) for v in NOISE_DISTRIBUTIONS[noise]]


@pytest.mark.parametrize("count", [0,1,2])
def test_reference_endpoint_legacy_crosscheck(count):
    original = base()
    original["reports"] = [report(original, i, (i+1)%4, rid=f"r{i}") for i in range(count)]
    result = h5_model_a.infer(adapt_payload(original))
    assert_equal(result, old_infer(original))
    assert_equal(result, old_reference(original, precision=80))
    assert len(result["patches"]) == 144


@pytest.mark.parametrize("noise", list(NOISE_DISTRIBUTIONS))
def test_g_zero_posterior_invariance_all_outcomes(noise):
    original = base()
    payload = adapt_payload(original, illumination="0", noise=noise)
    baseline = h5_model_a.infer(payload)
    payload["reports"] = [report(original, i%2, i, "0.55", f"r{i}") for i in range(4)]
    result = h5_model_a.infer(payload)
    assert_equal(result, baseline, log_shift=sum(math.log(float(p)) for p in NOISE_DISTRIBUTIONS[noise]))


def test_multi_position_source_and_unobserved_latents():
    original = base()
    payload = adapt_payload(original, illumination="0.60")
    payload["reports"] = [report(original,i,(i+t)%4, "0.55" if t%2 else "0.80", f"r{i}_{t}")
                          for i in range(4) for t in range(3)]
    result = h5_model_a.infer(payload)
    refined = h5_model_a.infer(payload, refined=True)
    assert_equal(result, refined, 1e-9)
    baseline = h5_model_a.infer(adapt_payload(original, illumination="0.60"))
    for patch in original["scope"]["patches"][4:]:
        key = patch["id"]
        assert result["patches"][key]["eligible"] == baseline["patches"][key]["eligible"]
        assert result["patches"][key]["mimic"] == baseline["patches"][key]["mimic"]
    reverse = copy.deepcopy(payload)
    reverse["reports"].reverse()
    assert_equal(result,h5_model_a.infer(reverse),1e-9)


def test_old_q_two_position_gate_preserved():
    original = base()
    original["reports"] = [report(original,i,rid=f"r{i}") for i in range(3)]
    payload = {"schema_version":"h5.condition_joint.v1", "visual":original,
               "condition_model":copy.deepcopy(CENTRE_CONDITION_MODEL), "condition_reports":[]}
    with pytest.raises(OutOfScope):
        validate_condition(payload)
    assert h5_model_a.infer(adapt_payload(original))["status"] == "ok"


@pytest.mark.parametrize("mutation, expected", [
    (lambda p:p.update(private_truth=True), "input_error"),
    (lambda p:p["observation_model"].update(illumination="0.5"), "out_of_scope"),
    (lambda p:p["observation_model"].update(noise_distribution=[".5",".2",".2",".2"]), "input_error"),
    (lambda p:p["prior"].update(gamma_rate="2"), "out_of_scope"),
])
def test_contract_rejects_mutation(mutation, expected):
    payload = adapt_payload(base())
    mutation(payload)
    assert h5_model_a.infer(payload)["status"] == expected


def test_invalid_append_blocks_subsequent_results_and_no_mutation():
    payload = adapt_payload(base())
    before = copy.deepcopy(payload)
    updater = h5_model_a.OfflineUpdater(payload)
    bad = report(payload,quality="0.30")
    assert updater.append(bad)["status"] == "out_of_scope"
    assert updater.append(report(payload,rid="r1"))["status"] == "out_of_scope"
    assert payload == before


def test_mathematical_report_cap():
    payload = adapt_payload(base())
    payload["reports"] = [report(payload,rid=f"r{i}") for i in range(33)]
    assert h5_model_a.infer(payload)["status"] == "out_of_scope"


def test_144_positions_eight_reports_each_scaled_support():
    payload = adapt_payload(base(), illumination="0.60")
    payload["reports"] = [report(payload,i,(i+t)%4,"0.55" if t%2 else "0.80",f"r{i}_{t}")
                          for i in range(144) for t in range(8)]
    result = h5_model_a.infer(payload)
    assert result["status"] == "ok", result
    assert len(result["patches"]) == 144
    assert result["diagnostics"]["observed_locations"] == 144
    assert math.isfinite(result["log_evidence"])


def test_long_history_keeps_tiny_source_support_in_log_space():
    payload = adapt_payload(base())
    payload["reports"] = [report(payload,i,3,"0.80",f"r{i}_{t}")
                          for i in range(144) for t in range(32)]
    result = h5_model_a.infer(payload)
    assert result["status"] == "ok", result
    assert math.isfinite(result["log_evidence"])
    assert result["diagnostics"]["positive_support"]
    underflows = result["diagnostics"]["output_underflows"]
    assert underflows
    assert all(item["positive_support"] and math.isfinite(item["log_probability"])
               and item["log_probability"] < -700 for item in underflows)
    assert any(item["path"] == "global.source_degraded" for item in underflows)
    assert all(Decimal(item["absolute_rounding_error_upper_bound"]) > 0 for item in underflows)


@pytest.mark.parametrize("illumination", ["1", "0.60", "0.20"])
def test_positive_long_history_strict_probability_range(illumination):
    payload = adapt_payload(base(),illumination=illumination)
    payload["reports"] = [report(payload,i,1,"0.80" if t%2==0 else "0.55",f"r{i}_{t}")
                          for i in range(144) for t in range(32)]
    result = h5_model_a.infer(payload)
    assert all(0 <= p <= 1 for p in leaves(result))


def test_288_report_conflict_regression_uses_stable_complement_normalization():
    payload=adapt_payload(base())
    payload['reports']=[report(payload,i,1 if t==0 else 3,
                               '0.80' if t==0 else '0.55',f'r{i}_{t}')
                        for t in range(2) for i in range(144)]
    for refined in (False,True):
        result=h5_model_a.infer(payload,refined=refined)
        assert all(0<=p<=1 for p in leaves(result))
        assert result['diagnostics']['normalization']=='paired_event_complement_log_masses_no_clipping'
        assert result['diagnostics']['roundoff_outside_unit_interval_count']==0
        assert all(row['event_complement_relative_closure_error']<=1e-10
                   for row in result['diagnostics']['integration_calls'])


@pytest.mark.parametrize('illumination',['1','0.60','0.20'])
@pytest.mark.parametrize('length',[8,32])
@pytest.mark.parametrize('mode',['positive','conflict','cycle'])
def test_all_declared_long_sequence_prefixes_float_precheck(illumination,length,mode):
    """18 histories / 378 prefixes, both float routes; no high-precision runs."""
    payload=adapt_payload(base(),illumination=illumination)
    for prefix in range(length+1):
        if prefix:
            step=prefix-1
            for i in range(144):
                category=(1 if mode=='positive' else (1 if step%2==0 else 3)
                          if mode=='conflict' else (i+step)%4)
                payload['reports'].append(report(payload,i,category,('0.80','0.55')[step%2],f'r{i}_{step}'))
        main=h5_model_a.infer(payload)
        refined=h5_model_a.infer(payload,refined=True)
        for result in (main,refined):
            assert all(0<=p<=1 for p in leaves(result)), (illumination,length,mode,prefix,result)
            assert set(result['global'])=={'any_event','branch_structural','source_degraded','branch_source'}
            assert len(result['patches'])==144
            assert all(set(row)=={'event','eligible','mimic'} for row in result['patches'].values())
            assert math.isfinite(result['log_evidence'])
        assert_equal(main,refined,1e-9)
