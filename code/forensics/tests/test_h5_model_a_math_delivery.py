"""Bounded mathematical-delivery checks; no worlds or action execution."""
import json

import pytest

from forensics.scripts import h5_model_a_math_delivery as delivery


def test_manifest_has_declared_cartesian_kernel_and_inputs():
    manifest=delivery.build_manifest()
    assert len(manifest["kernel_cases"])==1536
    assert len({row["id"] for row in manifest["kernel_cases"]})==1536
    assert len(manifest["actual_zero_inputs"])==8
    assert len(manifest["algebra_inputs"])==4
    assert all(len(row["payload"]["scope"]["patches"])==144
               for row in manifest["actual_zero_inputs"]+manifest["algebra_inputs"])
    assert all(row["payload"]["observation_model"]["illumination"]=="1"
               for row in manifest["algebra_inputs"])


def test_complete_math_is_reproducible_and_inputs_precede_compute(tmp_path,monkeypatch):
    original=delivery.joint_report_probability
    active=[tmp_path/"first"]
    def checked(*args,**kwargs):
        root=active[0]
        assert (root/"manifest.json").exists()
        assert len(list((root/"inputs").glob("*.json")))==21
        return original(*args,**kwargs)
    monkeypatch.setattr(delivery,"joint_report_probability",checked)
    first=delivery.run_kernel_checks(active[0])
    assert first["passed"],first
    assert first["counts"]["kernel_probabilities"]==6144
    assert first["counts"]["zero_information_identities"]==20
    active[0]=tmp_path/"second"
    second=delivery.run_kernel_checks(active[0])
    assert second==first
    files=sorted(p.relative_to(tmp_path/"first") for p in (tmp_path/"first").rglob("*.json"))
    assert files
    for file in files:
        assert (tmp_path/"first"/file).read_bytes()==(tmp_path/"second"/file).read_bytes()


def test_changed_manifest_cannot_be_silently_replaced(tmp_path):
    (tmp_path/"manifest.json").write_text(json.dumps({"changed":True}))
    with pytest.raises(ValueError,match="manifest differs"):
        delivery.run_kernel_checks(tmp_path)


def test_external_numerical_budget_receives_all_twelve_inputs(tmp_path):
    class BudgetRecorder:
        def __init__(self):
            self.calls=[]
        def check(self,name,payload,*,analytic):
            self.calls.append((name,payload,analytic))
            return {"name":name,"status":"PASS","input_sha256":delivery.digest(payload)}
    recorder=BudgetRecorder()
    result=delivery.run_kernel_checks(tmp_path,recorder)
    assert result["passed"]
    assert len(recorder.calls)==12
    assert all(analytic for _,_,analytic in recorder.calls)
    assert result["positive_integral_checks_requested"]
    assert result["positive_integral_check_count"]==12
