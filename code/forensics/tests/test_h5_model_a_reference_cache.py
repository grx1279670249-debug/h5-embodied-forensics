"""Read-only reference-cache checks using synthetic archived results.

No inference function is invoked by these tests.  Numerical records are small
fixture dictionaries designed to test validation, never experimental evidence.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

import mpmath
import pytest

from forensics.scripts import h5_model_a_reference_cache as cache_module


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cache_module._canonical(value))


def _payload():
    return {"schema_version": "cache_fixture_only",
            "scope": {"component_id": "P2_C1", "patches": [{"id": "a", "area_m2": "1"},
                                                           {"id": "b", "area_m2": "1"}]},
            "reports": []}


def _result(precision, subdivided=False, analytic=False):
    return {"status": "ok", "log_evidence": "0",
            "global": {"any_event": ".5", "branch_structural": ".5", "source_degraded": ".1",
                       "branch_source": {"S_normal": ".45", "S_degraded": ".05",
                                         "F_normal": ".45", "F_degraded": ".05"}},
            "patches": {key: {"event": ".1", "eligible": ".55", "mimic": ".001"} for key in ("a", "b")},
            "diagnostics": {"precision": precision, "subdivided": subdivided,
                            "method": cache_module._ANALYTIC_METHOD if analytic else cache_module._POSITIVE_METHOD}}


def _archive(path, *, analytic=True, old_main_status="FAIL", timing=1.0):
    path.mkdir()
    source = cache_module._CURRENT_REFERENCE.read_bytes()
    sha = hashlib.sha256(source).hexdigest()
    frozen = path/"frozen_source"/cache_module._REFERENCE_RELATIVE
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(source)
    _write(path/"source_hashes.json", {cache_module._REFERENCE_RELATIVE: sha})
    _write(path/"environment.json", {"python": sys.version, "mpmath": mpmath.__version__})
    payload = _payload()
    computation = "a"*64
    _write(path/"numerical_checks/index.json", {"rows": [{"name": "synthetic", "computation_id": computation,
             "input_sha256": cache_module._digest(payload), "status": old_main_status}]})
    folder = path/"numerical_checks"/computation
    _write(folder/"input.json", payload)
    _write(folder/"check.json", {"status": old_main_status})
    reference = {"complete": True, "cpu_s": timing, "wall_s": timing,
                 "routes": {name: {"result": result, "cpu_s": timing, "wall_s": timing} for name, result in (
                     ("precision60", _result(60)), ("precision80", _result(80)),
                     ("subdivided80", _result(80, True)))}}
    if analytic:
        reference["routes"]["analytic80"] = {"result": _result(80, analytic=True), "cpu_s": timing, "wall_s": timing}
    _write(folder/"reference.json", reference)
    return payload, folder, reference


def test_reference_can_be_reused_when_historical_float_failed(tmp_path):
    payload, folder, expected = _archive(tmp_path/"old")
    before = {p: p.read_bytes() for p in (tmp_path/"old").rglob("*") if p.is_file()}
    cache = cache_module.HistoricalReferences(tmp_path/"old")
    found = cache.load(payload, analytic=True)
    assert found is not None
    reference, provenance = found
    assert reference == expected
    assert provenance["reused"] is True
    assert provenance["historical_main_result_required"] is False
    assert provenance["historical_cpu_recounted"] is False
    assert provenance["old_computation_id"] == "a"*64
    assert str(tmp_path) not in json.dumps(provenance)
    reference["routes"].clear()
    assert cache.load(payload, analytic=True)[0] == expected
    assert {p: p.read_bytes() for p in before} == before


def test_result_metadata_ignores_different_old_timing_and_paths(tmp_path):
    payload, _, _ = _archive(tmp_path/"own_main", timing=1.0)
    _archive(tmp_path/"own_reproduction", timing=99.0)
    a = cache_module.HistoricalReferences(tmp_path/"own_main").load(payload, analytic=True)
    b = cache_module.HistoricalReferences(tmp_path/"own_reproduction").load(payload, analytic=True)
    assert a[1] == b[1]
    assert a[0]["cpu_s"] != b[0]["cpu_s"]


@pytest.mark.parametrize("change", [
    lambda r: r.update(complete=False),
    lambda r: r.update(error="interrupted"),
    lambda r: r["routes"].pop("precision60"),
    lambda r: r["routes"]["precision60"]["result"].update(status="numerical_failure"),
    lambda r: r["routes"]["precision60"]["result"]["diagnostics"].update(precision=80),
    lambda r: r["routes"]["subdivided80"]["result"]["diagnostics"].update(subdivided=False),
    lambda r: r["routes"]["precision80"]["result"]["global"].update(source_degraded=".2"),
    lambda r: r["routes"]["precision60"]["result"]["patches"].pop("b"),
    lambda r: r["routes"]["precision80"]["result"].update(log_evidence="NaN"),
    lambda r: [route["result"]["global"].update(source_degraded="1.00000000000001") for route in r["routes"].values()],
])
def test_incomplete_invalid_or_disagreeing_references_are_misses(tmp_path, change):
    payload, folder, ref = _archive(tmp_path/"old")
    change(ref)
    _write(folder/"reference.json", ref)
    cache = cache_module.HistoricalReferences(tmp_path/"old")
    assert cache.load(payload) is None
    assert cache.rejections


def test_analytic_requirement_cannot_be_satisfied_by_three_positive_routes(tmp_path):
    payload, folder, ref = _archive(tmp_path/"old", analytic=False)
    cache = cache_module.HistoricalReferences(tmp_path/"old")
    assert cache.load(payload) is not None
    assert cache.load(payload, analytic=True) is None
    ref["routes"]["analytic80"] = {"result": _result(80, analytic=True)}
    ref["routes"]["analytic80"]["result"]["global"]["any_event"] = ".6"
    _write(folder/"reference.json", ref)
    assert cache.load(payload, analytic=True) is None


def test_changed_input_and_wrong_archived_input_are_not_reused(tmp_path):
    payload, folder, _ = _archive(tmp_path/"old")
    cache = cache_module.HistoricalReferences(tmp_path/"old")
    changed = copy.deepcopy(payload)
    changed["reports"] = [{"id": "different"}]
    assert cache.load(changed) is None
    _write(folder/"input.json", changed)
    assert cache.load(payload) is None


@pytest.mark.parametrize("field", ["python", "mpmath"])
def test_environment_mismatch_is_a_hard_error(tmp_path, field):
    _archive(tmp_path/"old")
    env = {"python": sys.version, "mpmath": mpmath.__version__}
    env[field] = "different-version"
    _write(tmp_path/"old/environment.json", env)
    with pytest.raises(ValueError, match="environment"):
        cache_module.HistoricalReferences(tmp_path/"old")


def test_changed_frozen_source_manifest_or_current_reference_is_rejected(tmp_path, monkeypatch):
    payload, _, _ = _archive(tmp_path/"old")
    cache = cache_module.HistoricalReferences(tmp_path/"old")
    frozen = tmp_path/"old/frozen_source"/cache_module._REFERENCE_RELATIVE
    frozen.write_bytes(frozen.read_bytes()+b"\n# changed\n")
    with pytest.raises(ValueError, match="source changed"):
        cache.load(payload)
    with pytest.raises(ValueError, match="manifest"):
        cache_module.HistoricalReferences(tmp_path/"old")
    frozen.write_bytes(cache_module._CURRENT_REFERENCE.read_bytes())
    current = tmp_path/"different_reference.py"
    current.write_text("# a different implementation\n")
    monkeypatch.setattr(cache_module, "_CURRENT_REFERENCE", current)
    with pytest.raises(ValueError, match="differs from current"):
        cache_module.HistoricalReferences(tmp_path/"old")


def test_single_explicit_tree_never_falls_back_to_sibling_archive(tmp_path):
    payload, own_folder, ref = _archive(tmp_path/"own")
    _archive(tmp_path/"sibling")
    ref["complete"] = False
    _write(own_folder/"reference.json", ref)
    cache = cache_module.HistoricalReferences(tmp_path/"own")
    assert cache.load(payload) is None


def test_cache_validation_does_not_call_any_inference_function(tmp_path, monkeypatch):
    import forensics.inference.h5_model_a_reference as reference
    import forensics.inference.h5_model_a as main
    def forbidden(*args, **kwargs):
        raise AssertionError("a read-only cache must never call a model")
    monkeypatch.setattr(reference, "infer_reference", forbidden)
    monkeypatch.setattr(reference, "infer_analytic", forbidden)
    monkeypatch.setattr(main, "infer", forbidden)
    payload, _, _ = _archive(tmp_path/"old")
    assert cache_module.HistoricalReferences(tmp_path/"old").load(payload, analytic=True) is not None
