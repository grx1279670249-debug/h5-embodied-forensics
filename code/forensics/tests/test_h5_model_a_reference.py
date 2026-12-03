"""Independent checks of the new positive and finite reference paths."""
import ast
import copy
from decimal import Decimal, localcontext
import inspect
import json
from pathlib import Path

import pytest

from forensics.inference.h5_model_a_contract import adapt_payload
from forensics.inference.h5_model_a_reference import infer_reference, infer_analytic
from forensics.inference.h5_reference import infer_reference as legacy_reference
from forensics.inference.h5_model_a import infer


FIXTURE = Path(__file__).parents[1] / "fixtures/h5_offline_v1/public/case_0001.json"


def _payload(g=".6", noise="center"):
    old = json.loads(FIXTURE.read_text())
    old["reports"] = []
    return adapt_payload(old, illumination=g, noise=noise)


def _report(pid, index, q=".55", outcome=1):
    return {"id": f"report_{index}", "patch_id": pid, "source_group": "visual_0",
            "repeat_group": "visual_0:"+pid, "modality": "visual", "quality": q,
            "qualification": outcome != 0,
            "outcome": ("indeterminate", "buckling_cue", "suspected", "local_no_detection")[outcome]}


def _numbers(output):
    assert output["status"] == "ok", output
    result = {"log_evidence": Decimal(str(output["log_evidence"]))}
    for key, value in output["global"].items():
        if key == "branch_source":
            result.update(("global/"+k, Decimal(str(v))) for k, v in value.items())
        else:
            result["global/"+key] = Decimal(str(value))
    for pid, row in output["patches"].items():
        result.update((pid+"/"+k, Decimal(str(v))) for k, v in row.items())
    return result


def _compare(a, b, tolerance="1e-30"):
    av, bv = _numbers(a), _numbers(b)
    assert av.keys() == bv.keys()
    with localcontext() as ctx:
        ctx.prec = 110
        differences = {k: abs(v-bv[k]) for k, v in av.items()}
        worst = max(differences, key=differences.get)
        assert differences[worst] <= Decimal(tolerance), (worst, differences[worst])


@pytest.mark.parametrize("g", ["0", ".2", ".6", "1"])
@pytest.mark.parametrize("noise", ["center", "eta025", "eta075", "uniform"])
def test_empty_history_exact_reference(g, noise):
    p = _payload(g, noise)
    result = infer_reference(p, precision=60)
    _compare(result, infer_analytic(p))
    assert len(result["patches"]) == 144
    assert result["diagnostics"]["quadrature"][0]["nodes"] == 0


def test_four_positions_mixed_history_three_numerical_paths():
    p = _payload()
    ids = sorted(p["prior"]["structural_probabilities"])[:4]
    for i, pid in enumerate(ids):
        for t in range(3):
            p["reports"].append(_report(pid, i*3+t, (".80", ".55", ".300001")[(i+t)%3], (i+t)%4))
    analytic = infer_analytic(p)
    low = infer_reference(p, precision=60)
    high = infer_reference(p, precision=80)
    split = infer_reference(p, precision=80, subdivided=True)
    for item in (low, high, split):
        _compare(item, analytic)
    _compare(infer(p), analytic, "1e-8")
    untouched = sorted(set(p["prior"]["structural_probabilities"])-set(ids))[0]
    assert Decimal(high["patches"][untouched]["eligible"]) == Decimal(".55")
    empty = infer_analytic(_payload())
    assert high["patches"][untouched]["mimic"] == empty["patches"][untouched]["mimic"]


def test_original_reference_quality_compatibility():
    old = json.loads(FIXTURE.read_text())
    p = adapt_payload(old)
    _compare(infer_reference(p, precision=60), legacy_reference(old, precision=80))
    _compare(infer_analytic(p), legacy_reference(old, precision=80))


def test_pure_noise_preserves_full_prior_and_changes_only_log_evidence():
    p = _payload("0")
    prior = infer_analytic(p)
    ids = sorted(p["prior"]["structural_probabilities"])[:2]
    for i in range(8):
        p["reports"].append(_report(ids[i%2], i, ".55", i%4))
    result = infer_reference(p, precision=60)
    _compare({**result, "log_evidence": prior["log_evidence"]}, prior)
    with localcontext() as ctx:
        ctx.prec = 90
        expected = sum(Decimal(x).ln()*2 for x in p["observation_model"]["noise_distribution"])
        assert abs(Decimal(result["log_evidence"])-expected) < Decimal("1e-50")


def test_long_full_scope_positive_reference():
    p = _payload("1")
    for i, pid in enumerate(sorted(p["prior"]["structural_probabilities"])):
        for t in range(32):
            p["reports"].append(_report(pid, 32*i+t, ".8" if t%2 == 0 else ".55", 1))
    low = infer_reference(p, precision=60)
    high = infer_reference(p, precision=80)
    _compare(low, high)
    _compare(infer(p), high, "1e-8")
    assert low["diagnostics"]["observed_positions"] == 144
    assert low["diagnostics"]["report_count"] == 4608
    assert max(q["groups"] for q in low["diagnostics"]["quadrature"]) < 144


@pytest.mark.parametrize("edit,expected", [
    (lambda p: p.update(private=True), "input_error"),
    (lambda p: p.update(schema_version="h5.offline.v1"), "input_error"),
    (lambda p: p["observation_model"].update(illumination=".4"), "out_of_scope"),
    (lambda p: p["observation_model"].update(illumination="NaN"), "input_error"),
    (lambda p: p["observation_model"].update(noise_distribution=[".1"]*4), "input_error"),
    (lambda p: p["prior"].update(gamma_rate="2"), "out_of_scope"),
    (lambda p: p["reports"][0].update(quality=".3"), "out_of_scope"),
    (lambda p: p["reports"][0].update(quality="NaN"), "input_error"),
    (lambda p: p["reports"][0].update(quality=0.5), "input_error"),
    (lambda p: p["reports"][0].update(qualification=False), "input_error"),
    (lambda p: p["reports"][0].update(source_group="visual_1"), "out_of_scope"),
    (lambda p: p["reports"].append(copy.deepcopy(p["reports"][0])), "input_error"),
])
def test_independent_parser_rejects_invalid_inputs(edit, expected):
    p = _payload()
    pid = next(iter(p["prior"]["structural_probabilities"]))
    p["reports"] = [_report(pid, 0)]
    edit(p)
    assert infer_reference(p)["status"] == expected
    assert infer_analytic(p)["status"] == expected


def test_finite_reference_cannot_silently_expand_to_many_positions():
    p = _payload()
    p["reports"] = [_report(pid, i) for i, pid in enumerate(list(p["prior"]["structural_probabilities"])[:5])]
    assert infer_analytic(p)["status"] == "out_of_scope"


def test_reference_has_no_production_or_simulator_import():
    import forensics.inference.h5_model_a_reference as module
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.level
            assert not (node.module or "").startswith("forensics")
        elif isinstance(node, ast.Import):
            assert all(not x.name.startswith("forensics") for x in node.names)


def test_pure_power_cache_hits_are_exact_and_routes_are_isolated():
    import forensics.inference.h5_model_a_reference as module
    from mpmath import mp
    module.clear_caches()
    ctx = mp.clone()
    ctx.dps = 156
    t, area = ctx.mpf(".125"), ctx.mpf(".5")
    expected = (ctx.exp(area*ctx.log(t)), -ctx.expm1(area*ctx.log(t)))
    first = module._area_powers(ctx, t, (area,), False)[area]
    second = module._area_powers(ctx, t, (area,), False)[area]
    assert tuple(x._mpf_ for x in first) == tuple(x._mpf_ for x in expected)
    assert tuple(x._mpf_ for x in second) == tuple(x._mpf_ for x in first)
    assert module.cache_info()["area_powers"]["hits"] == 1
    assert module.cache_info()["area_powers"]["misses"] == 1
    split = module._area_powers(ctx, t, (area,), True)[area]
    assert tuple(x._mpf_ for x in split) == tuple(x._mpf_ for x in first)
    assert module.cache_info()["area_powers"]["misses"] == 2
    high = mp.clone()
    high.dps = 176
    module._area_powers(high, high.mpf(".125"), (high.mpf(".5"),), False)
    assert module.cache_info()["area_powers"]["misses"] == 3
    assert module.cache_info()["area_powers"]["entries"] == 3
    for _, (value, _) in module._POWER_CACHE.entries.items():
        assert all(type(raw) is tuple and all(type(x) is int for x in raw) for raw in value)
    module.clear_caches()


def test_lru_cache_enforces_bytes_entries_and_recency():
    from forensics.inference.h5_model_a_reference import _BoundedCache
    cache = _BoundedCache(100, 2)
    cache.put("a", (1,), 40)
    cache.put("b", (2,), 40)
    assert cache.get("a") == (1,)
    cache.put("c", (3,), 40)
    assert cache.get("b") is None
    assert cache.get("a") == (1,)
    cache.put("d", (4,), 80)
    assert cache.info()["entries"] == 1
    assert cache.info()["accounted_bytes"] == 80
    cache.put("too_large", (5,), 101)
    assert cache.get("too_large") is None
    assert cache.info()["accounted_bytes"] <= cache.info()["max_bytes"]
    assert cache.info()["entries"] <= cache.info()["max_entries"]


def test_cached_inference_preserves_exact_deterministic_output():
    import forensics.inference.h5_model_a_reference as module
    p = _payload(".6")
    pid = next(iter(p["prior"]["structural_probabilities"]))
    p["reports"] = [_report(pid, 0), _report(pid, 1, ".8", 3)]
    module.clear_caches()
    cold = infer_reference(p, precision=60)
    assert cold["status"] == "ok"
    info = module.cache_info()
    warm = infer_reference(p, precision=60)
    assert cold == warm
    assert module.cache_info()["area_powers"]["hits"] > info["area_powers"]["hits"]
    assert module.cache_info()["area_powers"]["accounted_bytes"] <= 192*1024**2
    assert module.cache_info()["nodes"]["accounted_bytes"] <= 64*1024**2
    assert module.cache_info()["total_max_accounted_bytes"] == 256*1024**2
