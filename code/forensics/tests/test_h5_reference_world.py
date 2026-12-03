"""Independent probability and privacy checks for the reference generator.

The sampling oracle integrates explicitly controlled, disjoint uniform
intervals. It does not call the generator's probability helper or reuse its
branch implementation; the second oracle is the existing Decimal reference.
"""

import copy
import itertools
import json
import math
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from forensics.inference.h5_reference import _joint_report, _parse
from forensics.sim.h5_reference_world import (
    JOINT_OUTCOMES,
    ReferenceWorld,
    joint_probabilities,
)


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "h5_offline_v1"
PATCH = "P2_C1:shell:r00:s1_1"
SECOND = "P2_C1:shell:r00:s2_1"


def _base():
    payload = json.loads((FIXTURES / "public" / "case_0007.json").read_text())
    payload["reports"] = []
    return payload


def _world(b=False, e=True, m=False, c=False, seed=8871):
    return ReferenceWorld(
        _base(), seed, cell_overrides={PATCH: {"b": b, "e": e, "m": m}},
        source_degraded_override=c,
    )


def _midpoints(probabilities):
    """A partition of [0,1) constructed outside the sampled implementation."""
    left = 0.0
    for probability in probabilities:
        p = float(probability)
        if p:
            yield left + p / 2, p
        left += p
    assert left == pytest.approx(1, abs=1e-15)


def _controlled_paths(model, b, e, m, c):
    """All executable path cells and their independent Lebesgue measures."""
    u, v = float(model["false_admission"]), float(model["false_rejection"])
    h = float(model["eligible_mimic_trigger"]) if m else 0.0
    k = float(model["joint_mimic_trigger"]) if m else 0.0
    if e:
        yield v, {"eligibility_rejection": v / 2}
        admitted = {"eligibility_rejection": (v + 1) / 2}
        if h:
            yield (1-v)*h, {**admitted, "eligible_mimic_trigger": h / 2}
        base = {
            **admitted, "eligible_mimic_trigger": (h + 1) / 2,
        }
        table = model["visual_table"]["degraded" if c else "normal"][
            "present" if b else "absent"]
        for value, probability in _midpoints(table):
            yield (1-v)*(1-h)*probability, {**base, "base_classification": value}
    else:
        if k:
            yield k, {"ineligible_mimic_trigger": k / 2}
        ordinary = {"ineligible_mimic_trigger": (k + 1) / 2}
        yield (1-k)*(1-u), {**ordinary, "ordinary_admission": (u + 1) / 2}
        admitted = {**ordinary, "ordinary_admission": u / 2}
        for value, probability in _midpoints(model["background"]):
            yield (1-k)*u*probability, {
                **admitted, "background_classification": value,
            }


@pytest.mark.parametrize("b,e,m,c", tuple(itertools.product((False, True), repeat=4)))
def test_all_sixteen_state_rows_match_independent_decimal_and_path_measures(b, e, m, c):
    payload = _base()
    world = _world(b, e, m, c)
    masses = defaultdict(float)
    paths = list(_controlled_paths(payload["model"], b, e, m, c))
    assert math.fsum(weight for weight, _ in paths) == pytest.approx(1, abs=1e-15)
    for index, (weight, uniforms) in enumerate(paths):
        report = world.observe(f"controlled-path-{index}", PATCH, "0.81",
                               uniform_overrides=uniforms)
        assert set(report) == {"qualification", "outcome"}
        masses[(report["qualification"], report["outcome"])] += weight
    with localcontext() as context:
        context.prec = 80
        model = _parse(payload)[4]
        expected = tuple(_joint_report(r, y, int(b), int(e), int(m),
                                       "degraded" if c else "normal", model)
                         for r, y in JOINT_OUTCOMES)
    actual = joint_probabilities(payload["model"], b=b, e=e, m=m, c=c)
    assert tuple(JOINT_OUTCOMES) == (
        (False, "indeterminate"), (True, "buckling_cue"),
        (True, "suspected"), (True, "local_no_detection"),
    )
    assert len(actual) == 4
    for category, probability, reference in zip(JOINT_OUTCOMES, actual, expected):
        assert float(probability) == pytest.approx(float(reference), abs=1e-15)
        assert masses[category] == pytest.approx(float(reference), abs=1e-15)


def test_retransmission_returns_same_report_without_new_draws_or_mutable_aliases():
    world = _world()
    controls = {"eligibility_rejection": 0.9, "base_classification": 0.5}
    first = world.observe("capture-one", PATCH, "0.81", uniform_overrides=controls)
    snapshot = world.snapshot()
    repeated = world.observe("capture-one", PATCH, "0.810", uniform_overrides=controls)
    assert repeated == first
    assert world.snapshot() == snapshot
    first["outcome"] = "mutated-by-caller"
    repeated["qualification"] = "mutated-by-caller"
    snapshot["cells"][PATCH]["b"] = not snapshot["cells"][PATCH]["b"]
    assert world.observe("capture-one", PATCH, "0.81",
                         uniform_overrides=controls)["outcome"] != "mutated-by-caller"
    assert world.snapshot()["cells"][PATCH]["b"] is False
    for quality, uniforms in (
        ("0.82", controls),
        ("0.81", {"eligibility_rejection": 0.8, "base_classification": 0.5}),
        ("0.81", None),
    ):
        unchanged = world.snapshot()
        with pytest.raises(ValueError):
            world.observe("capture-one", PATCH, quality, uniform_overrides=uniforms)
        assert world.snapshot() == unchanged


def test_new_capture_identity_keeps_static_truth_and_draws_only_its_own_residuals():
    world = ReferenceWorld(_base(), 38734)
    before = world.snapshot()
    for acquisition in ("new-one", "new-two", "new-three"):
        world.observe(acquisition, PATCH, "0.81")
        world.observe(acquisition, SECOND, "0.82")
    after = world.snapshot()
    for name in ("seed", "branch", "lambda", "source_degraded", "cells", "world_draw_audit"):
        assert after[name] == before[name], name
    audits = after["observation_audits"]
    assert len(audits) == 6
    assert {(row["acquisition_id"], row["patch_id"]) for row in audits} == {
        (acquisition, patch) for acquisition in ("new-one", "new-two", "new-three")
        for patch in (PATCH, SECOND)
    }


def test_keyed_residual_draws_do_not_depend_on_processing_order_or_fixture_draws():
    first, second = ReferenceWorld(_base(), 4827), ReferenceWorld(_base(), 4827)
    queries = [("capture-one", PATCH), ("capture-one", SECOND), ("capture-two", PATCH)]
    forward = {key: first.observe(*key, "0.81") for key in queries}
    reverse = {key: second.observe(*key, "0.81") for key in reversed(queries)}
    assert forward == reverse
    by_key = lambda snapshot: {
        (row["acquisition_id"], row["patch_id"]): row
        for row in snapshot["observation_audits"]
    }
    assert by_key(first.snapshot()) == by_key(second.snapshot())
    for name in ("branch", "lambda", "source_degraded", "cells", "world_draw_audit"):
        assert first.snapshot()[name] == second.snapshot()[name]
    fresh = ReferenceWorld(_base(), 4827)
    fresh.observe("private-fixture", PATCH, "0.81",
                  uniform_overrides={"eligibility_rejection": 0.01})
    assert fresh.observe("capture-two", PATCH, "0.81") == forward[("capture-two", PATCH)]


def test_prior_geometry_is_preserved_and_mimic_total_matches_approved_column_rate():
    payload = _base()
    saved = copy.deepcopy(payload)
    world = ReferenceWorld(payload, 1948)
    cells = world.snapshot()["cells"]
    assert payload == saved
    assert len(cells) == 144
    assert set(cells) == {patch["id"] for patch in payload["scope"]["patches"]}
    assert math.fsum(row["area_share"] for row in cells.values()) == pytest.approx(1)
    assert 1-math.prod(1-row["mimic_probability"] for row in cells.values()) == pytest.approx(
        0.10, abs=1e-13, rel=0)
    for row in cells.values():
        assert row["mimic_probability"] == pytest.approx(
            -math.expm1(math.log(0.9)*row["area_share"]), abs=1e-15)
    # A private test intervention changes the designated latent cell only.
    alternate = ReferenceWorld(payload, 1948, cell_overrides={
        PATCH: {"b": not cells[PATCH]["b"]},
    }).snapshot()
    for patch, row in cells.items():
        if patch != PATCH:
            assert alternate["cells"][patch] == row
    assert alternate["source_degraded"] == world.snapshot()["source_degraded"]


@pytest.mark.parametrize("quality", ("0.79", "0.30", "NaN", "-1", "1.1", True))
def test_out_of_scope_or_invalid_quality_does_not_create_observation(quality):
    world = _world()
    before = world.snapshot()
    with pytest.raises(ValueError):
        world.observe("bad-quality", PATCH, quality)
    assert world.snapshot() == before


@pytest.mark.parametrize("uniforms", (
    {"eligibility_rejection": -0.1},
    {"eligibility_rejection": 1},
    {"eligibility_rejection": float("nan")},
    {"eligibility_rejection": True},
    {"not_a_declared_stage": 0.5},
))
def test_invalid_private_path_control_fails_without_partial_observation(uniforms):
    world = _world()
    before = world.snapshot()
    with pytest.raises(ValueError):
        world.observe("bad-control", PATCH, "0.81", uniform_overrides=uniforms)
    assert world.snapshot() == before


@pytest.mark.parametrize("overrides", (
    {PATCH: {"e": 1}}, {PATCH: {"b": "false"}}, {PATCH: {"M": True}},
    {"outside-public-scope": {"b": True}},
))
def test_hidden_state_fixture_validation_is_strict(overrides):
    with pytest.raises(ValueError):
        ReferenceWorld(_base(), 7412, cell_overrides=overrides)


def test_public_report_contains_no_truth_or_private_generation_reason():
    world = _world(b=False, e=False, m=True)
    result = world.observe("private-trigger-fixture", PATCH, "0.81",
                           uniform_overrides={"ineligible_mimic_trigger": 0.1})
    assert result == {"qualification": True, "outcome": "buckling_cue"}
    audit = world.snapshot()["observation_audits"][-1]
    assert audit["report"] == result
    assert audit["stages"]["ineligible_mimic_trigger"]["status"] == "executed"
    assert audit["stages"]["ordinary_admission"]["status"] == "not_executed"
    assert audit["stages"]["background_classification"]["status"] == "not_executed"
    assert audit["stages"]["eligibility_rejection"]["status"] == "not_executed"


def test_actual_base_positive_is_not_relabelled_as_a_mimic_trigger_from_final_report():
    world = _world(b=True, e=True, m=True)
    report = world.observe("base-positive-with-mimic-present", PATCH, "0.81",
                           uniform_overrides={"eligibility_rejection": 0.9,
                                              "eligible_mimic_trigger": 0.9,
                                              "base_classification": 0.1})
    assert report == {"qualification": True, "outcome": "buckling_cue"}
    audit = world.snapshot()["observation_audits"][-1]
    assert audit["path"] == "eligible_base_classification"
    assert audit["stages"]["eligible_mimic_trigger"]["result"] is False
    assert audit["stages"]["base_classification"]["status"] == "executed"
    assert audit["stages"]["ineligible_mimic_trigger"]["status"] == "not_executed"


def test_new_world_gamma_branch_and_local_priors_follow_independent_draw_identities():
    payload = _base()
    branches = set()
    for seed in (9730, 9731, 9732, 9733, 9734, 9735, 9736, 9737):
        state = ReferenceWorld(payload, seed).snapshot()
        branches.add(state["branch"])
        assert state["branch"] == (
            "S" if state["world_draw_audit"]["branch"]["uniform"] < 0.5 else "F")
        if state["branch"] == "S":
            assert state["lambda"] is None
            for patch, row in state["cells"].items():
                assert row["event_probability"] == float(
                    payload["prior"]["structural_probabilities"][patch])
        else:
            uniform = state["world_draw_audit"]["lambda"]["uniform"]
            assert state["lambda"] == pytest.approx(-math.log(1-uniform), abs=1e-15)
            for row in state["cells"].values():
                assert row["event_probability"] == pytest.approx(
                    1-math.exp(-state["lambda"]*row["area_share"]), abs=1e-15)
        for patch, row in state["cells"].items():
            assert row["b"] == (
                state["world_draw_audit"]["cells"][patch]["b"]["uniform"]
                < row["event_probability"])
    assert branches == {"S", "F"}
