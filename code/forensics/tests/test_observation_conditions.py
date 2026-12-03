"""The nominal conditions boundary must never manufacture acquired evidence."""
import copy
import inspect
import json
import math

import pytest

from forensics.evidence.observation_conditions import (
    ConditionsError, PROFILE, describe_nominal_conditions, geometry_quality,
    validate_nominal_conditions,
)


def describe(**changes):
    inputs = dict(action_id="visual_action_0004", patch_id="P2_C1:shell:r00:s1_1",
                  geometric_status="observed", distance_m=1.5, incidence_cos=0.98,
                  q_geometry=0.8, profile=PROFILE)
    inputs.update(changes)
    return describe_nominal_conditions(**inputs)


def test_public_json_roundtrip_has_no_acquisition_or_quality_guarantee():
    original = describe()
    restored = json.loads(json.dumps(original, allow_nan=False))
    assert validate_nominal_conditions(restored) is None
    assert restored == original
    assert restored["evidence_role"] == "candidate_geometry"
    assert restored["counts_as_acquired_evidence"] is False
    assert restored["h5_reference_support"]["actual_qualification"] == "not_assessed"
    assert restored["h5_reference_support"]["completion"] == "not_assessed"
    assert restored["illumination"] == {"status": "not_modelled"}
    assert restored["camera_calibration"]["status"] == "missing"
    assert restored["gsd"]["status"] == "missing"


@pytest.mark.parametrize("q,supported", [(math.nextafter(.8, 0), False), (.8, True), (1, True), (0, False)])
def test_reference_quality_endpoint_is_inclusive_but_not_qualification(q, supported):
    value = describe(q_geometry=q)
    assert value["h5_reference_support"]["reference_quality_supported"] is supported
    assert value["h5_reference_support"]["actual_qualification"] == "not_assessed"
    validate_nominal_conditions(value)


def test_occlusion_out_of_view_and_low_quality_remain_distinct():
    low = describe(q_geometry=.4)
    blocked = describe(geometric_status="occluded", q_geometry=None)
    outside = describe(geometric_status="out_of_view", q_geometry=None, incidence_cos=-.5)
    values = [low, blocked, outside]
    assert len({v["h5_reference_support"]["reason"] for v in values}) == 3
    for value in values:
        validate_nominal_conditions(value)
        assert value["h5_reference_support"]["reference_quality_supported"] is False
        assert value["counts_as_acquired_evidence"] is False


@pytest.mark.parametrize("status", ["occluded", "out_of_view"])
@pytest.mark.parametrize("q", [0, .2, .8, True])
def test_nonvisible_candidates_cannot_carry_a_manufactured_quality(status, q):
    with pytest.raises(ConditionsError):
        describe(geometric_status=status, q_geometry=q)


@pytest.mark.parametrize("field", ["distance_m", "incidence_cos", "q_geometry"])
@pytest.mark.parametrize("invalid", [True, False, float("nan"), float("inf"), -float("inf"), "0.8", None])
def test_non_numeric_or_nonfinite_geometry_rejected(field, invalid):
    with pytest.raises(ConditionsError):
        describe(**{field: invalid})


@pytest.mark.parametrize("changes", [
    {"distance_m": -1}, {"distance_m": 0}, {"incidence_cos": 0},
    {"incidence_cos": -1}, {"incidence_cos": 1.01}, {"q_geometry": -0.1},
    {"q_geometry": 1.01}, {"profile": "measured_camera.v1"},
    {"geometric_status": "acquired"}, {"action_id": ""}, {"patch_id": " padded "},
])
def test_invalid_geometry_profile_or_identity_rejected(changes):
    with pytest.raises(ConditionsError):
        describe(**changes)


@pytest.mark.parametrize("field", ["E", "M", "C", "truth_id", "source_degraded", "acquisition_id"])
def test_private_or_acquisition_keyword_injection_rejected(field):
    with pytest.raises(TypeError):
        describe(**{field: True})


@pytest.mark.parametrize("location", [None, "geometry", "illumination", "h5_reference_support"])
@pytest.mark.parametrize("field", ["E", "M", "C", "private_truth", "acquisition_id"])
def test_json_validation_rejects_private_and_extra_fields_at_every_level(location, field):
    value = describe()
    target = value if location is None else value[location]
    target[field] = True
    with pytest.raises(ConditionsError):
        validate_nominal_conditions(value)


@pytest.mark.parametrize("field,forged", [
    ("basis", "actual_capture"), ("evidence_role", "acquisition"),
    ("counts_as_acquired_evidence", True), ("counts_as_acquired_evidence", 0),
    ("camera_calibration", {"status": "calibrated"}),
    ("gsd", {"status": "available", "mm_per_pixel": .1}),
    ("illumination", {"status": "measured"}),
])
def test_json_cannot_be_promoted_to_real_evidence_or_measured_conditions(field, forged):
    value = describe()
    value[field] = forged
    with pytest.raises(ConditionsError):
        validate_nominal_conditions(value)


@pytest.mark.parametrize("field,forged", [
    ("reference_quality_supported", 1), ("actual_qualification", "eligible"),
    ("completion", "complete"), ("quality_threshold", .3), ("reason", "correct_detection"),
])
def test_json_support_and_semantics_cannot_be_overridden(field, forged):
    value = describe()
    value["h5_reference_support"][field] = forged
    with pytest.raises(ConditionsError):
        validate_nominal_conditions(value)


def test_json_validation_recomputes_support_and_does_not_mutate_input():
    value = describe()
    preserved = copy.deepcopy(value)
    validate_nominal_conditions(value)
    assert value == preserved
    value["geometry"]["q_geometry"] = .79
    with pytest.raises(ConditionsError):
        validate_nominal_conditions(value)


def test_explicit_proxy_parameters_match_existing_rational_definition():
    # A frontal point at the declared distance scale has half the platform quality.
    assert geometry_quality(distance_m=5, incidence_cos=1, quality_scale=1,
                            platform_multiplier=.9, decay_length_m=5) == .45
    assert geometry_quality(distance_m=5, incidence_cos=.5, quality_scale=1,
                            platform_multiplier=.9, decay_length_m=5) == .225
    assert geometry_quality(distance_m=0, incidence_cos=1, quality_scale=1,
                            platform_multiplier=2, decay_length_m=5) == 1
    for function in (geometry_quality, describe_nominal_conditions):
        assert all(p.default is inspect.Parameter.empty
                   for p in inspect.signature(function).parameters.values())


@pytest.mark.parametrize("field,invalid", [
    ("quality_scale", True), ("quality_scale", 1.1),
    ("platform_multiplier", float("nan")), ("platform_multiplier", -1),
    ("decay_length_m", 0), ("decay_length_m", float("inf")),
    ("distance_m", False), ("incidence_cos", -1),
])
def test_proxy_parameters_must_be_explicit_finite_and_physical(field, invalid):
    values = dict(distance_m=1, incidence_cos=.9, quality_scale=1,
                  platform_multiplier=.9, decay_length_m=5)
    values[field] = invalid
    with pytest.raises(ConditionsError):
        geometry_quality(**values)
