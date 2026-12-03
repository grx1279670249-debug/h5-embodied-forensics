"""Opportunity denominators and public/private boundaries, without simulation."""
import copy
import json
import math

import pytest

from forensics.evidence.view_opportunity import (
    OpportunityError, classify_action, summarize_opportunities,
    REFERENCE, INTERMEDIATE, WEAK, INVISIBLE,
)


def scope():
    return [{"patch_id": "p1", "area_m2": 1, "region_id": "r1"},
            {"patch_id": "p2", "area_m2": 3, "region_id": "r1"},
            {"patch_id": "p3", "area_m2": 6, "region_id": "r2"}]


def action(aid="a1", qualities=(.8, .5, None)):
    return {"action_id": aid, "profile": "synthetic_rational_q.v1", "basis": "synthetic_nominal_geometry",
            "evidence_role": "candidate_geometry", "counts_as_acquired_evidence": False,
            "rows": [{"patch_id": "p" + str(i),
                      "geometry_status": "occluded" if q is None else "observed",
                      "q_geometry": q} for i, q in enumerate(qualities, 1)]}


def summarize(actions, declared=None):
    return summarize_opportunities(scope() if declared is None else declared, actions,
                                   q_ref=.8, q_diag=.3)


def test_full_denominator_area_weighting_and_duplicate_coverage():
    result = summarize([action("a1"), action("a2")])
    coverage = result["coverage"]
    assert coverage["scope_patch_count"] == 3
    assert coverage["scope_area_m2"] == 10
    assert coverage["reference_supported_patch_fraction"] == pytest.approx(1 / 3)
    assert coverage["reference_supported_area_m2"] == 1
    assert coverage["reference_supported_area_fraction"] == .1
    assert result["patches"][0]["reference_candidate_count"] == 2
    assert result["regions"][0]["reference_supported_area_fraction"] == .25
    assert result["regions"][1]["reference_supported_area_fraction"] == 0
    expanded = summarize([action("a1"), action("a2"), action("a3", (None, None, .9))])
    assert expanded["coverage"]["reference_supported_area_fraction"] == .7
    assert expanded["coverage"]["reference_supported_patch_count"] == 2


@pytest.mark.parametrize("qualities,category", [
    ((.8, None, None), REFERENCE),
    ((math.nextafter(.8, 0), None, None), INTERMEDIATE),
    ((math.nextafter(.3, 1), None, None), INTERMEDIATE),
    ((.3, 0, None), WEAK), ((None, None, None), INVISIBLE),
])
def test_exact_threshold_boundaries(qualities, category):
    result = classify_action(scope(), action(qualities=qualities), q_ref=.8, q_diag=.3)
    assert result["category"] == category
    assert result["normal_candidate"] is (category == REFERENCE)
    assert all(r["latent_eligibility"] == "not_assessed" for r in result["rows"])
    assert all(r["counts_as_acquired_evidence"] is False for r in result["rows"])


def test_negative_candidates_are_retained_and_gaps_never_become_healthy():
    actions = [action("reference"), action("medium", (.7, .5, None)),
               action("weak", (.3, .1, None)), action("invisible", (None, None, None))]
    result = summarize(actions)
    assert result["normal_candidate_ids"] == ["reference"]
    assert result["diagnostic_candidate_ids"] == ["invisible", "medium", "weak"]
    assert set(result["category_counts"].values()) == {1}
    assert {g["reason"] for g in result["gaps"]} == {
        "quality_outside_reference", "no_nominal_geometric_opportunity_in_supplied_candidates"}
    assert all(g["health_conclusion"] == "not_assessed" for g in result["gaps"])
    assert len(result["actions"]) == 4
    assert all(len(a["rows"]) == 3 for a in result["actions"])


def test_empty_candidates_do_not_establish_physical_unobservability():
    result = summarize([])
    assert result["coverage"]["scope_area_m2"] == 10
    assert result["coverage"]["reference_supported_area_fraction"] == 0
    assert result["coverage"]["unsupported_patch_ids"] == ["p1", "p2", "p3"]
    assert {g["reason"] for g in result["gaps"]} == {"no_candidates_provided"}


def test_input_order_determinism_json_roundtrip_and_no_mutation():
    declared = scope()
    actions = [action("b"), action("a", (.7, .1, None))]
    original = copy.deepcopy((declared, actions))
    result = summarize(actions, declared)
    assert (declared, actions) == original
    for candidate in actions:
        candidate["rows"].reverse()
    reordered = summarize(list(reversed(actions)), list(reversed(declared)))
    assert result == reordered
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_optional_regions_are_all_or_none():
    declared = scope()
    for patch in declared:
        patch.pop("region_id")
    assert summarize([action()], declared)["regions"] == []
    declared[0]["region_id"] = "r1"
    with pytest.raises(OpportunityError):
        summarize([action()], declared)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "unknown"])
def test_every_action_must_describe_exactly_the_whole_scope(problem):
    candidate = action()
    if problem == "missing":
        candidate["rows"].pop()
    elif problem == "duplicate":
        candidate["rows"].append(copy.deepcopy(candidate["rows"][0]))
    else:
        candidate["rows"][0]["patch_id"] = "outside"
    with pytest.raises(OpportunityError):
        summarize([candidate])


def test_duplicate_action_and_scope_id_rejected():
    with pytest.raises(OpportunityError):
        summarize([action(), action()])
    declared = scope() + [copy.deepcopy(scope()[0])]
    with pytest.raises(OpportunityError):
        summarize([action()], declared)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -1, 0, "1"])
def test_area_must_be_positive_finite_and_not_boolean(value):
    declared = scope()
    declared[0]["area_m2"] = value
    with pytest.raises(OpportunityError):
        summarize([action()], declared)


def test_finite_individual_areas_cannot_overflow_scope_total():
    declared = scope()
    for patch in declared:
        patch["area_m2"] = 1e308
    with pytest.raises(OpportunityError):
        summarize([], declared)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -.1, 1.1, "0.8"])
def test_observed_quality_must_be_finite_probability_range_number(value):
    with pytest.raises(OpportunityError):
        summarize([action(qualities=(value, .5, None))])


@pytest.mark.parametrize("status", ["occluded", "out_of_view"])
def test_nonvisible_quality_cannot_be_zero_or_high(status):
    for q in (0, .9):
        candidate = action()
        candidate["rows"][0].update(geometry_status=status, q_geometry=q)
        with pytest.raises(OpportunityError):
            summarize([candidate])


@pytest.mark.parametrize("q_ref,q_diag", [(True, .3), (.8, False), (float("nan"), .3),
                                          (.8, float("inf")), (.3, .3), (.2, .3), (1.1, .3), (.8, -1)])
def test_thresholds_are_explicit_ordered_finite_numbers(q_ref, q_diag):
    with pytest.raises(OpportunityError):
        summarize_opportunities(scope(), [action()], q_ref=q_ref, q_diag=q_diag)


@pytest.mark.parametrize("field", ["E", "M", "C", "private_occluders", "truth_id", "acquisition_id"])
@pytest.mark.parametrize("location", ["scope", "action", "row"])
def test_private_or_acquisition_fields_are_rejected_without_silent_projection(field, location):
    declared, candidate = scope(), action()
    target = declared[0] if location == "scope" else candidate if location == "action" else candidate["rows"][0]
    target[field] = True
    with pytest.raises(OpportunityError):
        summarize([candidate], declared)


@pytest.mark.parametrize("field,value", [("basis", "actual_capture"),
                                         ("profile", "unknown_quality.v1"),
                                         ("evidence_role", "acquisition"),
                                         ("counts_as_acquired_evidence", True),
                                         ("counts_as_acquired_evidence", 0)])
def test_only_explicit_candidate_roles_are_allowed(field, value):
    candidate = action()
    candidate[field] = value
    with pytest.raises(OpportunityError):
        summarize([candidate])


@pytest.mark.parametrize("location,field", [("scope", "area_m2"), ("action", "basis"), ("action", "profile"),
                                           ("row", "q_geometry"), ("row", "geometry_status")])
def test_missing_required_fields_rejected(location, field):
    declared, candidate = scope(), action()
    target = declared[0] if location == "scope" else candidate if location == "action" else candidate["rows"][0]
    target.pop(field)
    with pytest.raises(OpportunityError):
        summarize([candidate], declared)
