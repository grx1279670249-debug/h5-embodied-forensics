"""Independent invariants for the bounded, deterministic event-mapping package.

Fixtures are symbolic geometry, not calibrated engineering damage samples.
No observation probability or inference code is exercised by these tests.
"""
from dataclasses import replace
from fractions import Fraction as F
import json
import math

import pytest

from forensics.sim.buckling_env import BucklingConfig, BucklingEnv
from forensics.sim.p2_c1_event_mapping import (
    ActualFootprint, EstimatedFootprint, PeriodicRectangle, PrivateEvent,
    build_public_partition, evaluate_actual_overlap, locate_public_cell, map_private_events,
)


TIME = "symbolic_inspection_snapshot_0"


@pytest.fixture(scope="module")
def task():
    # Construction reads public geometry only: no reset, world draw or capture.
    return BucklingEnv(BucklingConfig(ultrasound_enabled=False))._task


@pytest.fixture(scope="module")
def partition(task):
    return build_public_partition(task, inspection_time=TIME)


def cell(partition, suffix="r00:s0_0"):
    return next(c for c in partition.cells if c.id == "P2_C1:shell:" + suffix)


def interior(partition, suffix="r00:s0_0"):
    u0, u1, v0, v1 = cell(partition, suffix).bounds_uv_m
    return PeriodicRectangle(u0 + (u1-u0)/4, (u1-u0)/2,
                             v0 + (v1-v0)/4, v0 + 3*(v1-v0)/4)


def event(partition, support=None, event_id="event_1", **changes):
    fields = dict(event_id=event_id, component_id=partition.component_id,
                  surface_id=partition.surface_id, inspection_time=TIME,
                  active=True, label_basis="symbolic_fixture_not_engineering_label",
                  support=support or interior(partition), bar_id=None)
    fields.update(changes)
    return PrivateEvent(**fields)


def mapped(partition, events):
    return map_private_events(partition, events).to_dict()


def positive_ids(result):
    return {key for key, value in result["cell_labels"].items() if value}


def test_old_ids_centres_and_areas_preserved(partition, task):
    old = {p["id"]: p for p in task["patches"]}
    assert len(partition.cells) == len(old) == 144
    assert len({c.region_id for c in partition.cells}) == 16
    assert {c.id for c in partition.cells} == set(old)
    for c in partition.cells:
        assert tuple(c.uv_m) == tuple(old[c.id]["uv_m"])
        assert c.area_m2 == old[c.id]["area_m2"]
    assert math.isclose(float(partition.circumference_m), 2*math.pi*.6)
    assert math.isclose(float(partition.height_m), 7.)


def test_every_atomic_slab_has_exactly_one_owner(partition):
    # Independent tiling oracle: split at every boundary, count owners at each
    # open slab's midpoint. This detects gaps and double area, including seams.
    us = sorted({x for c in partition.cells for x in c.bounds_uv_m[:2]})
    vs = sorted({x for c in partition.cells for x in c.bounds_uv_m[2:]})
    assert (us[0], us[-1], vs[0], vs[-1]) == (
        0, partition.circumference_m, 0, partition.height_m)
    for left, right in zip(us, us[1:]):
        for bottom, top in zip(vs, vs[1:]):
            u, v = (left+right)/2, (bottom+top)/2
            assert sum(a <= u < b and c <= v < d
                       for a,b,c,d in (p.bounds_uv_m for p in partition.cells)) == 1
    exact_area = sum((b-a)*(d-c) for a,b,c,d in
                     (p.bounds_uv_m for p in partition.cells))
    assert exact_area == partition.circumference_m * partition.height_m


def test_no_events_and_inactive_events(partition):
    for events in ([], [event(partition, active=False)]):
        result = mapped(partition, events)
        assert result["event_count"] == 0
        assert not result["column_has_event"] and not result["cell_or"]
        assert positive_ids(result) == set()


def test_one_event_crossing_two_cells_stays_one(partition):
    a, b = cell(partition), cell(partition, "r00:s0_1")
    u0,u1,v0,v1 = a.bounds_uv_m
    _,u2,_,_ = b.bounds_uv_m
    support = PeriodicRectangle((u0+u1)/2, (u2-u0)/2,
                                v0+(v1-v0)/4, v0+3*(v1-v0)/4)
    result = mapped(partition, [event(partition, support)])
    assert result["event_count"] == 1
    assert result["column_has_event"] and result["cell_or"]
    assert positive_ids(result) == {a.id, b.id}


def test_periodic_seam_and_integer_turns(partition):
    u0,u1,v0,v1 = cell(partition).bounds_uv_m
    width = (u1-u0)/2
    base = PeriodicRectangle(partition.circumference_m-width/2, width,
                              v0+(v1-v0)/4, v0+3*(v1-v0)/4)
    expected = {"P2_C1:shell:r00:s0_0", "P2_C1:shell:r12:s0_2"}
    results = []
    for turns in (-3, 0, 5):
        support = replace(base, u_start_m=base.u_start_m+turns*partition.circumference_m)
        result = mapped(partition, [event(partition, support)])
        assert result["event_count"] == 1
        assert positive_ids(result) == expected
        results.append(result["event_overlaps"])
    assert results[0] == results[1] == results[2]


def test_two_private_events_in_same_cell_are_not_merged(partition):
    result = mapped(partition, [event(partition, event_id="first"),
                                event(partition, event_id="second")])
    assert result["event_count"] == 2
    assert positive_ids(result) == {cell(partition).id}
    assert {r["event_id"] for r in result["event_overlaps"]} == {"first", "second"}


def test_boundary_only_contact_and_tiny_positive_overlap(partition):
    a, b = cell(partition), cell(partition, "r00:s0_1")
    u0,u1,v0,v1 = a.bounds_uv_m
    support = PeriodicRectangle(u0, u1-u0, v0+(v1-v0)/4, v0+3*(v1-v0)/4)
    result = mapped(partition, [event(partition, support)])
    assert positive_ids(result) == {a.id}
    tiny = F(1, 10**40)  # Not a new damage scale: test that no area cutoff exists.
    result = mapped(partition, [event(partition, replace(support, u_extent_m=u1-u0+tiny))])
    assert positive_ids(result) == {a.id, b.id}


def test_full_circumference_maps_every_cell_in_one_height_row(partition):
    a = cell(partition)
    _,_,v0,v1 = a.bounds_uv_m
    support = PeriodicRectangle(F(1,7), partition.circumference_m,
                                v0+(v1-v0)/4, v0+3*(v1-v0)/4)
    result = mapped(partition, [event(partition, support)])
    assert result["event_count"] == 1
    assert len(positive_ids(result)) == 12


def test_grid_refinement_does_not_create_events(partition):
    original = event(partition)
    reference = mapped(partition, [original])
    for n in (2, 4):
        other_task = BucklingEnv(BucklingConfig(samples_per_axis=n, ultrasound_enabled=False))._task
        other = build_public_partition(other_task, inspection_time=TIME, samples_per_axis=n)
        result = mapped(other, [original])
        assert result["event_count"] == reference["event_count"] == 1
        assert result["column_has_event"] == result["cell_or"] == reference["column_has_event"]
        area = sum(F(row["overlap_area_exact_m2"]) for row in result["event_overlaps"][0]["cell_overlaps"])
        support = original.support
        assert area == support.u_extent_m*(support.v_max_m-support.v_min_m)


def test_half_open_ownership_at_seam_internal_boundary_and_top(partition):
    a, b = cell(partition), cell(partition, "r00:s0_1")
    _,u1,v0,v1 = a.bounds_uv_m
    assert locate_public_cell(partition,u1,(v0+v1)/2) == b.id
    assert locate_public_cell(partition,partition.circumference_m,(v0+v1)/2) == a.id
    assert locate_public_cell(partition,0,partition.height_m) == "P2_C1:shell:r03:s2_0"


def test_centre_visible_is_not_event_overlap(partition):
    u0,u1,v0,v1 = cell(partition).bounds_uv_m
    du,dv=u1-u0,v1-v0
    small_event = PeriodicRectangle(u0+du/10,du/10,v0+dv/10,v0+dv/5)
    centre = PeriodicRectangle(u0+2*du/5,du/5,v0+2*dv/5,v0+3*dv/5)
    footprint = ActualFootprint("action","capture","source",partition.component_id,
                               partition.surface_id,TIME,centre)
    private_events=[event(partition,small_event)]
    assert mapped(partition,private_events)["column_has_event"]
    assert evaluate_actual_overlap(partition,private_events,footprint)["overlapping_active_event_ids"] == []


def test_scope_time_identity_and_degenerate_inputs_rejected(partition):
    original = event(partition)
    invalid = [
        [original, original],
        [replace(original, component_id="P2_C2")],
        [replace(original, surface_id="P2_C2:shell")],
        [replace(original, inspection_time="another_inspection")],
    ]
    for events in invalid:
        with pytest.raises(ValueError):
            mapped(partition, events)
    for args in [(0,0,0,1), (0,1,1,1), (0,1,-1,1),
                 (0,1,0,partition.height_m+1),
                 (0,partition.circumference_m+1,0,1)]:
        with pytest.raises(ValueError):
            mapped(partition, [event(partition, PeriodicRectangle(*args))])


def test_public_partition_has_no_dependency_on_private_events(partition):
    before = json.dumps(partition.to_dict(), sort_keys=True)
    mapped(partition, [])
    mapped(partition, [event(partition, event_id="SECRET_EVENT")])
    assert json.dumps(partition.to_dict(), sort_keys=True) == before
    for word in ("SECRET_EVENT", "event_overlaps", "cell_labels", "bar_id", "eligible"):
        assert word not in before


def test_geometric_overlap_accepts_only_actual_footprint(partition):
    common = dict(action_id="symbolic_action", acquisition_id="capture_1",
                  source_id="symbolic_camera", component_id=partition.component_id,
                  surface_id=partition.surface_id, inspection_time=TIME,
                  support=interior(partition))
    actual = ActualFootprint(**common)
    estimated = EstimatedFootprint(**common, basis="nominal_public_geometry",
                                    error_description="symbolic_uncertain_footprint")
    events = [event(partition)]
    baseline = mapped(partition, events)
    result = evaluate_actual_overlap(partition, events, actual)
    assert result is not None
    assert mapped(partition, events) == baseline  # Observation cannot mutate truth.
    with pytest.raises((TypeError, ValueError)):
        evaluate_actual_overlap(partition, events, estimated)
    # This geometric query must not manufacture a report, E or a decision.
    text = json.dumps(result)
    for key in ('"eligible":', '"outcome":', '"decision":', '"probability":'):
        assert key not in text


def test_partition_rejects_missing_or_mismatched_legacy_metadata(task):
    import copy
    for corrupt in ("missing_patch", "shifted_centre", "wrong_area", "missing_region"):
        candidate = copy.deepcopy(task)
        if corrupt == "missing_patch":
            candidate["patches"].pop()
        elif corrupt == "shifted_centre":
            candidate["patches"][0]["uv_m"][0] += .1
        elif corrupt == "wrong_area":
            candidate["patches"][0]["area_m2"] *= 2
        else:
            candidate["regions"].pop()
        with pytest.raises(ValueError):
            build_public_partition(candidate, inspection_time=TIME)
