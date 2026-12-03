"""Public ownership, historical replay, and unknown legacy measurements."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from forensics.evidence.schema import (
    CandidateView, InspectionRegion, SurfacePoint, TaskSpec,
    component_region_map_for_task, task_from_dict, task_to_dict,
)
from forensics.evidence.replay import read_events, read_task, summarize


def _task():
    # IDs deliberately have no shared naming convention. Ownership must come
    # from the public field rather than parsing a region/surface name.
    return TaskSpec(
        task_id="ownership", component_id="legacy_hint", surface_id="legacy_hint",
        regions=(
            InspectionRegion("a", "north", "north_uv", (SurfacePoint("s1", 0, 0),),
                             component_id="pier_01"),
            InspectionRegion("b", "south", "south_uv", (SurfacePoint("s2", 0, 0),),
                             component_id="pier_01"),
            InspectionRegion("c", "top", "top_uv", (SurfacePoint("s3", 0, 0),),
                             component_id="deck_01"),
        ),
        candidates=(CandidateView(0, "ground"),), target_categories=("crack",),
        length_unit="m", max_actions=4, quality_threshold=0.6,
    )


def test_multiple_surfaces_of_one_component_survive_public_json_roundtrip():
    restored = task_from_dict(json.loads(json.dumps(task_to_dict(_task()))))
    assert component_region_map_for_task(restored) == {
        "pier_01": ("a", "b"), "deck_01": ("c",),
    }


def test_surface_cannot_silently_change_component_or_coordinate_frame():
    task = _task()
    for conflicting in (
        replace(task.regions[1], surface_id="north", coordinate_frame="north_uv", component_id="deck_01"),
        replace(task.regions[1], surface_id="north"),
    ):
        with pytest.raises(ValueError, match="one component and coordinate frame"):
            replace(task, regions=(task.regions[0], conflicting))


def test_v2_requires_explicit_ownership_and_v1_does_not_guess_multi_surface_mapping():
    data = task_to_dict(_task())
    for region in data["regions"]:
        region.pop("component_id")
    with pytest.raises(ValueError, match="component_id required"):
        task_from_dict(data)
    data["schema_version"] = "m2.v1"
    with pytest.raises(ValueError, match="legacy ownership is ambiguous"):
        task_from_dict(data)


def test_v2_detection_frame_unambiguously_identifies_one_surface():
    task = _task()
    ambiguous = replace(task.regions[1], coordinate_frame=task.regions[0].coordinate_frame)
    with pytest.raises(ValueError, match="frame must identify exactly one surface"):
        replace(task, regions=(task.regions[0], ambiguous))


def test_archived_v1_single_surface_examples_still_replay_without_rewriting():
    archive = Path(__file__).parents[1] / "demo_output_bridge"
    task_paths = sorted(archive.glob("*.task.json"))
    assert len(task_paths) == 4
    for path in task_paths:
        task = read_task(path)
        assert task.schema_version == "m2.v1"
        mapping = component_region_map_for_task(task)
        assert mapping == {task.component_id: tuple(r.region_id for r in task.regions)}
        events = read_events(str(path).replace(".task.json", ".events.jsonl"))
        summary = summarize(task, events)
        assert summary["task_completion_assessed"] is False
        assert summary["unique_target_count"] is None


def test_legacy_adapter_never_infers_region_coverage_from_detections():
    from forensics.evidence.placeholder_detector import legacy_task_spec, step_to_observation
    from forensics.sim.config import SimConfig
    from forensics.sim.env import RawDetection, StepResult

    task = legacy_task_spec(SimConfig())
    region = replace(task.regions[0], samples=(SurfacePoint("known_sample", 0.5, 0.5),))
    task = replace(task, regions=(region,))
    for detections in ([], [RawDetection(0.5, 0.5, "red", "square", 1.0, 0.5, 0.0)]):
        step = StepResult(detections, 0, 0, 0.0, False, False, False)
        event = step_to_observation(step, episode_id="legacy", task=task)
        sample = event.regions[0].samples[0]
        assert sample.status == "unknown"
        assert sample.quality_proxy is None
        assert event.sensor_pose is None
        summary = summarize(task, [event])
        assert summary["regions"][0]["quality_qualified_samples"] == 0
        assert summary["all_declared_samples_quality_met"] is False


def test_scene_adapter_aggregates_multiple_surfaces_without_overwriting():
    from forensics.evidence.bridge_adapter import component_region_map, defect_counts_by_component
    from forensics.sim.bridge_surface import (
        BridgeSurfaceConfig, BridgeSurfaceEnv, ComponentSurfaceSpec, SurfaceDefect,
    )

    cfg = BridgeSurfaceConfig(extra_components=(
        ComponentSurfaceSpec("second_face", "railing_01", world_offset_x=10),
    ))
    task = BridgeSurfaceEnv(cfg).task_spec
    expected = tuple(r.region_id for r in task.regions)
    assert len(expected) == 8
    assert component_region_map(cfg) == {"railing_01": expected}
    assert component_region_map_for_task(task_from_dict(task_to_dict(task))) == {"railing_01": expected}
    env = BridgeSurfaceEnv(cfg, defects=(
        SurfaceDefect("a", 0.3, 0.3, "crack"),
        SurfaceDefect("b", 0.3, 0.3, "crack", surface_id="second_face"),
    ))
    env.reset(seed=0)
    assert defect_counts_by_component(env.oracle(), cfg) == {"railing_01": 2}
