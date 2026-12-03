"""A minimal M2 consumer: schema validation and observational summaries only.

This module imports no simulation code and reads no evaluation truth. Detection
records are not unique target counts; sampled quality coverage is not completion.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from forensics.evidence.schema import (
    ObservationEvent, TaskSpec, observation_from_dict, observation_to_dict,
    task_from_dict, task_to_dict,
)


def validate_for_task(task: TaskSpec, event: ObservationEvent) -> None:
    if event.task_id != task.task_id:
        raise ValueError("observation belongs to a different task")
    candidates = {(v.agent_id, v.viewpoint_id) for v in task.candidates}
    if (event.agent_id, event.viewpoint_id) not in candidates:
        raise ValueError("actual viewpoint is not in the task")
    if event.requested_viewpoint_id is not None and (event.agent_id, event.requested_viewpoint_id) not in candidates:
        raise ValueError("requested viewpoint is not in the task")
    if event.step_index > task.max_actions:
        raise ValueError("action budget exceeded")
    if event.remaining_actions is not None and event.remaining_actions != task.max_actions - event.step_index:
        raise ValueError("remaining action budget is inconsistent")
    if event.truncated != (event.step_index == task.max_actions):
        raise ValueError("budget truncation flag is inconsistent")
    if {r.region_id for r in event.regions} != {r.region_id for r in task.regions}:
        raise ValueError("region observations must include every declared region, including unknowns")
    declared = {r.region_id: {s.sample_id for s in r.samples} for r in task.regions}
    frames = {r.coordinate_frame for r in task.regions}
    for region in event.regions:
        if {s.sample_id for s in region.samples} != declared[region.region_id]:
            raise ValueError("sample observations do not match declared surface samples")
    for detection in event.detections:
        if detection.coordinate_frame not in frames or detection.length_unit != task.length_unit:
            raise ValueError("detection coordinates need a declared frame and unit")
        if detection.category is not None and detection.category not in task.target_categories:
            raise ValueError("unsupported observed category")


def write_events(path: str | Path, events: Iterable[ObservationEvent]) -> None:
    with Path(path).open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(observation_to_dict(event), ensure_ascii=False, allow_nan=False) + "\n")


def read_events(path: str | Path) -> list[ObservationEvent]:
    with Path(path).open(encoding="utf-8") as stream:
        return [observation_from_dict(json.loads(line)) for line in stream if line.strip()]


def write_task(path: str | Path, task: TaskSpec) -> None:
    Path(path).write_text(json.dumps(task_to_dict(task), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_task(path: str | Path) -> TaskSpec:
    return task_from_dict(json.loads(Path(path).read_text()))


def summarize(task: TaskSpec, events: Iterable[ObservationEvent]) -> dict:
    events = list(events)
    if not events:
        raise ValueError("no observations to replay")
    seen_ids = set()
    episode = events[0].episode_id
    cumulative = 0.0
    measured = set()
    good = set()
    for step, event in enumerate(events):
        validate_for_task(task, event)
        if event.episode_id != episode or event.step_index != step:
            raise ValueError("replay must be one complete prefix starting with reset observation")
        if event.observation_id in seen_ids:
            raise ValueError("duplicate observation event id")
        seen_ids.add(event.observation_id)
        cumulative += event.action_cost
        if event.cumulative_cost is not None and not math.isclose(event.cumulative_cost, cumulative, abs_tol=1e-8):
            raise ValueError("cumulative cost disagrees with the event history")
        for region in event.regions:
            for sample in region.samples:
                if sample.status == "observed":
                    measured.add(sample.sample_id)
                    if sample.quality_proxy >= task.quality_threshold:
                        good.add(sample.sample_id)
    by_region = []
    required_samples = set()
    for region in task.regions:
        ids = {p.sample_id for p in region.samples}
        if region.required:
            required_samples.update(ids)
        by_region.append({
            "region_id": region.region_id, "declared_samples": len(ids),
            "measured_samples": len(ids & measured), "quality_qualified_samples": len(ids & good),
            "qualified_sample_fraction": len(ids & good) / len(ids) if ids else None,
        })
    return {
        "schema_version": task.schema_version, "task_id": task.task_id, "episode_id": episode,
        "observation_events": len(events), "actions": events[-1].step_index,
        "empty_detection_events": sum(not e.detections for e in events),
        "detection_records_including_repeats": sum(len(e.detections) for e in events),
        "action_failures": sum(e.action_failed for e in events),
        "cumulative_cost": cumulative, "cost_unit": events[-1].cost_unit,
        "budget_unit": task.budget_unit, "truncated": events[-1].truncated,
        "regions": by_region,
        "all_declared_samples_quality_met": bool(required_samples) and required_samples <= good,
        "task_completion_assessed": False, "unique_target_count": None,
        "note": "M2 replay only; sampled quality is not continuous coverage, negative proof or H5 completion",
    }
