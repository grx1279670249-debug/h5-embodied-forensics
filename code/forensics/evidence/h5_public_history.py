"""Deployable history projections. Pairing and generation metadata stay with the caller in evaluation."""
from copy import deepcopy
import json
import math

from forensics.inference.h5_surface_evidence import SurfaceReport


SCHEMA = "inspection_history.v1"
PAIR_ARCHIVE_V2 = "surface_exposure_study.v2"
VIEWS = frozenset(("near", "far", "left", "right"))


def paired_history(view, first, second, *, component, patch, prior):
    if view not in VIEWS or not patch.startswith(component + ":") or not math.isfinite(prior) or not 0 < prior < 1:
        raise ValueError("invalid declared inspection context")
    return dict(schema=SCHEMA, component=component, patch=patch, prior=prior, observations=[
        dict(capture="capture-1", view="near", report=SurfaceReport.from_wire(first).to_wire()),
        dict(capture="capture-2", view=view, report=SurfaceReport.from_wire(second).to_wire())])


def read_legacy_pair(row, *, archive_version, component, patch, prior):
    if archive_version != PAIR_ARCHIVE_V2:
        raise ValueError("unsupported paired archive")
    return paired_history(row["view"], json.loads(row["first"]), json.loads(row["second"]),
                          component=component, patch=patch, prior=prior)


def validate_paired_history(history):
    """Models consume only this schema, including when loading a previously exported training history."""
    if set(history) != {"schema", "component", "patch", "prior", "observations"} or history["schema"] != SCHEMA:
        raise ValueError("invalid public history fields")
    first, second = history["observations"]
    canonical = paired_history(second["view"], first["report"], second["report"], component=history["component"],
                               patch=history["patch"], prior=history["prior"])
    if canonical != history:
        raise ValueError("unexpected capture, view, or report field")
    return canonical


def published_action(event):
    """External policy/training input from an executor receipt, with archive IDs and selector debug data excluded."""
    allowed = ("i", "action", "task", "mode", "src", "dst", "root", "occ", "pose", "pose_occ", "success",
               "start", "time", "fees", "readings", "frames", "observed_items", "task_observation")
    return {k: deepcopy(event[k]) for k in allowed if k in event}
