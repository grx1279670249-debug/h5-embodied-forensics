"""Deterministic event-to-cell geometry for the approved P2_C1 symbolic pack.

This independent module does not generate a world, infer a probability, acquire
an image, or issue a diagnosis. Rectangles are finite surface-projection proxies
for symbolic checks, not calibrated buckling shapes or camera footprints.

Geometry endpoints use Fraction throughout. Use ``bounds_uv_m`` (or its exact
serialized strings) when constructing boundary fixtures; ``*_approx_m`` is for
display only. No area tolerance removes small positive intersections. Historical
float centres/areas are retained and checked only as public metadata.

PrivateEvent, PrivateMapping and ActualFootprint are evaluator-side objects.
EstimatedFootprint is a distinct public type and cannot substitute for an actual
footprint. These Python types enforce an interface, not a security sandbox.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
from typing import Iterable, Mapping


COMPONENT_ID = "P2_C1"
SURFACE_ID = "P2_C1:shell"
SCOPE_REF = "P2_C1:full_column_7m.v1"
GEOMETRY_REVISION = "mid_tie_column7_2026_10_14"
PUBLIC_VERSION = "p2_c1.event_cells.public.v1"
PRIVATE_VERSION = "p2_c1.event_mapping.private.v1"


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal, Fraction)):
        raise ValueError(name + " must be a finite numeric value")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(name + " must be finite")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(name + " must be finite")
    try:
        # repr/str floats describe the public serialized value, rather than
        # importing an unadvertised binary denominator into the contract.
        return Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(name + " must be a finite number or exact fraction") from exc


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be a nonempty string")
    return value


def _approx(value):
    try:
        result = float(value)
    except OverflowError:
        return None
    # Never export a tiny positive exact area as a seemingly exact zero.
    return result if math.isfinite(result) and (result != 0 or value == 0) else None


def _bounds(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(name + " requires (u0,u1,v0,v1)")
    result = tuple(_number(x, name) for x in value)
    if result[0] >= result[1] or result[2] >= result[3]:
        raise ValueError(name + " must have positive width and height")
    return result


def _intersection(a, b):
    return max(Fraction(0), min(a[1], b[1]) - max(a[0], b[0])) * max(
        Fraction(0), min(a[3], b[3]) - max(a[2], b[2]))


@dataclass(frozen=True)
class PublicCell:
    id: str
    region_id: str
    bounds_uv_m: tuple[Fraction, Fraction, Fraction, Fraction]
    uv_m: tuple[float, float]
    area_m2: float

    def __post_init__(self):
        _identifier(self.id, "cell id")
        _identifier(self.region_id, "region id")
        object.__setattr__(self, "bounds_uv_m", _bounds(self.bounds_uv_m, "cell bounds"))
        if not isinstance(self.uv_m, (tuple, list)) or len(self.uv_m) != 2:
            raise ValueError("two public centre coordinates required")
        centre = tuple(float(_number(x, "public centre")) for x in self.uv_m)
        area = float(_number(self.area_m2, "public area"))
        if any(not math.isfinite(x) for x in centre) or not math.isfinite(area) or area <= 0:
            raise ValueError("finite centre and positive finite public area required")
        object.__setattr__(self, "uv_m", centre)
        object.__setattr__(self, "area_m2", area)

    @property
    def exact_area_m2(self):
        u0, u1, v0, v1 = self.bounds_uv_m
        return (u1-u0)*(v1-v0)

    def to_dict(self):
        return dict(id=self.id, region_id=self.region_id,
                    bounds_uv_m=[str(x) for x in self.bounds_uv_m],
                    bounds_uv_approx_m=[_approx(x) for x in self.bounds_uv_m],
                    uv_m=list(self.uv_m), area_m2=self.area_m2,
                    exact_area_m2=str(self.exact_area_m2))


@dataclass(frozen=True)
class PublicPartition:
    component_id: str
    surface_id: str
    scope_ref: str
    inspection_time: str
    geometry_revision: str
    circumference_m: Fraction
    height_m: Fraction
    cells: tuple[PublicCell, ...]

    def to_dict(self):
        return dict(schema_version=PUBLIC_VERSION, visibility="public_geometry_only",
                    component_id=self.component_id, surface_id=self.surface_id,
                    scope_ref=self.scope_ref, inspection_time=self.inspection_time,
                    geometry_revision=self.geometry_revision,
                    circumference_m=str(self.circumference_m), height_m=str(self.height_m),
                    area_exact_m2=str(self.circumference_m*self.height_m),
                    coordinates="u is periodic circumferential arc length; v is height above column base",
                    boundary_rule="half-open u and v intervals; the upper column rim belongs to the last v cell",
                    canonicalization="shared exact subdivisions of the public circumference and confirmed height/tie parameters; original float bounds checked within 1e-12 m",
                    numeric_contract="fraction strings are exact; approximate bounds are display-only",
                    cells=[cell.to_dict() for cell in self.cells])


def _validate_partition(partition):
    if type(partition) is not PublicPartition:
        raise TypeError("PublicPartition required")
    if (partition.component_id != COMPONENT_ID or partition.surface_id != SURFACE_ID
            or partition.scope_ref != SCOPE_REF or partition.geometry_revision != GEOMETRY_REVISION):
        raise ValueError("the approved P2_C1 component, surface, scope and geometry are required")
    _identifier(partition.inspection_time, "inspection_time")
    width, height = partition.circumference_m, partition.height_m
    if (not isinstance(width, Fraction) or not isinstance(height, Fraction) or width <= 0 or height != 7
            or not math.isclose(float(width), 2*math.pi*.6, rel_tol=1e-14)):
        raise ValueError("positive exact circumference and the full seven-metre height required")
    if not partition.cells or len({c.id for c in partition.cells}) != len(partition.cells):
        raise ValueError("nonempty unique public cells required")
    for cell in partition.cells:
        if type(cell) is not PublicCell:
            raise TypeError("PublicCell required")
        u0, u1, v0, v1 = _bounds(cell.bounds_uv_m, "cell bounds")
        if not (0 <= u0 < u1 <= width and 0 <= v0 < v1 <= height):
            raise ValueError("cell outside the complete column scope")
    for i, left in enumerate(partition.cells):
        if any(_intersection(left.bounds_uv_m, right.bounds_uv_m) > 0
               for right in partition.cells[i+1:]):
            raise ValueError("public cells have overlapping interiors")
    if sum((c.exact_area_m2 for c in partition.cells), Fraction(0)) != width*height:
        raise ValueError("public cells do not cover the complete column area")


def build_public_partition(public_task: Mapping, *, inspection_time: str,
                           samples_per_axis: int = 3) -> PublicPartition:
    """Derive cells from the existing BucklingEnv *public* task, without reset.

    Default 16 x 3 x 3 preserves all 144 IDs, centres and historical areas.
    Other explicit finite subdivision counts serve deterministic partition
    checks only; the caller must provide the matching existing public task.
    """
    _identifier(inspection_time, "inspection_time")
    if type(samples_per_axis) is not int or not 1 <= samples_per_axis <= 20:
        raise ValueError("samples_per_axis must be an integer in [1,20]")
    if not isinstance(public_task, Mapping) or public_task.get("component_id") != COMPONENT_ID:
        raise ValueError("P2_C1 public task required")
    if public_task.get("time_semantics") != "inspection_snapshot_static":
        raise ValueError("inspection-snapshot static task required")
    if public_task.get("bridge_config", {}).get("geometry_revision") != GEOMETRY_REVISION:
        raise ValueError("current confirmed geometry revision required")
    surfaces = public_task.get("surfaces", [])
    if len(surfaces) != 1 or surfaces[0].get("id") != SURFACE_ID or surfaces[0].get("kind") != "cylinder":
        raise ValueError("one complete P2_C1 cylindrical surface required")
    surface = surfaces[0]
    if surface.get("component_id") != COMPONENT_ID:
        raise ValueError("surface component differs")
    width = _number(surface["width_m"], "circumference")
    old_height = _number(surface["height_m"], "height")
    config = public_task["bridge_config"]
    height = _number(config["pier_height_m"], "confirmed column height")
    radius = _number(surface["radius_m"], "radius")
    if (height != 7 or not math.isclose(float(old_height), float(height), rel_tol=0, abs_tol=1e-12)
            or radius != Fraction(3, 5) or not math.isclose(float(width), 2*math.pi*float(radius), rel_tol=1e-14)):
        raise ValueError("current full column dimensions required")
    origin = surface.get("frame", {}).get("origin")
    if not isinstance(origin, (tuple, list)) or len(origin) != 3 or _number(origin[2], "column base") != Fraction(4, 5):
        raise ValueError("column base must be at the confirmed 0.80 m elevation")
    base = _number(origin[2], "column base")
    levels = tuple(_number(x, "tie level") for x in config["tie_beam_levels_m"])
    if not levels:
        raise ValueError("public tie levels required")
    centre = max(levels)
    tie_height = _number(config["tie_beam_height_m"], "tie height")
    if centre != Fraction(43, 10) or tie_height != Fraction(6, 5):
        raise ValueError("confirmed midpoint tie dimensions required")
    cuts = (Fraction(0), Fraction(1), centre-tie_height/2-base,
            centre+tie_height/2-base, height)
    regions = public_task.get("regions", [])
    expected_regions = {f"{SURFACE_ID}:r{i:02d}" for i in range(16)}
    if len(regions) != 16 or {r.get("id") for r in regions} != expected_regions:
        raise ValueError("the original sixteen public regions are required")
    patches = public_task.get("patches", [])
    if len(patches) != 16*samples_per_axis**2 or len({p["id"] for p in patches}) != len(patches):
        raise ValueError("public patch count or identity differs from the requested partition")
    by_id = {p["id"]: p for p in patches}
    cells = []
    for region_index, region in enumerate(sorted(regions, key=lambda r: r["id"])):
        rid = region["id"]
        if region.get("component_id") != COMPONENT_ID or region.get("surface_id") != SURFACE_ID:
            raise ValueError("region component or surface differs")
        raw_bounds = _bounds(region["bounds_uv_m"], "region bounds")
        sector, band = divmod(region_index, 4)
        u0, u1, v0, v1 = width*sector/4, width*(sector+1)/4, cuts[band], cuts[band+1]
        if any(not math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)
               for a, b in zip(raw_bounds, (u0, u1, v0, v1))):
            raise ValueError("region bounds differ from the current public geometry")
        n = samples_per_axis
        # The same exact endpoints are shared by all adjacent children.
        us = tuple(u0+(u1-u0)*i/n for i in range(n+1))
        vs = tuple(v0+(v1-v0)*j/n for j in range(n+1))
        for j in range(n):
            for i in range(n):
                pid = f"{rid}:s{j}_{i}"
                if pid not in by_id:
                    raise ValueError("missing public patch " + pid)
                patch = by_id[pid]
                if patch.get("region_id") != rid:
                    raise ValueError("patch region differs")
                uv = patch["uv_m"]
                if not isinstance(uv, (list, tuple)) or len(uv) != 2:
                    raise ValueError("two public centre coordinates required")
                uv = tuple(float(_number(x, "public centre")) for x in uv)
                bounds = (us[i], us[i+1], vs[j], vs[j+1])
                centre = ((us[i]+us[i+1])/2, (vs[j]+vs[j+1])/2)
                if any(not math.isclose(a, float(b), rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(uv, centre)):
                    raise ValueError("public centre differs from its original subdivision")
                area = float(_number(patch["area_m2"], "public area"))
                expected_area = (us[i+1]-us[i])*(vs[j+1]-vs[j])
                if area <= 0 or not math.isclose(area, float(expected_area), rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("public area differs from its subdivision")
                cells.append(PublicCell(pid, rid, bounds, uv, area))
    partition = PublicPartition(COMPONENT_ID, SURFACE_ID, SCOPE_REF, inspection_time,
                                GEOMETRY_REVISION, width, height, tuple(cells))
    _validate_partition(partition)
    return partition


@dataclass(frozen=True)
class PeriodicRectangle:
    u_start_m: Fraction
    u_extent_m: Fraction
    v_min_m: Fraction
    v_max_m: Fraction

    def __post_init__(self):
        for name in ("u_start_m", "u_extent_m", "v_min_m", "v_max_m"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if self.u_extent_m <= 0 or self.v_max_m <= self.v_min_m:
            raise ValueError("symbolic rectangle must have strictly positive width and height")

    def segments(self, partition):
        width, height = partition.circumference_m, partition.height_m
        if self.u_extent_m > width or not 0 <= self.v_min_m < self.v_max_m <= height:
            raise ValueError("rectangle outside the declared column scope or spans more than one circumference")
        if self.u_extent_m == width:
            return ((Fraction(0), width, self.v_min_m, self.v_max_m),)
        start = self.u_start_m % width
        end = start+self.u_extent_m
        first = (start, min(end, width), self.v_min_m, self.v_max_m)
        return (first,) if end <= width else (first, (Fraction(0), end-width, self.v_min_m, self.v_max_m))

    def to_dict(self):
        return {name: str(getattr(self, name)) for name in
                ("u_start_m", "u_extent_m", "v_min_m", "v_max_m")}


@dataclass(frozen=True)
class PrivateEvent:
    event_id: str
    component_id: str
    surface_id: str
    inspection_time: str
    active: bool
    label_basis: str
    support: PeriodicRectangle
    bar_id: None = None
    scope_ref: str = SCOPE_REF

    def __post_init__(self):
        for field in ("event_id", "component_id", "surface_id", "inspection_time", "label_basis", "scope_ref"):
            _identifier(getattr(self, field), field)
        if type(self.active) is not bool or type(self.support) is not PeriodicRectangle:
            raise ValueError("explicit Boolean active label and PeriodicRectangle required")
        if self.bar_id is not None:
            raise ValueError("this symbolic pack has no verified real rebar identity; bar_id must be None")

    def to_dict(self):
        return dict(visibility="private_evaluation_only", event_id=self.event_id,
                    component_id=self.component_id, surface_id=self.surface_id,
                    scope_ref=self.scope_ref, inspection_time=self.inspection_time,
                    active=self.active, label_basis=self.label_basis,
                    support=self.support.to_dict(), bar_id=self.bar_id,
                    support_semantics="symbolic finite surface-projection rectangle; not rebar shape")


@dataclass(frozen=True)
class PrivateMapping:
    inspection_time: str
    event_overlaps: tuple
    cell_labels: tuple
    event_count: int
    column_has_event: bool
    cell_or: bool

    def to_dict(self):
        return dict(schema_version=PRIVATE_VERSION, visibility="private_evaluation_only",
                    component_id=COMPONENT_ID, surface_id=SURFACE_ID, scope_ref=SCOPE_REF,
                    inspection_time=self.inspection_time, event_count=self.event_count,
                    event_count_semantics="active at the declared inspection snapshot",
                    provided_event_count=len(self.event_overlaps),
                    column_has_event=self.column_has_event, cell_or=self.cell_or,
                    cell_labels=dict(self.cell_labels),
                    event_overlaps=[dict(event_id=eid, active=active,
                        cell_overlaps=[dict(patch_id=pid, overlap_area_exact_m2=str(area),
                                            overlap_area_m2=_approx(area)) for pid, area in rows])
                        for eid, active, rows in self.event_overlaps])


def _same_scope(partition, item):
    for field in ("component_id", "surface_id", "inspection_time", "scope_ref"):
        if getattr(item, field) != getattr(partition, field):
            raise ValueError(field + " does not match the declared inspection scope")
    item.support.segments(partition)


def _events(partition, events):
    rows = tuple(events)
    if any(type(event) is not PrivateEvent for event in rows):
        raise TypeError("PrivateEvent objects required")
    if len({e.event_id for e in rows}) != len(rows):
        raise ValueError("duplicate event_id; repeated observations must not create repeated events")
    for event in rows:
        _same_scope(partition, event)
    return rows


def map_private_events(partition: PublicPartition, events: Iterable[PrivateEvent]) -> PrivateMapping:
    """Compute private positive-area existence labels, never detector reports."""
    _validate_partition(partition)
    events = _events(partition, events)
    labels = {cell.id: False for cell in partition.cells}
    mapped = []
    for event in events:
        segments = event.support.segments(partition)
        overlaps = tuple((cell.id, area) for cell in partition.cells
                         if (area := sum((_intersection(rect, cell.bounds_uv_m)
                                          for rect in segments), Fraction(0))) > 0)
        expected_area = event.support.u_extent_m*(event.support.v_max_m-event.support.v_min_m)
        if sum((area for _, area in overlaps), Fraction(0)) != expected_area:
            raise ValueError("event support is not completely accounted for by the public partition")
        if event.active:
            for pid, _ in overlaps:
                labels[pid] = True
        mapped.append((event.event_id, event.active, overlaps))
    count = sum(e.active for e in events)
    private_or = any(e.active for e in events)
    cell_or = any(labels.values())
    if private_or != cell_or:
        raise ValueError("private whole-column event OR differs from cell OR")
    return PrivateMapping(partition.inspection_time, tuple(mapped), tuple(labels.items()),
                          count, private_or, cell_or)


@dataclass(frozen=True)
class ActualFootprint:
    action_id: str
    acquisition_id: str
    source_id: str
    component_id: str
    surface_id: str
    inspection_time: str
    support: PeriodicRectangle
    basis: str = "symbolic_actual_geometry"
    scope_ref: str = SCOPE_REF

    def __post_init__(self):
        _footprint_fields(self)
        if self.basis != "symbolic_actual_geometry":
            raise ValueError("actual footprint is only a symbolic geometry fixture in this pack")

    def to_dict(self):
        return dict(schema_version="p2_c1.actual_footprint.private.v1",
                    visibility="private_evaluation_only", action_id=self.action_id,
                    acquisition_id=self.acquisition_id, source_id=self.source_id,
                    component_id=self.component_id, surface_id=self.surface_id,
                    inspection_time=self.inspection_time, scope_ref=self.scope_ref,
                    support=self.support.to_dict(), basis=self.basis,
                    real_camera_footprint_implemented=False)


@dataclass(frozen=True)
class EstimatedFootprint:
    action_id: str
    acquisition_id: str
    source_id: str
    component_id: str
    surface_id: str
    inspection_time: str
    support: PeriodicRectangle
    basis: str
    error_description: str
    scope_ref: str = SCOPE_REF

    def __post_init__(self):
        _footprint_fields(self)
        if self.basis not in {"nominal_public_geometry", "estimated_from_executed_feedback"}:
            raise ValueError("a declared public nominal or estimated footprint basis is required")
        _identifier(self.error_description, "error_description")

    def to_dict(self):
        return dict(schema_version="p2_c1.estimated_footprint.public.v1",
                    visibility="public_estimate_only", action_id=self.action_id,
                    acquisition_id=self.acquisition_id, source_id=self.source_id,
                    component_id=self.component_id, surface_id=self.surface_id,
                    inspection_time=self.inspection_time, scope_ref=self.scope_ref,
                    support=self.support.to_dict(), basis=self.basis,
                    error_description=self.error_description, actual_coverage_guaranteed=False)


def _footprint_fields(value):
    for field in ("action_id", "acquisition_id", "source_id", "component_id", "surface_id", "inspection_time", "scope_ref"):
        _identifier(getattr(value, field), field)
    if type(value.support) is not PeriodicRectangle:
        raise TypeError("PeriodicRectangle footprint support required")


def evaluate_actual_overlap(partition: PublicPartition, events: Iterable[PrivateEvent],
                            footprint: ActualFootprint) -> dict:
    """Private geometry only: an intersection establishes neither E nor R/Y.

    No actual footprint is derived from the event support. The caller provides
    a separate symbolic executed-acquisition fixture; this is not a camera
    renderer or evidence of a real acquisition.
    """
    _validate_partition(partition)
    if type(footprint) is not ActualFootprint:
        raise TypeError("ActualFootprint required; an EstimatedFootprint is not actual coverage")
    _same_scope(partition, footprint)
    events = _events(partition, events)
    actual = footprint.support.segments(partition)
    result = []
    for event in events:
        area = sum((_intersection(a, b) for a in actual
                    for b in event.support.segments(partition)), Fraction(0))
        result.append(dict(event_id=event.event_id, active=event.active,
                           overlap_area_exact_m2=str(area), overlap_area_m2=_approx(area),
                           positive_area_overlap=area > 0,
                           active_event_overlap=event.active and area > 0))
    return dict(schema_version="p2_c1.actual_overlap.private.v1", visibility="private_evaluation_only",
                component_id=COMPONENT_ID, surface_id=SURFACE_ID, scope_ref=SCOPE_REF,
                action_id=footprint.action_id, acquisition_id=footprint.acquisition_id,
                source_id=footprint.source_id, inspection_time=partition.inspection_time,
                event_overlaps=result,
                overlapping_active_event_ids=[r["event_id"] for r in result if r["active_event_overlap"]],
                establishes_eligibility=False, establishes_detection=False, creates_report=False)


def locate_public_cell(partition: PublicPartition, u_m, v_m) -> str:
    """Half-open point ownership for public geometry; not an event label rule."""
    _validate_partition(partition)
    u = _number(u_m, "u") % partition.circumference_m
    v = _number(v_m, "v")
    if not 0 <= v <= partition.height_m:
        raise ValueError("point height outside the column scope")
    hits = []
    for cell in partition.cells:
        u0, u1, v0, v1 = cell.bounds_uv_m
        if u0 <= u < u1 and (v0 <= v < v1 or v == v1 == partition.height_m):
            hits.append(cell.id)
    if len(hits) != 1:
        raise ValueError("public partition does not give unique half-open ownership")
    return hits[0]
