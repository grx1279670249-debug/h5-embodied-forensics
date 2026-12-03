"""Public nominal surface classification, independent of observations and truth.

The registered target is assumed to be a boundary of its owning component.
Other-component analytic solids determine cover/contact. A view catalogue,
hidden instance location, detector result or historical omission never enters
this module. Areas below are weighted sample estimates, not exact Boolean CAD
intersection areas or a proof of continuous-surface completeness.
"""
from __future__ import annotations

import math

VERSION = 'h5.whole_bridge_public_surface_scope.v1'
CLASSES = ('external', 'solid_contact_or_covered', 'boundary_unknown')


def _need(value, message):
    if not value:
        raise ValueError(message)


def _number(value, label, *, positive=False):
    _need(type(value) in (int, float) and math.isfinite(value), label + ': finite number required')
    _need(not positive or value > 0, label + ': positive value required')
    return float(value)


def _solid_constraints(solid, point, outward):
    """Interior-positive metric constraints and directional derivatives."""
    p = solid.frame.local(point)
    n = tuple(sum(outward[j] * axis[j] for j in range(3)) for axis in solid.frame.axes)
    if solid.kind == 'box':
        return [(solid.size[i] / 2 - sign * p[i], -sign * n[i])
                for i in range(3) for sign in (-1, 1)]
    if solid.kind == 'cylinder':
        radius = math.hypot(p[0], p[1])
        radial_derivative = 0. if radius == 0 else -(p[0] * n[0] + p[1] * n[1]) / radius
        return [(solid.size[0] - radius, radial_derivative),
                (solid.size[2] / 2 - p[2], -n[2]),
                (solid.size[2] / 2 + p[2], n[2])]
    _need(solid.kind == 'prism', 'unsupported analytic solid type')
    constraints = [(solid.size[0] / 2 - p[0], -n[0]),
                   (solid.size[0] / 2 + p[0], n[0])]
    for i, a in enumerate(solid.section_yz):
        b = solid.section_yz[(i + 1) % len(solid.section_yz)]
        ny, nz = b[1] - a[1], a[0] - b[0]
        length = math.hypot(ny, nz)
        _need(length > 0, 'duplicate prism vertices')
        ny, nz = ny / length, nz / length
        constraints.append((ny * a[0] + nz * a[1] - ny * p[1] - nz * p[2],
                            -ny * n[1] - nz * n[2]))
    return constraints


def classify_surface_point(geometry, surface, uv, tolerance_m=1e-6):
    """Classify a public point against other-component solids.

    Strict containment is distinguished from exact outward contact. Contact is
    confirmed only at a numerical boundary where the target's outward normal
    enters every active boundary constraint. Tangency and the rest of the
    tolerance band stay unknown. Classification says nothing about camera
    visibility, reachability, detection or engineering condition.
    """
    tolerance = _number(tolerance_m, 'surface classification tolerance', positive=True)
    if isinstance(surface, str):
        surface = geometry.surface(surface)
    _need(isinstance(uv, (list, tuple)) and len(uv) == 2, 'UV pair required')
    u, v = (_number(x, 'surface coordinate') for x in uv)
    _need(0 <= u <= surface.width and 0 <= v <= surface.height, 'point outside registered surface bounds')
    point, normal = surface.point(u, v), surface.normal(u, v)
    owners = [s for s in geometry.solids if s.component_id == surface.component_id]
    _need(bool(owners), 'registered target has no owning public solid')
    own_constraints = [_solid_constraints(s, point, normal) for s in owners]
    _need(any(min(x[0] for x in constraints) >= -tolerance for constraints in own_constraints),
          'registered target point does not lie on or in its owning component')
    _need(not any(min(x[0] for x in constraints) > tolerance for constraints in own_constraints),
          'target is inside its own component; an exterior surface registration is required')
    inside, contact, boundary, details = [], [], [], []
    for solid in geometry.solids:
        if solid.component_id == surface.component_id:
            continue
        constraints = _solid_constraints(solid, point, normal)
        slack = min(x[0] for x in constraints)
        if slack < -tolerance:
            continue
        numerical_eps = min(tolerance / 16, 1e-12 * max(1., *solid.size))
        active = [derivative for distance, derivative in constraints if abs(distance) <= numerical_eps]
        if slack > tolerance:
            relation = 'strict_inside'
            inside.append(solid.solid_id)
        elif slack >= -numerical_eps and active and all(d > 1e-12 for d in active):
            relation = 'exact_outward_contact'
            contact.append(solid.solid_id)
        else:
            relation = 'boundary_or_contact_unresolved'
            boundary.append(solid.solid_id)
        details.append(dict(solid_id=solid.solid_id, component_id=solid.component_id,
                            relation=relation, minimum_constraint_clearance_m=slack))
    classification = ('solid_contact_or_covered' if inside or contact else
                      'boundary_unknown' if boundary else 'external')
    return dict(schema_version=VERSION, surface_id=surface.surface_id, component_id=surface.component_id,
                uv_m=[u, v], point_world_m=list(point), classification=classification,
                other_solid_ids=sorted(inside + contact + boundary),
                inside_solid_ids=sorted(inside), contact_solid_ids=sorted(contact),
                boundary_solid_ids=sorted(boundary), relations=sorted(details, key=lambda x: x['solid_id']),
                tolerance_m=tolerance, classification_basis='public_analytic_other_component_solids',
                catalogue_opportunity_assessed=False, engineering_condition_assessed=False)


def audit_task_surface_scope(geometry, registry, *, tolerance_m=1e-6):
    """Partition all registered task sample weights; deduplicate physical faces.

    Multiple task grids on one surface retain separate task denominators. The
    unique-surface summary uses an inventory grid first, then the denser grid,
    then task ID. Reference-only surfaces never add target obligations or area.
    Full registered scope and all private truth remain unchanged.
    """
    _need(isinstance(registry, dict) and bool(registry), 'nonempty public task registry required')
    tasks, grouped, references = {}, {}, set()
    for tid, entry in sorted(registry.items()):
        _need(entry.get('task_id', tid) == tid, 'task mapping identity differs')
        sid = entry['surface_id']
        surface = geometry.surface(sid)
        _need(surface.component_id == entry['component_id'], 'task surface owner differs')
        patches = entry['patches']
        _need(isinstance(patches, dict) and bool(patches), 'complete registered task sample map required')
        _need(set(entry.get('full_scope_patch_ids', patches)) == set(patches), 'full task scope differs from samples')
        reference = entry.get('reference_id')
        if reference:
            geometry.surface(reference)
            references.add(reference)
        areas = {name: 0. for name in CLASSES}
        counts = {name: 0 for name in CLASSES}
        samples = {}
        for pid, patch in sorted(patches.items()):
            _need(patch.get('surface_id', sid) == sid, 'task sample belongs to another surface')
            area = _number(patch['area_m2'], 'sample area', positive=True)
            classified = classify_surface_point(geometry, surface, patch['uv_m'], tolerance_m=tolerance_m)
            name = classified['classification']
            areas[name] += area
            counts[name] += 1
            samples[pid] = dict(classified, patch_id=pid, area_m2=area)
        total = math.fsum(p['area_m2'] for p in patches.values())
        nominal = surface.width * surface.height
        _need(math.isclose(total, nominal, abs_tol=1e-9, rel_tol=1e-10), 'registered grid area differs from full surface')
        _need(sum(counts.values()) == len(patches) and math.isclose(math.fsum(areas.values()), total,
              abs_tol=1e-9, rel_tol=1e-10), 'surface class partition lost area or samples')
        tasks[tid] = dict(task_id=tid, task_kind=entry['task_kind'], component_id=entry['component_id'],
                          surface_id=sid, full_sample_count=len(patches), full_area_m2=total,
                          area_by_class_m2=areas, sample_count_by_class=counts, samples=samples,
                          classes_mutually_exclusive_and_exhaustive=True,
                          full_scope_preserved=True, area_is_finite_quadrature_estimate=True)
        grouped.setdefault(sid, []).append(tid)
    physical = {}
    for sid, tids in sorted(grouped.items()):
        selected = min(tids, key=lambda tid: (tasks[tid]['task_kind'] != 'inventory',
                                              -tasks[tid]['full_sample_count'], tid))
        chosen = tasks[selected]
        physical[sid] = dict(surface_id=sid, task_ids=sorted(tids), accounting_task_id=selected,
                             full_area_m2=chosen['full_area_m2'], area_by_class_m2=chosen['area_by_class_m2'])
    return dict(schema_version=VERSION, task_count=len(tasks), tasks=tasks,
                unique_target_surface_count=len(physical), physical_surfaces=physical,
                physical_area_m2=math.fsum(r['full_area_m2'] for r in physical.values()),
                physical_area_by_class_m2={name: math.fsum(r['area_by_class_m2'][name] for r in physical.values())
                                           for name in CLASSES},
                reference_only_surface_ids=sorted(references - set(physical)),
                reference_only_surfaces_count_as_tasks=False,
                unique_surface_grid_rule='inventory first, then most samples, then task ID',
                coverage_and_visibility_assessed=False, truth_filtering_performed=False,
                engineering_grade=None, engineering_grade_status='NOT_ASSESSED')
