"""Classify public nominal candidate geometry without acquiring any evidence.

Every action must describe the complete declared scope. Normal-candidate
membership uses only the supplied public geometry and explicit quality bounds;
it says nothing about hidden morphology eligibility, future observations or
health. Known geometry may be used upstream, but private occluders/truth must
never be used to construct this input. This module cannot certify that provenance.
"""
from __future__ import annotations

import math


SCHEMA = "view_opportunity.v1"
PROFILE = "synthetic_rational_q.v1"
REFERENCE = "reference_quality_candidate"
INTERMEDIATE = "intermediate_quality_unsupported"
WEAK = "weak_quality_unsupported"
INVISIBLE = "no_nominally_visible_patch"
CATEGORIES = (REFERENCE, INTERMEDIATE, WEAK, INVISIBLE)
_ACTION_FIELDS = {"action_id", "profile", "basis", "evidence_role",
                  "counts_as_acquired_evidence", "rows"}
_ROW_FIELDS = {"patch_id", "geometry_status", "q_geometry"}
_STATUSES = {"observed", "occluded", "out_of_view"}


class OpportunityError(ValueError):
    """An incomplete, ambiguous or non-public candidate was supplied."""


def _number(value, name, *, minimum=0, maximum=None, positive=False):
    if type(value) not in (int, float):
        raise OpportunityError(f"{name} requires a finite JSON number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if (not finite or value < minimum or (positive and value == 0)
            or (maximum is not None and value > maximum)):
        raise OpportunityError(f"{name} is outside its supported finite range")
    return value


def _identifier(value, name):
    if type(value) is not str or not value or value != value.strip():
        raise OpportunityError(f"{name} requires a nonempty, unpadded string")
    return value


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != expected:
        raise OpportunityError(f"{name} has missing or unsupported fields")


def _sum(values):
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise OpportunityError("scope area total exceeds finite range") from exc
    if not math.isfinite(total):
        raise OpportunityError("scope area total must be finite")
    return total


def _scope(scope):
    if type(scope) is not list or not scope:
        raise OpportunityError("scope requires a nonempty JSON list")
    lookup = {}
    region_flags = set()
    for patch in scope:
        if type(patch) is not dict:
            raise OpportunityError("scope patches require JSON objects")
        region = "region_id" in patch
        fields = {"patch_id", "area_m2"} | ({"region_id"} if region else set())
        _keys(patch, fields, "scope patch")
        pid = _identifier(patch["patch_id"], "patch_id")
        if pid in lookup:
            raise OpportunityError("duplicate scope patch")
        area = _number(patch["area_m2"], "area_m2", positive=True)
        record = {"patch_id": pid, "area_m2": area}
        if region:
            record["region_id"] = _identifier(patch["region_id"], "region_id")
        region_flags.add(region)
        lookup[pid] = record
    if len(region_flags) != 1:
        raise OpportunityError("region_id must be present for every patch or none")
    lookup = {pid: lookup[pid] for pid in sorted(lookup)}
    _sum(p["area_m2"] for p in lookup.values())
    return lookup


def _thresholds(q_ref, q_diag):
    _number(q_ref, "q_ref", maximum=1)
    _number(q_diag, "q_diag", maximum=1)
    if not q_diag < q_ref:
        raise OpportunityError("thresholds require 0 <= q_diag < q_ref <= 1")


def _classify(scope, action, q_ref, q_diag):
    _keys(action, _ACTION_FIELDS, "action")
    aid = _identifier(action["action_id"], "action_id")
    if type(action["profile"]) is not str or action["profile"] != PROFILE:
        raise OpportunityError("unsupported nominal quality profile")
    if (type(action["basis"]) is not str or action["basis"] != "synthetic_nominal_geometry"
            or type(action["evidence_role"]) is not str
            or action["evidence_role"] != "candidate_geometry"
            or action["counts_as_acquired_evidence"] is not False):
        raise OpportunityError("only explicitly unacquired synthetic candidate geometry is accepted")
    if type(action["rows"]) is not list:
        raise OpportunityError("action rows require a JSON list")
    rows = {}
    for row in action["rows"]:
        _keys(row, _ROW_FIELDS, "action patch")
        pid = _identifier(row["patch_id"], "patch_id")
        if pid not in scope or pid in rows:
            raise OpportunityError("action contains an unknown or duplicate patch")
        status = row["geometry_status"]
        if type(status) is not str or status not in _STATUSES:
            raise OpportunityError("unsupported geometric status")
        q = row["q_geometry"]
        visible = status == "observed"
        if visible:
            _number(q, "q_geometry", maximum=1)
            supported = q >= q_ref
            diagnostic = q > q_diag
            reason = "reference_quality_supported" if supported else "quality_outside_reference"
        else:
            if q is not None:
                raise OpportunityError("occluded/out_of_view rows require q_geometry=null")
            supported = diagnostic = False
            reason = "nominally_" + status
        rows[pid] = {
            **scope[pid], "geometry_status": status, "q_geometry": q,
            "nominally_visible": visible,
            "reference_quality_supported": supported,
            "above_diagnostic_threshold": diagnostic,
            "support_reason": reason,
            "latent_eligibility": "not_assessed",
            "evidence_role": "candidate_geometry",
            "counts_as_acquired_evidence": False,
        }
    if set(rows) != set(scope):
        raise OpportunityError("each action must retain the complete declared scope")
    ordered = [rows[pid] for pid in scope]
    supported = [r for r in ordered if r["reference_quality_supported"]]
    above_diag = [r for r in ordered if r["above_diagnostic_threshold"]]
    visible = [r for r in ordered if r["nominally_visible"]]
    category = (REFERENCE if supported else INTERMEDIATE if above_diag else
                WEAK if visible else INVISIBLE)
    total = _sum(p["area_m2"] for p in scope.values())
    supported_area = _sum(r["area_m2"] for r in supported)
    return {
        "schema": SCHEMA, "profile": action["profile"], "action_id": aid,
        "basis": "synthetic_nominal_geometry", "evidence_role": "candidate_geometry",
        "counts_as_acquired_evidence": False,
        "thresholds": {"q_ref": q_ref, "q_diag": q_diag,
                       "reference_boundary": "inclusive", "diagnostic_boundary": "exclusive"},
        "category": category, "normal_candidate": category == REFERENCE,
        "scope_patch_count": len(scope), "scope_area_m2": total,
        "nominally_visible_patch_count": len(visible),
        "above_diagnostic_patch_count": len(above_diag),
        "reference_supported_patch_count": len(supported),
        "reference_supported_area_m2": supported_area,
        "reference_supported_area_fraction": supported_area / total,
        "latent_eligibility": "not_assessed", "task_completion": "not_assessed",
        "rows": ordered,
    }


def classify_action(scope, action, *, q_ref, q_diag):
    """Classify one full-scope action, with both thresholds explicitly supplied.

    Scope: [{patch_id, area_m2, region_id?}], all or no region identifiers.
    Action: {action_id, profile='synthetic_rational_q.v1', basis='synthetic_nominal_geometry',
             evidence_role='candidate_geometry', counts_as_acquired_evidence=False,
             rows=[{patch_id, geometry_status, q_geometry}]}.
    ``observed`` means nominal geometry here, never a completed acquisition.
    """
    _thresholds(q_ref, q_diag)
    return _classify(_scope(scope), action, q_ref, q_diag)


def summarize_opportunities(scope, actions, *, q_ref, q_diag):
    """Summarize unions using the full-scope area denominator, never view counts.

    Empty action lists are allowed and explicitly describe an unprovided
    candidate set. They do not establish physical unobservability. Order of
    scope, action and row lists cannot change the returned JSON structure.
    """
    _thresholds(q_ref, q_diag)
    declared = _scope(scope)
    if type(actions) is not list:
        raise OpportunityError("actions require a JSON list")
    classified = {}
    for action in actions:
        result = _classify(declared, action, q_ref, q_diag)
        aid = result["action_id"]
        if aid in classified:
            raise OpportunityError("duplicate action_id")
        classified[aid] = result
    ordered = [classified[aid] for aid in sorted(classified)]
    patches = {}
    for pid, patch in declared.items():
        patches[pid] = {**patch, "reference_candidate_ids": [],
                        "above_diagnostic_candidate_ids": [], "nominally_visible_candidate_ids": []}
    for action in ordered:
        for row in action["rows"]:
            p = patches[row["patch_id"]]
            for field, target in (
                ("reference_quality_supported", "reference_candidate_ids"),
                ("above_diagnostic_threshold", "above_diagnostic_candidate_ids"),
                ("nominally_visible", "nominally_visible_candidate_ids"),
            ):
                if row[field]:
                    p[target].append(action["action_id"])
    for patch in patches.values():
        patch["reference_candidate_count"] = len(patch["reference_candidate_ids"])
        patch["above_diagnostic_candidate_count"] = len(patch["above_diagnostic_candidate_ids"])
        patch["nominally_visible_candidate_count"] = len(patch["nominally_visible_candidate_ids"])
        patch["latent_eligibility"] = "not_assessed"
        patch["evidence_role"] = "candidate_geometry"
        patch["counts_as_acquired_evidence"] = False

    def coverage(ids):
        ids = sorted(ids)
        total_area = _sum(declared[pid]["area_m2"] for pid in ids)
        supported = [pid for pid in ids if patches[pid]["reference_candidate_count"]]
        above_diag = [pid for pid in ids if patches[pid]["above_diagnostic_candidate_count"]]
        visible = [pid for pid in ids if patches[pid]["nominally_visible_candidate_count"]]
        supported_area = _sum(declared[pid]["area_m2"] for pid in supported)
        return {
            "scope_patch_count": len(ids), "scope_area_m2": total_area,
            "reference_supported_patch_ids": supported,
            "reference_supported_patch_count": len(supported),
            "reference_supported_patch_fraction": len(supported) / len(ids),
            "reference_supported_area_m2": supported_area,
            "reference_supported_area_fraction": supported_area / total_area,
            "above_diagnostic_patch_count": len(above_diag),
            "above_diagnostic_area_m2": _sum(declared[pid]["area_m2"] for pid in above_diag),
            "nominally_visible_patch_count": len(visible),
            "nominally_visible_area_m2": _sum(declared[pid]["area_m2"] for pid in visible),
            "unsupported_patch_ids": [pid for pid in ids if pid not in supported],
        }

    regions = {}
    if "region_id" in next(iter(declared.values())):
        for pid, patch in declared.items():
            regions.setdefault(patch["region_id"], []).append(pid)
    gaps = []
    for pid, patch in patches.items():
        if patch["reference_candidate_count"]:
            continue
        reason = ("no_candidates_provided" if not ordered else
                  "quality_outside_reference" if patch["nominally_visible_candidate_count"] else
                  "no_nominal_geometric_opportunity_in_supplied_candidates")
        gaps.append({**declared[pid], "status": "unresolved_reference_opportunity",
                     "reason": reason, "latent_eligibility": "not_assessed",
                     "health_conclusion": "not_assessed"})
    return {
        "schema": SCHEMA, "profile": PROFILE, "basis": "synthetic_nominal_geometry",
        "evidence_role": "candidate_geometry", "counts_as_acquired_evidence": False,
        "thresholds": {"q_ref": q_ref, "q_diag": q_diag},
        "scope": list(declared.values()), "candidate_count": len(ordered),
        "candidate_set_status": "provided" if ordered else "empty",
        "category_counts": {category: sum(a["category"] == category for a in ordered)
                            for category in CATEGORIES},
        "normal_candidate_ids": [a["action_id"] for a in ordered if a["normal_candidate"]],
        "diagnostic_candidate_ids": [a["action_id"] for a in ordered if not a["normal_candidate"]],
        "coverage": coverage(declared),
        "regions": [{"region_id": region, **coverage(regions[region])} for region in sorted(regions)],
        "patches": list(patches.values()), "gaps": gaps, "actions": ordered,
        "latent_eligibility": "not_assessed", "task_completion": "not_assessed",
        "health_conclusion": "not_assessed",
    }
