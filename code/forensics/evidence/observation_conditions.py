"""Public candidate geometry, never an acquisition or a detector likelihood.

This standalone preparation contract has no simulator, hardware, ledger, or
inference dependencies. Visibility is supplied by the caller. As in the current
geometry proxy, occluded/out-of-view candidates carry no quality value. The
reference-quality flag describes only the existing q >= 0.80 support boundary;
it establishes neither actual morphology eligibility nor task sufficiency.
"""
from __future__ import annotations

import json
import math


SCHEMA = "nominal_observation_conditions.v1"
PROFILE = "synthetic_rational_q.v1"
REFERENCE_QUALITY_MIN = 0.80
_STATUSES = {"observed", "occluded", "out_of_view"}
_TOP_KEYS = {
    "schema", "profile", "action_id", "patch_id", "basis", "evidence_role",
    "counts_as_acquired_evidence", "geometry", "illumination",
    "camera_calibration", "gsd", "h5_reference_support",
}
_GEOMETRY_KEYS = {"status", "distance_m", "incidence_cos", "q_geometry",
                  "quality_meaning"}


class ConditionsError(ValueError):
    """The candidate description violates the public-only contract."""


def _number(value, name, *, minimum, maximum=None):
    if type(value) not in (int, float):
        raise ConditionsError(f"{name} requires a finite JSON number, not a boolean")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < minimum or (maximum is not None and value > maximum):
        raise ConditionsError(f"{name} is outside its finite supported range")
    return value


def _identity(value, name):
    if type(value) is not str or not value or value != value.strip():
        raise ConditionsError(f"{name} requires a nonempty, unpadded string")
    return value


def geometry_quality(*, distance_m, incidence_cos, quality_scale,
                     platform_multiplier, decay_length_m):
    """Compute an ungated rational geometry proxy with all parameters explicit.

    This reproduces clip(scale * platform * cosine / (1 + (d/L)^2), 0, 1).
    It does not test FOV, occlusion, reachability, qualification or correctness.
    A caller must apply visibility gates before describing an observed candidate.
    """
    d = _number(distance_m, "distance_m", minimum=0)
    cosine = _number(incidence_cos, "incidence_cos", minimum=0, maximum=1)
    scale = _number(quality_scale, "quality_scale", minimum=0, maximum=1)
    platform = _number(platform_multiplier, "platform_multiplier", minimum=0)
    length = _number(decay_length_m, "decay_length_m", minimum=0)
    if length == 0:
        raise ConditionsError("decay_length_m must be positive")
    ratio = d / length
    attenuation = 1.0 / (1.0 + ratio * ratio)
    return min(1.0, max(0.0, scale * platform * cosine * attenuation))


def describe_nominal_conditions(*, action_id, patch_id, geometric_status,
                                distance_m, incidence_cos, q_geometry, profile):
    """Describe explicit public geometry; unknown keyword fields are rejected.

    ``q_geometry`` is supplied, not calibrated or inferred here. The profile is
    an explicit caller declaration, not proof that the geometry was measured.
    Non-observed candidates require q=None rather than a manufactured low score.
    """
    action_id = _identity(action_id, "action_id")
    patch_id = _identity(patch_id, "patch_id")
    if type(profile) is not str or profile != PROFILE:
        raise ConditionsError("unsupported nominal geometry profile")
    if type(geometric_status) is not str or geometric_status not in _STATUSES:
        raise ConditionsError("unsupported geometric status")
    distance = _number(distance_m, "distance_m", minimum=0)
    cosine = _number(incidence_cos, "incidence_cos", minimum=-1, maximum=1)
    if geometric_status == "observed":
        if distance <= 1e-9 or cosine <= 0:
            raise ConditionsError("observed geometry requires nonzero distance and front-facing incidence")
        _number(q_geometry, "q_geometry", minimum=0, maximum=1)
        supported = q_geometry >= REFERENCE_QUALITY_MIN
        reason = ("within_reference_quality_range" if supported else
                  "below_reference_quality_range")
    else:
        if q_geometry is not None:
            raise ConditionsError("non-observed geometry requires q_geometry=null")
        supported = False
        reason = "geometry_" + geometric_status
    return {
        "schema": SCHEMA,
        "profile": profile,
        "action_id": action_id,
        "patch_id": patch_id,
        "basis": "synthetic_nominal_geometry",
        "evidence_role": "candidate_geometry",
        "counts_as_acquired_evidence": False,
        "geometry": {
            "status": geometric_status,
            "distance_m": distance,
            "incidence_cos": cosine,
            "q_geometry": q_geometry,
            "quality_meaning": "geometry_proxy_not_detection_probability",
        },
        "illumination": {"status": "not_modelled"},
        "camera_calibration": {"status": "missing"},
        "gsd": {"status": "missing", "reason": "camera_calibration_not_provided"},
        "h5_reference_support": {
            "reference_quality_supported": supported,
            "quality_threshold": REFERENCE_QUALITY_MIN,
            "reason": reason,
            "scope": "reference_quality_only",
            "actual_qualification": "not_assessed",
            "completion": "not_assessed",
        },
    }


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != expected:
        raise ConditionsError(f"{name} has missing or unsupported fields")


def _canonical(value):
    # Do not let Python's True == 1 / False == 0 equality accept forged flags.
    def check(node):
        if type(node) is dict:
            if any(type(key) is not str for key in node):
                raise ConditionsError("only JSON string keys are allowed")
            for child in node.values():
                check(child)
        elif type(node) is list:
            for child in node:
                check(child)
        elif node is not None and type(node) not in (str, int, float, bool):
            raise ConditionsError("only native JSON values are allowed")
    check(value)
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ConditionsError("finite JSON payload required") from exc


def validate_nominal_conditions(payload):
    """Validate the full JSON contract without dropping unknown/private fields.

    Returns None on success; raises ConditionsError on invalid input. It checks
    consistency and roles, not the physical truth of a caller's public geometry.
    """
    _keys(payload, _TOP_KEYS, "candidate conditions")
    geometry = payload["geometry"]
    _keys(geometry, _GEOMETRY_KEYS, "geometry")
    expected = describe_nominal_conditions(
        action_id=payload["action_id"], patch_id=payload["patch_id"],
        geometric_status=geometry["status"], distance_m=geometry["distance_m"],
        incidence_cos=geometry["incidence_cos"], q_geometry=geometry["q_geometry"],
        profile=payload["profile"],
    )
    if _canonical(payload) != _canonical(expected):
        raise ConditionsError("candidate roles, missing conditions or reference support were changed")
