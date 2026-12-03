"""Strict, non-executing contract for the P2_C1 preparation interfaces.

Validation checks a declared compatibility profile, not engineering validity,
user authorization or the authenticity of measurements.  The two capabilities
permit deterministic preparation calculations only.  This module does not read
source files, import a simulator, sample observations, or authorize a run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math


SCHEMA_VERSION = "forensics.experiment_preparation.v1"
CAPABILITIES = ("motion_math", "nominal_observation")
RULES = "任务协议/实验规则与参数表_首批准备接口_v0.1.md"
PLAN = "任务协议/近期任务推进计划_环境定稿到M5_v0.1.md"
TASK = "任务协议/单柱纵筋屈曲确认任务卡_v0.8.md"
GEOMETRY = "code/forensics/sim/bridge_reference.py"
AGENTS = "code/forensics/sim/bridge_agents.py"
EXECUTION = "code/forensics/sim/h5_sequential_env.py"
QUALITY = "code/forensics/sim/bridge_observation.py"
REFERENCE = "code/forensics/sim/h5_reference_world.py"
JOINT = "code/forensics/inference/h5_condition.py"
SPLIT = "code/forensics/scripts/bridge_state.py"


class ContractError(ValueError):
    """Malformed, changed, or unsupported preparation contract."""


class CapabilityError(ContractError):
    """The requested operation is not allowed by this preparation contract."""


# This is a deliberately narrow first profile, not a general experiment schema.
# New scientific settings require a separately versioned, reviewed contract.
# Each row: exact declared value, unit, basis, and expected local source refs.
_PARAMETERS = {
    "scope.component_id": ("P2_C1", "identifier", "existing_task", [TASK, RULES]),
    "scope.geometry_revision": ("mid_tie_column7_2026_10_14", "identifier", "existing_synthetic", [GEOMETRY, RULES]),
    "scope.column_bottom_m": (0.8, "m", "existing_synthetic", [GEOMETRY, TASK]),
    "scope.column_top_m": (7.8, "m", "existing_synthetic", [GEOMETRY, TASK]),
    "scope.full_circumference": (True, "boolean", "existing_task", [TASK]),
    "scope.region_count": (16, "count", "existing_task", [TASK]),
    "scope.patch_count": (144, "count", "existing_task", [TASK]),
    "motion.core_random_navigation_failure_probability": (0.0, "probability", "user_accepted_direction", [RULES, PLAN]),
    "motion.speed_m_s": (1.5, "m/s", "existing_synthetic", [AGENTS, RULES]),
    "motion.time_multiplier": (1.5, "dimensionless", "existing_synthetic", [AGENTS, RULES]),
    "motion.request_s": (0.5, "s", "existing_synthetic", [EXECUTION, RULES]),
    "motion.preparation_s": (0.3, "s", "existing_synthetic", [EXECUTION, RULES]),
    "motion.acquisition_s": (2.0, "s", "existing_synthetic", [EXECUTION, RULES]),
    "motion.processing_s": (0.4, "s", "existing_synthetic", [EXECUTION, RULES]),
    "motion.stress.hazard_per_m": (None, "1/m", "pending", [RULES, PLAN]),
    "motion.stress.failure_location": (None, "category", "pending", [RULES, PLAN]),
    "motion.stress.recovery_semantics": (None, "category", "pending", [RULES, PLAN]),
    "observation.quality_family": ("rational", "category", "existing_synthetic", [QUALITY, RULES]),
    "observation.quality_scale": (1.0, "dimensionless", "existing_synthetic", [QUALITY, RULES]),
    "observation.platform_quality_multiplier": (0.9, "dimensionless", "existing_synthetic", [AGENTS, RULES]),
    "observation.distance_scale_m": (5.0, "m", "existing_synthetic", [QUALITY, RULES]),
    "observation.fov_deg": (85.0, "degree", "existing_synthetic", [AGENTS, RULES]),
    "observation.max_range_m": (8.0, "m", "existing_synthetic", [AGENTS, RULES]),
    "observation.reference_quality_min": (0.8, "dimensionless", "compatibility_profile", [REFERENCE, RULES]),
    "observation.acquisition_failure_probability": (0.02, "probability", "existing_synthetic_record_only", [EXECUTION, RULES]),
    "observation.low_quality.qualification_likelihood": (None, "model", "pending", [RULES, PLAN]),
    "observation.lighting.model": (None, "model", "not_modelled", [RULES, PLAN]),
    "observation.camera.gsd_m_per_pixel": (None, "m/pixel", "missing", [RULES, PLAN]),
    "observation.camera.intrinsic_matrix": (None, "pixel", "missing", [RULES, PLAN]),
    "observation.camera.minimum_buckling_feature_m": (None, "m", "missing", [RULES, PLAN]),
    "legacy_q.max_joint_observed_positions": (2, "count", "existing_contract", [JOINT, RULES]),
    "data_split.algorithm": ("sha256_utf8_first8_hex_mod10", "algorithm", "existing_algorithm", [SPLIT, RULES]),
    "data_split.bucket_counts": ([6, 2, 1, 1], "buckets_of_10", "existing_algorithm", [SPLIT, RULES]),
    "data_split.labels": (["train", "selection", "calibration", "test"], "ordered_labels", "existing_algorithm", [SPLIT, RULES]),
    "data_split.manifest": (None, "local_path", "pending", [RULES, PLAN]),
}

_LITERALS = {
    "schema_version": SCHEMA_VERSION,
    "contract_id": "p2_c1_preparation_v1",
    "status": "preparation_only",
    "task1_scientific_contract_complete": False,
    "capabilities": list(CAPABILITIES),
    "runtime_authority": "none",
    "hash_meaning": "content_integrity_only_not_authorization_or_acquisition_authenticity",
    "motion.cost_semantics": "distance_over_speed_times_multiplier_plus_unscaled_single_column_stage_costs",
    "motion.stress.status": "pending_disabled",
    "observation.status": "compatibility_profile_not_engineering_calibration",
    "observation.sampling_enabled": False,
    "observation.low_quality.status": "pending_disabled",
    "observation.lighting.status": "not_modelled",
    "observation.camera.status": "missing",
    "legacy_q.status": "record_only_not_expanded",
    "data_split.status": "algorithm_only_manifest_pending",
}


def _plain_json(value, path="contract"):
    """Reject Python-only and non-finite values before any equality checks."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ContractError(path + ": non-finite number")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _plain_json(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ContractError(path + ": keys must be strings")
            _plain_json(item, path + "." + key)
        return
    raise ContractError(path + ": plain JSON values required")


def _exact(actual, expected, path):
    # JSON integers and floats are interchangeable for non-count numeric fields,
    # but bool must never be accepted as 0/1; counts remain strict integers.
    if type(expected) is float:
        valid = type(actual) in (int, float) and actual == expected
    elif type(expected) is list:
        valid = type(actual) is list and len(actual) == len(expected)
        if valid:
            for index, (a, e) in enumerate(zip(actual, expected)):
                _exact(a, e, f"{path}[{index}]")
    else:
        valid = type(actual) is type(expected) and actual == expected
    if not valid:
        raise ContractError(path + ": value is not part of this preparation profile")


def _keys(value, expected, path):
    if type(value) is not dict:
        raise ContractError(path + ": object required")
    missing, unknown = set(expected) - set(value), set(value) - set(expected)
    if missing or unknown:
        raise ContractError(f"{path}: missing={sorted(missing)}, unknown={sorted(unknown)}")


def _shape():
    tree = {}
    for path in (*_PARAMETERS, *_LITERALS):
        node = tree
        parts = path.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = path
    return tree


def validate_contract(payload):
    """Return a detached validated copy; do not authorize any runtime action."""
    _plain_json(payload)

    def visit(value, schema, path):
        _keys(value, schema, path)
        for key, rule in schema.items():
            location = path + "." + key
            actual = value[key]
            if type(rule) is dict:
                visit(actual, rule, location)
            elif rule in _PARAMETERS:
                expected, unit, basis, refs = _PARAMETERS[rule]
                _keys(actual, ("value", "unit", "basis", "source_refs"), location)
                for name, wanted in (("value", expected), ("unit", unit),
                                     ("basis", basis), ("source_refs", refs)):
                    _exact(actual[name], wanted, location + "." + name)
            else:
                _exact(actual, _LITERALS[rule], location)

    visit(payload, _shape(), "contract")
    return copy.deepcopy(payload)


def require_capability(payload, capability):
    """Gate deterministic preparation only; no new-world/run capability exists."""
    contract = validate_contract(payload)
    if type(capability) is not str or capability not in CAPABILITIES:
        raise CapabilityError("preparation contract does not permit requested capability")
    return contract


def contract_sha256(payload):
    """Fingerprint declared contents, not provenance truth or user permission."""
    contract = validate_contract(payload)
    encoded = json.dumps(contract, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
