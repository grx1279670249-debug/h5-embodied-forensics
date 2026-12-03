"""Deterministic manual task contract for the approved M3 entry-point pilot.

This module performs no file I/O, simulation, inference or engineering decision.
Source files are checked against the trusted manifest by the outer runner;
the hashes here bind the supplied public content, not physical truth.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from forensics.inference.h5_contract import InputError


SCHEMA_VERSION = "m3.manual_task_bundle.v1"
BASE_FIXTURE_SHA256 = "4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297"
BASE_CONTENT_SHA256 = "4c08e64ea529f04c1afc777ddbc813d785bff310d63b30e2b3f8b800c1ef1921"
EXECUTOR = "forensics.sim.h5_condition_env.ConditionSequentialEnv"
EXECUTOR_VERSION = "h5.condition_sequential.v1"
BINDING_MODES = ("pre_execution", "retrospective_review")
RULE_IDS = ("K1", "K2", "K3", "K4", "K5", "P")
_CENTRE_Q = {
    "base_table": {
        "normal": {"eligible": ["0.80", "0.10", "0.10"], "ineligible": ["0.10", "0.80", "0.10"]},
        "degraded": {"eligible": ["0.60", "0.20", "0.20"], "ineligible": ["0.20", "0.60", "0.20"]},
    }, "mimic_trigger": "0.50",
}
_PROFILES = {
    "V": {"id": "h5_reference_visual.v1", "processor_id": "h5_reference_joint_observer",
          "version": "1", "config_ref": "h5_centre_reference_q_ge_080.v1",
          "quality_basis": "public_nominal_geometric_proxy"},
    "Q": {"id": "h5_condition_visual.v1", "processor_id": "h5_condition_reference_observer",
          "version": "1", "config_ref": "h5_condition_centre_q_ge_080.v1",
          "quality_basis": "public_nominal_geometric_proxy"},
}
_OBLIGATIONS = ["preserve_complete_scope", "trace_actual_acquisitions", "separate_report_from_truth",
                "preserve_quality_and_model_gaps", "retain_conflicts_and_unresolved_conditions",
                "keep_engineering_claims_unassessed"]
_DECLARATION_POLICY = {"sufficiency": "not_assessed", "completion_claim": None,
                       "positive_confirmation_enabled": False, "whole_column_negative_enabled": False,
                       "automatic_action_selection": False}
_RULE_SEMANTICS = {
    "K1": "execution_capture_processing_report_are_separate",
    "K2": "complete_scope_and_channel_applicability_gaps_are_preserved",
    "K3": "R_and_Q_are_fallible_report_facts_not_E_truth",
    "K4": "morphology_report_belief_and_engineering_claim_are_separate",
    "K5": "ultrasound_joint_fusion_is_not_supported_by_this_adapter",
    "P": "capture_lineage_primary_selection_and_information_roles_are_preserved",
}
_UNRESOLVED = [
    {"code": "response_to_b_mapping", "status": "unresolved", "reason": "No response-to-buckling probability mapping is enabled."},
    {"code": "ds_to_b_mapping", "status": "unresolved", "reason": "A component DS proxy is not a local buckling prior."},
    {"code": "engineering_sufficiency", "status": "unresolved", "reason": "No engineering sufficiency or stopping threshold is enabled."},
    {"code": "identity_association_calibration", "status": "unresolved", "reason": "Ideal registered patches do not certify rebar identity."},
    {"code": "ultrasound_joint_fusion", "status": "unresolved", "reason": "Existing ultrasound capability is outside the current V/Q fusion."},
    {"code": "other_task_adapters", "status": "unresolved", "reason": "Inventory and bearing tasks retain separate unresolved requirements."},
]
_TASK_FIELDS = {"task_id", "task_type", "component_id", "property_id", "time_semantics",
                "scope_ref", "identity_basis", "obligations", "declaration_policy"}
_BUNDLE_FIELDS = {"schema_version", "binding_mode", "task", "base_visual", "condition_model",
                  "execution_contract", "provenance", "input_derivation", "rules",
                  "engineering_materials", "unresolved", "declarations", "bindings"}
_REQUIRED_SOURCE_ROLES = {"task_card", "scope", "knowledge", "specification", "base_visual", "executor"}
_FORBIDDEN_KEYS = {"seed", "seeds", "pair_seed", "truth", "ground_truth", "true_b", "true_e", "true_m", "true_c",
                   "world", "private", "private_world", "private_state", "cell_overrides", "fixture_overrides",
                   "uniform", "uniform_overrides", "source_degraded_override", "observation_uniform_overrides",
                   "condition_uniform_overrides", "execution_uniform_overrides", "sampling_key", "private_sampling_key"}
_MATHEMATICAL_ORIGINS = {"enumerated_model_history", "enumerated_model_state_measure", "offline_assumed_reports"}
_MATERIAL_FIELDS = {"id", "material_type", "object_ref", "quantity", "definition", "value", "unit",
                    "direction", "reference", "coordinate_frame", "time_basis", "model_version", "input_version",
                    "source", "applicability", "uncertainty", "intended_use"}
_MATERIAL_TYPES = {"structural_response_prediction", "synthetic_probability_input", "format_test_data"}
_UNITS = {
    "node_displacement": {"m", "mm", "cm"},
    "relative_displacement": {"m", "mm", "cm"},
    "bearing_relative_displacement": {"m", "mm", "cm"},
    "chord_rotation": {"rad", "deg"}, "plastic_rotation": {"rad", "deg"},
    "curvature": {"1/m", "1/mm", "m^-1", "mm^-1"},
    "axial_material_strain": {"1", "m/m", "dimensionless", "microstrain"},
    "material_strain": {"1", "m/m", "dimensionless", "microstrain"},
    "bending_moment": {"N*m", "kN*m", "N·m", "kN·m"}, "shear_force": {"N", "kN"},
    "damage_state_distribution": {"1", "probability"}, "buckling_probability": {"1", "probability"},
}


def _canonical_text(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise InputError("finite JSON content required") from exc


def canonical_hash(value):
    return hashlib.sha256(_canonical_text(value).encode("utf-8")).hexdigest()


def _issue(code, path, message):
    return {"code": code, "path": path, "message": message}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _same_json(first, second):
    return canonical_hash(first) == canonical_hash(second)


def _json_types(value):
    if type(value) is dict:
        return all(type(k) is str and _json_types(v) for k, v in value.items())
    if type(value) is list:
        return all(_json_types(v) for v in value)
    return type(value) in (str, int, float, bool, type(None))


def _public_reference(path):
    return _text(path) and not any(part in {"private", "private_evaluation"}
                                   for part in path.replace("\\", "/").split("/"))


def _private_fields(value, errors, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            location = path + "/" + str(key)
            if str(key).lower() in _FORBIDDEN_KEYS:
                errors.append(_issue("private_field", location, "Private generating or evaluation fields are not public task inputs."))
            _private_fields(item, errors, location)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _private_fields(item, errors, path + "/" + str(index))
    elif isinstance(value, str) and value in _MATHEMATICAL_ORIGINS:
        errors.append(_issue("mathematical_evidence", path, "Mathematical histories cannot be registered as acquisition material."))


def declaration_catalog():
    """Three different task declarations; only the first has this adapter."""
    return [
        {"task_type": "severe_event_confirmation", "property_id": "longitudinal_rebar_buckling",
         "statement": "At least one longitudinal reinforcing bar buckles in the declared P2_C1 scope at inspection time.",
         "execution_supported": True, "completion_assessed": False,
         "existing_interface": "h5.condition_joint.v1",
         "unresolved": ["engineering_sufficiency", "response_to_b_mapping", "identity_association_calibration"]},
        {"task_type": "unknown_defect_inventory", "property_id": "unknown_defect_completeness",
         "statement": "Unknown defects and required attributes within a separately declared finite inspection surface.",
         "execution_supported": False, "completion_assessed": False,
         "existing_interface": "pws.bridge.v1",
         "unresolved": ["surface_scope", "defect_categories_and_attributes", "independent_evaluation_basis"]},
        {"task_type": "known_bearing_quantification", "property_id": "bearing_relative_measurement",
         "statement": "Required relative measurements for separately identified known bearings.",
         "execution_supported": False, "completion_assessed": False,
         "existing_interface": "pws.bridge.v1",
         "unresolved": ["measurement_direction_and_reference", "quantity_and_tolerance", "independent_evaluation_basis"]},
    ]


def _marker(value, path, errors, gaps, *, allow_na=False):
    if not isinstance(value, dict) or "status" not in value:
        return False
    if set(value) != {"status", "reason"} or not _text(value.get("reason")):
        errors.append(_issue("invalid_missing_marker", path, "Explicit status and nonempty reason are required."))
    elif value["status"] == "missing":
        gaps.append(_issue("material_field_missing", path, value["reason"]))
    elif value["status"] == "not_applicable" and allow_na:
        pass
    else:
        errors.append(_issue("invalid_not_applicable", path, "This field requires a definition or an explicit missing marker."))
    return True


def validate_materials(materials):
    """Validate metadata; missing material never creates a zero-valued fact.

    Explicit missing fields are gaps. Omitted keys, invalid units and unjustified
    not-applicable markers are errors. None of these records is consumed as a
    measurement or converted to a probability by this entry point.
    """
    errors, gaps = [], []
    try:
        _canonical_text(materials)
    except InputError as exc:
        return {"valid": False, "errors": [_issue("invalid_json", "/engineering_materials", str(exc))], "gaps": []}
    if not _json_types(materials):
        return {"valid": False, "errors": [_issue("invalid_json_type", "/engineering_materials", "Only explicit JSON field types are supported.")], "gaps": []}
    if not isinstance(materials, list):
        return {"valid": False, "errors": [_issue("materials_type", "/engineering_materials", "A list is required.")], "gaps": []}
    _private_fields(materials, errors, "/engineering_materials")
    identities, response_supplied = set(), False
    for index, material in enumerate(materials):
        path = f"/engineering_materials/{index}"
        if not isinstance(material, dict) or set(material) != _MATERIAL_FIELDS:
            errors.append(_issue("material_fields", path, "Material fields must be complete and explicit."))
            continue
        identity = material["id"]
        if not _text(identity) or identity in identities:
            errors.append(_issue("material_id", path + "/id", "A unique nonempty material ID is required."))
        elif isinstance(identity, str):
            identities.add(identity)
        kind = material["material_type"]
        if not isinstance(kind, str) or kind not in _MATERIAL_TYPES:
            errors.append(_issue("unsupported_material_role", path + "/material_type", "Actual reports belong to the ledger; forecasts, mathematical histories and evaluation labels are not task evidence."))
        if material["intended_use"] != "metadata_only":
            errors.append(_issue("unapproved_material_mapping", path + "/intended_use", "No response or DS-to-B mapping is enabled."))
        quantity = material["quantity"]
        probability = quantity in ("damage_state_distribution", "buckling_probability")
        for name in ("quantity", "definition", "unit", "direction", "reference", "coordinate_frame", "time_basis",
                     "model_version", "input_version", "applicability", "uncertainty"):
            value = material[name]
            allow_na = ((name in ("direction", "reference", "coordinate_frame") and probability)
                        or (name == "reference" and quantity in ("axial_material_strain", "material_strain", "curvature"))
                        or (name in ("model_version", "input_version") and kind == "format_test_data"))
            if not _marker(value, path + "/" + name, errors, gaps, allow_na=allow_na) and not _text(value):
                errors.append(_issue("material_text", path + "/" + name, "Provided metadata must be nonempty text; use an explicit missing marker."))
        if isinstance(quantity, str) and isinstance(material["unit"], str):
            if quantity in _UNITS and material["unit"] not in _UNITS[quantity]:
                errors.append(_issue("unit_dimension_mismatch", path + "/unit", "Unit does not match the declared supported quantity; no conversion is performed."))
            elif quantity not in _UNITS:
                gaps.append(_issue("quantity_dimension_not_checked", path + "/quantity", "This quantity is retained as metadata; its unit mapping is not registered."))
        value = material["value"]
        if not _marker(value, path + "/value", errors, gaps):
            valid_value = type(value) is int or (type(value) is float and math.isfinite(value))
            if isinstance(value, str):
                try:
                    valid_value = Decimal(value).is_finite()
                except InvalidOperation:
                    valid_value = False
            if isinstance(value, dict):
                valid_value = (set(value) == {"time_series_ref", "sha256", "format"}
                               and _public_reference(value["time_series_ref"]) and _sha(value["sha256"]) and _text(value["format"]))
            if not valid_value:
                errors.append(_issue("material_value", path + "/value", "A finite scalar, explicit series reference, or missing marker is required."))
        obj = material["object_ref"]
        if not _marker(obj, path + "/object_ref", errors, gaps):
            if (not isinstance(obj, dict) or set(obj) != {"component_id", "location_ref"}
                    or not all(_text(v) for v in obj.values())):
                errors.append(_issue("material_object", path + "/object_ref", "Component and location reference are required."))
        source = material["source"]
        if not _marker(source, path + "/source", errors, gaps):
            if (not isinstance(source, dict) or set(source) != {"path", "sha256"}
                    or not _text(source["path"]) or not _sha(source["sha256"])):
                errors.append(_issue("material_source", path + "/source", "A source file reference and SHA256 are required."))
            elif any(part in {"private", "private_evaluation"} for part in source["path"].replace("\\", "/").split("/")):
                errors.append(_issue("private_material_source", path + "/source", "Private evaluation sources cannot enter the task package."))
        if kind == "format_test_data":
            gaps.append(_issue("format_fixture_not_engineering_data", path, "Artificial format data does not establish this bridge's response or a threshold."))
        if quantity == "damage_state_distribution":
            gaps.append(_issue("ds_to_b_mapping_unapproved", path, "DS metadata is not used as a local buckling probability."))
        if kind == "structural_response_prediction" and not any(g["path"].startswith(path + "/") for g in gaps):
            response_supplied = True
    if not response_supplied:
        gaps.append(_issue("real_response_not_provided", "/engineering_materials", "A usable bridge-response record has not been supplied; the synthetic baseline remains available."))
    return {"valid": not errors, "errors": errors, "gaps": gaps}


def _provenance_errors(provenance):
    errors, roles = [], set()
    if not isinstance(provenance, list) or not provenance:
        return [_issue("provenance_type", "/provenance", "A nonempty static source manifest is required.")]
    seen = set()
    for index, source in enumerate(provenance):
        path = f"/provenance/{index}"
        if not isinstance(source, dict) or set(source) != {"path", "sha256", "role", "version"}:
            errors.append(_issue("provenance_fields", path, "Source path, SHA256, role and version are required.")); continue
        if not all(_text(source[k]) for k in ("path", "role", "version")) or not _sha(source["sha256"]):
            errors.append(_issue("provenance_value", path, "Invalid source metadata.")); continue
        pair = (source["path"], source["role"])
        if pair in seen:
            errors.append(_issue("duplicate_provenance", path, "Duplicate source-role record."))
        seen.add(pair); roles.add(source["role"])
        if any(part in {"private", "private_evaluation"} for part in source["path"].replace("\\", "/").split("/")):
            errors.append(_issue("private_provenance", path, "Private files cannot be public task sources."))
        if source["role"] == "base_visual" and source["sha256"] != BASE_FIXTURE_SHA256:
            errors.append(_issue("base_source_hash", path, "Base source must retain the frozen original fixture SHA256."))
    if not _REQUIRED_SOURCE_ROLES <= roles:
        errors.append(_issue("missing_source_role", "/provenance", "Missing required task/scope/knowledge/specification/base/executor source role."))
    return errors


def make_material_example(*, source_path, source_sha256):
    """Format-only displacement example bound to an actual runner-owned file.

    The caller supplies the public source artifact identity; no fictitious
    existing file or claim about this bridge is manufactured here.
    """
    result = {
        "id": "format_node_displacement", "material_type": "format_test_data",
        "object_ref": {"component_id": "format_test_component", "location_ref": "format_test_node"},
        "quantity": "node_displacement",
        "definition": "Artificial node translation for format validation; not a prediction for this bridge.",
        "value": "0.001", "unit": "m", "direction": "declared artificial local x axis",
        "reference": "declared artificial undeformed nodal position", "coordinate_frame": "format_test_local",
        "time_basis": "instantaneous",
        "model_version": {"status": "not_applicable", "reason": "No structural analysis model generated this format fixture."},
        "input_version": {"status": "not_applicable", "reason": "No loading analysis input generated this format fixture."},
        "source": {"path": source_path, "sha256": source_sha256},
        "applicability": "Parser checks only; no response-to-damage or engineering threshold use.",
        "uncertainty": "Artificial value with no calibrated engineering error interpretation.",
        "intended_use": "metadata_only",
    }
    checked = validate_materials([result])
    if not checked["valid"]:
        raise InputError("invalid source for artificial material example")
    return result


def _rules(provenance):
    sources = [p for p in provenance if isinstance(p, dict) and p.get("role") == "specification"] if isinstance(provenance, list) else []
    source = sources[0] if sources else {}
    return [{"rule_id": rid, "version": "1", "status": "approved", "source_role": "specification",
             "source_ref": source.get("path"), "source_sha256": source.get("sha256"),
             "scope": "P2_C1_reference_VQ", "semantics": _RULE_SEMANTICS[rid]} for rid in RULE_IDS]


def _derivation():
    return {"operation": "clear_reports_only", "source_fixture_sha256": BASE_FIXTURE_SHA256,
            "source_kind": "geometry_weighted_synthetic_probability_prior"}


def _bindings(bundle):
    base = bundle["base_visual"]
    contents = {"scope": base["scope"], "base_visual": base, "prior": base["prior"],
                "visual_model": base["model"], "condition_model": bundle["condition_model"],
                "execution": bundle["execution_contract"], "rules": bundle["rules"],
                "provenance": bundle["provenance"], "task": bundle["task"],
                "engineering_materials": bundle["engineering_materials"], "unresolved": bundle["unresolved"],
                "declarations": bundle["declarations"], "input_derivation": bundle["input_derivation"]}
    return {key + "_sha256": canonical_hash(value) for key, value in contents.items()}


def _execution_errors(contract, mode):
    fields = {"executor", "version", "max_actions", "time_budget_s", "action_ids", "allowed_channels", "processing_profiles"}
    if not isinstance(contract, dict) or set(contract) != fields:
        return [_issue("execution_fields", "/execution_contract", "Complete typed execution contract required.")]
    errors = []
    def err(code, field, message): errors.append(_issue(code, "/execution_contract/" + field, message))
    if contract["executor"] != EXECUTOR or contract["version"] != EXECUTOR_VERSION:
        err("executor_mismatch", "executor", "Only the existing approved V/Q executor version is supported.")
    maximum, budget = contract["max_actions"], contract["time_budget_s"]
    if type(maximum) is not int or not 1 <= maximum <= 2:
        err("max_actions", "max_actions", "An integer action bound from 1 to 2 is required.")
    if type(budget) not in (int, float) or not math.isfinite(budget) or not 0 < budget <= 600:
        err("budget_type", "time_budget_s", "A finite positive numerical budget up to 600 is required.")
    ids = contract["action_ids"]
    allowed_actions = {"visual_action_0004", "visual_action_0001", "condition_action_0004", "condition_action_0001"}
    if (not isinstance(ids, list) or not ids or any(not isinstance(x, str) or x not in allowed_actions for x in ids)
            or (type(maximum) is int and len(ids) > maximum)):
        err("action_sequence", "action_ids", "A nonempty declared action sequence within its action bound is required.")
    channels = contract["allowed_channels"]
    if (not isinstance(channels, list) or not channels or any(x not in ("V", "Q") for x in channels)
            or len(channels) != len(set(channels))):
        err("allowed_channels", "allowed_channels", "A unique V/Q channel list is required.")
    elif isinstance(ids, list) and any(("Q" if x.startswith("condition_") else "V") not in channels
                                     for x in ids if isinstance(x, str)):
        err("disallowed_action_channel", "action_ids", "A scheduled action uses a channel absent from the allowed list.")
    if contract["processing_profiles"] != _PROFILES:
        err("processing_profile", "processing_profiles", "Exact frozen V and Q processing profiles are required.")
    if mode == "pre_execution":
        if ids != ["visual_action_0004", "condition_action_0004"] or maximum != 2:
            err("unapproved_new_sequence", "action_ids", "New runs are limited to the two-step approved VQ sequence.")
        if type(budget) in (int, float) and budget not in (600, 15.775):
            err("unapproved_new_budget", "time_budget_s", "New runs use only the two approved integration budgets.")
    return errors


def validate_bundle(bundle, *, expected_base=None, expected_condition_model=None, expected_execution=None):
    """Return schema/semantic validity, separate gaps, and content identity.

    External expected values are compared exactly. No source file is opened,
    and a valid result does not authenticate a physical acquisition or prove
    that a caller-supplied source hash was independently verified.
    """
    if isinstance(bundle, FrozenTaskBundle):
        bundle = bundle.to_dict()
    errors, gaps = [], []
    try:
        digest = canonical_hash(bundle)
    except InputError as exc:
        return {"valid": False, "errors": [_issue("invalid_json", "/", str(exc))], "gaps": [], "bundle_hash": None}
    if not _json_types(bundle):
        return {"valid": False, "errors": [_issue("invalid_json_type", "/", "Only explicit JSON field types are supported.")], "gaps": [], "bundle_hash": digest}
    if not isinstance(bundle, dict) or set(bundle) != _BUNDLE_FIELDS:
        return {"valid": False, "errors": [_issue("bundle_fields", "/", "Complete task bundle fields required.")], "gaps": [], "bundle_hash": digest}
    _private_fields(bundle, errors)
    if bundle["schema_version"] != SCHEMA_VERSION:
        errors.append(_issue("bundle_schema", "/schema_version", "Unknown task bundle schema."))
    mode = bundle["binding_mode"]
    if mode not in BINDING_MODES:
        errors.append(_issue("binding_mode", "/binding_mode", "Explicit pre_execution or retrospective_review required."))
    task = bundle["task"]
    expected_task = {"task_type": "severe_event_confirmation", "component_id": "P2_C1",
                     "property_id": "longitudinal_rebar_buckling", "time_semantics": "inspection_snapshot_static",
                     "scope_ref": "P2_C1:grid.v1", "identity_basis": "ideal_registered_discrete_task_patches",
                     "obligations": _OBLIGATIONS, "declaration_policy": _DECLARATION_POLICY}
    if not isinstance(task, dict) or set(task) != _TASK_FIELDS or not _text(task.get("task_id")):
        errors.append(_issue("task_fields", "/task", "Complete typed task identity required."))
    elif not _same_json({key: task[key] for key in expected_task}, expected_task):
        errors.append(_issue("task_semantics", "/task", "This adapter cannot change the approved P2_C1 proposition, scope obligations or declaration limits."))
    base = bundle["base_visual"]
    if not isinstance(base, dict) or canonical_hash(base) != BASE_CONTENT_SHA256:
        errors.append(_issue("frozen_base_mismatch", "/base_visual", "The complete 144-position frozen central input with reports cleared is required."))
    q = bundle["condition_model"]
    allowed_q = [copy.deepcopy(_CENTRE_Q)]
    if mode == "retrospective_review":
        for h in ("0", "1"):
            variant = copy.deepcopy(_CENTRE_Q); variant["mimic_trigger"] = h; allowed_q.append(variant)
        null = copy.deepcopy(_CENTRE_Q); null["mimic_trigger"] = "0"
        for rows in null["base_table"].values():
            for key in rows: rows[key] = ["0.80", "0.10", "0.10"]
        allowed_q.append(null)
    if q not in allowed_q:
        errors.append(_issue("condition_model_mismatch", "/condition_model", "Q must match the centre for new execution, or a frozen historical endpoint/null model for replay."))
    errors.extend(_execution_errors(bundle["execution_contract"], mode))
    errors.extend(_provenance_errors(bundle["provenance"]))
    if bundle["input_derivation"] != _derivation():
        errors.append(_issue("prior_origin", "/input_derivation", "The prior is the explicitly declared geometry-weighted synthetic input, with only reports cleared."))
    if not _same_json(bundle["rules"], _rules(bundle["provenance"])):
        errors.append(_issue("unapproved_rule", "/rules", "Only the fixed approved K1-K5/P semantics may be active."))
    if not _same_json(bundle["unresolved"], _UNRESOLVED):
        errors.append(_issue("unresolved_changed", "/unresolved", "Unapproved mappings, sufficiency and other adapters cannot be silently marked resolved."))
    else:
        gaps.extend(_issue(row["code"], "/unresolved", row["reason"]) for row in _UNRESOLVED)
    if not _same_json(bundle["declarations"], declaration_catalog()):
        errors.append(_issue("declaration_catalog", "/declarations", "Three separate task declarations and unsupported adapters must remain explicit."))
    material_result = validate_materials(bundle["engineering_materials"])
    errors.extend(material_result["errors"]); gaps.extend(material_result["gaps"])
    try:
        expected_bindings = _bindings(bundle)
    except (KeyError, TypeError, InputError):
        expected_bindings = None
    if expected_bindings is None or bundle["bindings"] != expected_bindings:
        errors.append(_issue("binding_hash_mismatch", "/bindings", "Content changed or required content hashes are missing."))
    for value, supplied, key in ((expected_base, base, "base_visual"),
                                 (expected_condition_model, q, "condition_model"),
                                 (expected_execution, bundle["execution_contract"], "execution_contract")):
        if value is not None:
            try:
                same = canonical_hash(value) == canonical_hash(supplied)
            except InputError:
                same = False
            if not same:
                errors.append(_issue("external_binding_mismatch", "/" + key, "Supplied content differs from the externally trusted execution/input contract."))
    return {"valid": not errors, "errors": errors, "gaps": gaps, "bundle_hash": digest}


def make_task_bundle(base_visual, condition_model, execution_contract, *, provenance, binding_mode,
                     task_id="P2_C1_buckling", engineering_materials=None):
    bundle = {
        "schema_version": SCHEMA_VERSION, "binding_mode": binding_mode,
        "task": {"task_id": task_id, "task_type": "severe_event_confirmation", "component_id": "P2_C1",
                 "property_id": "longitudinal_rebar_buckling", "time_semantics": "inspection_snapshot_static",
                 "scope_ref": "P2_C1:grid.v1", "identity_basis": "ideal_registered_discrete_task_patches",
                 "obligations": copy.deepcopy(_OBLIGATIONS), "declaration_policy": copy.deepcopy(_DECLARATION_POLICY)},
        "base_visual": copy.deepcopy(base_visual), "condition_model": copy.deepcopy(condition_model),
        "execution_contract": copy.deepcopy(execution_contract), "provenance": copy.deepcopy(provenance),
        "input_derivation": _derivation(), "rules": _rules(provenance),
        "engineering_materials": copy.deepcopy([] if engineering_materials is None else engineering_materials),
        "unresolved": copy.deepcopy(_UNRESOLVED), "declarations": declaration_catalog(),
    }
    try:
        bundle["bindings"] = _bindings(bundle)
    except (KeyError, TypeError) as exc:
        raise InputError("incomplete input cannot be bound") from exc
    result = validate_bundle(bundle)
    if not result["valid"]:
        raise InputError("invalid task bundle: " + ", ".join(row["code"] for row in result["errors"]))
    return bundle


@dataclass(frozen=True, slots=True)
class FrozenTaskBundle:
    """Immutable canonical text only; every public dictionary is a fresh copy."""
    _canonical: str

    def __post_init__(self):
        try:
            value = json.loads(self._canonical)
        except (TypeError, ValueError) as exc:
            raise InputError("invalid frozen task content") from exc
        if _canonical_text(value) != self._canonical or not validate_bundle(value)["valid"]:
            raise InputError("frozen task content must be canonical and valid")

    @property
    def digest(self):
        return hashlib.sha256(self._canonical.encode("utf-8")).hexdigest()

    def to_dict(self):
        return json.loads(self._canonical)


def freeze_bundle(bundle, *, expected_base=None, expected_condition_model=None, expected_execution=None):
    data = bundle.to_dict() if isinstance(bundle, FrozenTaskBundle) else copy.deepcopy(bundle)
    checked = validate_bundle(data, expected_base=expected_base,
                              expected_condition_model=expected_condition_model, expected_execution=expected_execution)
    if not checked["valid"]:
        raise InputError("cannot freeze invalid task bundle: " + ", ".join(row["code"] for row in checked["errors"]))
    return FrozenTaskBundle(_canonical_text(data))
