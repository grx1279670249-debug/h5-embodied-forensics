"""Preparation-contract boundaries, including attempts to enable scientific runs."""
import ast
import copy
import json
from pathlib import Path

import pytest

from forensics.evidence.experiment_contract import (
    CapabilityError, ContractError, contract_sha256, require_capability,
    validate_contract,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiment_contract/p2_c1_preparation_v1.json"


@pytest.fixture
def contract():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def replace(payload, path, value):
    parts = path.split(".")
    node = payload
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def test_checked_in_profile_is_preparation_only_and_detached(contract):
    validated = validate_contract(contract)
    assert validated["status"] == "preparation_only"
    assert validated["runtime_authority"] == "none"
    assert validated["task1_scientific_contract_complete"] is False
    assert validated["scope"]["patch_count"]["value"] == 144
    assert validated["motion"]["core_random_navigation_failure_probability"]["value"] == 0
    assert validated["observation"]["reference_quality_min"]["value"] == .8
    assert validated["observation"]["sampling_enabled"] is False
    validated["scope"]["patch_count"]["value"] = 1
    assert contract["scope"]["patch_count"]["value"] == 144


@pytest.mark.parametrize("capability", ["motion_math", "nominal_observation"])
def test_only_deterministic_preparation_capabilities_are_available(contract, capability):
    result = require_capability(contract, capability)
    assert result == contract and result is not contract


@pytest.mark.parametrize("capability", [
    "reset", "new_world", "run", "stress_run", "sample_observation",
    "lighting_inference", "low_quality_inference", "posterior_update",
    "autonomous_completion", "motion_math ", None, True, ["motion_math"],
])
def test_runtime_and_unrecognized_capabilities_are_rejected(contract, capability):
    with pytest.raises(CapabilityError):
        require_capability(contract, capability)


@pytest.mark.parametrize("path,value", [
    ("status", "ready"),
    ("runtime_authority", "user_approved"),
    ("task1_scientific_contract_complete", True),
    ("capabilities", ["motion_math", "nominal_observation", "new_world"]),
    ("motion.core_random_navigation_failure_probability.value", .01),
    ("motion.core_random_navigation_failure_probability.basis", "existing_synthetic"),
    ("motion.stress.status", "enabled"),
    ("motion.stress.hazard_per_m.value", .005),
    ("motion.stress.failure_location.value", "before_departure"),
    ("motion.stress.recovery_semantics.value", "retry"),
    ("observation.reference_quality_min.value", .3),
    ("observation.sampling_enabled", True),
    ("observation.low_quality.qualification_likelihood.value", "linear"),
    ("observation.lighting.model.value", "constant_light"),
    ("observation.camera.gsd_m_per_pixel.value", .001),
    ("observation.camera.intrinsic_matrix.value", [[1000, 0, 500], [0, 1000, 500], [0, 0, 1]]),
    ("observation.camera.minimum_buckling_feature_m.value", .01),
    ("legacy_q.max_joint_observed_positions.value", 144),
    ("data_split.manifest.value", "test_manifest.json"),
    ("data_split.bucket_counts.value", [8, 0, 1, 1]),
])
def test_changed_scientific_settings_cannot_reuse_preparation_profile(contract, path, value):
    replace(contract, path, value)
    with pytest.raises(ContractError):
        require_capability(contract, "motion_math")


@pytest.mark.parametrize("path,value", [
    ("motion.speed_m_s.value", True),
    ("motion.core_random_navigation_failure_probability.value", False),
    ("scope.patch_count.value", 144.0),
    ("legacy_q.max_joint_observed_positions.value", True),
    ("motion.processing_s.value", float("nan")),
    ("motion.stress.hazard_per_m.value", float("inf")),
    ("observation.camera.gsd_m_per_pixel.value", float("-inf")),
    ("data_split.bucket_counts.value", [6, 2, True, 1]),
    ("motion.speed_m_s.value", "1.5"),
    ("motion.speed_m_s.unit", "km/h"),
    ("scope.full_circumference.value", 1),
])
def test_numeric_units_and_plain_json_types_are_strict(contract, path, value):
    replace(contract, path, value)
    with pytest.raises(ContractError):
        validate_contract(contract)


@pytest.mark.parametrize("path", [
    "motion.speed_m_s.value", "motion.request_s.unit",
    "motion.processing_s.basis", "scope.patch_count.source_refs",
    "observation.camera", "data_split.manifest",
])
def test_required_values_units_and_provenance_cannot_be_omitted(contract, path):
    parts = path.split(".")
    node = contract
    for part in parts[:-1]:
        node = node[part]
    del node[parts[-1]]
    with pytest.raises(ContractError):
        validate_contract(contract)


@pytest.mark.parametrize("path,key,value", [
    ("", "private", {"labels": [True]}),
    ("scope", "true_buckling", True),
    ("observation", "source_degraded", False),
    ("observation.camera", "E", True),
    ("motion.speed_m_s", "seed", 123),
    ("data_split.manifest", "test_labels", [0, 1]),
    ("motion", "extra_parameter", 1),
])
def test_unknown_fields_and_private_label_injection_are_rejected(contract, path, key, value):
    node = contract
    if path:
        for part in path.split("."):
            node = node[part]
    node[key] = value
    with pytest.raises(ContractError):
        validate_contract(contract)


@pytest.mark.parametrize("refs", [[], ["/tmp/authorization.json"], ["../private/truth.json"], ["https://example.com/"]])
def test_source_references_cannot_be_replaced_by_self_asserted_authorization(contract, refs):
    contract["motion"]["core_random_navigation_failure_probability"]["source_refs"] = refs
    with pytest.raises(ContractError):
        validate_contract(contract)


def test_hash_is_order_stable_but_not_a_permission_or_truth_claim(contract):
    reordered = {key: contract[key] for key in reversed(contract)}
    assert contract_sha256(reordered) == contract_sha256(contract)
    assert len(contract_sha256(contract)) == 64
    assert contract["hash_meaning"] == "content_integrity_only_not_authorization_or_acquisition_authenticity"
    with pytest.raises(CapabilityError):
        require_capability(contract, "new_world")
    modified = copy.deepcopy(contract)
    modified["motion"]["stress"]["hazard_per_m"]["value"] = .005
    with pytest.raises(ContractError):
        contract_sha256(modified)


def test_validator_has_no_simulator_or_file_io_dependencies():
    source = ROOT / "evidence/experiment_contract.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert modules == {"__future__", "copy", "hashlib", "json", "math"}


@pytest.mark.parametrize("invalid", [None, [], "preparation_only", {1: "bad"}])
def test_non_contract_roots_are_rejected(invalid):
    with pytest.raises(ContractError):
        validate_contract(invalid)
