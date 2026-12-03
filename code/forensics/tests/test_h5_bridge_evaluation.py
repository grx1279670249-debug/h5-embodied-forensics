"""Guard the new registry boundary; detailed evidence rules stay in old tests."""
from copy import deepcopy

import pytest

from forensics.evaluation.h5_bridge_evaluation import validate_bridge_task_contract, _truth_domain


def task():
    registry = {}
    for cid in ('P1_C1', 'P3_C2', 'RAIL_L'):
        tid = 'inventory:' + cid
        registry[tid] = dict(task_id=tid, component_id=cid, surface_id=cid + ':face', task_kind='inventory')
    tid = 'bearing:A0_B_G1'
    registry[tid] = dict(task_id=tid, component_id='A0_B_G1', surface_id='A0_B_G1:front',
                         reference_id='A0_B_G1_PED:front', task_kind='bearing')
    return dict(registry=registry)


def test_registry_counts_are_dynamic_and_references_are_not_assets():
    result = validate_bridge_task_contract(task())
    assert result['registered_task_count'] == 4
    assert result['task_counts_by_kind'] == {'bearing': 1, 'inventory': 3}
    assert result['unique_target_surface_count'] == 4
    assert result['reference_only_surface_count'] == 1


def test_second_face_cannot_reuse_component_indexed_inventory_truth():
    contract = task()
    other = deepcopy(contract['registry']['inventory:RAIL_L'])
    other.update(task_id='inventory:RAIL_L:other', surface_id='RAIL_L:other')
    contract['registry'][other['task_id']] = other
    with pytest.raises(ValueError, match='new truth-index'):
        validate_bridge_task_contract(contract)


def test_grades_are_not_silently_attached_to_event_inventory_or_measurement_tasks():
    contract = task()
    contract['engineering_grade'] = None
    validate_bridge_task_contract(contract)
    contract['registry']['inventory:P1_C1']['damage_grade'] = 'moderate'
    with pytest.raises(ValueError, match='grades are deferred'):
        validate_bridge_task_contract(contract)
    contract = task()
    contract['engineering_grade_status'] = 'ASSESSED'
    with pytest.raises(ValueError, match='NOT_ASSESSED'):
        validate_bridge_task_contract(contract)


def test_domain_binding_cannot_relabel_nonexternal_or_candidate_conditioned_truth():
    declared = dict(truth_domain='public_external_centres', classification='external',
                    candidate_support_conditioned=False, count_model_area_scaled=False,
                    nonexternal_fixtures_allowed=False, classifier_version='scope.v1', tolerance_m=1e-6)
    contract = dict(observation_details=dict(inventory_truth_scope=declared))
    instance = dict(surface_scope=dict(classification='external', schema_version='scope.v1', tolerance_m=1e-6))
    private = dict(mixed_world=dict(inventory_truth_scope=deepcopy(declared)),
                   inventory={'C': dict(instances=[instance])})
    assert _truth_domain(contract, private) == 'public_external_centres'
    private['inventory']['C']['instances'][0]['surface_scope']['classification'] = 'solid_contact_or_covered'
    with pytest.raises(ValueError, match='nonexternal'):
        _truth_domain(contract, private)
    private['mixed_world']['inventory_truth_scope']['candidate_support_conditioned'] = True
    with pytest.raises(ValueError, match='must match'):
        _truth_domain(contract, private)


@pytest.mark.parametrize('field', ['component_grade', 'whole_bridge_grade'])
def test_actual_environment_grade_field_names_are_rejected_at_any_depth(field):
    contract = task()
    contract['registry']['inventory:P1_C1']['grade_contract'] = {field: None}
    validate_bridge_task_contract(contract)
    contract['registry']['inventory:P1_C1']['grade_contract'][field] = 'moderate'
    with pytest.raises(ValueError, match='grade fields must be null'):
        validate_bridge_task_contract(contract)
