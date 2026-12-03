"""Semantic failure checks for the manual engineering-task entry contract."""
import ast
import copy
import dataclasses
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from forensics.evidence import task_contract as tc
from forensics.evidence.h5_condition_provenance import VISUAL_PROFILE, CONDITION_PROFILE
from forensics.inference.h5_condition import CENTRE_CONDITION_MODEL
from forensics.inference.h5_contract import InputError


def base():
    path = Path(__file__).resolve().parents[1] / 'fixtures/h5_offline_v1/public/case_0001.json'
    result = json.loads(path.read_text()); result['reports'] = []
    return result


def execution(**updates):
    result = {'executor': tc.EXECUTOR, 'version': tc.EXECUTOR_VERSION, 'max_actions': 2,
              'time_budget_s': 600.0, 'action_ids': ['visual_action_0004','condition_action_0004'],
              'allowed_channels': ['V','Q'],
              'processing_profiles': {'V': copy.deepcopy(VISUAL_PROFILE), 'Q': copy.deepcopy(CONDITION_PROFILE)}}
    result.update(updates)
    return result


def provenance():
    return [{'path': f'public_contract_fixtures/{role}.json', 'version': 'test-v1', 'role': role,
             'sha256': tc.BASE_FIXTURE_SHA256 if role == 'base_visual' else 'a'*64}
            for role in ('task_card','scope','knowledge','specification','base_visual','executor')]


def bundle(mode='pre_execution', *, model=None, materials=None, contract=None):
    return tc.make_task_bundle(base(), copy.deepcopy(CENTRE_CONDITION_MODEL if model is None else model),
                               execution() if contract is None else contract,
                               provenance=provenance(), binding_mode=mode, engineering_materials=materials)


def material():
    return tc.make_material_example(source_path='public_contract_fixtures/format_values.json', source_sha256='b'*64)


def codes(result):
    return {x['code'] for x in result['errors']}


def refresh_bindings(value):
    # Model an attacker recomputing every self-declared integrity hash: the
    # separate semantic checks and external expected contract must still hold.
    value['bindings'] = tc._bindings(value)


def test_canonical_hash_has_the_declared_json_convention():
    value = {'中文': ['a', None, True, 3.5], 'a': {'b': 1}}
    expected = hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                        separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert tc.canonical_hash(value) == expected
    with pytest.raises(InputError): tc.canonical_hash({'x': float('nan')})


def test_valid_task_with_missing_engineering_inputs_preserves_synthetic_baseline():
    value = bundle(); result = tc.validate_bundle(value,expected_base=base(),
                                                 expected_condition_model=CENTRE_CONDITION_MODEL,
                                                 expected_execution=execution())
    assert result['valid'], result
    assert result['errors'] == []
    gaps = {x['code'] for x in result['gaps']}
    assert {'real_response_not_provided','response_to_b_mapping','ds_to_b_mapping','engineering_sufficiency'} <= gaps
    assert value['task']['declaration_policy']['completion_claim'] is None
    assert value['task']['declaration_policy']['sufficiency'] == 'not_assessed'
    assert value['input_derivation']['source_kind'] == 'geometry_weighted_synthetic_probability_prior'
    assert value['bindings']['base_visual_sha256'] == tc.BASE_CONTENT_SHA256
    assert len(value['base_visual']['scope']['patches']) == 144
    assert value['base_visual']['reports'] == []


def test_three_declarations_are_distinct_and_other_execution_is_explicitly_unsupported():
    declarations = tc.declaration_catalog()
    assert len(declarations) == 3
    assert len({d['task_type'] for d in declarations}) == len({d['property_id'] for d in declarations}) == 3
    assert [d['execution_supported'] for d in declarations] == [True,False,False]
    assert all(d['completion_assessed'] is False and d['unresolved'] for d in declarations)
    declarations[1]['execution_supported'] = True
    value = bundle(); value['declarations'] = declarations; refresh_bindings(value)
    assert 'declaration_catalog' in codes(tc.validate_bundle(value))
    value = bundle(); value['task']['task_type'] = 'known_bearing_quantification'; refresh_bindings(value)
    assert 'task_semantics' in codes(tc.validate_bundle(value))


def test_freeze_owns_only_immutable_content_and_does_not_mutate_or_alias_input():
    value = bundle(materials=[material()]); before = copy.deepcopy(value)
    frozen = tc.freeze_bundle(value,expected_base=base(),expected_execution=execution())
    assert value == before
    assert frozen.to_dict() == value
    assert frozen.digest == tc.canonical_hash(value)
    with pytest.raises(dataclasses.FrozenInstanceError): frozen._canonical = '{}'
    value['task']['task_id'] = 'changed'
    exported = frozen.to_dict(); exported['base_visual']['scope']['patches'].clear()
    assert frozen.to_dict() == before
    assert tc.validate_bundle(frozen)['valid']
    with pytest.raises(InputError): tc.FrozenTaskBundle('{}')


@pytest.mark.parametrize('changed', ('prior','scope','visual_model','Q','execution','rule','provenance'))
def test_hashes_bind_all_essential_content(changed):
    value = bundle()
    if changed=='prior': value['base_visual']['prior']['gamma_rate']='2'
    elif changed=='scope': value['base_visual']['scope']['patches'].pop()
    elif changed=='visual_model': value['base_visual']['model']['false_admission']='0.1'
    elif changed=='Q': value['condition_model']['mimic_trigger']='0'
    elif changed=='execution': value['execution_contract']['time_budget_s']=15.775
    elif changed=='rule': value['rules'][0]['version']='2'
    else: value['provenance'][0]['sha256']='c'*64
    checked = tc.validate_bundle(value)
    assert not checked['valid'] and 'binding_hash_mismatch' in codes(checked)
    with pytest.raises(InputError): tc.freeze_bundle(value)


def test_rehashed_model_and_scope_mutations_do_not_create_an_approved_input():
    value = bundle(); value['base_visual']['prior']['mixture_weight']='0.8'; refresh_bindings(value)
    assert 'frozen_base_mismatch' in codes(tc.validate_bundle(value))
    value = bundle(); value['base_visual']['scope']['patches']=value['base_visual']['scope']['patches'][:2]
    refresh_bindings(value)
    assert 'frozen_base_mismatch' in codes(tc.validate_bundle(value))


def test_independent_expected_execution_rejects_a_self_consistent_different_budget():
    value = bundle(contract=execution(time_budget_s=15.775))
    assert tc.validate_bundle(value)['valid']
    checked = tc.validate_bundle(value,expected_execution=execution(time_budget_s=600.0))
    assert 'external_binding_mismatch' in codes(checked)
    with pytest.raises(InputError): tc.freeze_bundle(value,expected_execution=execution())


@pytest.mark.parametrize('key,value', (
    ('max_actions',True), ('max_actions',2.0), ('time_budget_s','600'),
    ('time_budget_s',True), ('time_budget_s',0), ('time_budget_s',float('inf')),
    ('action_ids',['visual_action_0004','visual_action_0004']),
    ('allowed_channels',['V']), ('allowed_channels',['V','V','Q']),
    ('executor','another.executor'), ('version','unreviewed_version'),
))
def test_new_execution_contract_rejects_coercion_or_changed_methods(key,value):
    with pytest.raises(InputError): bundle(contract=execution(**{key:value}))


def test_pre_execution_cannot_enable_historical_model_or_single_step_as_new_design():
    model=copy.deepcopy(CENTRE_CONDITION_MODEL); model['mimic_trigger']='1'
    with pytest.raises(InputError): bundle(model=model)
    with pytest.raises(InputError): bundle(contract=execution(action_ids=['condition_action_0001']))
    historical=bundle('retrospective_review',model=model,
                      contract=execution(action_ids=['condition_action_0001'],allowed_channels=['Q']))
    assert tc.validate_bundle(historical)['valid']
    assert 'external_binding_mismatch' in codes(tc.validate_bundle(historical,expected_condition_model=CENTRE_CONDITION_MODEL))


@pytest.mark.parametrize('kind',('centre','h0','h1','null'))
def test_declared_historical_condition_models_remain_distinct(kind):
    model=copy.deepcopy(CENTRE_CONDITION_MODEL)
    if kind in ('h0','h1'): model['mimic_trigger']=kind[-1]
    if kind=='null':
        model['mimic_trigger']='0'
        for rows in model['base_table'].values():
            for key in rows: rows[key]=['0.80','0.10','0.10']
    value=bundle('retrospective_review',model=model,
                 contract=execution(action_ids=['visual_action_0004','visual_action_0004']))
    assert value['condition_model']==model and tc.validate_bundle(value)['valid']


@pytest.mark.parametrize('change',('disabled_rule','new_threshold','missing_rule','new_source','resolved_mapping','claim','integer_bool'))
def test_rules_and_engineering_declarations_cannot_be_silently_changed(change):
    value=bundle()
    if change=='disabled_rule': value['rules'][0]['status']='draft'
    elif change=='new_threshold': value['rules'][3]['confidence_threshold']=.9
    elif change=='missing_rule': value['rules'].pop()
    elif change=='new_source': value['rules'][0]['source_sha256']='c'*64
    elif change=='resolved_mapping': value['unresolved'][0]['status']='resolved'
    elif change=='claim': value['task']['declaration_policy']['completion_claim']='healthy'
    else: value['task']['declaration_policy']['positive_confirmation_enabled']=0
    refresh_bindings(value)
    result=tc.validate_bundle(value)
    assert not result['valid']
    assert {'unapproved_rule','unresolved_changed','task_semantics'} & codes(result)


@pytest.mark.parametrize('field',('seed','cell_overrides','ground_truth','uniform_overrides','private_world'))
def test_private_inputs_are_rejected_even_inside_provenance(field):
    value=bundle(); value['provenance'][0][field]=123; refresh_bindings(value)
    assert 'private_field' in codes(tc.validate_bundle(value))


def test_source_manifest_requires_all_roles_and_correct_base_source():
    sources=provenance(); sources=[s for s in sources if s['role']!='scope']
    with pytest.raises(InputError):
        tc.make_task_bundle(base(),CENTRE_CONDITION_MODEL,execution(),provenance=sources,binding_mode='pre_execution')
    sources=provenance(); next(s for s in sources if s['role']=='base_visual')['sha256']='0'*64
    with pytest.raises(InputError):
        tc.make_task_bundle(base(),CENTRE_CONDITION_MODEL,execution(),provenance=sources,binding_mode='pre_execution')


def test_format_example_cannot_be_misread_as_real_response_or_probability():
    value=material(); before=copy.deepcopy(value); result=tc.validate_materials([value])
    assert result['valid'] and value==before
    assert {'format_fixture_not_engineering_data','real_response_not_provided'} <= {g['code'] for g in result['gaps']}
    assert value['object_ref']['component_id']=='format_test_component'
    assert value['intended_use']=='metadata_only'
    value['intended_use']='buckling_probability_prior'
    assert 'unapproved_material_mapping' in codes(tc.validate_materials([value]))


@pytest.mark.parametrize('field',('unit','reference','time_basis','source'))
def test_explicit_missing_is_a_gap_but_omission_or_null_is_an_error(field):
    value=material(); value[field]={'status':'missing','reason':'Not supplied in the available material.'}
    result=tc.validate_materials([value])
    assert result['valid'] and any(g['path'].endswith('/'+field) for g in result['gaps'])
    assert tc.validate_bundle(bundle(materials=[value]))['valid']
    value=material(); del value[field]
    assert 'material_fields' in codes(tc.validate_materials([value]))
    value=material(); value[field]=None
    assert not tc.validate_materials([value])['valid']


def test_material_direction_and_reference_not_applicable_are_quantity_specific():
    value=material(); value['reference']={'status':'not_applicable','reason':'No reference was recorded.'}
    assert 'invalid_not_applicable' in codes(tc.validate_materials([value]))
    value=material(); value.update(quantity='axial_material_strain',unit='1',value='0.001')
    value['definition']='Axial material-point strain with compression negative; artificial format fixture.'
    value['direction']='local material axial direction'
    value['reference']={'status':'not_applicable','reason':'Not a relative displacement between two nodes.'}
    assert tc.validate_materials([value])['valid']
    value['direction']={'status':'not_applicable','reason':'No axis provided.'}
    assert 'invalid_not_applicable' in codes(tc.validate_materials([value]))


def test_incompatible_unit_and_unrecorded_uncertainty_are_not_silently_fixed():
    value=material(); value['unit']='kN'
    assert 'unit_dimension_mismatch' in codes(tc.validate_materials([value]))
    value=material(); value['uncertainty']={'status':'not_applicable','reason':'Assumed exact.'}
    assert 'invalid_not_applicable' in codes(tc.validate_materials([value]))


@pytest.mark.parametrize('kind',('evaluation_material','actual_acquisition_report','hypothetical_action_prediction','mathematical_history'))
def test_non_task_information_roles_cannot_become_engineering_material(kind):
    value=material(); value['material_type']=kind
    assert 'unsupported_material_role' in codes(tc.validate_materials([value]))


def test_math_history_and_private_timeseries_references_are_rejected():
    value=material(); value['definition']='enumerated_model_history'
    assert 'mathematical_evidence' in codes(tc.validate_materials([value]))
    value=material(); value['value']={'time_series_ref':'archive/private/truth.json','sha256':'c'*64,'format':'json'}
    assert 'material_value' in codes(tc.validate_materials([value]))
    value=material(); value['source']['path']='archive/private_evaluation/truth.json'
    assert 'private_material_source' in codes(tc.validate_materials([value]))


def test_ds_record_can_only_be_metadata_with_mapping_gap():
    value=material(); value.update(quantity='damage_state_distribution',unit='1')
    value['value']={'time_series_ref':'public_contract_fixtures/DS_distribution.json','sha256':'c'*64,'format':'json'}
    for key in ('direction','reference','coordinate_frame'):
        value[key]={'status':'not_applicable','reason':'Component-level categorical probability metadata.'}
    result=tc.validate_materials([value])
    assert result['valid']
    assert 'ds_to_b_mapping_unapproved' in {g['code'] for g in result['gaps']}
    value['intended_use']='1-P(DS0)_to_local_B'
    assert 'unapproved_material_mapping' in codes(tc.validate_materials([value]))


@pytest.mark.parametrize('value',(None,{},[],True,{'schema_version':'bad'}))
def test_malformed_bundle_is_a_structured_failure(value):
    result=tc.validate_bundle(value)
    assert not result['valid'] and result['errors']


def test_tuples_and_bool_substitutions_are_not_accepted_as_strict_json_types():
    value=bundle(); value['base_visual']['scope']['patches']=tuple(value['base_visual']['scope']['patches'])
    assert 'invalid_json_type' in codes(tc.validate_bundle(value))
    value=bundle(); value['declarations'][1]['execution_supported']=0; refresh_bindings(value)
    assert 'declaration_catalog' in codes(tc.validate_bundle(value))


@pytest.mark.parametrize('field,value',(('material_type',{}),('quantity',[]),('object_ref',None),('id',[]),('value',True)))
def test_material_type_errors_never_escape_as_unhandled_exceptions(field,value):
    row=material(); row[field]=value
    result=tc.validate_materials([row])
    assert not result['valid'] and result['errors']


def test_contract_has_no_simulation_private_io_or_inference_calls(monkeypatch):
    value=bundle()
    def fail(*args,**kwargs): raise AssertionError('contract attempted file I/O')
    monkeypatch.setattr('builtins.open',fail)
    assert tc.validate_bundle(value)['valid']
    assert tc.freeze_bundle(value).to_dict()==value
    tree=ast.parse(inspect.getsource(tc))
    imports=[node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
    assert all(not str(name).startswith('forensics.sim') for name in imports)
    calls=[node.func.id for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)]
    assert not {'infer','infer_snapshot','open','read_text','read_bytes'} & set(calls)
