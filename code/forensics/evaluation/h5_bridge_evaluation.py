"""Thin whole-bridge adapter over the unchanged typed observation evaluator.

Dynamic registries retain the original event/instance/property denominators.
This version supports one inventory face and one bearing task per component.
It deliberately has no damage-grade or engineering-completion algorithm.
"""
from __future__ import annotations

from collections import Counter

from forensics.evaluation.h5_inventory_evaluation_v2 import (
    score_episode as _base_score_episode, score_snapshot as _base_score_snapshot,
)

VERSION = 'h5.whole_bridge_functional_evaluation.v1'
GRADE_FIELDS = frozenset(('engineering_grade', 'damage_grade', 'bridge_grade', 'severity_grade',
                         'component_grade', 'whole_bridge_grade'))
GRADE_STATUS_FIELDS = frozenset(name + '_status' for name in GRADE_FIELDS)


def _reject_grades(value):
    if isinstance(value, dict):
        for name, child in value.items():
            if name in GRADE_FIELDS and child is not None:
                raise ValueError('engineering grades are deferred; grade fields must be null')
            if name in GRADE_STATUS_FIELDS and child != 'NOT_ASSESSED':
                raise ValueError('engineering grades are deferred; grade status must be NOT_ASSESSED')
            _reject_grades(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _reject_grades(child)


def validate_bridge_task_contract(task):
    """Validate registry identity and the limits of the retained typed evaluator."""
    if not isinstance(task, dict) or not isinstance(task.get('registry'), dict) or not task['registry']:
        raise ValueError('nonempty explicit whole-bridge task registry required')
    _reject_grades(task)
    seen, targets, references = set(), set(), set()
    kinds = Counter()
    for tid, entry in task['registry'].items():
        kind, cid, sid = entry.get('task_kind'), entry.get('component_id'), entry.get('surface_id')
        if entry.get('task_id') != tid or kind not in ('severe', 'inventory', 'bearing'):
            raise ValueError('registered task identity/kind differs')
        if not isinstance(cid, str) or not cid or not isinstance(sid, str) or not sid:
            raise ValueError('explicit component and target surface identities required')
        if (kind, cid) in seen:
            raise ValueError('one task per kind/component required; multiple inventory surfaces need a new truth-index contract')
        seen.add((kind, cid)); kinds[kind] += 1; targets.add(sid)
        if kind == 'bearing':
            ref = entry.get('reference_id')
            if not isinstance(ref, str) or not ref or ref == sid:
                raise ValueError('bearing target and public reference must be distinct')
            references.add(ref)
    return dict(registered_task_count=sum(kinds.values()), task_counts_by_kind=dict(sorted(kinds.items())),
                registered_component_count=len({e['component_id'] for e in task['registry'].values()}),
                unique_target_surface_count=len(targets), reference_only_surface_count=len(references - targets),
                inventory_truth_index='component_id_with_one_registered_inventory_surface',
                reference_surfaces_add_asset_obligations=False)


def _truth_domain(task, private):
    declared = task.get('observation_details', {}).get('inventory_truth_scope')
    actual = private.get('mixed_world', {}).get('inventory_truth_scope')
    if not isinstance(declared, dict) or declared != actual:
        raise ValueError('public and actual private inventory truth-domain contracts must match')
    if (declared.get('truth_domain') != 'public_external_centres' or declared.get('classification') != 'external'
            or declared.get('candidate_support_conditioned') is not False
            or declared.get('count_model_area_scaled') is not False
            or declared.get('nonexternal_fixtures_allowed') is not False):
        raise ValueError('unsupported whole-bridge external-centre truth-domain contract')
    for row in private.get('inventory', {}).values():
        for instance in row['instances']:
            scope = instance.get('surface_scope', {})
            if scope.get('classification') != 'external' or instance.get('mechanism_fixture_exception') is not None:
                raise ValueError('nonexternal private instance cannot enter external-domain scores')
            if (scope.get('schema_version') != declared.get('classifier_version')
                    or scope.get('tolerance_m') != declared.get('tolerance_m')):
                raise ValueError('instance classification version/tolerance differs from its public truth domain')
    return declared['truth_domain']


def _decorate(result, counts, domain):
    _reject_grades(result)
    result = dict(result)
    result.update(adapter_schema_version=VERSION, registry_accounting=counts,
                  assessment_scope='functional_and_scale_preflight_only',
                  engineering_grade=None, engineering_grade_status='NOT_ASSESSED',
                  engineering_completion_assessed=False, full_task_complete=False,
                  completion_claim=None, scientific_method_effectiveness_assessed=False,
                  full_registered_denominators_preserved=True, truth_domain=domain,
                  all_truth_instances_in_declared_domain_counted=True,
                  full_registered_surface_condition_assessed=False,
                  nonexternal_surface_condition_status='NOT_ASSESSED',
                  nonexternal_full_grid_area_obligations_retained=True)
    return result


def score_episode(public, private, task=None, *, config=None):
    contract = public.get('start', {}).get('task') if task is None else task
    counts = validate_bridge_task_contract(contract)
    _reject_grades(public)
    domain = _truth_domain(contract, private)
    return _decorate(_base_score_episode(public, private, task, config=config), counts, domain)


def score_snapshot(snapshot, private, task, *, observations_by_task=None,
                   reports_by_component=None, nominal_targets_by_task=None, config=None):
    counts = validate_bridge_task_contract(task)
    _reject_grades(snapshot)
    domain = _truth_domain(task, private)
    return _decorate(_base_score_snapshot(snapshot, private, task,
        observations_by_task=observations_by_task, reports_by_component=reports_by_component,
        nominal_targets_by_task=nominal_targets_by_task, config=config), counts, domain)
