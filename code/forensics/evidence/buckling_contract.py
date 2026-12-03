"""Public single-column event contract. No simulator or evaluation imports.

Patch identifiers name task sampling locations, never hidden event instances.
Observations are reports; a positive cue is not a calibrated declaration.
"""
from __future__ import annotations

import math
from forensics.evidence.bridge_state_contract import public_copy

VERSION = 'buckling.v1'
DIRECT = {'buckling_cue', 'suspected', 'local_no_detection', 'indeterminate'}
INTERNAL = {'internal_abnormality', 'local_no_anomaly', 'indeterminate'}
END_REASONS = {'positive_declared', 'transferred', 'budget_exhausted', 'execution_error'}


def validate_start(start):
    public_copy(start)
    task = start['task']
    if start['schema_version'] != VERSION or task['schema_version'] != VERSION:
        raise ValueError('unsupported buckling contract')
    if task['component_id'] != 'P2_C1' or task['time_semantics'] != 'inspection_snapshot_static':
        raise ValueError('unsupported object or time semantics')
    if task['allow_negative_declaration'] is not False:
        raise ValueError('whole-column negative declaration is disabled')
    if task['max_actions'] < 1 or task['time_budget_s'] <= 0:
        raise ValueError('positive finite budget required')
    patches = {p['id'] for p in task['patches']}
    actions = {a['id'] for a in task['actions']}
    if not patches or len(patches) != len(task['patches']) or len(actions) != len(task['actions']):
        raise ValueError('task identifiers must be unique')
    for a in task['actions']:
        if a['modality'] not in {'visual', 'ultrasound'}:
            raise ValueError('unknown modality')
        if a['modality'] == 'ultrasound' and a['patch_id'] not in patches:
            raise ValueError('unknown requested patch')
    entries = start['prior']['entries']
    if {p['patch_id'] for p in entries} != patches or len(entries) != len(patches):
        raise ValueError('prior must cover the fixed patch scope')
    if any(not 0 < p['event_probability'] < 1 for p in entries):
        raise ValueError('ordinary synthetic prior retains positive support')
    if start['observations']:
        raise ValueError('this version has no free initial observations')


def validate_result(task, result):
    public_copy(result)
    if result['schema_version'] != VERSION:
        raise ValueError('unsupported result version')
    ex = result['execution']
    action = next((a for a in task['actions'] if a['id'] == ex['action_id']), None)
    if action is None or not 1 <= ex['step_index'] <= task['max_actions']:
        raise ValueError('invalid executed action')
    if any(v < 0 for v in ex['cost_s'].values()) or not math.isclose(
            sum(ex['cost_s'].values()), ex['elapsed_s'], abs_tol=1e-8):
        raise ValueError('invalid execution cost')
    if ex['cumulative_s'] > task['time_budget_s'] + 1e-8:
        raise ValueError('budget exceeded')
    if ex['acquisition_success'] != bool(result['observations']):
        raise ValueError('a completed acquisition requires an event, including zero findings')
    if result['ended'] != (result['end_reason'] is not None):
        raise ValueError('inconsistent terminal state')
    if result['ended'] and result['end_reason'] != 'budget_exhausted':
        raise ValueError('only budget may terminate an execution tape')
    patches = {p['id']: p for p in task['patches']}
    ids = set()
    for obs in result['observations']:
        if obs['execution_id'] != ex['id'] or obs['component_id'] != task['component_id']:
            raise ValueError('observation provenance mismatch')
        if obs['modality'] != action['modality'] or obs['method'] != action['method']:
            raise ValueError('observation method mismatch')
        if obs['source_kind'] != 'synthetic' or obs['calibrated'] is not False:
            raise ValueError('v1 is an uncalibrated synthetic source')
        seen_patches = set()
        for reading in obs['readings']:
            pid = reading['patch_id']
            if pid not in patches or pid in seen_patches or reading['id'] in ids:
                raise ValueError('unknown or duplicated reading')
            seen_patches.add(pid); ids.add(reading['id'])
            if reading['effective_scope'] != [pid]:
                raise ValueError('a local reading cannot claim a larger scope')
            allowed = DIRECT if obs['modality'] == 'visual' else INTERNAL
            if reading['outcome'] not in allowed:
                raise ValueError('modality cannot support this observation meaning')
            if reading['outcome'] != 'indeterminate' and not reading['eligible']:
                raise ValueError('ineligible observation cannot become positive or negative evidence')
            if not 0 <= reading['quality_proxy'] <= 1 or not reading['source_group'] or not reading['repeat_group']:
                raise ValueError('missing quality or source lineage')
            if obs['modality'] == 'ultrasound':
                if pid != action['patch_id'] or not action['nominal_contact_available']:
                    raise ValueError('ultrasound requires its own contact opportunity')
                if action['method'] == 'relative_change' and not action['baseline_available']:
                    raise ValueError('relative change requires a matched baseline')


def replay(start, records):
    validate_start(start)
    elapsed = 0.; ended = False; observation_ids = set(); count = 0
    for index, result in enumerate(records, 1):
        validate_result(start['task'], result)
        ex = result['execution']
        if ended or ex['step_index'] != index or ex['episode_id'] != start['episode_id']:
            raise ValueError('execution tape must be an ordered single-episode prefix')
        if ex['id'] != f'{start["episode_id"]}:exec{index:04d}':
            raise ValueError('unexpected execution identity')
        elapsed += ex['elapsed_s']
        if not math.isclose(elapsed, ex['cumulative_s'], abs_tol=1e-7):
            raise ValueError('missing execution or inconsistent cumulative cost')
        for obs in result['observations']:
            if obs['id'] in observation_ids:
                raise ValueError('repeated observation event')
            observation_ids.add(obs['id'])
        count += 1; ended = result['ended']
    return dict(executions=count, observations=len(observation_ids), simulated_s=elapsed,
                evidence_only=True, calibrated=False)
