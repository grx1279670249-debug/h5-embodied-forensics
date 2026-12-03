"""Versioned public envelope for bridge events and real M2 v2 projections.

No simulation/evaluation imports. Executions (including zero acquisitions) are
the clock/budget authority; M2 v2 remains an unchanged observation projection.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from forensics.evidence.schema import observation_from_dict, task_from_dict
from forensics.evidence.replay import validate_for_task

VERSION = 'bridge_state.v1'
END_REASONS = {'declared_complete', 'transferred', 'budget_exhausted', 'execution_error'}


def public_copy(value: Any) -> Any:
    """Validate JSON finite numbers and return a detached tree."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def write_json(path: str | Path, value: Any) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_jsonl(path: str | Path, values) -> None:
    with Path(path).open('w', encoding='utf-8') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def validate_task(task: dict) -> None:
    public_copy(task)
    if task['schema_version'] != VERSION:
        raise ValueError('unsupported bridge task version')
    for key in ('regions','candidates','surfaces','agents'):
        ids=[x['id'] for x in task[key]]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate public identifiers: '+key)
    if not task['regions'] or task['time_budget_s'] <= 0 or task['max_actions'] < 1:
        raise ValueError('invalid finite task')
    if task['m2_task'] is not None:
        task_from_dict(task['m2_task'])


def validate_result(task: dict, result: dict) -> None:
    public_copy(result)
    if result['schema_version'] != VERSION:
        raise ValueError('unsupported bridge event version')
    ex=result['execution']
    if ex['step_index'] < 1 or ex['step_index'] > task['max_actions']:
        raise ValueError('execution step outside task budget')
    if ex['evidence_assessment_status'] not in {'not_assessed','insufficient','qualified_proxy'}:
        raise ValueError('unknown evidence assessment')
    parts=ex['cost_s']
    if any(not math.isfinite(v) or v < 0 for v in parts.values()):
        raise ValueError('invalid execution costs')
    if not math.isclose(sum(parts.values()), ex['elapsed_s'], abs_tol=1e-8):
        raise ValueError('execution cost parts do not sum')
    if ex['acquisition_success'] != bool(result['observations']):
        raise ValueError('captured-empty must be an event; no capture must have none')
    if not ex['acquisition_success'] and ex['evidence_assessment_status'] != 'not_assessed':
        raise ValueError('unacquired evidence cannot be assessed')
    for obs in result['observations']:
        base=observation_from_dict(obs['m2_event'])
        validate_for_task(task_from_dict(task['m2_task']),base)
        if base.step_index != ex['step_index'] or base.agent_id != ex['agent_id']:
            raise ValueError('event execution mismatch')
        if not math.isclose(base.action_cost,ex['elapsed_s'],abs_tol=1e-8):
            raise ValueError('M2 action cost mismatch')
        if set(obs['detection_details']) != {d.observation_id for d in base.detections}:
            raise ValueError('extended details must map to actual M2 detection ids')
        for d in obs['detection_details'].values():
            for attr in d['attributes'].values():
                if attr['status'] not in {'estimated','unknown','not_observable'}:
                    raise ValueError('invalid attribute status')
                if attr['status'] == 'estimated':
                    if attr['value'] is None or attr['std'] is None or attr['std'] < 0:
                        raise ValueError('estimated property needs uncertainty')
                elif attr['value'] is not None:
                    raise ValueError('unknown property cannot contain an answer')


def replay(task: dict, results: list[dict]) -> dict:
    """Executable v1 event tape validation; independent of policy stop time."""
    validate_task(task)
    elapsed=0.; observations=0; episode=None; ids=set(); ended=False
    for index,result in enumerate(results,1):
        if ended:
            raise ValueError('execution after terminal record')
        validate_result(task,result)
        ex=result['execution']
        if ex['step_index'] != index or ex['id'] in ids:
            raise ValueError('execution sequence must be a unique prefix from step 1')
        ids.add(ex['id'])
        if episode is None:
            episode=ex['episode_id']
        if episode != ex['episode_id']:
            raise ValueError('multiple episodes in tape')
        elapsed+=ex['elapsed_s']
        if not math.isclose(elapsed, ex['cumulative_s'], abs_tol=1e-7):
            raise ValueError('missing execution or inconsistent cost')
        if ex['cumulative_s'] > task['time_budget_s']+1e-7:
            raise ValueError('time budget exceeded')
        observations+=len(result['observations'])
        ended=result['ended']
    return dict(executions=len(results), observations=observations, total_simulated_s=elapsed,
                task_completion_assessed=False, schema_version=VERSION)


def surface_distance(surface: dict, a, b) -> float:
    du=abs(a[0]-b[0])
    if surface['kind']=='cylinder':
        du%=surface['width_m']; du=min(du,surface['width_m']-du)
    return math.hypot(du,a[1]-b[1])


def adapt_legacy_prior(table) -> dict:
    """Loss-aware public adapter: DS severity is NOT an omission consequence."""
    return dict(schema_version='bridge_prior.v1', entries=[
        dict(component_id=p.component_id,p_anomaly=p.attention_weight(),count_given_positive=None,
             spatial_distribution='unspecified',miss_consequence_weight=None,
             source_kind='legacy_ds_projection',source_record_id=p.source)
        for p in table.priors],
        unavailable=['count_given_positive','spatial_distribution','miss_consequence_weight'])
