"""Private aggregate condition sensor for the approved synthetic pilot.

The sampler does not call inference probability kernels. The same static
reference world supplies V and Q; only noisy reports cross the public boundary.
"""
from __future__ import annotations

import copy
import math
from decimal import Decimal, Inexact, localcontext

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.sim.h5_reference_world import ReferenceWorld
from forensics.sim.bridge_damage import rng_for


Q_OUTCOMES = ('supports_condition', 'opposes_condition', 'unresolved')
Q_STAGES = ('mimic_trigger', 'classification')
DEFAULT_MODEL = {
    'base_table': {
        'normal': {'eligible': ['0.80', '0.10', '0.10'],
                   'ineligible': ['0.10', '0.80', '0.10']},
        'degraded': {'eligible': ['0.60', '0.20', '0.20'],
                     'ineligible': ['0.20', '0.60', '0.20']},
    },
    'mimic_trigger': '0.50',
}


def _prob(value):
    if not isinstance(value, str):
        raise InputError('condition probabilities must be decimal strings')
    try:
        exact = Decimal(value)
    except Exception as exc:
        raise InputError('invalid condition probability') from exc
    if not exact.is_finite() or not 0 <= exact <= 1:
        raise InputError('condition probability outside [0,1]')
    converted = float(exact)
    if (exact > 0 and converted == 0) or (exact < 1 and converted == 1):
        raise InputError('condition probability loses support in float')
    return converted


def _model(value):
    if not isinstance(value, dict) or set(value) != {'base_table', 'mimic_trigger'}:
        raise InputError('complete condition model required')
    table = value['base_table']
    if not isinstance(table, dict) or set(table) != {'normal', 'degraded'}:
        raise InputError('condition table needs both source states')
    result = {'mimic_trigger': _prob(value['mimic_trigger']), 'base_table': {}, 'cdf_table': {}}
    for c, source_rows in table.items():
        if not isinstance(source_rows, dict) or set(source_rows) != {'eligible', 'ineligible'}:
            raise InputError('condition table needs both reference conditions')
        result['base_table'][c] = {}
        result['cdf_table'][c] = {}
        for e, row in source_rows.items():
            if not isinstance(row, list) or len(row) != 3:
                raise InputError('condition rows must have three probabilities')
            numbers = [_prob(p) for p in row]
            exact = [Decimal(p) for p in row]
            with localcontext() as ctx:
                ctx.prec = max(100, sum(len(p.as_tuple().digits) for p in exact) + 3)
                ctx.traps[Inexact] = True
                try:
                    normalized = sum(exact, Decimal(0)) == 1
                    cumulative = (exact[0], exact[0] + exact[1])
                except Inexact:
                    normalized = False
                if not normalized:
                    raise InputError('condition row must sum exactly to one')
            # Use the exact cumulative decimal probabilities, then verify
            # every float interval.  Converting each probability alone does
            # not stop a small middle interval from disappearing on addition.
            boundaries = [_prob(str(p)) for p in cumulative]
            edges = [0.0, *boundaries, 1.0]
            for i, probability in enumerate(exact):
                width = edges[i + 1] - edges[i]
                if probability > 0 and width <= 0:
                    raise InputError('positive condition category loses support in float CDF')
                if probability == 0 and width != 0:
                    raise InputError('float CDF introduced support for a zero condition category')
            result['base_table'][c][e] = numbers
            result['cdf_table'][c][e] = boundaries
    return result


class ConditionWorld(ReferenceWorld):
    def __init__(self, base_payload, seed, *, condition_model=None, **private):
        chosen = copy.deepcopy(DEFAULT_MODEL if condition_model is None else condition_model)
        self._condition_parameters = _model(chosen)
        self._condition_model = chosen
        self._q_cache = {}
        self._q_audit = []
        self._capture_channels = {}
        super().__init__(base_payload, seed, **private)

    def _check_capture_channel(self, acquisition_id, patch_id, channel):
        if not isinstance(acquisition_id, str) or not acquisition_id.strip():
            raise InputError('nonempty acquisition ID required')
        if (not isinstance(patch_id, str) or not patch_id.strip()
                or patch_id not in self._private['cells']):
            raise InputError('unknown observation target')
        previous = self._capture_channels.get(acquisition_id)
        if previous is not None and previous != channel:
            raise OutOfScope('one capture cannot supply both V and Q measurements')

    def observe(self, acquisition_id, patch_id, quality, *, uniform_overrides=None):
        """Original V sampler with this version's capture-level channel gate."""
        self._check_capture_channel(acquisition_id, patch_id, 'V')
        report = super().observe(acquisition_id, patch_id, quality,
                                 uniform_overrides=uniform_overrides)
        self._capture_channels[acquisition_id] = 'V'
        return report

    def observe_condition(self, acquisition_id, patch_id, quality, *, uniform_overrides=None):
        self._check_capture_channel(acquisition_id, patch_id, 'Q')
        if isinstance(quality, bool):
            raise InputError('invalid quality')
        try:
            exact_quality = Decimal(str(quality))
        except Exception as exc:
            raise InputError('invalid quality') from exc
        if not exact_quality.is_finite() or not 0 <= exact_quality <= 1:
            raise InputError('quality outside [0,1]')
        if exact_quality < Decimal('0.80'):
            raise OutOfScope('condition observer supports q>=0.80 only')
        controls = copy.deepcopy({} if uniform_overrides is None else uniform_overrides)
        if not isinstance(controls, dict) or not set(controls) <= set(Q_STAGES):
            raise InputError('unknown condition sampling stage')
        for value in controls.values():
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
                raise InputError('condition uniforms must be finite in [0,1)')
        signature = (exact_quality, controls)
        key = (acquisition_id, patch_id)
        if key in self._q_cache:
            old_signature, report = self._q_cache[key]
            if signature != old_signature:
                raise InputError('same condition capture/position cannot change quality or controls')
            return copy.deepcopy(report)

        cell = self._private['cells'][patch_id]
        audit = {'acquisition_id': acquisition_id, 'patch_id': patch_id,
                 'quality': str(exact_quality), 'stages': {}}

        def uniform(stage):
            value = controls.get(stage)
            if value is None:
                value = rng_for(self._seed, 'h5_condition_observation_v1',
                                acquisition_id, patch_id, stage).random()
            audit['stages'][stage] = {'uniform': value,
                                      'origin': 'private_control' if stage in controls else 'rng'}
            return value

        triggered = False
        if cell['m']:
            threshold = self._condition_parameters['mimic_trigger']
            triggered = uniform('mimic_trigger') < threshold
            audit['stages']['mimic_trigger'].update(probability=threshold, result=triggered)
        if triggered:
            outcome = Q_OUTCOMES[0]
            audit['path'] = 'mimic_support'
        else:
            c = 'degraded' if self._private['source_degraded'] else 'normal'
            e = 'eligible' if cell['e'] else 'ineligible'
            row = self._condition_parameters['base_table'][c][e]
            boundaries = self._condition_parameters['cdf_table'][c][e]
            u = uniform('classification')
            outcome = Q_OUTCOMES[0] if u < boundaries[0] else (
                Q_OUTCOMES[1] if u < boundaries[1] else Q_OUTCOMES[2])
            audit['stages']['classification'].update(
                probabilities=row, cdf_boundaries=boundaries, result=outcome)
            audit['path'] = 'base_condition_classification'
        report = {'condition_outcome': outcome}
        audit['report'] = copy.deepcopy(report)
        self._q_audit.append(audit)
        self._q_cache[key] = (signature, copy.deepcopy(report))
        self._capture_channels[acquisition_id] = 'Q'
        return copy.deepcopy(report)

    def snapshot(self):
        result = super().snapshot()
        result['condition_model'] = copy.deepcopy(self._condition_model)
        result['condition_observations'] = copy.deepcopy(self._q_audit)
        result['capture_channels'] = copy.deepcopy(self._capture_channels)
        return result
