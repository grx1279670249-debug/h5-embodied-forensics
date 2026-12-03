"""Private staged model-A observer, independent of its inference likelihood.

The old reference world supplies only its approved centre static states and
reference sampling mechanism. The new mixture switch and noise category are
sampled explicitly. Public reports contain R/Y only; all controls and branches
remain in the private audit. Slot-keyed streams pair configuration derivatives.
snapshot() keeps the original static-state draw audit, reference-path stage
audits, and model-A mixture/noise audits separately. It is evaluator-only and
must never be passed to policy, public provenance, or inference consumers.
"""
from __future__ import annotations

import copy
from decimal import Decimal, InvalidOperation
import math

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_reference_world import ReferenceWorld, STAGES, JOINT_OUTCOMES


VERSION = 'h5.model_a_world.private.v1'
RNG_NAMESPACE = 'h5_model_a_v1'
A_STAGES = ('mixture', 'noise') + STAGES


def _decimal(value, name):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise InputError(name + ': a finite decimal is required')
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise InputError(name + ': invalid decimal') from exc
    if not result.is_finite():
        raise InputError(name + ': finite decimal required')
    return result


def _uniform(value):
    result = _decimal(value, 'uniform')
    if not 0 <= result < 1:
        raise InputError('uniform must lie in [0,1)')
    return float(result)


def reference_payload(payload):
    """Strip only the new observation contract; never import a new likelihood."""
    if not isinstance(payload, dict) or payload.get('schema_version') != 'h5.model_a.v1':
        raise InputError('model-A base payload required')
    result = copy.deepcopy(payload)
    observation = result.pop('observation_model', None)
    if (not isinstance(observation, dict) or set(observation) !=
            {'schema_version', 'illumination', 'noise_distribution'}
            or observation['schema_version'] != 'h5.observation_a.v1'):
        raise InputError('complete model-A observation contract required')
    result['schema_version'] = 'h5.offline.v1'
    return result


class ModelAWorld:
    def __init__(self, base_payload, seed, *, cell_overrides=None,
                 source_degraded_override=None):
        old = reference_payload(base_payload)
        observation = copy.deepcopy(base_payload['observation_model'])
        illumination = _decimal(observation['illumination'], 'illumination')
        if illumination not in {Decimal('1'), Decimal('.6'), Decimal('.2')}:
            raise OutOfScope('executable illumination is 1, .6, or .2; zero is mathematical only')
        noise = observation['noise_distribution']
        if not isinstance(noise, list) or len(noise) != 4:
            raise InputError('four noise probabilities required')
        exact_noise = tuple(_decimal(p, 'noise') for p in noise)
        approved = {
            (Decimal('.50'), Decimal('.05'), Decimal('.40'), Decimal('.05')),
            (Decimal('.25'), Decimal('.075'), Decimal('.60'), Decimal('.075')),
            (Decimal('.75'), Decimal('.025'), Decimal('.20'), Decimal('.025')),
            (Decimal('.25'),) * 4,
        }
        if exact_noise not in approved:
            raise OutOfScope('observer supports the four approved noise configurations')
        self._reference = ReferenceWorld(old, seed, cell_overrides=cell_overrides,
                                         source_degraded_override=source_degraded_override)
        self._seed = seed
        self._observation = observation
        self._illumination = illumination
        self._noise = exact_noise
        self._patch_ids = frozenset(p['id'] for p in old['scope']['patches'])
        self._cache = {}
        self._slot_bindings = {}
        self._audits = []

    def observe(self, acquisition_id, patch_id, quality, *, slot_index=None,
                uniform_overrides=None):
        if not isinstance(acquisition_id, str) or not acquisition_id:
            raise InputError('nonempty acquisition ID required')
        if patch_id not in self._patch_ids:
            raise InputError('unknown model-A position')
        q = _decimal(quality, 'quality')
        if not Decimal('.30') < q <= 1:
            raise OutOfScope('q must exceed .30 and be at most one')
        if slot_index is not None and (type(slot_index) is not int or not 1 <= slot_index <= 8):
            raise InputError('execution slot must be an integer in [1,8]')
        controls = copy.deepcopy({} if uniform_overrides is None else uniform_overrides)
        if not isinstance(controls, dict) or set(controls) - set(A_STAGES):
            raise InputError('unknown model-A observer fixture stage')
        controls = {name: _uniform(value) for name, value in controls.items()}
        key = acquisition_id, patch_id
        signature = (q, slot_index, controls)
        if key in self._cache:
            old_signature, report = self._cache[key]
            if signature != old_signature:
                raise InputError('same acquisition/position cannot change observation arguments')
            return copy.deepcopy(report)
        if slot_index is not None:
            existing = self._slot_bindings.get(slot_index)
            if existing is not None and existing != acquisition_id:
                raise InputError('one execution slot cannot represent different acquisitions')
        random_key = slot_index if slot_index is not None else acquisition_id
        rho_exact = min(Decimal(1), (q - Decimal('.30')) / Decimal('.50')) * self._illumination
        rho = float(rho_exact)
        uniforms = {
            name: controls.get(name, rng_for(self._seed, RNG_NAMESPACE, 'observation',
                                             random_key, patch_id, name).random())
            for name in A_STAGES
        }
        branch = 'reference' if uniforms['mixture'] < rho else 'noise'
        stages = {'mixture': {'status': 'executed', 'uniform': uniforms['mixture'],
                              'probability_reference': rho, 'branch': branch,
                              'origin': 'fixture' if 'mixture' in controls else 'rng'},
                  'noise': {'status': 'not_executed', 'reason': 'reference_branch'}}
        if branch == 'reference':
            # The supplied reference uniforms share slot/position keys across
            # public aliases and configurations; the old observer executes its
            # own stages and is never used as a likelihood table.
            report = self._reference.observe(acquisition_id, patch_id, '0.80',
                                             uniform_overrides={n: uniforms[n] for n in STAGES})
        else:
            draw = Decimal(str(uniforms['noise']))
            cumulative = Decimal(0)
            category = 3
            for index, probability in enumerate(self._noise):
                cumulative += probability
                if draw < cumulative:
                    category = index
                    break
            qualification, outcome = JOINT_OUTCOMES[category]
            report = {'qualification': qualification, 'outcome': outcome}
            stages['noise'] = {'status': 'executed', 'uniform': uniforms['noise'],
                               'probabilities': [str(p) for p in self._noise],
                               'category': category,
                               'origin': 'fixture' if 'noise' in controls else 'rng'}
        self._audits.append({'acquisition_id': acquisition_id, 'patch_id': patch_id,
                             'slot_index': slot_index, 'quality': str(q), 'rho': str(rho_exact),
                             'uniform_overrides': controls, 'stages': stages,
                             'report': copy.deepcopy(report)})
        if slot_index is not None:
            self._slot_bindings[slot_index] = acquisition_id
        self._cache[key] = signature, copy.deepcopy(report)
        return copy.deepcopy(report)

    def snapshot(self):
        result = self._reference.snapshot()
        result['schema_version'] = VERSION
        result['reference_observation_audits'] = result.pop('observation_audits')
        result['observation_audits'] = copy.deepcopy(self._audits)
        result['observation_model'] = copy.deepcopy(self._observation)
        result['model_a_rng_namespace'] = RNG_NAMESPACE
        result['observation_pairing'] = 'private_scene_seed_and_request_slot_and_position'
        return result
