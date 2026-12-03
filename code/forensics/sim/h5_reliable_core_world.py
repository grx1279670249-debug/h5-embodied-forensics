"""Private reliable-evidence core with the existing noisy normal report table.

This is a separately versioned synthetic channel contract, not a calibrated
field detector and not a perfect oracle.  E=1, M=0 and C=normal are declared
core conditions.  A successfully executed q>=.8 capture still has qualification
and classification errors.  The environment establishes visibility, cost and
capture success before calling observe; this module never exposes hidden B.

B/branch/lambda use the unchanged reference world's private random keys so
the same source seed preserves its damage world.  E/M/C are deterministic core
conditions rather than overwritten undocumented random draws.  Report sampling
uses its own namespace and is implemented independently of inference.
"""
from __future__ import annotations

import copy
from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import json
import math

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.inference.h5_model_a_contract import validate_payload
from forensics.scripts.h5_model_a_design import base_payload as original_base_payload
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_reference_world import _CENTRE, RNG_NAMESPACE as B_RNG_NAMESPACE


VERSION = 'h5.reliable_core_world.private.v1'
CONTRACT_VERSION = 'h5.reliable_visual_core.v1'
RNG_NAMESPACE = 'h5_reliable_core_v1'
OBSERVATION_STAGES = ('qualification', 'classification')
QUALITY_THRESHOLD = Decimal('.80')
OUTCOMES = ('buckling_cue', 'suspected', 'local_no_detection')
JOINT_OUTCOMES = ((False, 'indeterminate'),) + tuple((True, y) for y in OUTCOMES)


def _require(condition, message):
    if not condition:
        raise InputError(message)


def _decimal(value, label):
    if isinstance(value, bool) or type(value) not in (str, int, float, Decimal):
        raise InputError(label+': finite numeric value required')
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise InputError(label+': invalid numeric value') from exc
    if not result.is_finite():
        raise InputError(label+': finite numeric value required')
    return result


def _uniform(value):
    result = _decimal(value, 'uniform fixture')
    if not 0 <= result < 1:
        raise InputError('uniform fixtures must lie in [0,1)')
    return result


def _number(value):
    exact = _decimal(value, 'world probability/area')
    result = float(exact)
    if not math.isfinite(result) or (exact != 0 and result == 0):
        raise OutOfScope('world number cannot be faithfully represented')
    if 0 < exact < 1 and result == 1:
        raise OutOfScope('world probability complement was erased')
    return result


def _numeric_equal(actual, expected):
    if isinstance(expected, dict):
        return type(actual) is dict and set(actual) == set(expected) and all(
            _numeric_equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return type(actual) is list and len(actual) == len(expected) and all(
            _numeric_equal(a, b) for a, b in zip(actual, expected))
    return _decimal(actual, 'contract value') == _decimal(expected, 'contract value')


def _core_model():
    model = copy.deepcopy(_CENTRE)
    model.update(exposure_probability='1', column_mimic_probability='0',
                 source_degraded_probability='0')
    return model


def _validate_model(model):
    if not _numeric_equal(model, _core_model()):
        raise OutOfScope('core keeps the original normal report errors; only E=1/M=0/C=0 conditions differ')


def _scope(payload):
    return (payload['scope']['component_id'],
            {r['id']: Decimal(r['area_m2']) for r in payload['scope']['patches']})


def validate_reliable_payload(payload, *, world=False):
    """Validate an empty base configuration, without ever reading truth labels.

    Agent priors may use the existing spatial controls.  The world side must
    retain the exact original B-generating prior and full 144-position scope.
    The Model A payload schema is reused solely for the unchanged SH/ledger;
    execution/task metadata declares CONTRACT_VERSION separately.
    """
    validate_payload(payload)
    _require(not payload['reports'], 'reliable core base configuration must have empty reports')
    _validate_model(payload['model'])
    observation = payload['observation_model']
    if Decimal(observation['illumination']) != 1:
        raise OutOfScope('reliable core uses the declared good-light g=1 condition')
    if not _numeric_equal(observation['noise_distribution'], ['0.50','0.05','0.40','0.05']):
        raise OutOfScope('preserve the centre noise declaration; its weight is zero for qualified core captures')
    source = original_base_payload('1', 'center')
    if _scope(payload) != _scope(source):
        raise OutOfScope('reliable core retains the complete original 144-position scope and areas')
    if world and not _numeric_equal(payload['prior'], source['prior']):
        raise OutOfScope('world B generation remains the original centre; interventions belong to the agent')


def make_reliable_payload(base_payload=None, *, illumination='1'):
    """Copy an original empty Model A base into the reliable core contract.

    When a base is supplied its scope/prior are preserved.  Only the three
    latent-condition probabilities and illumination are changed.  This does
    not instantiate a world or infer a posterior.
    """
    if _decimal(illumination, 'illumination') != 1:
        raise OutOfScope('reliable core only supports g=1')
    source = original_base_payload('1', 'center') if base_payload is None else base_payload
    validate_payload(source)
    _require(not source['reports'], 'reliable conversion requires an empty history')
    if not (_numeric_equal(source['model'], _CENTRE) or
            _numeric_equal(source['model'], _core_model())):
        raise OutOfScope('conversion does not silently overwrite unrelated report model changes')
    try:
        result = json.loads(json.dumps(source, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise InputError('base must be plain finite JSON') from exc
    result['model'].update(exposure_probability='1', column_mimic_probability='0',
                           source_degraded_probability='0')
    result['observation_model']['illumination'] = '1'
    validate_reliable_payload(result)
    return result


def joint_probabilities(model, *, b):
    """Independent exact path probabilities in JOINT_OUTCOMES order.

    Returns Decimal values: P(R=false), then P(R=true,Y=cue/suspected/no).
    It does not call the observer sampler or an inference likelihood.
    """
    _require(type(b) is bool, 'Boolean private B required for channel diagnostic')
    _validate_model(model)
    with localcontext(Context(prec=80, rounding=ROUND_HALF_EVEN)):
        rejected = Decimal(model['false_rejection'])
        classified = tuple(Decimal(v) for v in model['visual_table']['normal']['present' if b else 'absent'])
        result = (rejected, *((1-rejected)*p for p in classified))
        _require(sum(result) == 1, 'core channel probabilities do not normalize')
        return result


class ReliableCoreWorld:
    """Private B world plus noisy qualified-capture report generator.

    Only the runner owns this object.  snapshot() is private evaluator/auditor
    data.  The public return of observe is only qualification/outcome.
    """

    def __init__(self, base_payload, seed, *, cell_overrides=None):
        validate_reliable_payload(base_payload, world=True)
        _require(type(seed) is int, 'private integer seed required')
        base = copy.deepcopy(base_payload)
        ids = {r['id'] for r in base['scope']['patches']}
        controls = copy.deepcopy({} if cell_overrides is None else cell_overrides)
        _require(type(controls) is dict and set(controls) <= ids, 'B fixtures contain unknown positions')
        for value in controls.values():
            _require(type(value) is dict and set(value) == {'b'} and type(value['b']) is bool,
                     'core fixtures support only an explicit private Boolean B override')
        self._seed = seed
        self._rejection = Decimal(base['model']['false_rejection'])
        self._classes = {b: tuple(Decimal(v) for v in base['model']['visual_table']['normal'][
            'present' if b else 'absent']) for b in (False, True)}
        self._cache = {}
        self._slot_bindings = {}
        self._acquisition_slots = {}
        self._audits = []
        prior = base['prior']
        draw = rng_for(seed, B_RNG_NAMESPACE, 'world', 'branch').random()
        structural = draw < float(prior['mixture_weight'])
        audit = dict(branch=dict(status='executed', uniform=draw,
                                 probability=float(prior['mixture_weight']), sampled=structural))
        intensity = None
        audit['lambda'] = dict(status='not_executed', reason='structural_branch')
        if not structural:
            u = rng_for(seed, B_RNG_NAMESPACE, 'world', 'lambda').random()
            intensity = -math.log1p(-u)/float(prior['gamma_rate'])
            audit['lambda'] = dict(status='executed', uniform=u, value=intensity,
                distribution='Gamma(shape=1, rate=1)', method='inverse_exponential_cdf')
        areas = {r['id']: _number(r['area_m2']) for r in base['scope']['patches']}
        total = math.fsum(areas.values())
        cells = {}
        audit['cells'] = {}
        for pid in sorted(ids):
            share = areas[pid]/total
            probability = (_number(prior['structural_probabilities'][pid]) if structural
                           else -math.expm1(-intensity*share))
            u = rng_for(seed, B_RNG_NAMESPACE, 'world', 'b', pid).random()
            sampled = u < probability
            effective = controls.get(pid, {}).get('b', sampled)
            cells[pid] = dict(area_share=share, event_probability=probability,
                             mimic_probability=0., b=effective, e=True, m=False)
            audit['cells'][pid] = dict(b=dict(status='executed', uniform=u,
                probability=probability, sampled=sampled,
                override=controls.get(pid, {}).get('b'), effective=effective),
                e=dict(status='declared_core_condition', probability=1., effective=True),
                m=dict(status='declared_core_condition', probability=0., effective=False))
        audit['source'] = dict(status='declared_core_condition', probability=0., effective=False)
        self._private = dict(schema_version=VERSION, contract_version=CONTRACT_VERSION,
            origin='synthetic_reliable_channel_contract_not_field_calibration',
            seed=seed, rng_namespace=B_RNG_NAMESPACE,
            branch='S' if structural else 'F', **{'lambda': intensity},
            source_degraded=False, cells=cells, world_draw_audit=audit,
            fixture_overrides=dict(cells=controls, source_degraded=None),
            observation_model=copy.deepcopy(base['observation_model']),
            core_channel=dict(quality_threshold='.80', illumination='1',
                eligibility='deterministic_E1_for_supported_channel', mimic='deterministic_M0',
                source='deterministic_normal', extra_noise_weight='0_for_qualified_capture',
                report_model=copy.deepcopy(base['model']),
                uncertainty='qualification and normal classification errors retained'),
            observation_pairing='private_seed_and_request_slot_and_position',
            reliable_core_rng_namespace=RNG_NAMESPACE,
            observation_audits=self._audits)

    def observe(self, acquisition_id, patch_id, quality, *, slot_index=None, uniform_overrides=None):
        _require(type(acquisition_id) is str and bool(acquisition_id), 'nonempty acquisition ID required')
        _require(type(patch_id) is str and patch_id in self._private['cells'], 'unknown core patch')
        q = _decimal(quality, 'quality')
        if not QUALITY_THRESHOLD <= q <= 1:
            raise OutOfScope('reliable core emits reports only for qualified q>=.8 captures')
        if slot_index is not None:
            _require(type(slot_index) is int and slot_index >= 1, 'request slot must be a positive integer')
        controls = copy.deepcopy({} if uniform_overrides is None else uniform_overrides)
        _require(type(controls) is dict and set(controls) <= set(OBSERVATION_STAGES),
                 'only private qualification/classification uniform fixtures are supported')
        controls = {name: _uniform(value) for name, value in controls.items()}
        key = acquisition_id, patch_id
        signature = q, slot_index, controls
        if key in self._cache:
            previous, report = self._cache[key]
            _require(signature == previous, 'a capture/position cannot change sampling arguments')
            return copy.deepcopy(report)
        if acquisition_id in self._acquisition_slots:
            _require(self._acquisition_slots[acquisition_id] == slot_index,
                     'one acquisition cannot be rebound to another request slot')
        if slot_index is not None and slot_index in self._slot_bindings:
            _require(self._slot_bindings[slot_index] == acquisition_id,
                     'one request slot cannot represent multiple acquisitions')
        random_key = slot_index if slot_index is not None else acquisition_id
        uniforms = {name: controls.get(name, Decimal(str(rng_for(self._seed,
                    RNG_NAMESPACE, 'observation', random_key, patch_id, name).random())))
                    for name in OBSERVATION_STAGES}
        qualification = uniforms['qualification'] >= self._rejection
        stages = dict(qualification=dict(status='executed', uniform=str(uniforms['qualification']),
            probability_rejection=str(self._rejection), qualified=qualification,
            origin='fixture' if 'qualification' in controls else 'rng'),
            classification=dict(status='not_executed', reason='qualification_rejected'))
        if not qualification:
            report = dict(qualification=False, outcome='indeterminate')
        else:
            probabilities = self._classes[self._private['cells'][patch_id]['b']]
            with localcontext(Context(prec=80, rounding=ROUND_HALF_EVEN)):
                cumulative = Decimal(0)
                category = 2
                for index, probability in enumerate(probabilities):
                    cumulative += probability
                    if uniforms['classification'] < cumulative:
                        category = index
                        break
            report = dict(qualification=True, outcome=OUTCOMES[category])
            stages['classification'] = dict(status='executed', uniform=str(uniforms['classification']),
                probabilities=[str(p) for p in probabilities], category=category,
                origin='fixture' if 'classification' in controls else 'rng')
        self._audits.append(dict(acquisition_id=acquisition_id, patch_id=patch_id,
            slot_index=slot_index, quality=str(q), reference_path_weight='1',
            extra_noise_weight='0', uniform_overrides={k: str(v) for k,v in controls.items()},
            stages=stages, report=copy.deepcopy(report)))
        self._acquisition_slots[acquisition_id] = slot_index
        if slot_index is not None:
            self._slot_bindings[slot_index] = acquisition_id
        self._cache[key] = signature, copy.deepcopy(report)
        return copy.deepcopy(report)

    def snapshot(self):
        """Evaluator-only copy; never an inference or action-selection input."""
        return copy.deepcopy(self._private)
