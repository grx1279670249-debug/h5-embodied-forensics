"""New pointwise engineering-risk world with the unchanged reliable observer.

Static B is sampled from the separately frozen structural risk configuration.
The reference B random keys, S/F mixing, Gamma fallback and reliable report
sampling keys remain fixed.  A changed S risk map can change B for an old seed;
this is a new world contract, not relabelling a legacy world's outcomes.
"""
from __future__ import annotations
import copy
from decimal import Decimal
import math

from forensics.inference.h5_engineering_prior import validate_engineering_payload, VERSION as PRIOR_VERSION
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_reliable_core_world import (
    ReliableCoreWorld, _require, _number, B_RNG_NAMESPACE, CONTRACT_VERSION, RNG_NAMESPACE,
)

VERSION = 'h5.engineering_core_world.private.v1'


class EngineeringCoreWorld(ReliableCoreWorld):
    """Only static-world construction differs; report generation is inherited."""
    def __init__(self, base_payload, seed, *, cell_overrides=None):
        validate_engineering_payload(base_payload, world=True)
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
            origin='synthetic_pointwise_engineering_risk_and_reliable_channel_not_field_calibration',
            seed=seed, rng_namespace=B_RNG_NAMESPACE, prior_contract_version=PRIOR_VERSION,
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

