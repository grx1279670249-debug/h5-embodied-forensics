"""Private independently sampled column worlds under a shared normal source.

Component seeds are namespaced before drawing S/F, Gamma or B. This is an
explicit functional-prototype factorization, not a physical bridge-wide risk
model. The global executor owns capture success and charges its cost once.
"""
from __future__ import annotations
import copy
from decimal import Decimal
import hashlib
import json
import math

from forensics.inference.h5_contract import InputError
from forensics.inference.h5_component_core import ComponentBinding,build_component_priors,canonical,digest
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_reliable_core_world import (
    ReliableCoreWorld,B_RNG_NAMESPACE,RNG_NAMESPACE,CONTRACT_VERSION,_number,
)

VERSION='h5.component_private_world.v1'
SEED_NAMESPACE='h5_component_latent_world_v1'


def derive_component_seed(global_world_seed,component_id):
    if type(global_world_seed) is not int or type(component_id) is not str or not component_id:
        raise InputError('integer world seed and public component ID required')
    material=json.dumps([SEED_NAMESPACE,global_world_seed,component_id],ensure_ascii=False,separators=(',',':')).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:16],'big')


class ComponentWorld(ReliableCoreWorld):
    def __init__(self,binding,global_world_seed,*,world_payload=None,cell_overrides=None):
        if not isinstance(binding,ComponentBinding):raise InputError('registered component binding required')
        bundle=build_component_priors(binding);expected=bundle['world_payload']
        if world_payload is not None and canonical(world_payload)!=canonical(expected):
            raise InputError('component world must retain its frozen public structural risk mapping')
        base=copy.deepcopy(expected);seed=derive_component_seed(global_world_seed,binding.component_id)
        controls=copy.deepcopy({} if cell_overrides is None else cell_overrides)
        if type(controls) is not dict or set(controls)-set(binding.global_patch_ids):raise InputError('unknown global B fixture positions')
        if any(type(v) is not dict or set(v)!={'b'} or type(v['b']) is not bool for v in controls.values()):
            raise InputError('component fixtures support only an explicit private Boolean B override')
        self.binding=binding;self._seed=seed
        self._rejection=Decimal(base['model']['false_rejection'])
        self._classes={b:tuple(Decimal(v) for v in base['model']['visual_table']['normal']['present' if b else 'absent']) for b in (False,True)}
        self._cache={};self._slot_bindings={};self._acquisition_slots={};self._audits=[]
        prior=base['prior'];draw=rng_for(seed,B_RNG_NAMESPACE,'world','branch').random()
        structural=draw<float(prior['mixture_weight']);intensity=None
        audit=dict(branch=dict(status='executed',uniform=draw,probability=float(prior['mixture_weight']),sampled=structural),
                   **{'lambda':dict(status='not_executed',reason='structural_branch')})
        if not structural:
            u=rng_for(seed,B_RNG_NAMESPACE,'world','lambda').random()
            intensity=-math.log1p(-u)/float(prior['gamma_rate'])
            audit['lambda']=dict(status='executed',uniform=u,value=intensity,distribution='Gamma(shape=1,rate=1)')
        areas={p['id']:_number(p['area_m2']) for p in base['scope']['patches']};total=math.fsum(areas.values())
        cells={};audit['cells']={}
        for local_pid,gid in sorted(binding.canonical_to_global.items()):
            share=areas[local_pid]/total
            probability=_number(prior['structural_probabilities'][local_pid]) if structural else -math.expm1(-intensity*share)
            u=rng_for(seed,B_RNG_NAMESPACE,'world','b',local_pid).random();sampled=u<probability
            effective=controls.get(gid,{}).get('b',sampled)
            cells[gid]=dict(component_id=binding.component_id,area_share=share,event_probability=probability,
                           mimic_probability=0.,b=effective,e=True,m=False)
            audit['cells'][gid]=dict(b=dict(status='executed',uniform=u,probability=probability,sampled=sampled,
                override=controls.get(gid,{}).get('b'),effective=effective),
                e=dict(status='declared_core_condition',probability=1.,effective=True),
                m=dict(status='declared_core_condition',probability=0.,effective=False))
        audit['source']=dict(status='globally_declared_normal_source',probability=0.,effective=False)
        self._private=dict(schema_version=VERSION,component_id=binding.component_id,scope_ref=binding.scope_ref,
            seed=seed,component_seed=seed,global_world_seed=global_world_seed,seed_namespace=SEED_NAMESPACE,
            rng_namespace=B_RNG_NAMESPACE,reliable_core_rng_namespace=RNG_NAMESPACE,
            contract_version=CONTRACT_VERSION,binding_id=binding.binding_id,
            world_payload_sha256=digest(base),branch='S' if structural else 'F',**{'lambda':intensity},
            source_degraded=False,cells=cells,world_draw_audit=audit,
            fixture_overrides=dict(cells=controls),observation_audits=self._audits,
            observation_model=copy.deepcopy(base['observation_model']),
            core_channel=dict(quality_threshold='.80',illumination='1',eligibility='E1',mimic='M0',
                              source='globally_declared_normal',report_model=copy.deepcopy(base['model'])),
            cross_component_model='independent component S/F and Gamma latent draws for this functional prototype',
            observation_source_condition='same globally declared normal source; no unknown source state reset at component switches',
            bridge_event_probability_reported=False,engineering_calibration=False)

    def observe(self,acquisition_id,patch_id,quality,*,slot_index=None,uniform_overrides=None):
        if patch_id not in self.binding.global_to_canonical:raise InputError('report requested for another component')
        return super().observe(acquisition_id,patch_id,quality,slot_index=slot_index,uniform_overrides=uniform_overrides)
