"""Finite, local evidence model for an exposed detail and an internal anomaly.

The model is for paired development experiments. It does not certify a column.
Geometry recipes enumerate what different hypothetical lips would hide; the
actual lip and the actual buckling state are never inputs to a policy.
"""
from dataclasses import dataclass
from copy import copy
from functools import lru_cache
from itertools import product
import math

import numpy as np

STATES=np.array(list(product(range(2),range(2),range(3),range(3),range(2),range(2))))
B,EXPOSED,LIP,MIMIC,INTERNAL,CONTACT=STATES.T
B_MASK=B.astype(bool)
D_MASK=INTERNAL.astype(bool)
REFER=B_MASK | D_MASK

@dataclass(frozen=True)
class Channel:
    exposure: float
    lip_probability: float
    mimic: float
    mimic_global_fraction: float
    internal_if_buckled: float
    internal_if_not_buckled: float
    contact_failure: float
    visual_sensitivity: float
    visual_fp: float
    visual_reject: float
    us_sensitivity: float
    us_fp: float
    us_quality: float

    @classmethod
    def from_protocol(cls, protocol):
        return cls(**{k:protocol[k] for k in cls.__dataclass_fields__})

    def __post_init__(self):
        if any(not 0<=v<=1 for v in vars(self).values()):
            raise ValueError("invalid observation channel")

    def exposure_probabilities(self):
        return self.exposure

    @lru_cache(maxsize=1024)
    def initial(self, prob):
        if not 0<prob<1:
            raise ValueError("finite local prior required")
        def binary(flag,p):
            return np.where(flag,p,1-p)
        lips=(1-self.lip_probability,self.lip_probability/2,self.lip_probability/2)
        artifacts=(1-self.mimic,self.mimic*(1-self.mimic_global_fraction),self.mimic*self.mimic_global_fraction)
        d=np.where(B_MASK,self.internal_if_buckled,self.internal_if_not_buckled)
        masses=(binary(B,prob)*binary(EXPOSED,self.exposure_probabilities())*np.take(lips,LIP)*np.take(artifacts,MIMIC)*
                binary(INTERNAL,d)*binary(CONTACT,1-self.contact_failure))
        masses/=masses.sum()
        masses.setflags(write=False)
        return masses

    @lru_cache(maxsize=1024)
    def law(self, recipe):
        mode,q,masks=recipe
        if mode=="us":
            abnormal=np.where(D_MASK,self.us_sensitivity*self.us_quality,self.us_fp)
            keys=("us:unknown","us:abnormal","us:clear")
            matrix=np.array([1-CONTACT,CONTACT*abnormal,CONTACT*(1-abnormal)])
        elif mode=="visual":
            visible=np.where(EXPOSED,np.take(masks,LIP),0)
            keys=["v:0:unknown"]; parts=[np.where(visible==0,1.,self.visual_reject)]
            for mask in sorted(set(masks)-{0}):
                usable=(visible==mask)*(1-self.visual_reject)
                apparent=B_MASK | (MIMIC==2) | ((MIMIC==1) & (mask&2==0))
                chance=np.where(apparent,self.visual_sensitivity*q,self.visual_fp)
                keys.extend(f"v:{mask}:{r}" for r in ("cue","suspected","clear"))
                parts.extend((usable*chance,usable*(1-chance)*.1,usable*(1-chance)*.9))
            matrix=np.array(parts)
        else:
            raise ValueError("unknown measurement mode")
        if np.min(matrix)<-1e-13 or not np.allclose(matrix.sum(axis=0),1,rtol=0,atol=1e-12):
            raise ArithmeticError("unclosed measurement law")
        matrix.setflags(write=False)
        return tuple(keys),matrix

US_RECIPE=("us",1.,(0,0,0))

def ray_recipe(camera, target, normal, tangent, q, protocol):
    """Intersect each camera-to-witness ray with a finite local foreground lip plane."""
    ray=tuple(a-b for a,b in zip(camera,target))
    depth=sum(a*b for a,b in zip(ray,normal))
    lateral=sum(a*b for a,b in zip(ray,tangent))
    if depth<=protocol["lip_depth_m"] or q+1e-12<protocol["visual_q"]:
        return ("visual",round(q,8),(0,0,0))
    alpha=protocol["lip_depth_m"]/depth
    crossing=[(1-alpha)*x+alpha*lateral for x in protocol["witness_offsets_m"]]
    masks=[7]
    for sign in (-1,1):
        masks.append(sum(1<<i for i,x in enumerate(crossing) if sign*x>protocol["lip_edge_m"]))
    return ("visual",round(q,8),tuple(masks))

def generate_reading(private,recipe,channel,rng):
    """Separate sampler; conditional on fixed physical states, using fresh readout noise."""
    b,exposed,lip,mimic,internal,contact=private
    mode,q,masks=recipe
    if mode=="us":
        if not contact:
            return "us:unknown",False
        hit=rng.random()<(channel.us_sensitivity*channel.us_quality if internal else channel.us_fp)
        return ("us:abnormal" if hit else "us:clear"),False
    mask=masks[lip] if exposed else 0
    if not mask or rng.random()<channel.visual_reject:
        return "v:0:unknown",False
    artifact=mimic==2 or (mimic==1 and not mask&2)
    p=channel.visual_sensitivity*q if b or artifact else channel.visual_fp
    cue=rng.random()<p
    outcome="cue" if cue else ("suspected" if rng.random()<.1 else "clear")
    return f"v:{mask}:{outcome}",bool(cue and b and mask&2 and not artifact)

class Evidence:
    def __init__(self,prior,channel):
        self.prior=prior
        self.channel=channel
        self.posterior={}
        self.independent={}
        self.sources={}
        self.cues={}
        self.clear=set()
        self.qualified=set()
        self.unknown=set()
        self.internal_flags=set()
        self.direct_candidates=set()
        self.direct_sources={}

    def fork(self):
        """Stage one action. Posterior arrays and previous signatures are replaced, never edited in place."""
        staged = copy(self)
        for name, value in vars(self).items():
            if name != "prior" and isinstance(value, (dict, set)):
                setattr(staged, name, value.copy())
        staged.direct_sources = {pid: list(roots) for pid, roots in self.direct_sources.items()}
        return staged

    def weights(self,pid):
        current=self.posterior.get(pid)
        return current if current is not None else self.channel_for(pid).initial(self.prior[pid])

    def channel_for(self, pid):
        return self.channel

    def probability(self,pid):
        return float(self.weights(pid)[B_MASK].sum())

    def update(self,pid,root,recipe,reading):
        key=(pid,root)
        signature=(recipe,reading)
        if key in self.sources:
            if self.sources[key]!=signature:
                raise ValueError("conflicting delivery for the same physical source")
            return False
        channel=self.channel_for(pid)
        labels,law=channel.law(recipe)
        likelihood=law[labels.index(reading)]
        raw=self.weights(pid)*likelihood
        total=raw.sum()
        if not math.isfinite(total) or total<=0:
            raise ValueError("report outside observation model")
        self.posterior[pid]=raw/total
        self.sources[key]=signature
        # Comparator: retain the same single-report marginals, redraw nuisances for each report.
        p=self.prior[pid]
        initial=channel.initial(p)*likelihood
        l1=float(initial[B_MASK].sum()/p); l0=float(initial[~B_MASK].sum()/(1-p))
        prev=self.independent.get(pid,p)
        self.independent[pid]=prev*l1/(prev*l1+(1-prev)*l0)
        self._record_reading(pid,root,recipe,reading)
        return True

    def _record_reading(self,pid,root,recipe,reading):
        if recipe[0]=="visual":
            if reading.endswith("unknown"):
                self.unknown.add(pid)
            else:
                self.qualified.add(pid)
                if reading.endswith(":cue"):
                    self.cues[pid]=self.cues.get(pid,0)+1
                    if int(reading.split(":")[1])&2:
                        self.direct_candidates.add(pid)
                        self.direct_sources.setdefault(pid,[]).append(root)
                if reading.endswith(":clear"):
                    self.clear.add(pid)
        elif reading=="us:abnormal":
            self.internal_flags.add(pid)

    def gain(self,pid,recipe,miss_cost,tiebreak):
        """Expected reduction of synthetic referral loss with Brier reduction as a small tie-break."""
        w=self.weights(pid)
        _,mat=self.channel_for(pid).law(recipe)
        event=mat@(w*REFER); clean=mat@(w*(~REFER)); pr=event+clean
        e0=float(w[REFER].sum())
        decision=min(miss_cost*e0,1-e0)-np.minimum(miss_cost*event,clean).sum()
        var_gain=0.
        for target in (B_MASK,D_MASK):
            p=float(w[target].sum());joint=mat@(w*target)
            var_gain+=float(np.sum(np.divide(joint*joint,pr,out=np.zeros_like(pr),where=pr>0)))-p*p
        return max(0.,float(decision+tiebreak*var_gain))
