"""Private damage and public priors generated from a shared latent risk.

The latent risk precedes both draws. Ordinary priors are never constructed from
this episode's sampled count/label. All probabilities are synthetic assumptions.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import asdict, dataclass
from forensics.sim.bridge_geometry import Surface, finite


def rng_for(seed: int, *keys) -> random.Random:
    digest=hashlib.sha256(repr((seed,*keys)).encode()).digest()
    return random.Random(int.from_bytes(digest[:16],'big'))


@dataclass(frozen=True)
class PrivateDefect:
    truth_id: str
    surface_id: str
    category: str
    u_m: float
    v_m: float
    support_uv_m: tuple[tuple[float,float],...]
    attributes: dict[str,float]
    labels: tuple[str,...]
    origin: str = 'scenario_new'
    task_kind: str = 'instances'

    def validate(self, surface: Surface) -> None:
        if not self.truth_id or self.surface_id != surface.surface_id or self.category not in surface.categories:
            raise ValueError('damage category/object is incompatible')
        if self.origin not in {'pre_existing','scenario_new','nominal_healthy'}:
            raise ValueError('invalid private origin')
        if self.task_kind != surface.task_kind or not self.support_uv_m:
            raise ValueError('damage support/task mismatch')
        finite((self.u_m,self.v_m,*self.attributes.values()))
        if not 0<=self.u_m<=surface.width or not 0<=self.v_m<=surface.height:
            raise ValueError('damage centroid outside surface')
        for u,v in self.support_uv_m:
            finite((u,v))
            if not 0<=u<=surface.width or not 0<=v<=surface.height:
                raise ValueError('damage support outside surface')
        if any(v < 0 for k,v in self.attributes.items() if k not in {'offset_m','rotation_rad'}):
            raise ValueError('negative physical damage dimension')
        if self.category in {'crack','pavement_crack'} and self.attributes.get('width_m',0)<=0:
            raise ValueError('crack width must be positive')
        if self.category=='spall' and self.attributes.get('area_m2',0)<=0:
            raise ValueError('spall area must be positive')


def validate_defects(defects, surfaces) -> None:
    lookup={s.surface_id:s for s in surfaces}; ids=set()
    for d in defects:
        if d.truth_id in ids or d.surface_id not in lookup:
            raise ValueError('duplicate truth id or unknown surface')
        ids.add(d.truth_id); d.validate(lookup[d.surface_id])


def count_distribution(p_anomaly: float, positive_mean: float=2., max_count=6) -> tuple[float,...]:
    """Hurdle distribution: zero versus positive, truncated Poisson positive part."""
    if not 0<p_anomaly<1 or positive_mean<=0 or not math.isfinite(positive_mean) or max_count<1:
        raise ValueError('nondegenerate probability and finite positive count model required')
    weights=[positive_mean**n/math.factorial(n) for n in range(1,max_count+1)]
    total=sum(weights)
    return (1-p_anomaly, *(p_anomaly*w/total for w in weights))


def draw_count(rng, probabilities) -> int:
    return rng.choices(range(len(probabilities)),weights=probabilities,k=1)[0]


def latent_risks(seed: int, components: list[str]) -> dict[str,float]:
    quake=rng_for(seed,'latent_global').betavariate(2.,2.)
    return {cid:min(.95,max(.05,.55*quake+.45*rng_for(seed,'latent',cid).random())) for cid in components}


def make_prior(seed: int, risks: dict[str,float], mode='informative', truth_counts=None,
               known_asset_components=frozenset()) -> dict:
    modes={'disabled','uniform','informative','miscalibrated','oracle_upper_bound'}
    if mode not in modes:
        raise ValueError('unknown prior condition')
    entries=[]
    if mode=='disabled':
        return dict(schema_version='bridge_prior.v1',entries=[])
    for index,(cid,risk) in enumerate(sorted(risks.items())):
        noise=rng_for(seed,'prior',cid).gauss(0,.12)
        p=.5 if mode=='uniform' else min(.98,max(.02,(risk if mode=='informative' else 1-risk)+noise))
        known=cid in known_asset_components
        dist=(1-p,p) if known else count_distribution(p,positive_mean=1.2+2*p)
        if mode=='oracle_upper_bound':
            if truth_counts is None:
                raise ValueError('oracle profile requires private counts, evaluation use only')
            count=truth_counts.get(cid,0); p=float(count>0)
            dist=tuple(float(n==count) for n in range(2 if known else max(6,count)+1))
        entries.append(dict(component_id=cid,p_anomaly=p,count_probabilities=list(dist),
            count_scope='anomalous_known_asset_indicator' if known else 'unknown_surface_instances',
            count_given_positive=None if p==0 else [v/p for v in dist[1:]],
            spatial_distribution='uniform_over_declared_surface_area',
            miss_consequence_weight=3. if '_B_' in cid or '_C' in cid else 1.,
            source_kind='declared_synthetic_prior',source_record_id=f'prior_record_{index:03d}'))
    return dict(schema_version='bridge_prior.v1',entries=entries)


def validate_prior(prior: dict, components: set[str], *, privileged=False) -> None:
    if prior['schema_version']!='bridge_prior.v1':
        raise ValueError('invalid prior version')
    seen=set()
    for p in prior['entries']:
        cid=p['component_id']
        if cid not in components or cid in seen:
            raise ValueError('prior ownership missing/duplicate')
        seen.add(cid); prob=p['p_anomaly']; dist=p['count_probabilities']
        finite((prob,*dist,p['miss_consequence_weight']))
        if not (0<=prob<=1 if privileged else 0<prob<1):
            raise ValueError('ordinary prior must retain positive support')
        if len(dist)<2 or any(x<0 for x in dist) or not math.isclose(sum(dist),1.,abs_tol=1e-8):
            raise ValueError('invalid count distribution')
        if not math.isclose(1-dist[0],prob,abs_tol=1e-8):
            raise ValueError('count and anomaly probability inconsistent')
        if p['miss_consequence_weight']<0 or not p['source_record_id']:
            raise ValueError('invalid consequence/source')


def generate_damage(seed: int, surfaces: tuple[Surface,...], regions: list[dict], risks: dict,
                    min_gap_m=.04, max_count=6) -> tuple[PrivateDefect,...]:
    if min_gap_m<0 or not math.isfinite(min_gap_m):
        raise ValueError('invalid physical spacing')
    lookup={s.surface_id:s for s in surfaces}; groups={}
    for r in regions:
        groups.setdefault(r['component_id'],[]).append(r)
    output=[]
    for cid,rs in sorted(groups.items()):
        rng=rng_for(seed,'damage',cid); surface=lookup[rs[0]['surface_id']]
        if surface.task_kind=='known_asset':
            offset=rng.gauss(.04 if rng.random()<risks[cid] else 0.,.007)
            u,v=surface.width/2,surface.height/2
            output.append(PrivateDefect(cid+':private',surface.surface_id,'bearing_anomaly',u,v,((u,v),),
                {'offset_m':offset,'gap_m':max(.001,.015+rng.gauss(0,.003))},('bearing_anomaly',),
                'scenario_new' if abs(offset)>.02 else 'nominal_healthy','known_asset'))
            continue
        count=draw_count(rng,count_distribution(risks[cid],1.2+2*risks[cid],max_count))
        local=[]
        for attempt in range(max(100,count*500)):
            if len(local)==count:
                break
            r=rng.choices(rs,weights=[x['area_m2'] for x in rs],k=1)[0]
            s=lookup[r['surface_id']]; u0,u1,v0,v1=r['bounds_uv_m']
            u=rng.uniform(u0+.05*(u1-u0),u1-.05*(u1-u0));v=rng.uniform(v0+.05*(v1-v0),v1-.05*(v1-v0))
            if any(d.surface_id==s.surface_id and s.distance_uv((u,v),(d.u_m,d.v_m))<min_gap_m for d in local):
                continue
            category=rng.choice(s.categories)
            half=min(.12,(u1-u0)*.04,(v1-v0)*.04)
            support=tuple(((u+du)%s.width if s.kind=='cylinder' else min(s.width,max(0,u+du)),min(s.height,max(0,v+dv)))
                          for du,dv in ((-half,0.),(0.,0.),(half,0.),(0.,-half),(0.,half)))
            if category in {'crack','pavement_crack'}:
                attrs={'width_m':rng.uniform(.0006,.004),'length_m':2*half,'orientation_rad':rng.uniform(0,math.pi)}
            elif category=='spall':
                attrs={'area_m2':4*half*half,'depth_m':rng.uniform(.002,.03),'exposed_rebar':float(rng.random()<.4)}
            else:
                attrs={'area_m2':4*half*half,'surface_intensity':rng.uniform(.1,.9)}
            labels=(category,'exposed_rebar') if attrs.get('exposed_rebar') else (category,)
            local.append(PrivateDefect(f'{cid}:private{len(local)}',s.surface_id,category,u,v,support,attrs,labels,
                                      'pre_existing' if rng.random()<.25 else 'scenario_new'))
        if len(local)!=count:
            raise ValueError('infeasible damage count and physical spacing')
        output.extend(local)
    validate_defects(output,surfaces)
    return tuple(output)
