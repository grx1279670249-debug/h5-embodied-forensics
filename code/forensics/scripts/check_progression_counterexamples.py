"""Independent checks of the WP1 direction and cross-zone sign criteria.

Use the continuous world (no inference node table) for the T5 pair. For T3
integrate the world geometry and continuous drift directly. Integrate the
Gamma alternative analytically by its Laplace transform, E[exp(-aL)]=1/(1+a).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import log_ndtr
from scipy.stats import beta

from forensics.inference.h5_progression_physics import load_config, p2_geometry
from forensics.sim.h5_progression_world import DIRECTIONS, WorldSampler, _far_probability


def monotonicity(sampler, observed, neighbor):
    col = sampler.columns[0]
    ids = [z.patch_id for z in col.zones]
    i,j = ids.index(observed),ids.index(neighbor)
    areas = np.array([z.area for z in col.zones])
    areas /= areas.sum()
    p = sampler.params
    sd = math.hypot(p['beta_cap'],p['beta_demand'])
    def integrand(t):
        z = sampler.mu + t*sd
        components = {}
        for axis, end in col.hinges:
            level = z + p['log_offset'][axis]
            if axis=='L' and p['theta_cap'] is not None:
                level=min(level,math.log(p['theta_cap']/p['theta_bb']['L']))
            base = p['lp'][axis]
            k = p['kappa']
            extent = min(p['spall_max_length'],base*np.clip(1+(k*math.exp(level)-1)/(k-1),1,2))
            hb=-log_ndtr(-level/p['beta_bb'][axis])*col.weights(axis,end,np.array([base]))[0]
            hs=-log_ndtr(-(level+math.log(k))/p['beta_sp'])*col.weights(axis,end,np.array([extent]))[0]
            components[axis,end]=np.stack((hb,hs))
        mixed = np.zeros(4)
        for d in DIRECTIONS:
            hz = sum(h for (axis,_),h in components.items() if axis==d or d=='B')
            pb,ps=-np.expm1(-hz)
            ly=.05+.80*(pb[i]+(1-pb[i])*ps[i])
            mixed+=sampler.cfg['direction_prior'][d]*np.array([pb[j],ly,pb[j]*ly,areas@ps])
        return math.exp(-.5*t*t)/math.sqrt(2*math.pi)*mixed
    vals, err=quad_vec(integrand,-12,12,epsabs=2e-12,epsrel=2e-12)
    b_s,y_s,by_s,sp_avg=map(float,vals)
    ai,aj=areas[i],areas[j]
    b_f=aj/(1+aj)
    y_f=.85-.8*(1-sp_avg)/(1+ai)
    by_f=.85*b_f-.8*(1-sp_avg)*aj/((1+ai)*(1+ai+aj))
    w=sampler.cfg['mixture_weight']
    cond=w*y_s+(1-w)*y_f
    prior=w*b_s+(1-w)*b_f
    posterior=(w*by_s+(1-w)*by_f)/cond
    return dict(observed=observed,neighbor=neighbor,report='seen',quality=.8,
                trust_prior=w,trust_after=w*y_s/cond,
                structural_prior=b_s,structural_after=by_s/y_s,
                fallback_prior=b_f,fallback_after=by_f/y_f,
                adaptive_prior=prior,adaptive_after=posterior,change=posterior-prior,
                integration_error_norm=float(err))


def direction(sampler, seed, pair, n):
    ids = [z.patch_id for z in sampler.columns[0].zones]
    target = [ids.index(pid) for pid in pair]
    world,sensor=(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    all_counts = np.zeros(3,dtype=int)
    kept_counts = np.zeros(3,dtype=int)
    for start in range(0,n,2048):
        draws=sampler.sample_batch(world,min(n-start,2048))
        s=draws['columns'][0]['s'][:,target]
        keep=(sensor.random(s.shape)<_far_probability(.8,s)).all(axis=1)
        for i,d in enumerate(DIRECTIONS):
            which=draws['direction']==d
            all_counts[i]+=which.sum()
            kept_counts[i]+=(keep & which).sum()
    kept=int(kept_counts.sum())
    # Bonferroni 99% simultaneous intervals for 3 directions × 2 bearings.
    tail=.01/(2*6)
    values={}
    for i,d in enumerate(DIRECTIONS):
        k=int(kept_counts[i])
        values[d]=dict(generated=int(all_counts[i]),accepted=k,prior=float(all_counts[i]/n),
                       two_seen_likelihood=float(k/all_counts[i]),posterior=k/kept,
                       ci99_family=[0. if k==0 else float(beta.ppf(tail,k,kept-k+1)),
                                    1. if k==kept else float(beta.isf(tail,k+1,kept-k))])
    return dict(worlds=n,seed=seed,accepted=kept,patches=pair,quality=.8,
                world_config_sha256=sampler.config_hash,by_direction=values)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    zones=p2_geometry()
    # The centers nearest +x and -x, at the base, with lexical tie breaking.
    base=[z for z in zones if z.v0==0]
    pair=[min(base,key=lambda z:(round(abs(math.remainder((z.angle0+z.angle1)/2-angle,2*math.pi)),12),
                                 z.patch_id)).patch_id for angle in (0,math.pi)]
    result={'schema':'h5.progression.sign_counterexamples.v1','t5_two_seen':{}}
    for idx,mu in enumerate((.2,.25)):
        sampler=WorldSampler(zones,dict(load_config('world'),bearing_mu_d=mu))
        result['t5_two_seen'][str(mu)]=direction(sampler,612052026+idx,pair,1_000_000)
        if mu==.2:
            result['t3_same_azimuth']=monotonicity(sampler,'P2_C1:shell:r00:s0_1','P2_C1:shell:r00:s2_1')
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
