"""Independent continuous P2 calculation for a single reported T3 witness.

Only public design data and the two zone IDs enter this calculation. Integrate
four prior moments by adaptive Gauss–Kronrod, then apply Bayes' rule once.
Use an analytic Gamma Laplace transform for the fallback branch.
"""
import math

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.special import log_ndtr


def counterexample(zones, mu_z, observed, other, report):
    ids = [z.patch_id for z in zones]
    i, j = ids.index(observed), ids.index(other)
    vlo, vhi = np.array([(z.v0,z.v1) for z in zones]).T
    area = np.array([z.area for z in zones]); area /= area.sum()
    sigma = math.sqrt(.4)
    beta = dict(T=math.sqrt(.3**2-.2**2), L=.15)
    beta_sp = math.sqrt(.35**2-.2**2)
    lp = dict(T=.5, L=.92)
    kappa = .0325/.016 * (1 + 150*.00567*452/41.6*.025/1.2)
    theta_l = .016*(1 - .15*18.4/41.6)*(1 + 8.75/12)*kappa
    limit = math.log(.013*(1+(470-430)/(520-430)*3)/theta_l)
    angular = {}
    for axis,trig in [('T',math.sin),('L',math.cos)]:
        angular[axis] = np.array([quad(lambda a: trig(a)**2,z.angle0,z.angle1)[0] /
                                  ((z.angle1-z.angle0)*(z.v1-z.v0)) for z in zones])
    def fractions(axis, origin, sign, length):
        a,b = sorted((origin,origin+sign*length))
        scores = angular[axis] * np.maximum(0., np.minimum(vhi,b) - np.maximum(vlo,a))
        return scores / scores.sum()
    hinges = [('T',0.,1), ('T',7.,-1), ('L',0.,1)]
    base = [fractions(d,o,s,lp[d]) for d,o,s in hinges]
    cuts = {limit, -math.log(kappa), 0., mu_z}
    for d,origin,sign in hinges:
        for v in (*vlo,*vhi,origin+sign*1.45):
            ratio = (v-origin)*sign/lp[d]
            if 1 < ratio < 2:
                cuts.add(math.log((1 + (ratio-1)*(kappa-1))/kappa))
    def moments(z):
        b_log, sp_log = [], []
        for k, (axis,origin,sign) in enumerate(hinges):
            amplitude = z if axis=='T' else min(z,limit)
            b_log.append(base[k] * log_ndtr(-amplitude/beta[axis]))
            length = lp[axis]*max(1.,min(2.,1+(kappa*math.exp(amplitude)-1)/(kappa-1)))
            share = fractions(axis,origin,sign,min(length,1.45))
            sp_log.append(share * log_ndtr(-(amplitude+math.log(kappa))/beta_sp))
        val = np.zeros(4)
        for active in [(0,1),(0,1,2),(2,)]:
            b = -np.expm1(sum(b_log[h] for h in active))
            sp = -np.expm1(sum(sp_log[h] for h in active))
            si = b[i] + (1-b[i])*sp[i]
            val += [b[j],si,b[j]*si if i!=j else b[j],sp @ area]
        return val*math.exp(-.5*((z-mu_z)/sigma)**2)/(3*sigma*math.sqrt(2*math.pi))
    (bj,si,bs,pbar),err = quad_vec(moments,-9.,9.,epsabs=5e-13,epsrel=5e-13,points=sorted(cuts))
    fallback_b = area[j]/(1+area[j])
    fallback_s = 1 - (1-pbar)/(1+area[i])
    fallback_bs = (fallback_b - (1-pbar)*(1/(1+area[i])-1/(1+area[i]+area[j]))
                   if i!=j else fallback_b)
    f0,f1 = (.05,.85) if report=='seen' else (.95,.15)
    def update(b,s,bs):
        py = f0 + (f1-f0)*s
        return dict(prior=float(b),likelihood=float(py),posterior=float((f0*b+(f1-f0)*bs)/py))
    structural = update(bj,si,bs)
    fallback = update(fallback_b,fallback_s,fallback_bs)
    trust = structural['likelihood']/(structural['likelihood']+fallback['likelihood'])
    return dict(prior=float((bj+fallback_b)/2), posterior=trust*structural['posterior']+(1-trust)*fallback['posterior'],
                trust=trust, structural=structural, fallback=fallback, max_norm_quadrature_error=float(err),
                mu_z_input=mu_z, observed=observed, other=other, report=report)
