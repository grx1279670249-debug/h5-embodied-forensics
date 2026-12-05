"""WP1 independent quadrature and geometry checks. Run with PYTHONPATH=code.

The reference uses nominal P2 values from the written specification, continuous
normal integration and direct three-state site likelihoods. It neither reads a
node table nor imports production modelling functions. Production calls appear
only in check(), after the independent result has already been computed.
"""
import json
import math

import mpmath as mp
import numpy as np


def reference():
    with mp.workdps(42):
        m = mp.mpf
        pi = mp.pi
        # Six rectangles spanning the column, with two unequal angular sectors.
        # Crossing bottom/top 0.75 m intentionally exercises the moving spall footprint.
        heights = [(m(0),m('.75')), (m('.75'),m('6.25')), (m('6.25'),m(7))]
        sectors = [(-pi/3,pi/3), (pi/3,5*pi/3)]
        zones = [(a,b,s,t) for a,b in heights for s,t in sectors]
        areas = [(b-a)*(t-s)*m('.60') for a,b,s,t in zones]
        shares = [a/sum(areas) for a in areas]
        # Evidence confined to two specific sites; each field is P(y|intact), P(y|spall).
        evidence = [(m('.05'),m('.85')), (1,1), (1,1),(1,1), (1,1), (m('.95'),m('.15'))]
        kappa = m('3.25')/m('1.6') * (1 + 150*m('.00567')*452/m('41.6')*m('.025')/m('1.2'))
        axial = m('.15')*m('18.4')/m('41.6')
        theta_l = m('.016')*(1-axial)*(1 + m('8.75')/12)*kappa
        z_limit = mp.log(m('.013')*(1 + m(40)/90*3)/theta_l)
        beta = {'T': mp.sqrt(m('.30')**2-m('.2')**2), 'L':m('.15')}
        beta_sp = mp.sqrt(m('.35')**2-m('.2')**2)
        sigma = mp.sqrt(m('.40'))
        lp = {'T':m('.50'), 'L':m('.92')}
        hinges = {'T': [('T',0,1),('T',7,-1)], 'L': [('L',0,1)]}
        hinges['B'] = hinges['T'] + hinges['L']
        def survival(x):
            return mp.erfc(x/mp.sqrt(2))/2
        def density_mu(z,mu):
            return mp.exp(-((z-mu)/sigma)**2/2) / (mp.sqrt(2*pi)*sigma)

        # Fixed integration intervals, independent of production normal tail selection.
        cuts = {m(x) for x in ('-8','-5','-3','-2','-1.5','-.75','0','.5','1.5','3','5','8')}
        cuts.update([z_limit, -mp.log(kappa)])
        for l in lp.values():
            for length in [m('.75'),m('1.45')]:
                if l < length < 2*l:
                    cuts.add(mp.log(((length/l-1)*(kappa-1)+1) / kappa))
        cuts = sorted(cuts)
        gx, gw = mp.gauss_quadrature(36, 'legendre')
        abscissae = [(z,w) for a,b in zip(cuts,cuts[1:]) for z,w in
                     [((b+a)/2+(b-a)/2*x,(b-a)/2*y) for x,y in zip(gx,gw)]]
        def effective(z, axis):
            return min(z,z_limit) if axis=='L' else z
        # Root uses only closed-form whole-column survival, independent of the zone allocation.
        uncond = []
        for z,w in abscissae:
            t = survival(z/beta['T'])**2
            l = survival(effective(z,'L')/beta['L'])
            uncond.append((z, w*(1-(t+l+t*l)/3)))
        mu = mp.findroot(lambda x: sum(w*density_mu(z,x) for z,w in uncond)-m('.5'), (0,m('.55')))

        # Direct integration of each sector footprint. Area denominator is the local zone height.
        axis_factors = {}
        for axis in ('T','L'):
            values = []
            for a,b,s,t in zones:
                f = mp.sin if axis=='T' else mp.cos
                values.append(mp.quad(lambda angle: f(angle)**2,[s,t]) / ((b-a)*(t-s)))
            axis_factors[axis] = values
        def weights_for(d, origin, sign, length):
            a0,b0 = sorted([origin,origin+sign*length])
            score = [max(0,min(b,b0)-max(a,a0))*x for (a,b,s,t),x in zip(zones,axis_factors[d])]
            return [v/sum(score) for v in score]
        def site_masses(pb, ps):
            local = []
            for b,s,(l0,l1) in zip(pb,ps,evidence):
                local.append(((1-b)*(1-s)*l0,(1-b)*s*l1,b*l1))
            normalizers = [sum(row) for row in local]
            likelihood = mp.fprod(normalizers)
            no_b = mp.fprod((x+y) for x,y,b in local)
            return [likelihood, likelihood-no_b,
                    *(likelihood*b/q for (x,y,b),q in zip(local,normalizers)),
                    *(likelihood*(y+b)/q for (x,y,b),q in zip(local,normalizers))]
        n = len(zones)
        st, pbar = [m(0)]*(2+2*n), m(0)
        for z,w in abscissae:
            for group in hinges.values():
                nob, nos = [m(1)]*n, [m(1)]*n
                for d, origin, sign in group:
                    r = effective(z,d)
                    v_b = survival(r/beta[d])
                    v_s = survival((r+mp.log(kappa))/beta_sp)
                    length = max(lp[d],min(2*lp[d], lp[d]*(1+(kappa*mp.exp(r)-1)/(kappa-1))))
                    aw_b = weights_for(d,origin,sign,lp[d])
                    aw_s = weights_for(d,origin,sign,min(m('1.45'),length))
                    for i in range(n):
                        nob[i] *= v_b**aw_b[i]
                        nos[i] *= v_s**aw_s[i]
                b = [1-x for x in nob]
                s = [1-x for x in nos]
                density = w*density_mu(z,mu)/3
                pbar += density*sum(x*y for x,y in zip(shares,s))
                st = [x+density*y for x,y in zip(st,site_masses(b,s))]
        # Exact integration over exponential intensity by expanding multilinear site factors in
        # exp(-a_i * lambda). Each term integrates to 1/(1+sum_{i in subset} a_i).
        def integrate_polynomial(factors):
            terms = [(m(1), m(0))]
            for share, (c0,c1) in zip(shares,factors):
                terms = [(coef*c,exp+j*share) for coef,exp in terms
                         for j,c in enumerate((c0,c1)) if c]
            return sum(coef/(1+exp) for coef,exp in terms)
        # Site evidence A_i + B_i exp(-a_i lambda), with same latent S at each site.
        densities, failures, successes, spalled = [], [], [], []
        for l0,l1 in evidence:
            e_absent = (1-pbar)*l0 + pbar*l1
            densities.append((l1,e_absent-l1))
            failures.append((0,e_absent))
            successes.append((l1,-l1))
            spalled.append((l1,-(1-pbar)*l1))
        def marginal(local, i):
            x = list(densities)
            x[i] = local[i]
            return integrate_polynomial(x)
        f = [integrate_polynomial(densities)]
        f += [f[0]-integrate_polynomial(failures)]
        f += [marginal(successes,i) for i in range(n)]
        f += [marginal(spalled,i) for i in range(n)]
        total = st[0]+f[0]
        out = [(a+b)/total for a,b in zip(st[1:],f[1:])]
        return dict(mu_z=float(mu), trust=float(st[0]/total), any=float(out[0]),
                    patch=list(map(float,out[1:n+1])), spall=list(map(float,out[n+1:])),
                    decimal_digits=42, quadrature_order_per_interval=36)


def check():
    expected = reference()
    from forensics.inference.h5_progression_physics import (
        Zone, build_node_table, derive_parameters, hinge_weights, load_config, p2_geometry)
    from forensics.inference.h5_progression_prior import ProgressionPriorTrust

    heights = [(0,.75),(.75,6.25),(6.25,7.)]
    sectors = [(-math.pi/3,math.pi/3),(math.pi/3,5*math.pi/3)]
    zones = tuple(Zone(f'z{i}{j}','single',a,b,s,t,(b-a)*(t-s)*.6)
                  for i,(a,b) in enumerate(heights) for j,(s,t) in enumerate(sectors))
    cfg = load_config('agent')
    table = build_node_table(zones, cfg)
    belief = ProgressionPriorTrust(table)
    belief.apply_far('bottom','z00',.9,'seen')
    belief.apply_far('top','z21',.9,'not_seen')
    result = belief.snapshot()['adaptive']
    result = {**result, 'mu_z':table.mu_z}
    relative = {}
    for key in ('mu_z','any','trust','patch','spall'):
        ref = np.asarray(expected[key])
        relative[key] = float(np.max(np.abs(np.asarray(result[key])-ref) / abs(ref)))
    if max(relative.values()) > 1e-8:
        raise AssertionError(dict(reference=expected, max_relative=relative))

    # Verify numeric hazard allocation for every P2 node and every represented rectangle.
    single = p2_geometry()
    actual = build_node_table(single,cfg)
    params = derive_parameters(cfg)
    t2 = 0.
    for d,origin,sign in [('T',0,1),('T',7,-1),('L',0,1)]:
        axis_z = actual.z[:,0]
        if d=='L':
            axis_z = np.minimum(axis_z,math.log(params['theta_cap']/params['theta_bb']['L']))
        lp,k = params['lp'][d],params['kappa']
        lengths = np.minimum(1.45, lp*np.clip(1+(k*np.exp(axis_z)-1)/(k-1),1,2))
        for length in (np.array([lp]), lengths):
            weights = hinge_weights(single,d,origin,sign,length)
            t2 = max(t2,float(np.max(np.abs(weights.sum(axis=1)-1))))
            edge = origin+sign*length[:,None]
            for i,zone in enumerate(single):
                outside = (np.maximum(edge[:,0],origin)<=zone.v0)|(np.minimum(edge[:,0],origin)>=zone.v1)
                if np.any(weights[outside,i] != 0):
                    raise AssertionError('hazard mass outside hinge')
    if t2 > 1e-13:
        raise AssertionError('nonconservative hinge weights')
    # A tie-band zone must have identically zero structural hazard for nominal P2.
    tie = np.array([zone.v0 >= 2.9-1e-10 and zone.v1 <= 4.1+1e-10 for zone in single])
    if not tie.any() or np.any(actual.p_B[:,tie]) or np.any(actual.p_Sprime[:,tie]):
        raise AssertionError('nominal structural hazard at tie')

    pair = build_node_table(p2_geometry(('P2_C1','P2_C2')),cfg)
    w = np.exp(pair.log_weights)
    centered = pair.z-(w@pair.z)
    cov = (centered*w[:,None]).T@centered
    rho = cov[0,1]/math.sqrt(cov[0,0]*cov[1,1])
    if abs(rho-.90)>1e-12:
        raise AssertionError('shared demand / independent capacity covariance error')
    paired = ProgressionPriorTrust(pair)
    base = paired.snapshot(include_branches=True)['branches']
    prior_any = base['structural']['column_any']
    if max(abs(value-.5) for value in prior_any.values()) > 1e-6:
        raise AssertionError('each column must retain its marginal risk in the paired law')
    # Largest transverse-face site in the first bottom row, chosen purely from public geometry.
    site = max((z for z in single if abs(z.v0)<1e-12),key=lambda z: math.sin((z.angle0+z.angle1)/2)**2)
    paired.apply_far('seen_c1',site.patch_id,.8,'seen')
    after = paired.snapshot(include_branches=True)['branches']
    def c2(branch,which):
        return branch[which]['column_any']['P2_C2']
    delta = c2(after,'structural') - c2(base,'structural')
    fb = c2(after,'fallback') - c2(base,'fallback')
    if delta <= 0 or fb != 0:
        raise AssertionError('unexpected inter-column evidence propagation')
    return dict(T6_small_reference=expected, T6_relative_errors=relative,
                T2_largest_weight_sum_error=t2, T2_zero_tie_zones=int(tie.sum()),
                paired_rho=float(rho), paired_prior_any=prior_any, paired_structural_c2_any_change=delta,
                paired_fallback_c2_any_change=fb, node_sha256=actual.node_hash,
                paired_node_sha256=pair.node_hash)


if __name__ == '__main__':
    print(json.dumps(check(),indent=2,allow_nan=False))
