"""WP1 T3 branch decomposition and T5 frozen analytical/continuous-world checks."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import log_ndtr

from forensics.inference.h5_progression_physics import build_node_table, load_config, p2_geometry
from forensics.inference.h5_progression_prior import ProgressionPriorTrust
from forensics.scripts.check_progression_mc import _interval
from forensics.sim.h5_progression_world import WorldSampler, _far_probability, DIRECTIONS


BASE = Path(__file__).resolve().parents[3]
EXAMPLES = BASE / 'M3_交付记录/2026-12-05_WP1损伤演化先验/results/examples.json'
EXAMPLES_SHA256 = '7bae23a2b2f9e9100737864fbdc7ddf735a2b3bdf4f0d2c17d13ad2c4b67656e'
QUALITY = .8
T3_TOL = 1e-10
T5_TOL = 1e-6
WORLDS = 1_000_000
BATCH = 2048
FIXTURE_SEEDS = {.20: 202612051501, .25: 202612051502}


def frozen_examples():
    raw = EXAMPLES.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXAMPLES_SHA256:
        raise ValueError('T5 analytical anchors require the original 192-world WP1 examples')
    return json.loads(raw)


def signed_face_pairs(table):
    """Follow the original 432 ordered comparisons, including observed==evaluated pairs."""
    columns = table.geometry
    hinges = [('T', 0., 1, (math.pi/2, 3*math.pi/2)),
              ('T', table.params['height'], -1, (math.pi/2, 3*math.pi/2)),
              ('L', 0., 1, (0., math.pi))]
    pairs = {}
    for axis, origin, sign, faces in hinges:
        lo, hi = sorted((origin, origin + sign*table.params['lp'][axis]))
        for face in faces:
            members = [i for i, z in enumerate(columns)
                       if min(z.v1, hi) > max(z.v0, lo)
                       and abs(math.remainder((z.angle0+z.angle1)/2-face, 2*math.pi)) <= math.pi/4+1e-12]
            for i in members:
                for j in members:
                    pairs.setdefault((i, j), []).append(f'{axis}@{origin:g}m/{math.degrees(face):g}deg')
    return pairs


def integrate_pairs(table, pairs):
    """Independent adaptive normal integration using the continuous generator geometry.

    Integrate B_j, S_i and B_j*S_i by mode. The fallback uses the analytic
    Laplace transform of a common Gamma(1,1) intensity. At i=j, B*S=B.
    """
    sampler = WorldSampler(table.geometry, dict(table.cfg, role='world', exposure_coupling='B'))
    col, p = sampler.columns[0], sampler.params
    sd = math.hypot(p['beta_cap'], p['beta_demand'])
    i, j = np.asarray(list(pairs)).T
    areas = np.array([z.area for z in col.zones])
    areas /= areas.sum()
    fixed_weights = {}
    for axis, end in col.hinges:
        length = np.array([p['lp'][axis]])
        weights = col.weights(axis, end, length)[0]
        if axis == 'T' and col.junction:
            tie = 'lower_tie' if end == 'bottom' else 'upper_tie'
            weights = (1-col.junction)*weights + col.junction*col.weights(axis, tie, length)[0]
        fixed_weights[axis, end] = weights

    def integrand(t):
        z = sampler.mu + sd*t
        hazards = {}
        for axis, end in col.hinges:
            u = z + p['log_offset'][axis]
            if axis == 'L' and p['theta_cap'] is not None:
                u = min(u, math.log(p['theta_cap']/p['theta_bb'][axis]))
            lp, k = p['lp'][axis], p['kappa']
            length = min(p['spall_max_length'], lp*np.clip(1+(k*math.exp(u)-1)/(k-1), 1, 2))
            hb = -log_ndtr(-u/p['beta_bb'][axis]) * fixed_weights[axis, end]
            hs = -log_ndtr(-(u+math.log(k))/p['beta_sp']) * col.weights(axis, end, np.array([length]))[0]
            hazards[axis, end] = np.stack((hb, hs))
        total = np.zeros(3*len(pairs)+1)
        for d in DIRECTIONS:
            hz = sum(v for (axis, _), v in hazards.items() if axis == d or d == 'B')
            b, sprime = -np.expm1(-hz)
            s = b + (1-b)*sprime
            bs = np.where(i == j, b[j], b[j]*s[i])
            total += sampler.cfg['direction_prior'][d] * np.r_[b[j], s[i], bs, areas@sprime]
        return total*math.exp(-.5*t*t)/math.sqrt(2*math.pi)

    moments, estimate = quad_vec(integrand, -12., 12., norm='max', epsabs=5e-13, epsrel=5e-13)
    bj, si, bs = np.split(moments[:-1], 3)
    pbar = moments[-1]
    ai, aj = areas[i], areas[j]
    b_f = aj/(1+aj)
    s_f = 1-(1-pbar)/(1+ai)
    bs_f = np.where(i == j, b_f, b_f - (1-pbar)*aj/((1+ai)*(1+ai+aj)))
    # Input quality .8 is on the registered plateau.
    l_s, l_f = .05 + .8*si, .05 + .8*s_f
    w0 = table.cfg['mixture_weight']
    w1 = w0*l_s/(w0*l_s+(1-w0)*l_f)
    structural = (.05*bj+.8*bs)/l_s
    fallback = (.05*b_f+.8*bs_f)/l_f
    return dict(s0=bj, f0=b_f, s1=structural, f1=fallback, w1=w1,
                fixed1=w0*structural+(1-w0)*fallback, mixed1=w1*structural+(1-w1)*fallback), float(estimate)


def t3_check(table, examples):
    pairs = signed_face_pairs(table)
    ref, integration_error = integrate_pairs(table, pairs)
    baseline = ProgressionPriorTrust(table).snapshot(include_branches=True)
    w0 = baseline['adaptive']['trust']
    updated = {}
    rows = []
    fixed_decreases = adaptive_decreases = 0
    for pos, ((i, j), membership) in enumerate(pairs.items()):
        if i not in updated:
            state = ProgressionPriorTrust(table)
            state.apply_far('T3', table.patch_ids[i], QUALITY, 'seen')
            updated[i] = state.snapshot(include_branches=True)
        after = updated[i]
        w1 = after['adaptive']['trust']
        s0, f0 = (baseline['branches'][m]['patch'][j] for m in ('structural','fallback'))
        s1, f1 = (after['branches'][m]['patch'][j] for m in ('structural','fallback'))
        before, mixed1 = baseline['adaptive']['patch'][j], after['adaptive']['patch'][j]
        fixed, fixed1 = baseline['fixed']['patch'][j], after['fixed']['patch'][j]
        actual = dict(s0=s0,f0=f0,s1=s1,f1=f1,w1=w1,fixed1=fixed1,mixed1=mixed1)
        error = max(abs(value-ref[k][pos]) for k, value in actual.items())
        trust_term = (w1-w0)*(s0-f0)
        structural_term = w1*(s1-s0)
        fallback_term = (1-w1)*(f1-f0)
        remainder = mixed1-before-(trust_term+structural_term+fallback_term)
        fixed_decreases += int(fixed1-fixed < -1e-13)
        adaptive_decreases += int(mixed1-before < -1e-13)
        rows.append(dict(observed=table.patch_ids[i], evaluated=table.patch_ids[j], same_zone=int(i==j),
                         memberships='|'.join(membership), quality=QUALITY, report='seen', w0=w0,
                         fixed_prior=fixed, mixed_prior=before, fixed_delta=fixed1-fixed, mixed_delta=mixed1-before,
                         trust_term=trust_term, structural_term=structural_term, fallback_term=fallback_term,
                         decomposition_residual=remainder, independent_max_abs_error=error, **actual))
    config_digest = hashlib.sha256(json.dumps(table.cfg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    locked = table.node_hash == examples['node_sha256'] and config_digest == examples['config_sha256']
    err = max(r['independent_max_abs_error'] for r in rows)
    residual = max(abs(r['decomposition_residual']) for r in rows)
    return dict(pairs=len(pairs), same_zone_pairs=sum(r['same_zone'] for r in rows),
                fixed_decreases=fixed_decreases, adaptive_decreases=adaptive_decreases,
                decline_threshold=-1e-13, p2_reference_unchanged=locked, bearing_mu_d=table.cfg['bearing_mu_d'],
                evidence='one seen report at quality 0.8; no negative reports',
                decomposition='(w1-w0)(s0-f0) + w1(s1-s0) + (1-w1)(f1-f0)',
                adaptive_direction_assertion=False, integration_method='adaptive Gauss-Kronrod in continuous drift + analytic Gamma Laplace transform',
                integration_error_estimate=integration_error, maximum_independent_abs_error=float(err),
                maximum_decomposition_residual=float(residual),
                passed=bool(max(err, residual, integration_error) <= T3_TOL and
                            (not locked or (len(rows)==432 and fixed_decreases==0)))), rows


def t5_cases(mu, examples):
    base, top = examples['faces']['bottom_x'], examples['faces']['top_y']
    cases = {'bottom_x_pair_seen': [(p,'seen') for p in base]}
    if mu == .20:
        cases['one_top_y_seen'] = [(top[0], 'seen')]
        cases['bottom_x_seen_and_top_y_actually_not_seen'] = cases['bottom_x_pair_seen']+[(p,'not_seen') for p in top]
    return cases


def analytic_t5(table, mu, examples):
    anchor = next(x for x in examples['T5'] if x['bearing_mu_d'] == mu)
    values = {}
    for name, records in t5_cases(mu, examples).items():
        state = ProgressionPriorTrust(table)
        for k,(patch,report) in enumerate(records):
            state.apply_far(f'T5-{k}',patch,QUALITY,report)
        posterior = state.snapshot()['direction']
        error = max(abs(posterior[d]-anchor[name][d]) for d in DIRECTIONS)
        p_l = posterior['L']
        if name == 'one_top_y_seen':
            direction = p_l < 1/3
        elif name == 'bottom_x_seen_and_top_y_actually_not_seen' or mu == .25:
            direction = p_l > 1/3
        else:
            direction = True  # All three marginal probabilities are locked without a sign assertion.
        values[name] = dict(bearing_mu_d=mu, conditioning='structural branch; adaptive mixture, direction conditional on this branch',
                            reports=[dict(patch_id=p, quality=QUALITY, report=y) for p,y in records],
                            posterior=posterior, frozen_anchor=anchor[name], maximum_absolute_error=error,
                            analytic_pass=bool(error <= T5_TOL and direction))
    return values


def empirical_t5(mu, zones, scenarios):
    sampler = WorldSampler(zones, dict(load_config('world'), bearing_mu_d=mu))
    ids = [z.patch_id for z in sampler.columns[0].zones]
    targets = sorted({r['patch_id'] for scenario in scenarios.values() for r in scenario['reports']})
    indices = [ids.index(p) for p in targets]
    counts = {name:np.zeros(3, dtype=np.int64) for name in scenarios}
    rng, sensor = (np.random.default_rng(s) for s in np.random.SeedSequence(FIXTURE_SEEDS[mu]).spawn(2))
    for start in range(0,WORLDS,BATCH):
        n = min(BATCH,WORLDS-start)
        data = sampler.sample_batch(rng,n)
        spall = data['columns'][0]['s'][:,indices]
        seen = sensor.random(spall.shape) < _far_probability(QUALITY, spall)
        for name, scenario in scenarios.items():
            keep = np.ones(n,dtype=bool)
            for report in scenario['reports']:
                observed = seen[:,targets.index(report['patch_id'])]
                keep &= observed if report['report'] == 'seen' else ~observed
            for i,d in enumerate(DIRECTIONS):
                counts[name][i] += np.count_nonzero(keep & (data['direction']==d))
    for name, scenario in scenarios.items():
        counts_row = counts[name]
        accepted = int(counts_row.sum())
        if not accepted:
            raise ArithmeticError('T5 has zero accepted Monte Carlo worlds')
        measures = {}
        for d,k in zip(DIRECTIONS,counts_row):
            prob = scenario['posterior'][d]
            ci = _interval(int(k),accepted,.01/2)
            ci_family = _interval(int(k),accepted,.01/(2*12))
            measures[d] = dict(count=int(k), fraction=float(k/accepted), ci99=list(ci),
                               family_ci99=list(ci_family), inside_99=ci[0]<=prob<=ci[1])
        scenario.update(mc_worlds=WORLDS, seed=FIXTURE_SEEDS[mu], batch_size=BATCH, accepted=accepted,
                        mc=measures, mc_pass=all(x['inside_99'] for x in measures.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples = frozen_examples()
    zones = p2_geometry()
    cfg = load_config('agent')
    table = build_node_table(zones,cfg)
    t3, rows = t3_check(table,examples)
    with (args.output_dir/'t3_pairs.tsv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    t5 = {}
    for mu in FIXTURE_SEEDS:
        nodes = table if mu == cfg['bearing_mu_d'] else build_node_table(zones,dict(cfg,bearing_mu_d=mu))
        scenarios = analytic_t5(nodes,mu,examples)
        empirical_t5(mu,zones,scenarios)
        t5[str(mu)] = scenarios
    passed = t3['passed'] and all(c['mc_pass'] and c['analytic_pass'] for row in t5.values() for c in row.values())
    result = dict(schema='h5.progression.rerun.regression.v1', frozen_examples_sha256=EXAMPLES_SHA256,
                  reference_node_sha256=table.node_hash, t3=t3, t5=t5, passed=passed)
    (args.output_dir/'regression_checks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if not passed:
        raise SystemExit('WP1 revised direction/monotonicity acceptance failed; see stored results')


if __name__ == '__main__':
    main()
