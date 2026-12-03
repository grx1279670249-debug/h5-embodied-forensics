"""Read-only, fixed-input arithmetic audit; no inference-module imports or scan."""
import hashlib
import json
from decimal import Decimal as D, localcontext
from itertools import product
from pathlib import Path

ROOT = Path('/home/gu/大论文/final_embodied_AI/M3_交付记录/2026-10-19_H5离线数值原型/数值结果_最终')
PUBLIC = ROOT / 'frozen_inputs/public/case_0007.json'
OUTPUT = Path('/tmp/h5_case0007_decomposition.json')


def encode(value):
    if isinstance(value, D):
        return str(value)
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [encode(item) for item in value]
    return value


with localcontext() as context:
    context.prec = 80
    zero, one = D(0), D(1)
    payload = json.loads(PUBLIC.read_text())
    reports = payload['reports']
    key = reports[0]['patch_id']
    assert len(reports) == 3
    assert all(r['patch_id'] == key and r['qualification'] is True
               and r['outcome'] == 'buckling_cue' and D(r['quality']) >= D('.80')
               and r['source_group'] == 'visual_0' for r in reports)
    model = payload['model']
    areas = {x['id']: D(x['area_m2']) for x in payload['scope']['patches']}
    area = areas[key] / sum(areas.values(), zero)
    ps = D(payload['prior']['structural_probabilities'][key])
    beta = D(payload['prior']['gamma_rate'])
    assert D(payload['prior']['gamma_shape']) == one
    pf = area / (beta + area)
    pi = D(payload['prior']['mixture_weight'])
    pb = pi * ps + (one - pi) * pf
    pe = D(model['exposure_probability'])
    pm = one - ((one - D(model['column_mimic_probability'])).ln() * area).exp()
    pc = D(model['source_degraded_probability'])
    u, v = D(model['false_admission']), D(model['false_rejection'])
    k, h = D(model['joint_mimic_trigger']), D(model['eligible_mimic_trigger'])
    fplus = D(model['background'][0])

    def report_probability(c, b, e, m):
        if e:
            base = D(model['visual_table']['degraded' if c else 'normal']
                     ['present' if b else 'absent'][0])
            extra = h if m else zero
            return (one - v) * (extra + (one - extra) * base)
        trigger = k if m else zero
        return trigger + (one - trigger) * u * fplus

    prior_s_zero = one
    for value in payload['prior']['structural_probabilities'].values():
        prior_s_zero *= one - D(value)
    prior_f_zero = beta / (beta + one)
    trajectories = []
    final_rows = []
    max_error = zero
    for count in range(4):
        rows = []
        for z, c, b, e, m in product((0, 1), repeat=5):
            bz = ps if z == 0 else pf
            prior = ((pi if z == 0 else one - pi)
                     * (pc if c else one - pc)
                     * (bz if b else one - bz)
                     * (pe if e else one - pe)
                     * (pm if m else one - pm))
            single = report_probability(c, b, e, m)
            rows.append(dict(z=z, c=c, b=b, e=e, m=m, prior=prior,
                             single=single, likelihood=single**count,
                             weight=prior * single**count))
        evidence = sum((row['weight'] for row in rows), zero)

        def posterior(**filters):
            return sum((row['weight'] for row in rows
                        if all(row[k] == value for k, value in filters.items())), zero) / evidence

        def prior_mass(**filters):
            return sum((row['prior'] for row in rows
                        if all(row[k] == value for k, value in filters.items())), zero)

        no_event = zero
        for z, c, e, m in product((0, 1), repeat=4):
            prior = ((pi if z == 0 else one - pi)
                     * (pc if c else one - pc)
                     * (prior_s_zero if z == 0 else prior_f_zero)
                     * (pe if e else one - pe)
                     * (pm if m else one - pm))
            no_event += prior * report_probability(c, 0, e, m)**count
        any_event = one - no_event / evidence
        marginals = dict(B=posterior(b=1), E=posterior(e=1), M=posterior(m=1),
                         C_degraded=posterior(c=1), Z_structural=posterior(z=0),
                         any_event=any_event, B_and_M=posterior(b=1, m=1),
                         B_without_M=posterior(b=1, m=0), M_without_B=posterior(b=0, m=1))
        groups = []
        for b, e, m in product((0, 1), repeat=3):
            normal = report_probability(0, b, e, m)**count
            degraded = report_probability(1, b, e, m)**count
            groups.append(dict(B=b, E=e, M=m, prior=prior_mass(b=b, e=e, m=m),
                               likelihood_normal=normal, likelihood_degraded=degraded,
                               likelihood_source_marginal=(one - pc) * normal + pc * degraded,
                               posterior=posterior(b=b, e=e, m=m),
                               posterior_normal_contribution=posterior(b=b, e=e, m=m, c=0),
                               posterior_degraded_contribution=posterior(b=b, e=e, m=m, c=1)))
        source = []
        for c in (0, 1):
            post_c = posterior(c=c)
            source.append(dict(source='degraded' if c else 'normal', posterior=post_c,
                               B_given_source=posterior(b=1, c=c) / post_c,
                               E_given_source=posterior(e=1, c=c) / post_c,
                               M_given_source=posterior(m=1, c=c) / post_c))
        result_path = ROOT / f'results/case_0007/prefix_{count:04d}/decimal80.json'
        frozen = json.loads(result_path.read_text())['result']
        targets = dict(B=D(frozen['patches'][key]['event']),
                       E=D(frozen['patches'][key]['eligible']),
                       M=D(frozen['patches'][key]['mimic']),
                       C_degraded=D(frozen['global']['source_degraded']),
                       Z_structural=D(frozen['global']['branch_structural']),
                       any_event=D(frozen['global']['any_event']))
        differences = {name: abs(marginals[name] - target) for name, target in targets.items()}
        differences['log_evidence'] = abs(evidence.ln() - D(frozen['log_evidence']))
        for z, branch in ((0, 'S'), (1, 'F')):
            for c, name in ((0, 'normal'), (1, 'degraded')):
                differences[f'{branch}_{name}'] = abs(posterior(z=z, c=c)
                    - D(frozen['global']['branch_source'][f'{branch}_{name}']))
        max_error = max(max_error, max(differences.values()))
        record = dict(prefix=count, evidence=evidence, log_evidence=evidence.ln(),
                      marginals=marginals, mutually_exclusive_BEM=groups,
                      source_conditionals=source,
                      branch_source={f'{branch}_{name}': posterior(z=z, c=c)
                                     for z, branch in ((0, 'S'), (1, 'F'))
                                     for c, name in ((0, 'normal'), (1, 'degraded'))},
                      frozen_decimal80_path=str(result_path),
                      frozen_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
                      absolute_differences_from_frozen=differences)
        trajectories.append(record)
        if count == 3:
            final_rows = [{**row, 'posterior': row['weight'] / evidence} for row in rows]
            A = next(group for group in groups if (group['B'], group['E'], group['M']) == (1, 1, 0))
            B = next(group for group in groups if (group['B'], group['E'], group['M']) == (0, 0, 1))
            prior_ratio = A['prior'] / B['prior']
            ratio_comparison = dict(
                numerator='B=1,E=1,M=0', denominator='B=0,E=0,M=1',
                prior_ratio=prior_ratio,
                likelihood_ratio_fixed_normal=A['likelihood_normal'] / B['likelihood_normal'],
                likelihood_ratio_source_marginal=A['likelihood_source_marginal'] / B['likelihood_source_marginal'],
                posterior_ratio_fixed_normal=A['posterior_normal_contribution'] / B['posterior_normal_contribution'],
                posterior_ratio_source_marginal=A['posterior'] / B['posterior'],
                E0M1_any_B_prior=prior_mass(e=0, m=1),
                E0M1_any_B_posterior=posterior(e=0, m=1),
                A_over_E0M1_any_B_prior=A['prior'] / prior_mass(e=0, m=1),
                A_over_E0M1_any_B_posterior=A['posterior'] / posterior(e=0, m=1))
            extra = dict(M_probability_increase_factor=marginals['M'] / pm,
                         M_odds_increase_factor=(marginals['M'] / (one - marginals['M'])) / (pm / (one - pm)),
                         other_event_with_local_B0=any_event - marginals['B'],
                         other_event_given_local_B0=(any_event - marginals['B']) / (one - marginals['B']))
    output = dict(kind='fixed_case_0007_independent_arithmetic_decomposition', decimal_precision=80,
                  input_path=str(PUBLIC), input_sha256=hashlib.sha256(PUBLIC.read_bytes()).hexdigest(),
                  patch_id=key, assumptions='Frozen input only; no parameter modifications, scans, inference imports, or private-state reads.',
                  initial=dict(area_share=area, structural_local_probability=ps,
                               fallback_local_probability=pf, mixed_B_probability=pb,
                               M_probability=pm, E_probability=pe,
                               C_degraded_probability=pc, Z_structural_probability=pi,
                               B_probability_over_M_probability=pb / pm),
                  trajectories=trajectories, final_32_state_rows=final_rows,
                  hypothesis_ratio_110_over_001=ratio_comparison, final_extra=extra,
                  max_absolute_difference_from_all_frozen_decimal80_outputs=max_error,
                  notes=['B and M marginals can coexist; B/E/M rows are mutually exclusive.',
                         'Source state is static: likelihood marginal is 0.9*f_normal**n+0.1*f_degraded**n.',
                         'E=0,M=1 positive-report probability .5025 includes both shared-trigger and ordinary-background paths.',
                         'Whole-column event includes all declared patches, including unobserved patches.'])
    OUTPUT.write_text(json.dumps(encode(output), ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(encode(dict(output=str(OUTPUT), max_difference=max_error,
          initial=output['initial'], trajectory=[dict(prefix=x['prefix'], **x['marginals']) for x in trajectories],
          ratios=ratio_comparison)), ensure_ascii=False, indent=2))
