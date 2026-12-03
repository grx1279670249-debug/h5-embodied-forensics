"""Static arithmetic audit of the frozen H5 mimic prior; no parameter scan."""
from collections import defaultdict
from decimal import Decimal as D, localcontext
import hashlib
import json
from pathlib import Path

PROJECT = Path('/home/gu/大论文/final_embodied_AI')
PUBLIC = PROJECT / 'M3_交付记录/2026-10-19_H5离线数值原型/数值结果_最终/frozen_inputs/public/case_0007.json'
GEOMETRY = PROJECT / '方案重审交付/2026-10-19_H5数值路线确认/公开几何输入核查.json'
PRIOR_SOURCE = PROJECT / '方案重审交付/2026-10-19_H5数值路线确认/公开先验_候选.json'
PROVENANCE = PROJECT / 'M3_交付记录/2026-10-19_H5离线数值原型/数值结果_最终/frozen_inputs/provenance.json'
OUTPUT = Path('/tmp/h5_mimic_spatial_audit.json')


def encode(value):
    if isinstance(value, D):
        return str(value)
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def product(values):
    result = D(1)
    for value in values:
        result *= value
    return result


def distribution(values):
    values = sorted(values)
    return {'min': values[0], 'mean': sum(values, D(0)) / len(values),
            'median': (values[(len(values)-1)//2] + values[len(values)//2]) / 2,
            'max': values[-1]}


with localcontext() as context:
    context.prec = 80
    payload = json.loads(PUBLIC.read_text())
    geometry = json.loads(GEOMETRY.read_text(), parse_float=D)
    prior_source = json.loads(PRIOR_SOURCE.read_text())
    provenance = json.loads(PROVENANCE.read_text())
    geo = {p['id']: p for p in geometry['patches']}
    prior_entries = {p['patch_id']: p for p in prior_source['entries']}
    patches = payload['scope']['patches']
    assert len(patches) == len(geo) == len(prior_entries) == 144
    areas = {p['id']: D(p['area_m2']) for p in patches}
    assert set(areas) == set(geo) == set(prior_entries)
    assert all(areas[key] == geo[key]['area_m2'] == D(prior_entries[key]['area_m2']) for key in areas)
    assert all(payload['prior']['structural_probabilities'][key] == prior_entries[key]['event_probability'] for key in areas)
    hash_checks = {}
    for entry in provenance['source_files']:
        path = PROJECT / entry['path_relative_to_project']
        if path in (GEOMETRY, PRIOR_SOURCE):
            hash_checks[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
    assert all(hash_checks.values())
    total_area = sum(areas.values(), D(0))
    r_m = D(payload['model']['column_mimic_probability'])
    eta = -(D(1) - r_m).ln()
    pi = D(payload['prior']['mixture_weight'])
    alpha = D(payload['prior']['gamma_shape'])
    beta = D(payload['prior']['gamma_rate'])
    assert alpha == 1
    priority_total = sum((areas[key] * (D(1) + geo[key]['priority_overlap']) for key in areas), D(0))
    high_candidates = geometry['reference_quality_candidates']
    high_ids = {p['id'] for p in high_candidates}
    assert len(high_candidates) == len(high_ids) == 14
    assert all(p['nominal_high_quality_pairs'] and all(q['quality'] >= D('.80') for q in p['nominal_high_quality_pairs']) for p in high_candidates)
    pair_count = sum(len(p['nominal_high_quality_pairs']) for p in high_candidates)
    rows = []
    for key, area in areas.items():
        share = area / total_area
        mimic = D(1) - (-eta * share).exp()
        structural = D(payload['prior']['structural_probabilities'][key])
        fallback = share / (beta + share)
        mixed = pi * structural + (D(1) - pi) * fallback
        weighted_share = area * (D(1) + geo[key]['priority_overlap']) / priority_total
        recomputed_s = D(1) - (-D(2).ln() * weighted_share).exp()
        rows.append(dict(id=key, region_id=geo[key]['region_id'], area_m2=area,
                         area_share=share, priority_overlap=geo[key]['priority_overlap'],
                         M_prior=mimic, B_structural_prior=structural,
                         B_fallback_prior=fallback, B_mixture_prior=mixed,
                         mixed_B_over_M=mixed / mimic,
                         structural_B_over_M=structural / mimic,
                         fallback_B_over_M=fallback / mimic,
                         structural_formula_abs_difference=abs(structural - recomputed_s),
                         has_nominal_reference_quality_opportunity=key in high_ids))
    p_zero = product(D(1) - row['M_prior'] for row in rows)
    p_one = p_zero * sum((row['M_prior'] / (D(1) - row['M_prior']) for row in rows), D(0))
    expected = sum((row['M_prior'] for row in rows), D(0))
    selected = [row for row in rows if row['id'] in high_ids]
    selected_area = sum((row['area_m2'] for row in selected), D(0))
    selected_share = selected_area / total_area
    selected_any = D(1) - product(D(1) - row['M_prior'] for row in selected)
    selected_any_formula = D(1) - (-eta * selected_share).exp()
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['area_m2'], row['priority_overlap'])].append(row)
    groups = []
    for (area, overlap), members in sorted(grouped.items()):
        first = members[0]
        groups.append(dict(count=len(members), nominal_high_quality_count=sum(row['id'] in high_ids for row in members),
                           area_m2=area, priority_overlap=overlap,
                           area_share_per_patch=first['area_share'], M_prior_per_patch=first['M_prior'],
                           B_structural_per_patch=first['B_structural_prior'],
                           B_fallback_per_patch=first['B_fallback_prior'],
                           B_mixture_per_patch=first['B_mixture_prior'],
                           mixed_B_over_M=first['mixed_B_over_M'],
                           structural_B_over_M=first['structural_B_over_M'],
                           fallback_B_over_M=first['fallback_B_over_M']))
    case_key = payload['reports'][0]['patch_id']
    output = dict(kind='frozen_prior_static_spatial_audit', decimal_precision=80,
                  no_new_h5_inference_or_parameter_scan=True,
                  input_paths=[str(PUBLIC), str(GEOMETRY), str(PRIOR_SOURCE), str(PROVENANCE)],
                  input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (PUBLIC, GEOMETRY, PRIOR_SOURCE, PROVENANCE)},
                  geometry_and_prior_source_hashes_match_frozen_provenance=hash_checks,
                  frozen_geometry_and_prior_values_match_sources=True,
                  column=dict(patch_count=len(rows), area_total_m2=total_area,
                              area_share_sum=sum((row['area_share'] for row in rows), D(0)),
                              declared_at_least_one_M=r_m, eta_M=eta,
                              computed_at_least_one_M=D(1)-p_zero,
                              declared_vs_computed_abs_difference=abs((D(1)-p_zero)-r_m),
                              expected_number_M_patches=expected,
                              expected_number_given_at_least_one=expected/r_m,
                              probability_exactly_one_M=p_one,
                              probability_two_or_more_M=D(1)-p_zero-p_one),
                  distributions={name: distribution([row[name] for row in rows])
                                 for name in ('area_share', 'M_prior', 'B_mixture_prior', 'mixed_B_over_M',
                                              'structural_B_over_M', 'fallback_B_over_M')},
                  area_priority_groups=groups,
                  nominal_high_quality_subset=dict(
                      interpretation='Union of positions with at least one static nominal q>=.80 opportunity; not executed action coverage.',
                      patch_count=len(selected), action_patch_pairs=pair_count,
                      area_total_m2=selected_area, complete_scope_area_share=selected_share,
                      probability_at_least_one_M=selected_any,
                      probability_formula_abs_difference=abs(selected_any-selected_any_formula),
                      expected_number_M_patches=sum((row['M_prior'] for row in selected), D(0)),
                      probability_at_least_one_M_given_column_has_M=selected_any/r_m,
                      patch_ids=sorted(high_ids)),
                  case_0007_patch=next(row for row in rows if row['id']==case_key),
                  checks=dict(max_structural_formula_abs_difference=max(row['structural_formula_abs_difference'] for row in rows),
                              all_local_M_positive=all(row['M_prior']>0 for row in rows),
                              all_mixed_B_prior_exceed_M=all(row['mixed_B_over_M']>1 for row in rows),
                              all_nominal_high_quality_ids_in_full_scope=high_ids<=set(areas)),
                  interpretation_notes=[
                      'M prior depends on complete-scope area share and r_M only; priority overlap enters structural B weights only.',
                      'Conditional on declared fixed parameters, M patches are independent, E is independent Bernoulli(.55), and source C is prior-independent; posterior independence is not implied.',
                      'Whole-column and fixed-subregion at-least-one M are invariant to consistent area subdivision; observed likelihoods and posterior decisions are not thereby grid invariant.',
                      'Splitting one patch can increase expected occupied patch count although union probability remains unchanged; patch count is not physical mimic-object count.',
                      'The 14-position nominal subset does not include budget, actual execution, acquisition failures, or actual E.',
                      'Fixed private counterexamples and static geometry cannot estimate engineering mimic prevalence or decide whether M should be correlated with B/E or priority.'],
                  patches=rows)
    OUTPUT.write_text(json.dumps(encode(output), ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(encode({key: value for key, value in output.items() if key not in ('patches','input_sha256','input_paths')}), ensure_ascii=False, indent=2))
    print('OUTPUT', OUTPUT)
