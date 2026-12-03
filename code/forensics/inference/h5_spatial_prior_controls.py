"""Pure, public-input spatial prior controls for a separately frozen agent.

Only ``prior.structural_probabilities`` may change. These functions never
construct a simulator, draw a world, run inference or inspect realised labels.
The caller must pass the returned payload as *agent_base_payload* while keeping
world_base_payload unchanged. A risk reversal is a deterministic spatial
perturbation, not proof that every realised world disagrees with the prior.
"""
from __future__ import annotations

import copy
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json

from .h5_contract import InputError, OutOfScope, decimal_value
from .h5_model_a_contract import validate_payload


VERSION = 'h5.spatial_prior_controls.v2'
VARIANTS = ('center', 'area_neutral', 'risk_reversed')
WORK_PRECISION = 160
OUTPUT_DECIMAL_PLACES = 120
CHECK_ABSOLUTE_TOLERANCE = Decimal('1e-100')


def _require(condition, message):
    if not condition:
        raise InputError(message)


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False)+'\n').encode('utf-8')


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _text(value):
    if value == 0:
        return '0'
    return format(value, 'f')


def _checked_copy(payload):
    validate_payload(payload)
    _require(not payload['reports'], 'spatial priors must be frozen before reports are received')
    # JSON copying prevents caller-owned aliases and excludes custom objects.
    try:
        copied = json.loads(_canonical(payload))
    except (TypeError, ValueError) as exc:
        raise InputError('plain finite JSON public payload required') from exc
    probabilities = copied['prior']['structural_probabilities']
    for value in probabilities.values():
        p = decimal_value(value)
        if p == 1:
            raise OutOfScope('finite cumulative-hazard controls require every structural p<1')
    return copied


def _statistics(payload):
    """High-precision prior-only quantities, not empirical risk estimates."""
    with localcontext(Context(prec=WORK_PRECISION, rounding=ROUND_HALF_EVEN)):
        areas = {row['id']: decimal_value(row['area_m2']) for row in payload['scope']['patches']}
        total = sum(areas.values())
        shares = {pid: area/total for pid, area in areas.items()}
        probabilities = {pid: decimal_value(p) for pid, p in payload['prior']['structural_probabilities'].items()}
        none_probability = Decimal(1)
        cumulative_hazard = Decimal(0)
        densities = {}
        for pid in sorted(probabilities):
            probability = probabilities[pid]
            complement = Decimal(1)-probability
            hazard = -complement.ln()
            if probability > 0 and hazard == 0:
                raise OutOfScope('source probability too small for declared cumulative-hazard precision')
            none_probability *= complement
            cumulative_hazard += hazard
            densities[pid] = hazard/shares[pid]
        pi = decimal_value(payload['prior']['mixture_weight'])
        rate = decimal_value(payload['prior']['gamma_rate'])
        # The existing Model A contract requires Gamma shape=rate=1. Keep the
        # analytic shape-one formula explicit rather than silently replacing F.
        f_any = Decimal(1)-rate/(rate+Decimal(1))
        f_count = sum(w/(rate+w) for w in shares.values())
        f_positive_area = sum(areas[pid]*w/(rate+w) for pid,w in shares.items())
        f_area_probability = f_positive_area/total
        s_any = Decimal(1)-none_probability
        s_count = sum(probabilities.values())
        s_positive_area = sum(areas[pid]*probabilities[pid] for pid in shares)
        s_area_probability = s_positive_area/total
        return dict(areas=areas, shares=shares, probabilities=probabilities,
                    s_none=none_probability, s_any=s_any, s_count=s_count,
                    s_hazard=cumulative_hazard, s_density=densities,
                    f_any=f_any, f_count=f_count,
                    s_area_probability=s_area_probability,
                    s_positive_area=s_positive_area,
                    f_area_probability=f_area_probability,
                    f_positive_area=f_positive_area,
                    mixed_any=pi*s_any+(1-pi)*f_any,
                    mixed_count=pi*s_count+(1-pi)*f_count,
                    mixed_area_probability=pi*s_area_probability+(1-pi)*f_area_probability,
                    mixed_positive_area=pi*s_positive_area+(1-pi)*f_positive_area)


def _public_statistics(stats):
    values = stats['probabilities'].values()
    density = stats['s_density'].values()
    return dict(
        structural_column_any_probability=_text(stats['s_any']),
        structural_column_none_probability=_text(stats['s_none']),
        structural_expected_positive_positions=_text(stats['s_count']),
        structural_area_weighted_mean_probability=_text(stats['s_area_probability']),
        structural_expected_positive_area_m2=_text(stats['s_positive_area']),
        structural_cumulative_hazard=_text(stats['s_hazard']),
        structural_min_probability=_text(min(values)),
        structural_max_probability=_text(max(values)),
        structural_hazard_per_area_share_min=_text(min(density)),
        structural_hazard_per_area_share_max=_text(max(density)),
        fallback_column_any_probability=_text(stats['f_any']),
        fallback_expected_positive_positions=_text(stats['f_count']),
        fallback_area_weighted_mean_probability=_text(stats['f_area_probability']),
        fallback_expected_positive_area_m2=_text(stats['f_positive_area']),
        mixed_column_any_probability=_text(stats['mixed_any']),
        mixed_expected_positive_positions=_text(stats['mixed_count']),
        mixed_area_weighted_mean_probability=_text(stats['mixed_area_probability']),
        mixed_expected_positive_area_m2=_text(stats['mixed_positive_area']))


def build_variant(base_payload, variant):
    """Return ``(agent_payload, audit)`` for one deterministic public control.

    ``center`` preserves every input value/text. ``area_neutral`` uses a
    uniform structural hazard density: p_i = 1-exp(-H*a_i/A), with H computed
    from the original S prior, so its column event probability is preserved.
    Its expected count is generally slightly different and is reported.

    ``risk_reversed`` (v2) reverses the probability ordering across *all*
    positions, with patch-ID tie breaks. Original decimal strings are
    reassigned without rounding, preserving the probability multiset, column
    event probability and expected positive-position count. Area-weighted
    expectation may change because source and destination areas may differ;
    its change and every transfer's two areas are explicitly reported.

    The v1 equal-area reversal could be an identity on the frozen geometry.
    A neutral/misaligned prior never changes the private world or validates a
    scientific improvement; all-equal probabilities explicitly yield no
    assignment contrast even under the v2 reversal.
    """
    _require(type(variant) is str and variant in VARIANTS, 'unknown spatial prior variant')
    original = _checked_copy(base_payload)
    result = copy.deepcopy(original)
    before = _statistics(original)
    assignments = []
    with localcontext(Context(prec=WORK_PRECISION, rounding=ROUND_HALF_EVEN)):
        source = original['prior']['structural_probabilities']
        if variant == 'area_neutral':
            quantum = Decimal(1).scaleb(-OUTPUT_DECIMAL_PLACES)
            transformed = {}
            for pid in sorted(source):
                h = before['s_hazard']*before['shares'][pid]
                # Decimal has no expm1 method. At declared precision evaluate
                # its equivalent and reject any erased nonzero probability.
                probability = (Decimal(1)-(-h).exp()).quantize(quantum)
                if h > 0 and not 0 < probability < 1:
                    raise OutOfScope('transformed probability loses interior support at declared precision')
                transformed[pid] = _text(probability)
            result['prior']['structural_probabilities'] = transformed
        elif variant == 'risk_reversed':
            transformed = dict(source)
            ordered = sorted(source, key=lambda pid: (before['probabilities'][pid], pid))
            for target, donor in zip(ordered, reversed(ordered)):
                transformed[target] = source[donor]
                target_area, donor_area = before['areas'][target], before['areas'][donor]
                assignments.append(dict(target_patch_id=target, donor_patch_id=donor,
                    target_area_m2=_text(target_area), donor_area_m2=_text(donor_area),
                    same_area=target_area == donor_area))
            result['prior']['structural_probabilities'] = transformed
        after = _statistics(result)
        any_error = abs(after['s_any']-before['s_any'])
        mixed_error = abs(after['mixed_any']-before['mixed_any'])
        density_error = (max(abs(v-before['s_hazard']) for v in after['s_density'].values())
                         if variant == 'area_neutral' else None)
        _require(any_error <= CHECK_ABSOLUTE_TOLERANCE
                 and mixed_error <= CHECK_ABSOLUTE_TOLERANCE,
                 'structural or mixture column event probability changed beyond declared tolerance')
        if density_error is not None:
            _require(density_error <= CHECK_ABSOLUTE_TOLERANCE,
                     'uniform hazard density changed beyond declared tolerance')
        if variant == 'risk_reversed':
            _require(sorted(source.values()) == sorted(result['prior']['structural_probabilities'].values()),
                     'risk reversal changed original probability texts')
            _require(after['s_count'] == before['s_count'], 'risk reversal changed expected count')
        count_delta = after['s_count']-before['s_count']
        mixed_count_delta = after['mixed_count']-before['mixed_count']
        s_area_delta = after['s_area_probability']-before['s_area_probability']
        mixed_area_delta = after['mixed_area_probability']-before['mixed_area_probability']
        s_positive_area_delta = after['s_positive_area']-before['s_positive_area']
        mixed_positive_area_delta = after['mixed_positive_area']-before['mixed_positive_area']
    validate_payload(result)
    # Explicit invariant over all other fields, including historical ordering.
    invariant = copy.deepcopy(result)
    invariant['prior']['structural_probabilities'] = copy.deepcopy(source)
    _require(invariant == original, 'spatial control modified a non-spatial field')
    changed = sorted(pid for pid in source if decimal_value(source[pid]) != decimal_value(
                     result['prior']['structural_probabilities'][pid]))
    audit = dict(schema_version=VERSION, variant=variant,
        source_payload_sha256=_digest(original), agent_payload_sha256=_digest(result),
        patch_count=len(source), changed_probability_positions=len(changed),
        changed_patch_ids=changed, before=_public_statistics(before), after=_public_statistics(after),
        has_probability_assignment_contrast_to_source=bool(changed),
        spatial_contrast_status=('changed_probability_assignment' if changed
                                 else 'no_probability_assignment_change'),
        reversal_assignment_scope='all_positions' if variant == 'risk_reversed' else None,
        cross_area_assignment_count=sum(not a['same_area'] for a in assignments),
        invariants=dict(non_spatial_fields_unchanged=True, original_input_unchanged=True,
            fallback_and_mixture_unchanged=True, world_configuration_not_accepted=True,
            source_history_empty=True),
        numeric_contract=dict(work_decimal_precision=WORK_PRECISION,
            rounding='ROUND_HALF_EVEN',
            neutral_probability_decimal_places=OUTPUT_DECIMAL_PLACES,
            absolute_tolerance=_text(CHECK_ABSOLUTE_TOLERANCE),
            structural_column_probability_absolute_difference=_text(any_error),
            mixture_column_probability_absolute_difference=_text(mixed_error),
            neutral_hazard_density_max_absolute_difference=None if density_error is None else _text(density_error),
            structural_expected_count_difference=_text(count_delta),
            mixed_expected_count_difference=_text(mixed_count_delta),
            structural_area_weighted_mean_probability_difference=_text(s_area_delta),
            mixed_area_weighted_mean_probability_difference=_text(mixed_area_delta),
            structural_expected_positive_area_m2_difference=_text(s_positive_area_delta),
            mixed_expected_positive_area_m2_difference=_text(mixed_positive_area_delta),
            interpretation='configuration arithmetic tolerance, not posterior calibration or a risk guarantee'),
        assignments=assignments,
        interpretation=('original public agent prior' if variant == 'center' else
            'uniform structural hazard per area; same column event probability, not necessarily same expected count'
            if variant == 'area_neutral' else
            'global structural probability-rank reversal, may cross areas; same probability multiset, column risk and expected position count, not necessarily same area-weighted expectation; not a claim every realised world is wrong'))
    return result, audit


def build_controls(base_payload):
    """Return three JSON-serialisable frozen-agent candidates plus audits."""
    controls = {}
    for variant in VARIANTS:
        payload, audit = build_variant(base_payload, variant)
        controls[variant] = dict(payload=payload, audit=audit)
    return dict(schema_version=VERSION, variants=controls,
                scope='agent-side configuration preparation only; no world generation or inference')
