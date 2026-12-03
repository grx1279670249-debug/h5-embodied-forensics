"""Public pointwise engineering-priority mapping for fixed B propositions.

This replaces only the old region-average priority assignment in a new
configuration version.  Existing sample locations, their represented areas,
the meaning of B, and the noisy reliable observation channel remain intact.
The priority bands are the already declared synthetic geometric planning
bands, not calibrated structural response or realised damage labels.
"""
from __future__ import annotations

import copy
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from functools import lru_cache
import hashlib
import json

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.sim.bridge_scope import column_priority_zones
from forensics.sim.h5_reliable_core_world import make_reliable_payload, validate_reliable_payload


VERSION = 'h5.engineering_point_prior.v1'
VARIANTS = ('structural', 'area_neutral', 'same_area_misaligned')
WORK_PRECISION = 160
OUTPUT_DECIMAL_PLACES = 120
TOLERANCE = Decimal('1e-100')


def _require(condition, message):
    if not condition:
        raise InputError(message)


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False)+'\n').encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _text(value):
    return '0' if value == 0 else format(value, 'f')


def _statistics(payload):
    with localcontext(Context(prec=WORK_PRECISION, rounding=ROUND_HALF_EVEN)):
        areas = {p['id']: Decimal(str(p['area_m2'])) for p in payload['scope']['patches']}
        total = sum(areas.values())
        probabilities = {p: Decimal(v) for p,v in payload['prior']['structural_probabilities'].items()}
        no_event = Decimal(1)
        for probability in probabilities.values():
            no_event *= 1-probability
        return dict(structural_column_any_probability=_text(1-no_event),
            structural_expected_positive_positions=_text(sum(probabilities.values())),
            structural_area_weighted_probability=_text(sum(areas[p]*probabilities[p] for p in areas)/total),
            structural_expected_positive_area_m2=_text(sum(areas[p]*probabilities[p] for p in areas)),
            cumulative_structural_hazard=_text(sum(-(1-p).ln() for p in probabilities.values())))


def _hazard_probabilities(areas, risks):
    with localcontext(Context(prec=WORK_PRECISION, rounding=ROUND_HALF_EVEN)):
        intensity = Decimal(2).ln()
        denominator = sum(areas[p]*risks[p] for p in areas)
        quantum = Decimal(1).scaleb(-OUTPUT_DECIMAL_PLACES)
        result = {}
        for pid in sorted(areas):
            hazard = intensity*areas[pid]*risks[pid]/denominator
            probability = (1-(-hazard).exp()).quantize(quantum)
            _require(0 < probability < 1, 'priority mapping erased interior event probability')
            result[pid] = _text(probability)
        return result


def build_engineering_priors(geometry=None):
    """Return a separately frozen world and three agent configurations.

    Only nominal geometry/declared priority bands are read.  No seed, world,
    observation, private fixture, inferred posterior, or selected outcome is
    accepted.  The world uses the structural mapping.  Changing the agent
    variant never changes that world configuration.
    """
    if geometry is None:
        from forensics.sim.h5_model_a_geometry import get_geometry
        geometry = get_geometry()
    source = make_reliable_payload()
    areas = {p['id']: Decimal(str(p['area_m2'])) for p in source['scope']['patches']}
    _require(set(geometry.patches) == set(areas) and len(areas) == 144,
             'engineering mapping requires the unchanged complete 144-position scope')
    zones, _ = column_priority_zones(geometry.surface, geometry.geometry.config)
    _require(zones and all(z['source_kind'] == 'synthetic_geometric_priority' for z in zones),
             'declared geometric priority zones are required')
    risks, rows = {}, []
    for pid in sorted(areas):
        patch = geometry.patches[pid]
        _require(Decimal(str(patch['area_m2'])) == areas[pid], 'public geometry area differs from frozen scope')
        u, v = (Decimal(str(x)) for x in patch['uv_m'])
        membership = []
        for zone in zones:
            u0,u1,v0,v1 = (Decimal(str(x)) for x in zone['bounds_uv_m'])
            if u0 <= u <= u1 and v0 <= v <= v1:
                membership.append(zone['id'])
        # Union membership, not the sum of overlapping engineering bands.
        risks[pid] = Decimal(2 if membership else 1)
        rows.append(dict(patch_id=pid, region_id=patch['region_id'],
            uv_m=list(patch['uv_m']), represented_area_m2=_text(areas[pid]),
            point_in_priority_union=bool(membership), priority_zone_ids=membership,
            relative_risk_density=_text(risks[pid]),
            previous_region_average_overlap=patch['priority_overlap']))
    structural = copy.deepcopy(source)
    structural['prior']['structural_probabilities'] = _hazard_probabilities(areas, risks)
    neutral = copy.deepcopy(source)
    neutral['prior']['structural_probabilities'] = _hazard_probabilities(areas, dict.fromkeys(areas, Decimal(1)))
    misaligned = copy.deepcopy(structural)
    assignments = []
    groups = {}
    for pid,area in areas.items():
        groups.setdefault(area, []).append(pid)
    original = structural['prior']['structural_probabilities']
    target = misaligned['prior']['structural_probabilities']
    for area, ids in sorted(groups.items()):
        ordered = sorted(ids, key=lambda pid: (Decimal(original[pid]), pid))
        for destination, donor in zip(ordered, reversed(ordered)):
            target[destination] = original[donor]
            assignments.append(dict(target_patch_id=destination, donor_patch_id=donor,
                same_area_m2=_text(area), changed_probability=target[destination] != original[destination]))
    agents = dict(structural=structural, area_neutral=neutral, same_area_misaligned=misaligned)
    statistics = {name:_statistics(payload) for name,payload in agents.items()}
    for name,payload in agents.items():
        validate_reliable_payload(payload, world=False)
        unchanged = copy.deepcopy(payload)
        unchanged['prior']['structural_probabilities'] = source['prior']['structural_probabilities']
        _require(unchanged == source, 'pointwise mapping changed a non-spatial field')
        _require(abs(Decimal(statistics[name]['structural_column_any_probability'])-Decimal('.5')) <= TOLERANCE,
                 'the fixed structural column risk changed beyond arithmetic tolerance')
    with localcontext(Context(prec=WORK_PRECISION, rounding=ROUND_HALF_EVEN)):
        for key in ('structural_expected_positive_positions', 'structural_expected_positive_area_m2',
                    'structural_area_weighted_probability'):
            _require(abs(Decimal(statistics['structural'][key])-Decimal(statistics['same_area_misaligned'][key])) <= TOLERANCE,
                     'same-area permutation changed a preserved expectation')
    changed_misaligned = [r['target_patch_id'] for r in assignments if r['changed_probability']]
    _require(changed_misaligned, 'same-area mismatch is an identity on this public geometry')
    _require(len({_digest(v) for v in agents.values()}) == 3, 'three agent controls must be distinct')
    grouped = []
    for area, ids in sorted(groups.items()):
        grouped.append(dict(area_m2=_text(area), positions=len(ids),
            priority_point_count=sum(risks[p] == 2 for p in ids),
            distinct_structural_probabilities=len({original[p] for p in ids})))
    audit = dict(schema_version=VERSION, source_kind='engineering_inspired_synthetic_public_geometry',
        engineering_calibration=False, risk_mapping='one_plus_point_membership_in_priority_union',
        event_semantics='unchanged_fixed_registered_sample_position_B_propositions',
        represented_area_role='existing allocation and evaluation weight; not a new area-event label',
        source_of_priority='existing bridge_scope.column_priority_zones default bands',
        risk_multiplier='existing 1+priority structure with pointwise binary membership, not tuned to outcomes',
        structural_total_hazard='ln(2)', structural_column_any_probability='.5',
        mixture_weight='.5', fallback='unchanged shared Gamma(shape=1,rate=1)',
        complete_scope_positions=144, priority_point_count=sum(r == 2 for r in risks.values()),
        priority_zones=copy.deepcopy(zones), public_point_mapping=rows, equal_area_groups=grouped,
        statistics=statistics, same_area_misalignment_assignments=assignments,
        same_area_changed_positions=len(changed_misaligned),
        world_payload_sha256=_digest(structural), agent_payload_sha256={k:_digest(v) for k,v in agents.items()},
        source_payload_sha256=_digest(source),
        expected_count_and_area_not_claimed_equal_to_legacy_or_neutral=True,
        selection_from_realised_damage=False, observations_generated=False,
        risk_misalignment_is_not_a_claim_every_realised_world_is_wrong=True)
    return dict(world_payload=copy.deepcopy(structural), agent_payloads=agents, audit=audit)


def make_engineering_payload(variant='structural', geometry=None):
    if variant not in VARIANTS:
        raise InputError('unknown engineering prior variant')
    return build_engineering_priors(geometry)['agent_payloads'][variant]


@lru_cache(maxsize=1)
def _approved_prior_texts():
    contract = build_engineering_priors()
    return tuple((name, _canonical(payload['prior'])) for name,payload in contract['agent_payloads'].items())


def validate_engineering_payload(payload, *, world=False):
    """Accept only the frozen new spatial controls under the old core channel."""
    validate_reliable_payload(payload, world=False)
    prior = _canonical(payload['prior'])
    approved = dict(_approved_prior_texts())
    if world:
        if prior != approved['structural']:
            raise OutOfScope('engineering world requires the frozen public pointwise structural mapping')
    elif prior not in approved.values():
        raise OutOfScope('engineering agent requires one of the three frozen pointwise prior controls')
