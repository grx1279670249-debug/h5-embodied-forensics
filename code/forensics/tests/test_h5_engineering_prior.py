"""Independent public arithmetic and intervention boundaries; no world sampling."""
from copy import deepcopy
from decimal import Decimal, localcontext

import pytest

from forensics.inference.h5_contract import OutOfScope
from forensics.inference.h5_engineering_prior import (
    VARIANTS, build_engineering_priors, make_engineering_payload, validate_engineering_payload,
)
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_reliable_core_world import make_reliable_payload, validate_reliable_payload


@pytest.fixture(scope='module')
def contract():
    return build_engineering_priors()


def test_public_point_membership_matches_literal_declared_height_bands(contract):
    g=get_geometry()
    bottom=g.surface.frame.origin[2]
    top=bottom+g.surface.height
    cfg=g.geometry.config
    center=max(cfg.tie_beam_levels_m)
    intervals=[(bottom,bottom+1.),(top-.5,top),
               (center-cfg.tie_beam_height_m/2-.25,center+cfg.tie_beam_height_m/2+.25)]
    mapping=contract['audit']['public_point_mapping']
    assert len(mapping)==144
    for row in mapping:
        z=bottom+row['uv_m'][1]
        expected=any(a<=z<=b for a,b in intervals)
        assert row['point_in_priority_union'] is expected
        assert Decimal(row['relative_risk_density'])==1+int(expected)
    assert sum(r['point_in_priority_union'] for r in mapping)==84
    assert any(g['distinct_structural_probabilities']>1 for g in contract['audit']['equal_area_groups'])
    assert contract['audit']['event_semantics']=='unchanged_fixed_registered_sample_position_B_propositions'
    assert not contract['audit']['engineering_calibration']


@pytest.mark.parametrize('variant',VARIANTS)
def test_probability_formula_preserves_column_risk_at_independent_precision(contract,variant):
    payload=contract['agent_payloads'][variant]
    with localcontext() as ctx:
        ctx.prec=110
        survival=Decimal(1)
        for value in payload['prior']['structural_probabilities'].values():
            survival*=1-Decimal(value)
        assert abs(survival-Decimal('.5'))<Decimal('1e-100')
    validate_engineering_payload(payload)


def test_pointwise_hazard_ratios_and_neutral_density(contract):
    area={p['id']:Decimal(p['area_m2']) for p in contract['world_payload']['scope']['patches']}
    risk={r['patch_id']:Decimal(r['relative_risk_density']) for r in contract['audit']['public_point_mapping']}
    with localcontext() as ctx:
        ctx.prec=110
        h=Decimal(2).ln()
        for variant in ('structural','area_neutral'):
            multipliers=risk if variant=='structural' else dict.fromkeys(area,Decimal(1))
            denom=sum(area[p]*multipliers[p] for p in area)
            ps=contract['agent_payloads'][variant]['prior']['structural_probabilities']
            for pid in area:
                actual=-(1-Decimal(ps[pid])).ln()
                expected=h*area[pid]*multipliers[pid]/denom
                assert abs(actual-expected)<Decimal('1e-100')


def test_same_area_misalignment_changes_locations_without_count_or_area_confound(contract):
    a=contract['agent_payloads']['structural'];b=contract['agent_payloads']['same_area_misaligned']
    pa,pb=a['prior']['structural_probabilities'],b['prior']['structural_probabilities']
    areas={p['id']:Decimal(p['area_m2']) for p in a['scope']['patches']}
    assert sorted(pa.values())==sorted(pb.values())
    for area in set(areas.values()):
        ids=[p for p in areas if areas[p]==area]
        assert sorted(pa[p] for p in ids)==sorted(pb[p] for p in ids)
    assert contract['audit']['same_area_changed_positions']==24
    assert sum(pa[p]!=pb[p] for p in pa)==24
    audit=contract['audit']['statistics']
    with localcontext() as ctx:
        ctx.prec=110
        for key in ('structural_expected_positive_positions','structural_expected_positive_area_m2',
                    'structural_area_weighted_probability'):
            assert abs(Decimal(audit['structural'][key])-Decimal(audit['same_area_misaligned'][key]))<Decimal('1e-100')


def test_only_spatial_prior_changes_and_outputs_are_detached(contract):
    old=make_reliable_payload()
    for variant in VARIANTS:
        actual=deepcopy(contract['agent_payloads'][variant])
        actual['prior']['structural_probabilities']=old['prior']['structural_probabilities']
        assert actual==old
    changed=make_engineering_payload()
    changed['prior']['structural_probabilities'].clear()
    assert len(make_engineering_payload()['prior']['structural_probabilities'])==144
    assert contract['world_payload']==contract['agent_payloads']['structural']
    assert contract['world_payload'] is not contract['agent_payloads']['structural']


def test_new_world_validation_does_not_relax_legacy_world_gate(contract):
    validate_reliable_payload(make_reliable_payload(),world=True)
    with pytest.raises(OutOfScope):validate_reliable_payload(contract['world_payload'],world=True)
    validate_engineering_payload(contract['world_payload'],world=True)
    for variant in ('area_neutral','same_area_misaligned'):
        with pytest.raises(OutOfScope):validate_engineering_payload(contract['agent_payloads'][variant],world=True)


def test_unknown_agent_intervention_and_truth_arguments_are_rejected(contract):
    bad=deepcopy(contract['world_payload'])
    pid=sorted(bad['prior']['structural_probabilities'])[0]
    bad['prior']['structural_probabilities'][pid]='0.01'
    with pytest.raises(OutOfScope):validate_engineering_payload(bad)
    with pytest.raises(TypeError):build_engineering_priors(seed=0)
    with pytest.raises(TypeError):build_engineering_priors(world={'cells':{}})
