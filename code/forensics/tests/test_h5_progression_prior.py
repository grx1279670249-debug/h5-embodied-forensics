"""WP1 T1–T5, T7–T9 on registered public P2 geometry, plus repeated-capture controls."""
import builtins
import io
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from forensics.inference.h5_engineering_prior import make_engineering_payload
from forensics.inference.h5_prior_trust import ColumnPriorTrust
from forensics.inference.h5_progression_physics import build_node_table, hinge_weights, load_config, p2_geometry
from forensics.inference.h5_progression_prior import ProgressionPriorTrust, create_progression_belief
from forensics.inference.h5_surface_evidence import SurfaceChannel, SurfaceReport, VERSION
from forensics.policies.h5_column_stop import ColumnStopper
from forensics.scripts.progression_examples import cardinal_pair as face_pair


NEAR = (VERSION, .9, (7, 1, 4), (511, 73, 292))
CUE = SurfaceReport(511, 'seen', 7, 'cue')


@pytest.fixture(scope='module')
def cfg():
    return load_config('agent')


@pytest.fixture(scope='module')
def zones():
    return p2_geometry()


@pytest.fixture(scope='module')
def table(zones, cfg):
    return build_node_table(zones, cfg)


@pytest.fixture(scope='module')
def channel():
    return SurfaceChannel(.55, .5, .04, .5, .75, .18, .1, .9, .02, .1, .8, .1, .85, .55, .55, .9, .95)


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


def test_t1_calibrated_whole_column(table):
    result = ProgressionPriorTrust(table).snapshot(include_branches=True)
    for law in (result['adaptive'], result['fixed'], *result['branches'].values()):
        assert abs(law['any'] - .5) <= 1e-6


def test_t2_hinge_allocation_and_zero_outside(table, zones):
    p = table.params
    for d, origin, sign in [('T', 0., 1), ('T', p['height'], -1), ('L', 0., 1)]:
        lengths = np.array([p['lp'][d], min(2*p['lp'][d], p['spall_max_length'])])
        allocation = hinge_weights(zones, d, origin, sign, lengths)
        np.testing.assert_allclose(allocation.sum(axis=1), 1., atol=1e-14, rtol=0)
    for phi in ('T', 'B', 'L'):
        active = [('L', 0., 1)] if phi != 'T' else []
        if phi != 'L':
            active += [('T', 0., 1), ('T', p['height'], -1)]
        for kind, probability in [('bb', table.p_B), ('sp', table.p_Sprime)]:
            def inside(z, d, origin, sign):
                length = p['lp'][d] if kind == 'bb' else min(2*p['lp'][d], p['spall_max_length'])
                lo, hi = sorted([origin, origin + sign*length])
                return min(hi, z.v1) > max(lo, z.v0)
            outside = [i for i, z in enumerate(zones) if not any(inside(z, *h) for h in active)]
            assert outside
            assert np.all(probability[table.direction == phi][:, outside] == 0.)


def test_t3_seen_propagates_and_unknown_is_bit_identical(table, zones):
    pid = face_pair(zones, 'bottom', 'y')[0]
    i = table.patch_ids.index(pid)
    neighbors = [j for j, p in enumerate(zones) if p.v0 < table.params['lp']['T']
                 and abs(math.remainder((p.angle0+p.angle1)/2 - math.pi/2, 2*math.pi)) <= math.pi/4 + 1e-12]
    assert i in neighbors and len(neighbors) > 1
    state = ProgressionPriorTrust(table)
    before = state.snapshot()
    for root, q, label in [('1', 1., 'unknown'), ('2', .299, 'seen')]:
        assert not state.apply_far(root, pid, q, label)
        same(state.snapshot(), before)
    state.apply_far('3', pid, .6, 'seen')
    seen = state.snapshot()
    for method in ('fixed', 'adaptive'):
        assert np.all(seen[method]['patch'][neighbors] >= before[method]['patch'][neighbors])
        assert seen[method]['patch'][i] > before[method]['patch'][i]
    negative = ProgressionPriorTrust(table)
    negative.apply_far('4', pid, .6, 'not_seen')
    assert negative.snapshot()['adaptive']['patch'][i] < before['adaptive']['patch'][i]


def test_t4_shared_spall_repeats_and_exposed_joint(table, zones):
    state = ProgressionPriorTrust(table)
    pid = face_pair(zones, 'bottom', 'y')[0]
    i = state.positions[pid]
    def inspect():
        result = state.snapshot(include_branches=True)
        for law in (*result['branches'].values(), result['adaptive'], result['fixed']):
            assert np.all(law['spall'] >= law['patch'] - 1e-14)
            assert np.all(law['joint_exposed'] <= law['patch'] + 1e-14)
        return result['branches']['structural']
    prior = inspect()
    for root in ('first', 'second'):
        state.apply_far(root, pid, .75, 'seen')
    post = inspect()
    evidence = prior['spall'][i]*.85**2 + (1-prior['spall'][i])*.05**2
    # A true buckling always emits the spalled-surface law, including repeats.
    assert post['patch'][i] == pytest.approx(prior['patch'][i]*.85**2/evidence)
    assert post['spall'][i] == pytest.approx(prior['spall'][i]*.85**2/evidence)


@pytest.mark.parametrize('mu', [.20, .25])
def test_t5_top_y_supports_transverse_direction(table, zones, cfg, mu):
    table = table if cfg['bearing_mu_d'] == mu else build_node_table(zones, dict(cfg, bearing_mu_d=mu))
    state = ProgressionPriorTrust(table)
    prior = state.snapshot()['direction']
    state.apply_far('top', face_pair(zones, 'top', 'y')[0], .8, 'seen')
    assert state.snapshot()['direction']['T'] > prior['T']


@pytest.mark.parametrize('mu', [.20, .25])
def test_t5_bottom_x_reports_support_longitudinal_direction(table, zones, cfg, mu):
    table = table if cfg['bearing_mu_d'] == mu else build_node_table(zones, dict(cfg, bearing_mu_d=mu))
    state = ProgressionPriorTrust(table)
    prior = state.snapshot()['direction']
    for i, pid in enumerate(face_pair(zones, 'bottom', 'x')):
        state.apply_far(f'bottom{i}', pid, .8, 'seen')
    assert state.snapshot()['direction']['L'] > prior['L']


def test_t5_any_longitudinal_buckling_bounded_by_sliding_cap(table):
    long_nodes = table.p_B[table.direction == 'L']
    bound = ndtr(math.log(table.params['theta_cap']/table.params['theta_bb']['L']) / table.params['beta_bb']['L'])
    assert np.max(-np.expm1(np.log1p(-long_nodes).sum(axis=1))) <= bound + 1e-14


def test_t7_junction_buckling_evidence_reduces_trust(table, channel, zones):
    state = ProgressionPriorTrust(table, channel)
    tie = table.params['tie_bounds'][0]
    z = min((z for z in zones if z.v1 <= tie + 1e-10), key=lambda z: abs(tie-z.v1))
    assert np.all(table.p_B[:, state.positions[z.patch_id]] == 0.)
    before = state.snapshot()['adaptive']['trust']
    state.apply('near-junction', z.patch_id, NEAR, CUE)
    assert state.snapshot()['adaptive']['trust'] < before


def test_t8_exact_frozen_control(cfg, channel, zones):
    payload = make_engineering_payload()
    baseline = ColumnPriorTrust({k: float(v) for k, v in payload['prior']['structural_probabilities'].items()},
                                {p['id']: float(p['area_m2']) for p in payload['scope']['patches']}, channel)
    control = create_progression_belief(zones, dict(cfg, propagation=False), channel)
    pid = baseline.ids[0]
    same(baseline.snapshot(), control.snapshot())
    control.apply_far('far-alone', pid, 1., 'seen')
    for root in ('one', 'two'):
        for state in (baseline, control):
            state.apply(root, pid, NEAR, CUE)
        same(baseline.snapshot(include_branches=True), control.snapshot(include_branches=True))


def test_t9_inference_paths_and_capture_boundary(monkeypatch, zones, cfg, channel):
    def guard(opener):
        def open_public(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and 'private' in Path(path).parts:
                pytest.fail(f'inference tried to open {path}')
            return opener(path, *args, **kwargs)
        return open_public
    monkeypatch.setattr(io, 'open', guard(io.open))
    monkeypatch.setattr(builtins, 'open', guard(builtins.open))
    state = create_progression_belief(zones, cfg, channel)
    patch = state.ids[0]
    row = dict(schema='far_spall.v1', patch_id=patch, quality=.7, report='seen', capture_id='one')
    assert state.apply_far_record(row)
    assert not state.apply_far_record(row)
    before = state.snapshot()
    for altered in (dict(row, private_truth=True), dict(row, quality=.9), dict(row, report='not_seen')):
        with pytest.raises(ValueError):
            state.apply_far_record(altered)
    with pytest.raises(ValueError):
        state.apply('one', patch, NEAR, CUE)
    same(state.snapshot(), before)


def test_joint_stopping_entry_and_independent_repeats(zones, table, channel, cfg):
    pid = face_pair(zones, 'bottom', 'y')[0]
    stoppers = [ColumnStopper.from_progression(method, zones, cfg, channel, table=table)
                for method in ('h5', 'independent', 'fixed')]
    first, second = [], []
    for state in stoppers:
        assert state.observe_far(dict(schema='far_spall.v1', patch_id=pid, quality=1., report='seen', capture_id='far')) is None
        first.append(state.observe('near1', pid, 'left', NEAR, CUE.to_wire())['score'])
        second.append(state.observe('near2', pid, 'left', NEAR, CUE.to_wire())['score'])
    assert first[0] == pytest.approx(first[1], abs=1e-12)
    assert abs(second[0] - second[1]) > 1e-6


def test_stage_b_and_paired_column_conditioning(zones, cfg, channel):
    table = build_node_table(p2_geometry(('P2_C1','P2_C2')), dict(cfg, exposure_coupling='B', quad_order=25))
    state = ProgressionPriorTrust(table, channel)
    before = state.snapshot()
    assert len(before['adaptive']['column_any']) == 2
    np.testing.assert_allclose(before['adaptive']['joint_exposed'], .85*before['adaptive']['patch'])
    state.apply_far('far-c1', face_pair(zones, 'bottom', 'y')[0], .9, 'seen')
    assert state.snapshot()['adaptive']['column_any']['P2_C2'] > before['adaptive']['column_any']['P2_C2']


def test_legacy_two_column_control_is_exactly_two_frozen_columns(zones, cfg, channel):
    off = dict(cfg, propagation=False)
    pair = create_progression_belief(p2_geometry(('P2_C1','P2_C2')), off, channel)
    singles = {c: create_progression_belief(p2_geometry((c,)), off, channel) for c in ('P2_C1','P2_C2')}
    patch = zones[0].patch_id
    pair.apply('c1', patch, NEAR, CUE)
    singles['P2_C1'].apply('c1', patch, NEAR, CUE)
    with pytest.raises(ValueError):
        pair.apply_far('c1', patch.replace('P2_C1','P2_C2'), .7, 'seen')
    result = pair.snapshot()
    for c, single in singles.items():
        rows = [pair.positions[p] for p in single.ids]
        for method in ('fixed','adaptive'):
            expected = single.snapshot()[method]
            np.testing.assert_array_equal(result[method]['patch'][rows], expected['patch'])
            assert result[method]['column_any'][c] == expected['any']
            assert result[method]['trust'][c] == expected['trust']


def test_joint_and_ordinary_agree_on_exposed_probability_after_one_capture(table, zones, channel):
    states = [ProgressionPriorTrust(table, channel, ordinary=b) for b in (False,True)]
    patch = face_pair(zones, 'bottom', 'y')[0]
    i = states[0].positions[patch]
    for state in states:
        state.apply('new',patch,NEAR,CUE)
    a, b = [state.snapshot()['adaptive'] for state in states]
    assert a['joint_exposed'][i] == pytest.approx(b['joint_exposed'][i])
    assert a['joint_exposed'][i] > a['patch'][i] * channel.exposure


def test_stage_a_registered_exposure_overrides_archived_damage_relation(table, channel):
    from dataclasses import replace
    historical = replace(channel, exposure_if_buckled=.70, exposure_if_not_buckled=.40)
    regular = ProgressionPriorTrust(table, channel)
    supplied = ProgressionPriorTrust(table, historical)
    for state in (regular, supplied):
        state.apply('one', state.ids[0], NEAR, CUE)
    same(regular.snapshot(), supplied.snapshot())


def test_t3_same_hinge_seen_report_never_lowers_another_compression_face_zone(table):
    from forensics.scripts.progression_examples import _face_monotonicity
    for method, diagnostics in _face_monotonicity(table).items():
        assert diagnostics['by_report']['seen']['wrong_sign'] == 0, (method, diagnostics['largest_violation'])
