"""Capture-channel and exact-support boundaries of the private Q sampler."""
import copy
import json
import math
from pathlib import Path

import pytest

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.sim.h5_condition_world import ConditionWorld, DEFAULT_MODEL, Q_OUTCOMES
from forensics.sim.h5_reference_world import ReferenceWorld


P = 'P2_C1:shell:r00:s1_1'
P2 = 'P2_C1:shell:r00:s2_1'


def _base():
    path = Path(__file__).resolve().parents[1] / 'fixtures/h5_offline_v1/public/case_0001.json'
    result = json.loads(path.read_text())
    result['reports'] = []
    return result


def _world(model=None):
    return ConditionWorld(_base(), 29100, condition_model=model,
                          cell_overrides={pid: {'b': False, 'e': True, 'm': False}
                                          for pid in (P, P2)},
                          source_degraded_override=False)


def _observe(world, channel, capture, pid=P, quality='.81', **kwargs):
    method = world.observe if channel == 'V' else world.observe_condition
    return method(capture, pid, quality, **kwargs)


@pytest.mark.parametrize('first,second', (('V', 'Q'), ('Q', 'V')))
@pytest.mark.parametrize('other_target', (P, P2))
def test_capture_is_locked_to_one_channel_across_all_targets(first, second, other_target):
    world = _world()
    _observe(world, first, 'capture', P)
    before = world.snapshot()
    with pytest.raises(OutOfScope, match='both V and Q'):
        _observe(world, second, 'capture', other_target)
    assert world.snapshot() == before
    assert before['capture_channels'] == {'capture': first}


@pytest.mark.parametrize('channel', ('V', 'Q'))
def test_same_channel_multiple_targets_and_reprocessing_reuse_original_reports(channel):
    world = _world()
    first = _observe(world, channel, 'capture', P)
    second = _observe(world, channel, 'capture', P2, '.82')
    before = world.snapshot()
    assert _observe(world, channel, 'capture', P) == first
    assert _observe(world, channel, 'capture', P2, '.82') == second
    assert world.snapshot() == before
    first['external_mutation'] = 'must not enter cache'
    assert 'external_mutation' not in _observe(world, channel, 'capture', P)
    with pytest.raises(InputError):
        _observe(world, channel, 'capture', P, '.83')
    assert world.snapshot() == before


def test_distinct_captures_can_use_different_channels_without_resetting_world():
    world = _world()
    before = world.snapshot()
    world.observe('visual_capture', P, '.81')
    world.observe_condition('condition_capture', P, '.81')
    after = world.snapshot()
    assert after['cells'] == before['cells']
    assert after['source_degraded'] == before['source_degraded']
    assert after['capture_channels'] == {'visual_capture': 'V', 'condition_capture': 'Q'}


@pytest.mark.parametrize('channel', ('V', 'Q'))
@pytest.mark.parametrize('capture,pid', (('', P), ('   ', P), ('cap', ''), ('cap', '  ')))
def test_empty_or_blank_identity_is_rejected_before_sampling(channel, capture, pid):
    world = _world()
    before = world.snapshot()
    with pytest.raises(InputError):
        _observe(world, channel, capture, pid)
    assert world.snapshot() == before


@pytest.mark.parametrize('first,second', (('V', 'Q'), ('Q', 'V')))
def test_unsampled_invalid_attempt_does_not_claim_a_capture(first, second):
    world = _world()
    with pytest.raises(OutOfScope):
        _observe(world, first, 'capture', P, '.79')
    assert world.snapshot()['capture_channels'] == {}
    _observe(world, second, 'capture')
    assert world.snapshot()['capture_channels'] == {'capture': second}


@pytest.mark.parametrize('row', (
    ['.5', '1e-20', '.49999999999999999999'],
    ['.5', '.49999999999999999999', '1e-20'],
))
def test_valid_decimal_row_with_collapsed_float_interval_is_rejected(row):
    model = copy.deepcopy(DEFAULT_MODEL)
    model['base_table']['normal']['eligible'] = row
    with pytest.raises(InputError, match='support'):
        _world(model)


@pytest.mark.parametrize('row', (
    ['.5', '1e-200', '.5'],
    ['1', '1e-200', '0'],
))
def test_decimal_roundoff_cannot_hide_a_positive_extra_probability(row):
    model = copy.deepcopy(DEFAULT_MODEL)
    model['base_table']['normal']['eligible'] = row
    with pytest.raises(InputError, match='sum exactly'):
        _world(model)


@pytest.mark.parametrize('row,expected', (
    (['0', '.5', '.5'], ('opposes_condition', 'unresolved')),
    (['.5', '0', '.5'], ('supports_condition', 'unresolved')),
    (['.5', '.5', '0'], ('supports_condition', 'opposes_condition')),
))
def test_zero_categories_get_no_spurious_sampling_interval(row, expected):
    model = copy.deepcopy(DEFAULT_MODEL)
    model['base_table']['normal']['eligible'] = row
    world = _world(model)
    results = [world.observe_condition(f'cap{i}', P, '.81', uniform_overrides={'classification': u})
               ['condition_outcome'] for i, u in enumerate((.25, .75))]
    assert results == list(expected)
    zero_category = Q_OUTCOMES[next(i for i, p in enumerate(row) if p == '0')]
    for i, u in enumerate((0., .5, math.nextafter(1., 0.))):
        result = world.observe_condition(f'edge{i}', P, '.81', uniform_overrides={'classification': u})
        assert result['condition_outcome'] != zero_category


def test_half_open_cdf_intervals_use_exact_declared_boundaries():
    world = _world()
    values = (0., math.nextafter(.8, 0.), .8, math.nextafter(.9, 0.), .9, math.nextafter(1., 0.))
    expected = ('supports_condition', 'supports_condition', 'opposes_condition',
                'opposes_condition', 'unresolved', 'unresolved')
    for i, (u, outcome) in enumerate(zip(values, expected)):
        report = world.observe_condition(f'cap{i}', P, '.81', uniform_overrides={'classification': u})
        assert report['condition_outcome'] == outcome
    assert all(row['stages']['classification']['cdf_boundaries'] == [.8, .9]
               for row in world.snapshot()['condition_observations'])


@pytest.mark.parametrize('uniform', (True, -0.1, 1., float('inf'), float('nan')))
def test_invalid_private_uniforms_do_not_create_measurements_or_claim_captures(uniform):
    world = _world()
    before = world.snapshot()
    with pytest.raises(InputError):
        world.observe_condition('cap', P, '.81', uniform_overrides={'classification': uniform})
    assert world.snapshot() == before


def test_visual_results_remain_identical_to_untouched_reference_world():
    settings = dict(cell_overrides={pid: {'b': False, 'e': True, 'm': False} for pid in (P, P2)},
                    source_degraded_override=False)
    reference = ReferenceWorld(_base(), 29100, **settings)
    world = ConditionWorld(_base(), 29100, **settings)
    for pid in (P, P2):
        assert world.observe('cap', pid, '.81') == reference.observe('cap', pid, '.81')
    assert world.snapshot()['observation_audits'] == reference.snapshot()['observation_audits']
