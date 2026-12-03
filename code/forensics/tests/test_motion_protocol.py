"""Physical-route and cost invariants without environments, worlds or reports."""
import math

import pytest

from forensics.sim.motion_protocol import (
    Polyline, advance_with_budget, navigation_failure_probability,
    navigation_survival_probability, quote_route, travel_time_s,
)


def test_same_physical_route_subdivision_preserves_quote_risk_and_budget_position():
    sparse = Polyline(((0., 0., 0.), (12., 0., 0.)))
    dense = Polyline(tuple((float(x), 0., 0.) for x in range(13)))
    parameters = dict(speed_m_s=2., time_multiplier=1.5, request_cost_s=.4)
    assert quote_route(sparse, **parameters) == quote_route(dense, **parameters)
    assert quote_route(sparse, **parameters).total_cost_s == pytest.approx(9.4)
    for budget in (.1, .4, 2.2, 9.4, 15.):
        first = advance_with_budget(sparse, budget_s=budget, **parameters)
        second = advance_with_budget(dense, budget_s=budget, **parameters)
        assert first.status == second.status
        assert first.position_m == pytest.approx(second.position_m)
        assert first.total_cost_s == pytest.approx(second.total_cost_s)
        assert first.travelled_distance_m == pytest.approx(second.travelled_distance_m)
    cut = advance_with_budget(sparse, budget_s=2.2, **parameters)
    assert cut.position_m == pytest.approx((2.4, 0., 0.))
    assert cut.status == "budget_exhausted"
    assert cut.remaining_budget_s == pytest.approx(0.)
    # Test-only rates exercise a mathematical identity, not an approved setting.
    for hazard in (0., .17):
        whole = navigation_survival_probability(sparse.length_m, profile="stress", hazard_per_m=hazard)
        parts = math.prod(navigation_survival_probability(length, profile="stress", hazard_per_m=hazard)
                          for length in dense.segment_lengths_m)
        assert whole == pytest.approx(parts)


def test_turning_route_interpolates_arc_length_instead_of_endpoint_chord():
    route = Polyline(((0, 0, 0), (3, 0, 0), (3, 4, 0)))
    assert route.length_m == 7
    assert route.position_at(3) == (3., 0., 0.)
    assert route.position_at(5) == pytest.approx((3, 2, 0))
    result = advance_with_budget(route, budget_s=6., request_cost_s=1., speed_m_s=1., time_multiplier=1.)
    assert result.position_m == pytest.approx((3, 2, 0))
    assert result.remaining_route_distance_m == pytest.approx(2.)
    assert result.request_cost_s == 1.
    assert result.movement_cost_s == 5.


def test_turning_route_subdivision_preserves_external_physical_stop():
    first = Polyline(((0, 0, 0), (3, 0, 0), (3, 4, 0)))
    second = Polyline(((0, 0, 0), (1, 0, 0), (3, 0, 0), (3, 1, 0), (3, 4, 0)))
    args = dict(budget_s=20., request_cost_s=.7, speed_m_s=2., time_multiplier=2., external_stop_distance_m=5.)
    a, b = advance_with_budget(first, **args), advance_with_budget(second, **args)
    assert a == b
    assert a.status == "external_stop"
    assert a.position_m == (3., 2., 0.)
    assert a.total_cost_s == pytest.approx(5.7)
    assert a.remaining_budget_s == pytest.approx(14.3)
    args['budget_s'] = 2.7
    cut = advance_with_budget(first, **args)
    assert cut.status == "budget_exhausted"
    assert cut.position_m == pytest.approx((2, 0, 0))


@pytest.mark.parametrize("points", [((2, -1, 4),), ((2, -1, 4), (2, -1, 4))])
def test_zero_length_is_a_known_route_and_does_not_consume_movement(points):
    route = Polyline(points)
    result = advance_with_budget(route, budget_s=.3, request_cost_s=.3, speed_m_s=1., time_multiplier=1.)
    assert result.status == "reached_goal"
    assert result.position_m == (2., -1., 4.)
    assert result.movement_cost_s == 0
    assert result.total_cost_s == .3
    assert navigation_failure_probability(0, profile="stress", hazard_per_m=.7) == 0


def test_no_path_and_unfunded_request_preserve_distinct_semantics():
    args = dict(speed_m_s=1., time_multiplier=1., request_cost_s=.5)
    no_path = advance_with_budget(None, budget_s=2., **args)
    assert no_path.status == "no_known_path"
    assert no_path.position_m is None
    assert no_path.total_cost_s == .5
    assert no_path.remaining_budget_s == 1.5
    route = Polyline(((0, 0, 0), (1, 0, 0)))
    for value in (None, route):
        result = advance_with_budget(value, budget_s=.4, **args)
        assert result.status == "request_not_started"
        assert result.total_cost_s == 0
        assert result.remaining_budget_s == .4
        assert result.travelled_distance_m == 0
    assert advance_with_budget(route, budget_s=.4, **args).position_m == (0., 0., 0.)


def test_endpoints_duplicate_points_and_zero_fee_request():
    route = Polyline(((0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)))
    assert route.position_at(0) == (0., 0., 0.)
    assert route.position_at(1) == (1., 0., 0.)
    assert route.position_at(.5) == (.5, 0., 0.)
    args = dict(budget_s=1., request_cost_s=0., speed_m_s=1., time_multiplier=1.)
    assert advance_with_budget(route, **args).status == "reached_goal"
    stopped = advance_with_budget(route, external_stop_distance_m=1., **args)
    assert stopped.status == "external_stop"
    assert stopped.position_m == route.points[-1]


def test_core_and_stress_probability_boundaries_are_explicit():
    for distance in (0., 1., 1e6):
        assert navigation_survival_probability(distance, profile="core") == 1.
        assert navigation_failure_probability(distance, profile="core") == 0.
    assert navigation_failure_probability(1e-12, profile="stress", hazard_per_m=1e-12) == pytest.approx(1e-24, rel=1e-12, abs=0.)
    assert navigation_survival_probability(1e308, profile="stress", hazard_per_m=1e308) == 0.
    assert navigation_failure_probability(1e308, profile="stress", hazard_per_m=1e308) == 1.
    for kwargs in ({'profile': 'stress'}, {'profile': 'core', 'hazard_per_m': 0.},
                   {'profile': True}, {'profile': 'legacy'}):
        with pytest.raises(ValueError):
            navigation_survival_probability(1., **kwargs)


@pytest.mark.parametrize("points", [(), None, True, 'abc', ((0, 0),), ((0, 0, 0, 0),),
    ((0, False, 0),), ((0, math.nan, 0),), ((0, math.inf, 0),), ((0, '1', 0),),
    ((-1e308, 0, 0), (1e308, 0, 0))])
def test_bad_paths_are_rejected(points):
    with pytest.raises(ValueError):
        Polyline(points)


@pytest.mark.parametrize("bad", [True, False, -1., math.nan, math.inf, -math.inf, '1'])
def test_nonnegative_numeric_arguments_reject_bad_values(bad):
    route = Polyline(((0, 0, 0), (2, 0, 0)))
    with pytest.raises(ValueError):
        route.position_at(bad)
    with pytest.raises(ValueError):
        navigation_failure_probability(bad, profile="core")
    with pytest.raises(ValueError):
        navigation_failure_probability(1., profile="stress", hazard_per_m=bad)
    valid = dict(budget_s=3., speed_m_s=1., time_multiplier=1., request_cost_s=.2)
    for field in valid:
        with pytest.raises(ValueError):
            advance_with_budget(route, **{**valid, field: bad})
    with pytest.raises(ValueError):
        advance_with_budget(route, external_stop_distance_m=bad, **valid)


def test_invalid_bounds_and_unrepresentable_costs_are_rejected():
    route = Polyline(((0, 0, 0), (2, 0, 0)))
    for distance in (2.1,):
        with pytest.raises(ValueError):
            route.position_at(distance)
    valid = dict(budget_s=3., speed_m_s=1., time_multiplier=1., request_cost_s=.2)
    for field in ('speed_m_s', 'time_multiplier'):
        with pytest.raises(ValueError):
            advance_with_budget(route, **{**valid, field: 0.})
    for value, stop in ((None, 0.), (route, 3.)):
        with pytest.raises(ValueError):
            advance_with_budget(value, external_stop_distance_m=stop, **valid)
    with pytest.raises(ValueError):
        travel_time_s(1e308, speed_m_s=1., time_multiplier=2.)
    with pytest.raises(ValueError):
        travel_time_s(1e-300, speed_m_s=1e300, time_multiplier=1.)
    with pytest.raises(ValueError):
        quote_route(None, speed_m_s=1., time_multiplier=1., request_cost_s=0.)


def test_required_cost_parameters_are_not_silently_defaulted():
    route = Polyline(((0, 0, 0),))
    with pytest.raises(TypeError):
        quote_route(route)
    with pytest.raises(TypeError):
        advance_with_budget(route, budget_s=1.)
    with pytest.raises(TypeError):
        advance_with_budget(route, budget_s=1., speed_m_s=1., time_multiplier=1.,
                            request_cost_s=0., profile='stress')
