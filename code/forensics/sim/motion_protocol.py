"""Pure mathematics for a future distance-based motion protocol.

This module is not an environment, collision detector, or sampling process. It
does not generate a world, observation, report, or posterior. All costs and
platform parameters are explicit inputs. ``advance_with_budget`` describes only
deterministic core motion, with no additional random navigation failure.

Stress survival probabilities are mathematical queries only: their existence
does not define an executable stress protocol. Event location, costs after a
failure, recovery, and retry semantics must be bound separately before use.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math


Point3 = tuple[float, float, float]


def _number(value: object, name: str, *, minimum: float | None = None,
            positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, not bool")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return number


def _finite_sum(values, name: str) -> float:
    try:
        result = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{name} is not representable as a finite float") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} is not representable as a finite float")
    return result


@dataclass(frozen=True)
class Polyline:
    """An ordered 3-D physical route in metres, independent of graph edge IDs.

    One point denotes a valid zero-distance route. Consecutive repeated points
    are allowed and add no distance or fee. An empty path is invalid; use
    ``route=None`` in ``advance_with_budget`` for no known path.
    """

    points: tuple[Point3, ...]
    segment_lengths_m: tuple[float, ...] = field(init=False)
    length_m: float = field(init=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.points, Sequence)
                or isinstance(self.points, (str, bytes)) or not self.points):
            raise ValueError("a polyline needs at least one 3-D point")
        points = []
        for index, point in enumerate(self.points):
            if (not isinstance(point, Sequence) or isinstance(point, (str, bytes))
                    or len(point) != 3):
                raise ValueError(f"point {index} must contain exactly three coordinates")
            points.append(tuple(_number(value, f"point {index} coordinate {axis}")
                                for axis, value in enumerate(point)))
        lengths = tuple(math.dist(first, last) for first, last in zip(points, points[1:]))
        length = _finite_sum(lengths, "route length")
        object.__setattr__(self, "points", tuple(points))
        object.__setattr__(self, "segment_lengths_m", lengths)
        object.__setattr__(self, "length_m", length)

    def position_at(self, distance_m: float) -> Point3:
        """Locate a physical arc length; do not snap to a preceding graph node."""
        distance = _number(distance_m, "distance_m", minimum=0.)
        if distance > self.length_m:
            raise ValueError("distance_m exceeds the route length")
        if distance == 0:
            return self.points[0]
        if distance == self.length_m:
            return self.points[-1]
        remaining = distance
        for first, last, length in zip(self.points, self.points[1:], self.segment_lengths_m):
            if length == 0:
                continue
            if remaining <= length:
                fraction = remaining / length
                # Convex combination avoids overflowing last - first.
                return tuple((1. - fraction) * a + fraction * b for a, b in zip(first, last))
            remaining -= length
        # A final positive residual can only be rounding of cumulative lengths.
        return self.points[-1]


def _route(route: object) -> Polyline:
    if not isinstance(route, Polyline):
        raise ValueError("route must be a Polyline")
    return route


def travel_time_s(distance_m: float, *, speed_m_s: float, time_multiplier: float) -> float:
    """Synthetic travel seconds; no request, sensing, or per-edge fee is added."""
    distance = _number(distance_m, "distance_m", minimum=0.)
    speed = _number(speed_m_s, "speed_m_s", positive=True)
    multiplier = _number(time_multiplier, "time_multiplier", positive=True)
    result = distance / speed * multiplier
    if not math.isfinite(result) or (distance > 0 and result == 0):
        raise ValueError("travel time is not representable as a positive finite float")
    return result


@dataclass(frozen=True)
class RouteQuote:
    distance_m: float
    request_cost_s: float
    movement_cost_s: float
    total_cost_s: float


def quote_route(route: Polyline, *, speed_m_s: float, time_multiplier: float,
                request_cost_s: float) -> RouteQuote:
    """Quote one successful request and movement, excluding observation stages."""
    route = _route(route)
    request = _number(request_cost_s, "request_cost_s", minimum=0.)
    movement = travel_time_s(route.length_m, speed_m_s=speed_m_s,
                             time_multiplier=time_multiplier)
    return RouteQuote(route.length_m, request, movement,
                      _finite_sum((request, movement), "total cost"))


@dataclass(frozen=True)
class MotionAdvance:
    status: str
    position_m: Point3 | None
    travelled_distance_m: float
    remaining_route_distance_m: float | None
    request_cost_s: float
    movement_cost_s: float
    total_cost_s: float
    remaining_budget_s: float


def advance_with_budget(route: Polyline | None, *, budget_s: float,
                        speed_m_s: float, time_multiplier: float,
                        request_cost_s: float,
                        external_stop_distance_m: float | None = None) -> MotionAdvance:
    """Deterministic core movement with continuous distance-based budget cutoff.

    A request is atomic: if its full explicit fee cannot be paid, nothing starts
    and nothing is charged. After payment, ``None`` yields ``no_known_path``;
    a zero-length Polyline reaches its goal without a movement charge.

    An external geometry/execution adapter may provide a *safe stopping arc
    length*, not an edge index. This function merely honours that bound. It does
    not detect an obstacle, determine contact clearance, or reveal hidden maps.
    Reaching the bound reports ``external_stop`` (including at the endpoint);
    exhausting the budget earlier reports ``budget_exhausted``. The paid request
    fee and actual movement time are retained. No camera stages are executed.

    This API has no stress profile: probability alone is insufficient to specify
    failure position, incurred costs, recovery, or repeat attempts.
    """
    budget = _number(budget_s, "budget_s", minimum=0.)
    request = _number(request_cost_s, "request_cost_s", minimum=0.)
    speed = _number(speed_m_s, "speed_m_s", positive=True)
    multiplier = _number(time_multiplier, "time_multiplier", positive=True)
    if route is not None:
        route = _route(route)
    if external_stop_distance_m is not None:
        stop = _number(external_stop_distance_m, "external_stop_distance_m", minimum=0.)
        if route is None or stop > route.length_m:
            raise ValueError("external stop must lie on a known route")
    else:
        stop = None
    start = route.points[0] if route is not None else None
    if budget < request:
        return MotionAdvance("request_not_started", start, 0.,
                             route.length_m if route is not None else None,
                             0., 0., 0., budget)
    if route is None:
        return MotionAdvance("no_known_path", None, 0., None,
                             request, 0., request, budget - request)
    limit = route.length_m if stop is None else stop
    needed = travel_time_s(limit, speed_m_s=speed, time_multiplier=multiplier)
    available = budget - request
    if available >= needed:
        distance, movement = limit, needed
        status = "reached_goal" if stop is None else "external_stop"
    else:
        # Scaling by a bounded ratio avoids overflow in available / m * speed.
        distance, movement = limit * (available / needed), available
        status = "budget_exhausted"
    total = _finite_sum((request, movement), "incurred cost")
    return MotionAdvance(status, route.position_at(distance), distance,
                         max(0., route.length_m - distance), request, movement,
                         total, max(0., budget - total))


def _exposure(distance_m: float, profile: str, hazard_per_m: float | None) -> float:
    distance = _number(distance_m, "distance_m", minimum=0.)
    if profile == "core":
        if hazard_per_m is not None:
            raise ValueError("core has no additional random navigation failure; omit hazard_per_m")
        return 0.
    if profile != "stress":
        raise ValueError("profile must be core or stress")
    if hazard_per_m is None:
        raise ValueError("stress requires an explicit hazard_per_m; no value is calibrated here")
    hazard = _number(hazard_per_m, "hazard_per_m", minimum=0.)
    return distance * hazard


def navigation_survival_probability(distance_m: float, *, profile: str,
                                    hazard_per_m: float | None = None) -> float:
    """Core survival is 1; stress is exp(-lambda L), a mathematical query only.

    The caller declares lambda in inverse metres. No default stress rate,
    calibration, sampling, failure location, or recovery protocol is supplied.
    """
    return math.exp(-_exposure(distance_m, profile, hazard_per_m))


def navigation_failure_probability(distance_m: float, *, profile: str,
                                   hazard_per_m: float | None = None) -> float:
    """Stable complement for very small exposure; not an execution contract."""
    return -math.expm1(-_exposure(distance_m, profile, hazard_per_m))
