"""Independent arbitrary-precision references for visual observation Model A.

This module does not import the production contract, likelihood, updater, or
simulator.  It parses the original decimal strings and sums the complete local
history before marginalising static E/M.  The large reference uses positive
tanh-sinh quadrature after t=exp(-lambda), sharing nodes across all marginals.
The separate small reference uses the finite Laplace transform expansion.
All numerical outputs are decimal strings; neither path goes through float.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from decimal import Decimal, InvalidOperation, localcontext
import sys
from mpmath import mp


_NAMES = ("normal", "degraded")
_OUTCOMES = ("indeterminate", "buckling_cue", "suspected", "local_no_detection")
_NOISE = ((".5", ".05", ".4", ".05"), (".25", ".075", ".6", ".075"),
          (".75", ".025", ".2", ".025"), (".25", ".25", ".25", ".25"))

class _BoundedCache:
    """LRU of context-free immutable tuples with conservative byte accounting.

    Each entry's size counts its full tuple/int tree, even shared integers, and
    an additional 256 bytes for mapping bookkeeping.  Large single entries
    are returned to the caller but are never retained above the declared cap.
    """
    def __init__(self, max_bytes, max_entries):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0

    def get(self, key):
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(key)
        return entry[0]

    def put(self, key, value, size):
        if key in self.entries:
            self.bytes -= self.entries.pop(key)[1]
        if size > self.max_bytes or self.max_entries < 1:
            return
        while self.entries and (self.bytes+size > self.max_bytes or len(self.entries) >= self.max_entries):
            _, (_, old_size) = self.entries.popitem(last=False)
            self.bytes -= old_size
            self.evictions += 1
        self.entries[key] = (value, size)
        self.bytes += size

    def clear(self):
        self.entries.clear()
        self.bytes = self.hits = self.misses = self.evictions = 0

    def info(self):
        return {"entries": len(self.entries), "accounted_bytes": self.bytes,
                "max_bytes": self.max_bytes, "max_entries": self.max_entries,
                "hits": self.hits, "misses": self.misses, "evictions": self.evictions}


_NODE_CACHE_BYTES = 64 * 1024**2
_POWER_CACHE_BYTES = 192 * 1024**2
_NODE_CACHE = _BoundedCache(_NODE_CACHE_BYTES, 512)
_POWER_CACHE = _BoundedCache(_POWER_CACHE_BYTES, 160_000)


def _tuple_bytes(value):
    """Conservative deep size for tuples of tuples/integers only."""
    return sys.getsizeof(value) + (sum(_tuple_bytes(v) for v in value) if isinstance(value, tuple) else 0)


def cache_info():
    """Operational diagnostics; excluded from deterministic inference output."""
    return {"nodes": _NODE_CACHE.info(), "area_powers": _POWER_CACHE.info(),
            "total_max_accounted_bytes": _NODE_CACHE_BYTES+_POWER_CACHE_BYTES}


def clear_caches():
    """Clear pure mathematical caches without changing any inference setting."""
    _NODE_CACHE.clear()
    _POWER_CACHE.clear()


class _InputError(ValueError):
    pass


class _ScopeError(ValueError):
    pass


class _NumericalFailure(ArithmeticError):
    pass


def _keys(obj, names, label):
    if type(obj) is not dict or set(obj) != set(names):
        raise _InputError(label + ": unexpected or missing fields")


def _decimal(raw, label, probability=False):
    if type(raw) is not str:
        raise _InputError(label + ": original decimal string required")
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise _InputError(label + ": invalid decimal") from exc
    if not value.is_finite() or (probability and not 0 <= value <= 1):
        raise _InputError(label + ": invalid finite range")
    return value


def _number(ctx, raw, label, probability=False):
    exact = _decimal(raw, label, probability)
    value = ctx.mpf(raw)
    if (exact != 0 and value == 0) or (probability and exact < 1 and value == 1):
        raise _NumericalFailure(label + ": finite precision erased positive support")
    return value


def _row(ctx, raw, size, label):
    if type(raw) is not list or len(raw) != size:
        raise _InputError(label + ": wrong row size")
    exact = [_decimal(x, label, True) for x in raw]
    with localcontext() as dc:
        dc.prec = max(100, sum(len(x.as_tuple().digits) for x in exact) + 10)
        if sum(exact) != 1:
            raise _InputError(label + ": probabilities must sum exactly to one")
    return tuple(_number(ctx, x, label, True) for x in raw)


def _parse(payload, ctx):
    _keys(payload, ("schema_version", "scope", "prior", "model", "reports", "observation_model"), "payload")
    if payload["schema_version"] != "h5.model_a.v1":
        raise _InputError("unsupported Model A schema")
    scope = payload["scope"]
    _keys(scope, ("component_id", "patches"), "scope")
    if scope["component_id"] != "P2_C1":
        raise _ScopeError("reference scope is P2_C1")
    patches = scope["patches"]
    if type(patches) is not list or not patches:
        raise _InputError("nonempty complete partition required")
    if len(patches) > 144:
        raise _ScopeError("at most 144 complete-partition positions")
    area = {}
    for row in patches:
        _keys(row, ("id", "area_m2"), "patch")
        pid = row["id"]
        if type(pid) is not str or not pid or pid in area:
            raise _InputError("patch identity invalid or duplicate")
        value = _number(ctx, row["area_m2"], "area")
        if value <= 0:
            raise _InputError("patch area must be positive")
        area[pid] = value
    total = ctx.fsum(area.values())
    area = {pid: value / total for pid, value in sorted(area.items())}
    prior = payload["prior"]
    _keys(prior, ("structural_probabilities", "mixture_weight", "gamma_shape", "gamma_rate"), "prior")
    if type(prior["structural_probabilities"]) is not dict or set(prior["structural_probabilities"]) != set(area):
        raise _InputError("structural probabilities must cover the complete scope")
    structural = {p: _number(ctx, prior["structural_probabilities"][p], "structural probability", True) for p in area}
    pi = _number(ctx, prior["mixture_weight"], "mixture weight", True)
    alpha = _number(ctx, prior["gamma_shape"], "Gamma shape")
    beta = _number(ctx, prior["gamma_rate"], "Gamma rate")
    if alpha <= 0 or beta <= 0:
        raise _InputError("positive Gamma shape and rate required")
    if alpha != 1 or beta != 1:
        raise _ScopeError("Model A reference requires Gamma shape=rate=1")
    scalars = ("exposure_probability", "column_mimic_probability", "source_degraded_probability",
               "false_admission", "false_rejection", "joint_mimic_trigger", "eligible_mimic_trigger")
    model = payload["model"]
    _keys(model, (*scalars, "visual_table", "background"), "model")
    parsed = {k: _number(ctx, model[k], k, True) for k in scalars}
    parsed["background"] = _row(ctx, model["background"], 3, "background")
    _keys(model["visual_table"], _NAMES, "visual table")
    table = []
    for name in _NAMES:
        _keys(model["visual_table"][name], ("absent", "present"), "source table")
        table.append(tuple(_row(ctx, model["visual_table"][name][state], 3, "classification")
                           for state in ("absent", "present")))
    parsed["visual_table"] = tuple(table)
    obs = payload["observation_model"]
    _keys(obs, ("schema_version", "illumination", "noise_distribution"), "observation model")
    if obs["schema_version"] != "h5.observation_a.v1":
        raise _InputError("unsupported observation schema")
    illumination = _number(ctx, obs["illumination"], "illumination", True)
    if _decimal(obs["illumination"], "illumination") not in tuple(map(Decimal, ("0", ".2", ".6", "1"))):
        raise _ScopeError("illumination outside approved settings")
    noise = _row(ctx, obs["noise_distribution"], 4, "noise distribution")
    if tuple(map(Decimal, obs["noise_distribution"])) not in {tuple(map(Decimal, row)) for row in _NOISE}:
        raise _ScopeError("noise distribution outside approved settings")
    reports = payload["reports"]
    if type(reports) is not list:
        raise _InputError("reports must be a list")
    if len(reports) > 4608:
        raise _ScopeError("mathematical report cap exceeded")
    histories, ids = {}, set()
    for row in reports:
        _keys(row, ("id", "patch_id", "source_group", "repeat_group", "modality", "quality", "qualification", "outcome"), "report")
        rid, pid = row["id"], row["patch_id"]
        if type(rid) is not str or not rid or rid in ids:
            raise _InputError("invalid or duplicate report identity")
        ids.add(rid)
        if type(pid) is not str or pid not in area:
            raise _InputError("report position outside scope")
        if row["source_group"] != "visual_0" or row["modality"] != "visual":
            raise _ScopeError("one visual_0 source required")
        if row["repeat_group"] != "visual_0:" + pid:
            raise _InputError("repeat group differs from source and position")
        q = _number(ctx, row["quality"], "quality", True)
        if q <= ctx.mpf(".30"):
            raise _ScopeError("quality<=.30 is a failed precondition, not a report")
        if type(row["qualification"]) is not bool:
            raise _InputError("qualification must be a reported boolean")
        y = row["outcome"]
        if (row["qualification"] and y not in _OUTCOMES[1:]) or (not row["qualification"] and y != _OUTCOMES[0]):
            raise _InputError("inconsistent joint report")
        rho = min(ctx.one, (q - ctx.mpf(".30")) / ctx.mpf(".50")) * illumination
        histories.setdefault(pid, []).append((rho, _OUTCOMES.index(y)))
    if any(len(x) > 32 for x in histories.values()):
        raise _ScopeError("at most 32 reports at each position")
    return area, structural, pi, parsed, noise, histories


def _product(ctx, values):
    result = ctx.one
    for value in values:
        result *= value
    return result


def _reference_kernel(ctx, model, b, e, m, c):
    """Construct four probabilities by mutually exclusive report paths."""
    if e:
        rejected = model["false_rejection"]
        accepted = 1 - rejected
        trigger = model["eligible_mimic_trigger"] if m else ctx.zero
        row = model["visual_table"][c][b]
        return (rejected, *tuple(accepted * ((1-trigger)*v + (trigger if i == 0 else 0))
                                 for i, v in enumerate(row)))
    trigger = model["joint_mimic_trigger"] if m else ctx.zero
    ordinary = (1-trigger) * model["false_admission"]
    return ((1-trigger)*(1-model["false_admission"]),
            *tuple(ordinary*v + (trigger if i == 0 else 0)
                   for i, v in enumerate(model["background"])))


def _local_tables(ctx, areas, model, noise, histories):
    r = model["column_mimic_probability"]
    mimic = {p: (r if r in (0, 1) else -ctx.expm1(a*ctx.log1p(-r))) for p, a in areas.items()}
    pe = model["exposure_probability"]
    kernels = {(b, e, m, c): _reference_kernel(ctx, model, b, e, m, c)
               for b in (0, 1) for e in (0, 1) for m in (0, 1) for c in (0, 1)}
    cache, locals_by_c, log_scale = {}, [{}, {}], ctx.zero
    for pid, history in sorted(histories.items()):
        counts = tuple(sorted(Counter(history).items()))
        cache_key = (mimic[pid], counts)
        if cache_key not in cache:
            values = []
            for c in (0, 1):
                all_b, e_b, m_b = [ctx.zero]*2, [ctx.zero]*2, [ctx.zero]*2
                for b in (0, 1):
                    for e in (0, 1):
                        for m in (0, 1):
                            weight = (pe if e else 1-pe) * (mimic[pid] if m else 1-mimic[pid])
                            if not weight:
                                continue
                            row = kernels[b, e, m, c]
                            for (rho, outcome), n in counts:
                                probability = rho*row[outcome] + (1-rho)*noise[outcome]
                                weight *= probability**n
                            all_b[b] += weight
                            if e:
                                e_b[b] += weight
                            if m:
                                m_b[b] += weight
                values.append((tuple(all_b), tuple(e_b), tuple(m_b)))
            scale = max(values[c][0][b] for c in (0, 1) for b in (0, 1))
            if scale == 0:
                cache[cache_key] = (None, ctx.zero)
            else:
                cache[cache_key] = (tuple(tuple(tuple(x/scale for x in pair) for pair in v) for v in values), ctx.log(scale))
        normalised, shift = cache[cache_key]
        if normalised is None:
            return None, mimic, ctx.zero
        log_scale += shift
        for c in (0, 1):
            locals_by_c[c][pid] = normalised[c]
    return locals_by_c, mimic, log_scale


def _group_factors(ctx, areas, local):
    grouped, mapping = {}, {}
    for pid, v in local.items():
        key = (areas[pid], *v[0], *v[1], *v[2])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(pid)
    groups = [(key, tuple(pids)) for key, pids in grouped.items()]
    for i, (_, pids) in enumerate(groups):
        mapping.update((p, i) for p in pids)
    unobserved_areas = tuple(sorted({areas[p] for p in areas if p not in local}))
    return groups, mapping, unobserved_areas


def _nodes(ctx, a, b, degree):
    key = (ctx.prec, a._mpf_, b._mpf_, degree)
    raw = _NODE_CACHE.get(key)
    if raw is None:
        # Raw tuples do not retain an mp.clone() context or its internal caches.
        raw = tuple((x._mpf_, w._mpf_) for x, w in ctx._tanh_sinh.get_nodes(a, b, degree, ctx.prec))
        _NODE_CACHE.put(key, raw, 256+_tuple_bytes(key)+_tuple_bytes(raw))
    return ((ctx.make_mpf(x), ctx.make_mpf(w)) for x, w in raw)


def _area_powers(ctx, t, areas, subdivided):
    """Reuse only t**area and 1-t**area at exactly the same precision/node.

    Source states and observations are absent from this cache.  The subdivision
    tag keeps the original and subdivided routes separately evaluated even if
    a node happens to coincide.  Each working precision has its own entries.
    """
    if t == 0:
        return {a: (ctx.zero, ctx.one) for a in areas}
    if t == 1:
        return {a: (ctx.one, ctx.zero) for a in areas}
    output, log_t = {}, None
    for area in areas:
        key = (ctx.prec, subdivided, area._mpf_, t._mpf_)
        raw = _POWER_CACHE.get(key)
        if raw is None:
            if log_t is None:
                log_t = ctx.log(t)
            exponent = area*log_t
            raw = (ctx.exp(exponent)._mpf_, (-ctx.expm1(exponent))._mpf_)
            _POWER_CACHE.put(key, raw, 256+_tuple_bytes(key)+_tuple_bytes(raw))
        output[area] = tuple(ctx.make_mpf(v) for v in raw)
    return output


def _positive_integrals(ctx, areas, local, precision, subdivided):
    groups, mapping, unobserved = _group_factors(ctx, areas, local)
    if not groups:
        return {"evidence": ctx.one, "queries": {},
                "unobserved": {a: a/(1+a) for a in unobserved}}, {"nodes": 0, "degrees": [], "groups": 0}
    unique_areas = tuple(sorted({g[0][0] for g in groups} | set(unobserved)))
    dimensions = 1 + 3*len(groups) + len(unobserved)
    node_count = 0

    def values(t):
        nonlocal node_count
        node_count += 1
        powers = _area_powers(ctx, t, unique_areas, subdivided)
        factors, total, zero_count = [], ctx.one, 0
        for key, pids in groups:
            a, l0, l1, *_ = key
            z, present = powers[a]
            factor = l0*z + l1*present
            factors.append(factor)
            if factor:
                total *= factor**len(pids)
            else:
                zero_count += len(pids)
        density = total if not zero_count else ctx.zero
        output = [density]
        for (key, pids), factor in zip(groups, factors):
            a, l0, l1, e0, e1, m0, m1 = key
            z, present = powers[a]
            if not zero_count:
                other = total/factor
            elif zero_count == 1 and not factor:
                other = total
            else:
                other = ctx.zero
            output.extend((other*l1*present, other*(e0*z+e1*present), other*(m0*z+m1*present)))
        output.extend(density*powers[a][1] for a in unobserved)
        return output

    points = [ctx.zero, ctx.mpf(1)/16, ctx.mpf(1)/4, ctx.mpf(1)/2,
              ctx.mpf(3)/4, ctx.mpf(15)/16, ctx.one]
    if subdivided:
        points = sorted(set(points + [(a+b)/2 for a, b in zip(points, points[1:])]))
    totals = [ctx.zero]*dimensions
    degrees, residuals = [], []
    target = ctx.mpf(10)**(-(precision-20))
    for lower, upper in zip(points, points[1:]):
        previous, converged_streak = None, 0
        degree_done = None
        for maximum in (8, 10, 12):
            start = 1 if degree_done is None else degree_done+1
            for degree in range(start, maximum+1):
                accum = [ctx.zero]*dimensions
                for t, weight in _nodes(ctx, lower, upper, degree):
                    row = values(t)
                    for i, value in enumerate(row):
                        accum[i] += weight*value
                h = ctx.mpf(2)**(-degree)
                current = [h*v + (previous[i]/2 if previous is not None else 0)
                           for i, v in enumerate(accum)]
                if previous is not None:
                    # Relative to branch evidence, matching the eventual
                    # normalisation; never accept tiny evidence by abs error.
                    scale = abs(current[0])
                    difference = max(abs(a-b) for a, b in zip(current, previous))
                    relative = difference/scale if scale else (ctx.zero if difference == 0 else ctx.inf)
                    converged_streak = converged_streak+1 if relative <= target else 0
                else:
                    relative = ctx.inf
                previous, degree_done = current, degree
                if converged_streak >= 2:
                    break
            if converged_streak >= 2:
                break
        if converged_streak < 2 or any(not ctx.isfinite(v) or v < 0 for v in previous):
            raise _NumericalFailure("positive tanh-sinh integral did not converge through degree 12; "
                                    f"interval=({lower},{upper}), relative_change={relative}, "
                                    f"evidence={previous[0]}, min_component={min(previous)}")
        totals = [a+b for a, b in zip(totals, previous)]
        degrees.append(degree_done)
        residuals.append(str(relative))
    queries = {pid: tuple(totals[1+3*i:1+3*i+3]) for pid, i in mapping.items()}
    start = 1+3*len(groups)
    result = {"evidence": totals[0], "queries": queries,
              "unobserved": dict(zip(unobserved, totals[start:]))}
    return result, {"nodes": node_count, "degrees": degrees, "groups": len(groups),
                    "relative_successive_difference": residuals, "target": str(target)}


def _laplace(ctx, factors, event_area=None):
    terms = [(ctx.one, ctx.zero)]
    for area, l0, l1 in factors:
        terms = [(coef*part, shift+offset) for coef, shift in terms
                 for part, offset in ((l1, ctx.zero), (l0-l1, area)) if part]
    if event_area is None:
        return ctx.fsum(coef/(1+shift) for coef, shift in terms)
    return ctx.fsum(coef*event_area/((1+shift)*(1+shift+event_area)) for coef, shift in terms)


def _analytic_integrals(ctx, areas, local):
    if len(local) > 4:
        raise _ScopeError("finite Laplace reference allows at most four observed positions")
    factors = [(areas[p], *v[0]) for p, v in local.items()]
    queries = {}
    for pid, v in local.items():
        rest = [(areas[p], *other[0]) for p, other in local.items() if p != pid]
        queries[pid] = (v[0][1]*_laplace(ctx, rest, areas[pid]),
                        _laplace(ctx, rest+[(areas[pid], *v[1])]),
                        _laplace(ctx, rest+[(areas[pid], *v[2])]))
    return {"evidence": _laplace(ctx, factors), "queries": queries,
            "unobserved": {a: _laplace(ctx, factors, a) for a in set(areas[p] for p in areas if p not in local)}}


def _structural(ctx, structural, local):
    factors = {pid: (1-structural[pid])*v[0][0]+structural[pid]*v[0][1] for pid, v in local.items()}
    evidence = _product(ctx, factors.values())
    queries = {}
    for pid, v in local.items():
        other = _product(ctx, (mass for p, mass in factors.items() if p != pid))
        s = structural[pid]
        queries[pid] = (other*s*v[0][1], other*((1-s)*v[1][0]+s*v[1][1]),
                        other*((1-s)*v[2][0]+s*v[2][1]))
    return {"evidence": evidence, "queries": queries}


def _failure(status, message, precision):
    return {"status": status, "global": None, "patches": None, "log_evidence": None,
            "diagnostics": {"precision": precision, "message": message}}


def _infer(payload, precision, subdivided, analytic):
    if type(precision) is not int or precision not in (60, 80):
        return _failure("input_error", "precision must be 60 or 80", precision)
    if type(subdivided) is not bool:
        return _failure("input_error", "subdivided must be boolean", precision)
    ctx = mp.clone()
    # With 144 simultaneous event factors, mass can concentrate near t=0.
    # Guard precision also controls tanh-sinh endpoint resolution, not just
    # rounding.  Fixed 96 guard digits retain the tiny interval contributions
    # needed for the declared 1e-30 posterior/log-evidence comparisons.
    ctx.dps = precision+96
    try:
        areas, structural, pi, model, noise, histories = _parse(payload, ctx)
        if analytic and len(histories) > 4:
            raise _ScopeError("finite Laplace reference allows at most four observed positions")
        local, mimic, log_scale = _local_tables(ctx, areas, model, noise, histories)
        if local is None:
            return _failure("model_unsupported", "no local state supports a complete history", precision)
        p_c = (1-model["source_degraded_probability"], model["source_degraded_probability"])
        s_results = [_structural(ctx, structural, v) for v in local]
        f_results, quadrature = [], []
        for c in (0, 1):
            if analytic:
                f_results.append(_analytic_integrals(ctx, areas, local[c]))
            else:
                result, diagnostic = _positive_integrals(ctx, areas, local[c], precision, subdivided)
                f_results.append(result)
                quadrature.append(diagnostic)
        weights = {(branch, c): (pi if branch == "S" else 1-pi)*p_c[c]*values[c]["evidence"]
                   for branch, values in (("S", s_results), ("F", f_results)) for c in (0, 1)}
        if any(value < 0 or not ctx.isfinite(value) for value in weights.values()):
            raise _NumericalFailure("invalid branch evidence")
        z = ctx.fsum(weights.values())
        if z <= 0:
            return _failure("model_unsupported", "all positive-prior explanations have zero likelihood", precision)

        def combine(sv, fv):
            return ctx.fsum(p_c[c]*(pi*sv[c]+(1-pi)*fv[c]) for c in (0, 1))/z

        s_none = _product(ctx, (1-s for s in structural.values()))
        l_none = [_product(ctx, (v[0][0] for v in by_c.values())) for by_c in local]
        none = combine([s_none*v for v in l_none], [v/2 for v in l_none])
        joint = {branch+"_"+_NAMES[c]: mass/z for (branch, c), mass in weights.items()}
        globals_ = {"any_event": 1-none,
                    "branch_structural": ctx.fsum(weights["S", c] for c in (0, 1))/z,
                    "source_degraded": ctx.fsum(weights[b, 1] for b in ("S", "F"))/z}
        patches = {}
        for pid, area in areas.items():
            if pid in histories:
                patches[pid] = {name: combine([s_results[c]["queries"][pid][i] for c in (0, 1)],
                                             [f_results[c]["queries"][pid][i] for c in (0, 1)])
                                for i, name in enumerate(("event", "eligible", "mimic"))}
            else:
                patches[pid] = {"event": combine([structural[pid]*s_results[c]["evidence"] for c in (0, 1)],
                                                  [f_results[c]["unobserved"][area] for c in (0, 1)]),
                                "eligible": model["exposure_probability"], "mimic": mimic[pid]}
        probabilities = list(globals_.values())+list(joint.values())+[v for row in patches.values() for v in row.values()]
        if any(not ctx.isfinite(p) or p < 0 or p > 1 for p in probabilities):
            raise _NumericalFailure("posterior outside [0,1]; no clipping applied")
        fmt = lambda v: ctx.nstr(v, precision, strip_zeros=False)
        return {"status": "ok", "log_evidence": fmt(ctx.log(z)+log_scale),
                "global": {**{k: fmt(v) for k, v in globals_.items()},
                           "branch_source": {k: fmt(v) for k, v in joint.items()}},
                "patches": {pid: {k: fmt(v) for k, v in row.items()} for pid, row in patches.items()},
                "diagnostics": {"precision": precision, "guard_digits": 96,
                                "method": "independent_model_a_laplace" if analytic else "independent_model_a_positive_tanh_sinh",
                                "subdivided": subdivided, "observed_positions": len(histories),
                                "report_count": len(payload["reports"]), "quadrature": quadrature}}
    except _InputError as exc:
        return _failure("input_error", str(exc), precision)
    except _ScopeError as exc:
        return _failure("out_of_scope", str(exc), precision)
    except (ArithmeticError, ValueError) as exc:
        return _failure("numerical_failure", type(exc).__name__+": "+str(exc), precision)


def infer_reference(payload: dict, *, precision=80, subdivided=False):
    """Independent positive quadrature for up to 144 observed positions."""
    return _infer(payload, precision, subdivided, False)


def infer_analytic(payload: dict, *, precision=80):
    """Independent finite Laplace expansion for <=4 observed positions."""
    return _infer(payload, precision, False, True)


def joint_probabilities(payload: dict, *, b, e, m, c, quality, precision=80):
    """Four independent joint probabilities for finite mathematical checks.

    Invalid inputs raise ValueError; this helper neither executes an observer
    nor reads a private world.  Hidden-state arguments are mathematical indices.
    """
    if type(precision) is not int or precision not in (60, 80):
        raise _InputError("precision must be 60 or 80")
    if any(type(x) not in (bool, int) or x not in (0, 1) for x in (b, e, m, c)):
        raise _InputError("B/E/M/C mathematical indices must be 0 or 1")
    ctx = mp.clone()
    ctx.dps = precision+20
    _, _, _, model, noise, _ = _parse(payload, ctx)
    q = _number(ctx, quality, "quality", True)
    if q <= ctx.mpf(".30"):
        raise _ScopeError("quality<=.30 is not a report")
    g = ctx.mpf(payload["observation_model"]["illumination"])
    rho = min(ctx.one, (q-ctx.mpf(".30"))/ctx.mpf(".50"))*g
    ref = _reference_kernel(ctx, model, b, e, m, c)
    return tuple(ctx.nstr(rho*value+(1-rho)*noise[i], precision, strip_zeros=False)
                 for i, value in enumerate(ref))
