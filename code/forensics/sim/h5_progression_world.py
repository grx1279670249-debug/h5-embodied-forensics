"""Independent, continuous P2 progression world and capture-bound observations.

A normal residual is sampled first for each hinge and failure mechanism.
It defines the first arrival of a unit-rate Poisson process on cumulative
hazard. Conditional on a first arrival before demand, one zone receives that
arrival, and independent Poisson increments supply further affected zones.
This preserves both the hinge fragility and independent Bernoulli occupancy
of disjoint zones given demand. No inference quadrature is used to draw truth.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr

from forensics.inference.h5_progression_physics import derive_parameters
from forensics.inference.h5_surface_evidence import VERSION as SURFACE, SurfaceChannel, sample_surface
from forensics.inference.h5_view_evidence import generate_reading
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_reference_world import _CENTRE, RNG_NAMESPACE as REFERENCE_RNG

VERSION = "h5.progression.v1"
DIRECTIONS = ("T", "B", "L")


def _json_sha(obj):
    serialized = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _local_z(z, axis, params):
    value = z + params["log_offset"][axis]
    if axis == "L" and params["theta_cap"] is not None:
        value = np.minimum(value, math.log(params["theta_cap"] / params["theta_bb"]["L"]))
    return value


def _calibrate(cfg, params):
    if cfg.get("mu_z") is not None:
        return float(cfg["mu_z"])
    sigma = math.hypot(params["beta_demand"], params["beta_cap"])
    prob = cfg["direction_prior"]

    def error(mu):
        def integrand(t):
            z = mu + sigma*t
            lt = 2 * log_ndtr(-_local_z(z, "T", params) / params["beta_bb"]["T"])
            ll = log_ndtr(-_local_z(z, "L", params) / params["beta_bb"]["L"])
            any_b = -(prob["T"]*math.expm1(lt) + prob["B"]*math.expm1(lt + ll)
                      + prob["L"]*math.expm1(ll))
            return any_b * math.exp(-0.5*t*t) / math.sqrt(2*math.pi)
        cuts = []
        if params["theta_cap"] is not None:
            cap = math.log(params["theta_cap"] / params["theta_bb"]["L"])
            t = (cap - params["log_offset"]["L"] - mu) / sigma
            if -12 < t < 12:
                cuts.append(t)
        return (quad(integrand, -12, 12, points=cuts, epsabs=3e-13, epsrel=3e-13)[0]
                - cfg["target_column_any"])

    return brentq(error, -10, 10, xtol=2e-13)


def _far_probability(quality, spall):
    if isinstance(quality, bool) or not math.isfinite(quality) or not 0 <= quality <= 1:
        raise ValueError("finite quality in [0,1] required")
    if quality < 0.3:
        return None
    sensitivity = 0.5 + 0.35 * min(1., (quality - 0.3)/0.3)
    return np.where(spall, sensitivity, 0.05)


class _Column:
    def __init__(self, zones, params, junction):
        self.zones = tuple(zones)
        self.params = params
        self.junction = junction
        self.low = np.asarray([row.v0 for row in zones])
        self.high = np.asarray([row.v1 for row in zones])
        a = np.asarray([row.angle0 for row in zones])
        b = np.asarray([row.angle1 for row in zones])
        # Independent angular integration via the cosine double-angle identity.
        cos2 = np.cos(a+b) * np.sinc((b-a)/np.pi)
        self.face = {"T": (1-cos2)/2, "L": (1+cos2)/2}
        h = params["height"]
        self.ranges = {"bottom": (0., 1), "top": (h, -1),
                       "lower_tie": (params["tie_bounds"][0], -1),
                       "upper_tie": (params["tie_bounds"][1], 1)}
        self.hinges = (("T", "bottom"), ("T", "top"), ("L", "bottom"))

    def weights(self, axis, placement, lengths):
        anchor, sign = self.ranges[placement]
        end = anchor + sign*lengths
        lo = np.minimum(anchor, end)[:, None]
        hi = np.maximum(anchor, end)[:, None]
        overlap = np.maximum(0., np.minimum(self.high, hi) - np.maximum(self.low, lo))
        density = overlap / (self.high-self.low) * self.face[axis]
        total = density.sum(axis=1, keepdims=True)
        if np.any(total <= 0):
            raise ValueError(f"no public zone covers {axis} {placement} hinge")
        return density/total

    def sample_hinge(self, rng, direction, z, axis, end, mechanism, audit):
        n = len(z)
        zone_events = np.zeros((n, len(self.zones)), dtype=bool)
        p = self.params
        beta = p["beta_bb"][axis] if mechanism == "B" else p["beta_sp"]
        offset = 0. if mechanism == "B" else math.log(p["kappa"])
        local = _local_z(z, axis, p)
        # Before assigning locations, sample the first failure threshold.
        residual = rng.normal(0., beta, size=n)
        active = (direction == axis) | (direction == "B")
        hit = active & (residual <= local + offset)
        rows = np.flatnonzero(hit)
        if len(rows):
            level = local[rows]
            length = np.full(len(rows), p["lp"][axis])
            if mechanism == "Sprime":
                k = p["kappa"]
                stretch = np.clip(1 + (k*np.exp(np.minimum(level, 1.)) - 1)/(k-1), 1, 2)
                length = np.minimum(length*stretch, p["spall_max_length"])
            weights = self.weights(axis, end, length)
            if self.junction and mechanism == "B" and axis == "T":
                tie = "lower_tie" if end == "bottom" else "upper_tie"
                weights = (1-self.junction)*weights + self.junction*self.weights(axis, tie, length)
            # The remainder of the Poisson process is independent of its
            # first arrival; counts after thinning have means remainder*w_i.
            first = -log_ndtr(-residual[rows]/beta)
            stop = -log_ndtr(-(level+offset)/beta)
            support = np.flatnonzero(np.any(weights > 0, axis=0))
            weights = weights[:, support]
            remaining = np.maximum(0., stop-first)
            extra = rng.random(weights.shape) < -np.expm1(-remaining[:, None]*weights)
            cdf = weights.cumsum(axis=1)
            cdf[:, -1] = 1.
            first_zone = (rng.random(len(rows))[:, None] >= cdf).sum(axis=1)
            extra[np.arange(len(rows)), first_zone] = True
            zone_events[np.ix_(rows, support)] = extra
        detail = None
        if audit:
            detail = {"residual_log_drift": float(residual[0]), "active": bool(active[0]),
                      "failed": bool(hit[0]), "effective_log_demand": float(local[0]),
                      "patches": [self.zones[i].patch_id for i in np.flatnonzero(zone_events[0])]}
        return zone_events, detail


class WorldSampler:
    """Reusable independent generator. Construct once per world config and geometry."""

    def __init__(self, geometry, world_cfg):
        self.cfg = copy.deepcopy(world_cfg)
        if self.cfg.get("role") != "world" or not self.cfg["propagation"]:
            raise ValueError("world generation requires the separate world configuration")
        if self.cfg.get("exposure_coupling") != "B":
            raise ValueError("worlds require progression phase B exposure")
        exposure = self.cfg["exposure_probabilities"]
        if (set(exposure) != {"buckled", "spall_only", "intact"} or exposure["intact"] != 0.
                or any(not 0 <= p <= 1 for p in exposure.values())):
            raise ValueError("invalid phase B exposure probabilities")
        zones = tuple(geometry)
        if not zones or len({z.patch_id for z in zones}) != len(zones):
            raise ValueError("nonempty geometry with unique patch IDs required")
        self.params = derive_parameters(self.cfg)
        self.mu = _calibrate(self.cfg, self.params)
        self.config_hash = _json_sha(self.cfg)
        self.column_ids = tuple(dict.fromkeys(z.column_id for z in zones))
        if len(self.column_ids) not in (1, 2):
            raise ValueError("a sampling unit is one pier with one or two columns")
        self.columns = tuple(_Column([z for z in zones if z.column_id == cid],
                                     self.params, self.cfg["junction_hazard_share"])
                             for cid in self.column_ids)

    def sample_batch(self, rng, count, *, audit=False):
        if type(count) is not int or count < 1 or (audit and count != 1):
            raise ValueError("positive batch size required, audit is for one pier")
        direction = rng.choice(DIRECTIONS, size=count,
                               p=[self.cfg["direction_prior"][d] for d in DIRECTIONS])
        demand = rng.normal(self.mu, self.params["beta_demand"], count)
        columns = []
        for col in self.columns:
            capacity = rng.normal(0., self.params["beta_cap"], count)
            z = demand-capacity
            b = np.zeros((count, len(col.zones)), dtype=bool)
            sp = np.zeros_like(b)
            hinges = {}
            for axis, end in col.hinges:
                buckled, b_audit = col.sample_hinge(rng, direction, z, axis, end, "B", audit)
                spalled, s_audit = col.sample_hinge(rng, direction, z, axis, end, "Sprime", audit)
                b |= buckled
                sp |= spalled
                if audit:
                    hinges[axis+"_"+end] = {"B": b_audit, "Sprime": s_audit,
                                             "S": b_audit["failed"] or s_audit["failed"]}
            s = b | sp
            pe = self.cfg["exposure_probabilities"]
            e = rng.random(b.shape) < np.where(b, pe["buckled"], np.where(s, pe["spall_only"], pe["intact"]))
            columns.append(dict(b=b, s=s, e=e, z=z, epsilon_c=capacity, hinges=hinges))
        return dict(direction=direction, log_demand=demand, columns=columns)

    def draw(self, seed, channel=None):
        if type(seed) is not int or seed < 0:
            raise ValueError("nonnegative private integer seed required")
        return ProgressionWorld._from_sampler(self, seed, channel)


class ProgressionWorld:
    """Private state and capture-bound public readouts for a single pier."""

    def __init__(self, geometry, world_cfg, seed, *, channel=None):
        self.__dict__.update(WorldSampler(geometry, world_cfg).draw(seed, channel).__dict__)

    @classmethod
    def _from_sampler(cls, sampler, seed, channel):
        self = cls.__new__(cls)
        self._seed, self._channel, self._reports = seed, channel, {}
        data = sampler.sample_batch(np.random.default_rng(seed), 1, audit=True)
        columns = []
        self._cells = {}
        for cid, geometry, damage in zip(sampler.column_ids, sampler.columns, data["columns"]):
            cells = {}
            area = math.fsum(zone.area for zone in geometry.zones)
            for i, row in enumerate(geometry.zones):
                pid = row.patch_id
                b, s, e = (bool(damage[key][0, i]) for key in ("b", "s", "e"))
                cell = {"b": b, "s": s, "e": e}
                if channel is not None:
                    def coin(tag):
                        return rng_for(seed, "view-modalities.v1", pid, tag).random()
                    lu, mu = coin("lip"), coin("mimic")
                    lip = 0 if lu >= channel.lip_probability else (1 if lu < channel.lip_probability/2 else 2)
                    mimic = 0 if mu >= channel.mimic else (2 if mu < channel.mimic*channel.mimic_global_fraction else 1)
                    internal = coin("internal") < (channel.internal_if_buckled if b else channel.internal_if_not_buckled)
                    state = (int(b), int(e), lip, mimic, int(internal), int(coin("contact") >= channel.contact_failure))
                    cell.update(m=mimic, view_state=state)
                else:
                    # A far-only world retains the legacy model-A mimic state.
                    # The six-state view sensor above carries its own typed mimic.
                    prob = -math.expm1(math.log1p(-float(_CENTRE["column_mimic_probability"]))*row.area/area)
                    cell["m"] = rng_for(seed, REFERENCE_RNG, "world", "m", pid).random() < prob
                cells[pid] = cell
            self._cells.update(cells)
            columns.append(dict(column_id=cid, z=float(damage["z"][0]),
                                epsilon_c=float(damage["epsilon_c"][0]), hinges=damage["hinges"], cells=cells))
        d = float(data["log_demand"][0])
        direction = str(data["direction"][0])
        self._private = dict(schema=VERSION, role="private_world", seed=seed,
                             config_sha256=sampler.config_hash, derived=copy.deepcopy(sampler.params),
                             mu_z=sampler.mu, log_demand=d, direction=direction,
                             theta={k: v*math.exp(d) for k,v in sampler.params["theta_reference"].items()
                                    if k == direction or direction == "B"},
                             source_degraded=rng_for(seed, REFERENCE_RNG, "world", "source").random()
                             < float(_CENTRE["source_degraded_probability"]), columns=columns)
        return self

    def private_snapshot(self):
        return copy.deepcopy(self._private)

    def _get(self, capture_id, patch_id, kind, signature, create):
        if not isinstance(capture_id, str) or not capture_id or patch_id not in self._cells:
            raise ValueError("public capture ID and registered patch ID required")
        binding = (kind, patch_id, signature)
        if capture_id not in self._reports:
            self._reports[capture_id] = (copy.deepcopy(binding), create())
        frozen, result = self._reports[capture_id]
        if frozen != binding:
            raise ValueError("one physical capture must retain its modality, target and arguments")
        return copy.deepcopy(result)

    def observe_far(self, capture_id, patch_id, quality):
        def create():
            p = _far_probability(quality, self._cells[patch_id]["s"])
            u = rng_for(self._seed, VERSION, "far", capture_id, patch_id).random()
            outcome = "unknown" if p is None else ("seen" if u < p else "not_seen")
            return dict(schema="far_spall.v1", capture_id=capture_id, patch_id=patch_id,
                        quality=quality, report=outcome)
        return self._get(capture_id, patch_id, "far", quality, create)

    def observe_near(self, capture_id, patch_id, recipe):
        def create():
            if self._channel is None:
                raise ValueError("near observations require an explicit world-side near channel")
            cell = self._cells[patch_id]["view_state"]
            local = rng_for(self._seed, VERSION, "near", capture_id, patch_id)
            if recipe[0] == SURFACE:
                if not isinstance(self._channel, SurfaceChannel):
                    raise ValueError("surface_visual.v2 requires the matching surface channel")
                reject = rng_for(self._seed, VERSION, "capture_quality", capture_id).random()
                return sample_surface(cell, recipe, self._channel,
                                      (reject, local.random(), local.random(), local.random()))
            if recipe[0] not in ("visual", "us"):
                raise ValueError("unknown near observation recipe")
            return generate_reading(cell, recipe, self._channel, local)[0]
        return self._get(capture_id, patch_id, "near", recipe, create)
