"""H5 buckling and spall inference from acquired, public, site-bound reports.

A structural node fixes direction and column demand. At a site the three
exclusive states are intact, spall without buckling, and buckling with spall.
This representation retains the same physical spall across repeated reports.
The fallback uses an independent shared Gamma intensity for each column.
"""
from dataclasses import replace
from functools import lru_cache
import math

import numpy as np
from scipy.special import logsumexp

from forensics.inference.h5_prior_trust import ColumnPriorTrust, SiteFactors, gamma_rule, mixture_weight
from forensics.inference.h5_progression_physics import build_node_table
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.inference.h5_view_evidence import B_MASK, EXPOSED
from forensics.policies.h5_column_stop import IndependentColumn
from forensics.policies.h5_view_allocation import as_recipe


FAR_SCHEMA = 'far_spall.v1'
FAR_FIELDS = {'schema', 'capture_id', 'patch_id', 'quality', 'report'}


def far_likelihood(quality, report):
    """Likelihood given intact and spalled surfaces, or None for an abstention."""
    if (isinstance(quality, (bool, np.bool_)) or not isinstance(quality, (int, float, np.number))
            or not math.isfinite(quality) or not 0 <= quality <= 1):
        raise ValueError('far quality must be a finite number in [0,1]')
    if report not in ('seen', 'not_seen', 'unknown'):
        raise ValueError('unrecognized far spall report')
    if report == 'unknown' or quality < .3:
        return None
    sensitivity = .5 + .35 * min(1., (quality - .3) / .3)
    if report == 'seen':
        return np.array([.05, sensitivity])
    return np.array([.95, 1. - sensitivity])


def rank_patches(ids, scores):
    """Rank a finite candidate set; break numerical ties by registered ID."""
    if len(ids) != len(scores):
        raise ValueError('one score per registered patch required')
    return [dict(patch_id=ids[i], score=float(scores[i]))
            for i in sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))]


def _far_record(state, record):
    if set(record) != FAR_FIELDS or record['schema'] != FAR_SCHEMA:
        raise ValueError('invalid far_spall.v1 wire record')
    return state.apply_far(record['capture_id'], record['patch_id'], record['quality'], record['report'])


def _repeated(captures, capture, patch, positions, signature):
    if not isinstance(capture, str) or not capture or patch not in positions:
        raise ValueError('unknown capture or patch')
    if capture not in captures:
        return False
    if captures[capture] != signature:
        raise ValueError('conflicting content or target for one physical capture')
    return True


@lru_cache(maxsize=32)
def _nuisance_given_b_and_e(channel):
    # Condition the unmodified readout model on each (B,E), even when the
    # caller assigned zero prior mass to one of those combinations.
    fields = {'exposure': .5}
    if hasattr(channel, 'exposure_if_buckled'):
        fields.update(exposure_if_buckled=.5, exposure_if_not_buckled=.5)
    prior = replace(channel, **fields).initial(.5)
    weights = np.stack([[np.where((B_MASK == b) & (EXPOSED == e), prior, 0.)
                         for e in (False, True)] for b in (False, True)])
    return weights / weights.sum(axis=2, keepdims=True)


def _near_masses(factors, channel, exposure):
    be = _nuisance_given_b_and_e(channel) @ factors.values
    # Rows are intact, spall only and buckled. Columns keep the exposure state
    # so the ranking can use the posterior joint P(B,E), including near data.
    return be[[0, 0, 1]] * np.column_stack((1. - exposure, exposure))


class _Branch:
    def __init__(self, buckling, sprime, log_weights, patch_column, column_ids):
        self.b = buckling
        self.sp_only = (1. - buckling) * sprime
        self.spall = self.b + self.sp_only
        self.log_weights = log_weights
        self.columns = {name: np.flatnonzero(patch_column == i) for i, name in enumerate(column_ids)}
        with np.errstate(divide='ignore'):
            log_survival = np.log1p(-self.b)
        self.log_survival = {name: log_survival[:, idx].sum(axis=1) for name, idx in self.columns.items()}

    def condition(self, observations, exposed_if_b):
        # Only observed positions change within a node. Retain node correlation
        # when evaluating the whole-column event, including unobserved positions.
        log_terms = self.log_weights.copy()
        survival = {name: values.copy() for name, values in self.log_survival.items()}
        updates = {}
        for i, (name, state_law, joint_e_b) in observations.items():
            b, sp_only = self.b[:, i], self.sp_only[:, i]
            intact = np.maximum(0., (1. - b) - sp_only)
            no_b_mass = intact * state_law[0] + sp_only * state_law[1]
            b_mass = b * state_law[2]
            mass = no_b_mass + b_mass
            valid = mass > 0
            with np.errstate(divide='ignore', invalid='ignore'):
                log_terms += np.log(mass)
                # Replace the observed site's prior no-event contribution. At
                # saturated B=1 nodes its column survival is already zero.
                ratio = np.divide(no_b_mass, 1. - b, out=np.zeros_like(b), where=b < 1.)
                factor = np.divide(ratio, mass, out=np.ones_like(mass), where=valid & (b < 1.))
                survival[name] += np.log(factor)
            def conditional(numerator):
                return np.divide(numerator, mass, out=np.zeros_like(b), where=valid)
            updates[i] = (conditional(b_mass), conditional(b_mass + sp_only * state_law[1]),
                          conditional(b * joint_e_b))
        log_evidence = float(logsumexp(log_terms))
        if log_evidence == -math.inf:
            node_weights = np.zeros_like(log_terms)
        else:
            node_weights = np.exp(log_terms - log_evidence)
        patch = node_weights @ self.b
        spall = node_weights @ self.spall
        joint = patch * exposed_if_b
        for i, (local_b, local_s, local_joint) in updates.items():
            patch[i] = node_weights @ local_b
            spall[i] = node_weights @ local_s
            joint[i] = node_weights @ local_joint
        def at_least_one(log_survive):
            return float(node_weights @ -np.expm1(np.minimum(0., log_survive)))
        result = dict(patch=patch, spall=spall, joint_exposed=joint,
                      column_any={k: at_least_one(v) for k, v in survival.items()},
                      any=at_least_one(sum(survival.values())))
        return result, node_weights, log_evidence


def _demand_summary(z, weight):
    order = np.argsort(z, kind='stable')
    cdf = np.cumsum(weight[order])
    positions = np.searchsorted(cdf, [.1, .5, .9]).clip(0, len(order)-1)
    return dict(mean=float(weight @ z), **dict(zip(('q10', 'q50', 'q90'), map(float, z[order[positions]]))))


class ProgressionPriorTrust:
    """Posterior on registered zones; this class never receives a world or reference label."""
    def __init__(self, table, channel=None, *, ordinary=False, initial_trust=None):
        self.table, self.channel, self.ordinary = table, channel, ordinary
        cfg = table.cfg
        if cfg.get('role', 'agent') != 'agent' or not cfg.get('propagation', True):
            raise ValueError('active agent progression table required')
        self.initial_trust = cfg.get('mixture_weight', .5) if initial_trust is None else initial_trust
        if not 0 < self.initial_trust < 1:
            raise ValueError('interior initial trust required')
        self.ids = tuple(table.patch_ids)
        self.positions = {pid: i for i, pid in enumerate(self.ids)}
        if cfg['exposure_coupling'] == 'B':
            physical = cfg['exposure_probabilities']
            self.exposure = np.array([physical['intact'], physical['spall_only'], physical['buckled']])
        elif cfg['exposure_coupling'] == 'A':
            # Stage A retains the existing independent local exposure prior.
            # The near channel supplies optics and the remaining nuisance laws.
            self.exposure = np.full(3, cfg['stage_a_exposure'], dtype=float)
        else:
            raise ValueError('unknown exposure stage')
        if not np.all(np.isfinite(self.exposure) & (self.exposure >= 0.) & (self.exposure <= 1.)):
            raise ValueError('invalid local exposure probability')
        self.structural = _Branch(table.p_B, table.p_Sprime, table.log_weights,
                                  table.patch_column, table.column_ids)
        self.fallback = {}
        weights = np.exp(table.log_weights)
        intensity, log_gamma = gamma_rule(1., 1., cfg.get('gamma_order', 32))
        for name, idx in self.structural.columns.items():
            shares = table.areas[idx] / math.fsum(table.areas[idx])
            mean_sprime = float(weights @ (table.p_Sprime[:, idx] @ shares))
            b = -np.expm1(-intensity[:, None] * shares)
            branch = _Branch(b, mean_sprime, log_gamma, np.zeros(len(idx), dtype=int), (name,))
            self.fallback[name] = (idx, branch)
        self.captures, self.sites, self.independent_factors, self.far = {}, {}, {}, {}
        self.latest_exposed_if_b = {}
        self.assessed = set()

    def apply_far(self, capture, patch, quality, report):
        likelihood = far_likelihood(quality, report)
        signature = (FAR_SCHEMA, patch, quality, report)
        if _repeated(self.captures, capture, patch, self.positions, signature):
            return False
        if likelihood is not None:
            self.far[patch] = self.far.get(patch, 0.) + np.log(likelihood)
        self.captures[capture] = signature
        return likelihood is not None

    def apply_far_record(self, record):
        return _far_record(self, record)

    def apply(self, capture, patch, recipe, reading):
        recipe = as_recipe(recipe)
        if isinstance(reading, dict):
            reading = SurfaceReport.from_wire(reading)
        signature = ('near', patch, recipe, reading)
        if _repeated(self.captures, capture, patch, self.positions, signature):
            return False
        if reading is not None:
            if self.channel is None:
                raise ValueError('a near-reading channel is required')
            if self.ordinary:
                # In this comparator the optical nuisances are drawn anew for
                # each capture conditional on its true damage state.
                single = SiteFactors()
                single.include(self.channel, recipe, reading)
                masses = _near_masses(single, self.channel, self.exposure)
                likelihood = masses.sum(axis=1)
                updated = self.independent_factors.get(patch, 1.) * likelihood
                if updated.max() <= 0:
                    raise ValueError('unexplained independent readings')
                self.independent_factors[patch] = updated / updated.max()
                # The ordinary model has a separate E per capture. Report its
                # latest observed E, conditional on buckling and that reading.
                self.latest_exposed_if_b[patch] = masses[2, 1] / likelihood[2] if likelihood[2] else 0.
            else:
                factors = self.sites.get(patch)
                if factors is None:
                    factors = SiteFactors()
                factors.include(self.channel, recipe, reading)
                self.sites[patch] = factors
            if getattr(reading, 'shape', 'unassessed') != 'unassessed':
                self.assessed.add(patch)
        self.captures[capture] = signature
        return reading is not None

    def snapshot(self, *, include_branches=False):
        table = self.table
        observations = {}
        for patch in sorted(self.sites.keys() | self.far.keys() | self.independent_factors.keys()):
            if patch in self.sites:
                masses = _near_masses(self.sites[patch], self.channel, self.exposure)
                likelihood, joint = masses.sum(axis=1), masses[2, 1]
            else:
                likelihood = self.independent_factors.get(patch, np.ones(3))
                joint = likelihood[2] * self.latest_exposed_if_b.get(patch, self.exposure[2])
            if patch in self.far:
                log_far = self.far[patch]
                f0, f1 = np.exp(log_far - log_far.max())
                likelihood, joint = likelihood * [f0, f1, f1], joint * f1
            i = self.positions[patch]
            observations[i] = (table.column_ids[table.patch_column[i]], likelihood, joint)
        structural, weights, log_s = self.structural.condition(observations, self.exposure[2])
        fallback = {key: np.zeros(len(self.ids)) for key in ('patch', 'spall', 'joint_exposed')}
        fallback['column_any'] = {}
        log_f = 0.
        for name, (idx, branch) in self.fallback.items():
            local = {j: observations[i] for j, i in enumerate(idx) if i in observations}
            values, _, log_z = branch.condition(local, self.exposure[2])
            log_f += log_z
            for key in ('patch', 'spall', 'joint_exposed'):
                fallback[key][idx] = values[key]
            fallback['column_any'][name] = values['any']
        fallback['any'] = 1. - math.prod(1. - p for p in fallback['column_any'].values())
        if not math.isfinite(max(log_s, log_f)):
            raise ValueError('no candidate model explains the observed history')
        trust = mixture_weight(self.initial_trust, log_s, log_f)
        direction = ({d: float(weights[table.direction == d].sum()) for d in ('T', 'B', 'L')}
                     if math.isfinite(log_s) else None)
        demand = ({name: _demand_summary(table.z[:, i], weights) for i, name in enumerate(table.column_ids)}
                  if math.isfinite(log_s) else None)
        structural.update(direction=direction, demand=demand)
        def mix(w):
            # A zero-evidence branch has no well-defined conditional posterior.
            if (w > 0 and log_s == -math.inf) or (w < 1 and log_f == -math.inf):
                return None
            out = {key: w * structural[key] + (1. - w) * fallback[key]
                   for key in ('patch', 'spall', 'joint_exposed', 'any')}
            out['column_any'] = {k: w * structural['column_any'][k] + (1. - w) * p
                                 for k, p in fallback['column_any'].items()}
            return dict(out, trust=w, ranking=rank_patches(self.ids, out['joint_exposed']))
        result = dict(fixed=mix(self.initial_trust), adaptive=mix(trust), direction=direction, demand=demand,
                      shape_assessed=sorted(self.assessed), engineering_declaration=None)
        if include_branches:
            result['branches'] = dict(structural=structural if math.isfinite(log_s) else None,
                                      fallback=fallback if math.isfinite(log_f) else None)
        return result


class _LegacyFarControl(ColumnPriorTrust):
    """The frozen near-only H5 model, ignoring all far captures for inference."""
    def apply_far(self, capture, patch, quality, report):
        far_likelihood(quality, report)
        signature = (FAR_SCHEMA, patch, quality, report)
        if not _repeated(self.captures, capture, patch, self.positions, signature):
            self.captures[capture] = signature
        return False

    def apply_far_record(self, record):
        return _far_record(self, record)

    def apply(self, capture, patch, recipe, reading):
        if isinstance(reading, dict):
            reading = SurfaceReport.from_wire(reading)
        return super().apply(capture, patch, recipe, reading)


class _IndependentLegacy(_LegacyFarControl, IndependentColumn):
    """Preserve the original independent near-reading control when propagation is off."""


class _LegacyPier:
    """Pair two independent frozen column models. Historical trust is per column."""
    def __init__(self, columns):
        self.columns = columns
        self.owner = {p: c for c, model in columns.items() for p in model.ids}
        self.ids = tuple(sorted(self.owner))
        self.positions = {p: i for i, p in enumerate(self.ids)}
        self.source_column = {}

    def _route(self, capture, patch):
        if patch not in self.owner or not isinstance(capture, str) or not capture:
            raise ValueError('unknown capture or patch')
        column = self.owner[patch]
        if capture in self.source_column and self.source_column[capture] != column:
            raise ValueError('one physical capture cannot target two columns')
        return self.columns[column]

    def apply(self, capture, patch, recipe, reading):
        used = self._route(capture, patch).apply(capture, patch, recipe, reading)
        self.source_column[capture] = self.owner[patch]
        return used

    def apply_far(self, capture, patch, quality, report):
        used = self._route(capture, patch).apply_far(capture, patch, quality, report)
        self.source_column[capture] = self.owner[patch]
        return used

    def apply_far_record(self, record):
        return _far_record(self, record)

    def snapshot(self, *, include_branches=False):
        parts = {c: model.snapshot(include_branches=include_branches) for c, model in self.columns.items()}
        def join(section, key):
            return np.array([parts[self.owner[p]][section][key][self.columns[self.owner[p]].positions[p]]
                             for p in self.ids])
        result = dict(local=dict(patch=join('local', 'patch')),
                      shape_assessed=sorted(p for part in parts.values() for p in part['shape_assessed']),
                      engineering_declaration=None)
        for mode in ('fixed', 'adaptive'):
            any_by_column = {c: part[mode]['any'] for c, part in parts.items()}
            result[mode] = dict(patch=join(mode, 'patch'), column_any=any_by_column,
                                any=1. - math.prod(1. - p for p in any_by_column.values()),
                                trust={c: part[mode]['trust'] for c, part in parts.items()})
        if include_branches:
            result['branches'] = {k: join('branches', k) for k in ('structural', 'fallback')}
        return result


@lru_cache(maxsize=1)
def _legacy_p2():
    from forensics.inference.h5_engineering_prior import make_engineering_payload
    payload = make_engineering_payload()
    probs = {p: float(v) for p, v in payload['prior']['structural_probabilities'].items()}
    areas = {row['id']: float(row['area_m2']) for row in payload['scope']['patches']}
    return probs, areas


def create_progression_belief(geometry, agent_cfg, channel=None, *, ordinary=False, table=None):
    """Build an agent from nominal geometry/config, optionally reusing its precomputed nodes."""
    if agent_cfg.get('role', 'agent') != 'agent':
        raise ValueError('agent configuration required')
    if agent_cfg['propagation']:
        if table is None:
            table = build_node_table(geometry, agent_cfg)
        elif table.cfg != agent_cfg or tuple(sorted(geometry, key=lambda z: z.patch_id)) != table.geometry:
            raise ValueError('precomputed nodes do not match the requested agent and geometry')
        return ProgressionPriorTrust(table, channel, ordinary=ordinary)
    from forensics.inference.h5_progression_physics import p2_geometry
    zones = tuple(sorted(geometry, key=lambda z: z.patch_id))
    columns = tuple(sorted({z.column_id for z in zones}))
    if zones != p2_geometry(columns):
        raise ValueError('frozen engineering control requires the complete original P2 column grid')
    probabilities, areas = _legacy_p2()
    model = _IndependentLegacy if ordinary else _LegacyFarControl
    per_column = {}
    for c in columns:
        def rename(mapping):
            return {c + p.removeprefix('P2_C1'): value for p, value in mapping.items()}
        per_column[c] = model(rename(probabilities), rename(areas), channel)
    return per_column[columns[0]] if len(columns) == 1 else _LegacyPier(per_column)
