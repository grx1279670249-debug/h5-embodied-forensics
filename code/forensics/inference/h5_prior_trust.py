"""Update trust in a column prior from deployable observations of registered targets.

One physical capture contributes one predeclared target to the trust calculation.
Within-site repeats share the same latent exposure, obstruction and appearance.
The fallback's Gamma intensity is common to all patches of one column.
"""
from functools import lru_cache
import math

import numpy as np
from scipy.special import expit, logsumexp, roots_genlaguerre

from forensics.inference.h5_view_evidence import B_MASK, STATES
from forensics.policies.h5_view_allocation import as_recipe


def mixture_weight(initial, log_structural, log_fallback):
    if not 0 < initial < 1:
        raise ValueError("interior model probability required")
    return float(expit(math.log(initial) - math.log1p(-initial) + log_structural - log_fallback))


class SiteFactors:
    """Joint likelihood of one site's observations, up to a common scale for all candidate priors."""
    def __init__(self):
        self.values = np.ones(len(STATES))

    def include(self, channel, recipe, reading):
        labels, law = channel.law(as_recipe(recipe))
        candidate = self.values * law[labels.index(reading)]
        scale = float(candidate.max())
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("joint observations outside the declared model")
        self.values = candidate / scale

    def conditional(self, channel):
        # Starting with equal B masses gives the two conditional nuisance distributions.
        joint = self.values * (2 * channel.initial(.5))
        return np.array([joint[~B_MASK].sum(), joint[B_MASK].sum()])


def local_relation_estimates(factors, channels, prior, initial_trust):
    """Both relationship models use the same physical readout conditional on a full latent state."""
    if not 0 < prior < 1 or len(channels) != 2:
        raise ValueError("two candidate models and an interior damage prior required")
    masses = np.stack([factors.conditional(ch) for ch in channels]) * [1-prior, prior]
    normalizers = masses.sum(axis=1)
    if np.any(normalizers <= 0):
        raise ValueError("a candidate relation cannot explain this history")
    conditional = masses[:, 1] / normalizers
    adaptive = mixture_weight(initial_trust, *np.log(normalizers))
    return dict(trust=adaptive, structural=float(conditional[0]), fallback=float(conditional[1]),
                fixed=float(initial_trust*conditional[0]+(1-initial_trust)*conditional[1]),
                adaptive=float(adaptive*conditional[0]+(1-adaptive)*conditional[1]))


@lru_cache(maxsize=16)
def gamma_rule(shape, rate, order):
    if not all(math.isfinite(v) and v > 0 for v in (shape,rate)) or not isinstance(order,int) or order < 2:
        raise ValueError("invalid Gamma quadrature configuration")
    nodes, weights = roots_genlaguerre(order, shape-1)
    if not np.all(weights > 0) or not np.isfinite(weights.sum()):
        raise ValueError("unrepresentable quadrature weights")
    return nodes / rate, np.log(weights/weights.sum())


class ColumnPriorTrust:
    def __init__(self, structural, areas, channel, *, initial_trust=.5, gamma_shape=1., gamma_rate=1., nodes=32):
        if not structural or set(structural) != set(areas) or not 0 < initial_trust < 1:
            raise ValueError("complete matching column scope and interior initial trust required")
        self.ids = tuple(sorted(structural))
        self.positions = {p:i for i,p in enumerate(self.ids)}
        self.structural = np.array([structural[p] for p in self.ids], dtype=float)
        area = np.array([areas[p] for p in self.ids], dtype=float)
        if not np.all((self.structural>0)&(self.structural<1)) or not np.all(np.isfinite(area)&(area>0)):
            raise ValueError("invalid structural probabilities or represented area")
        self.shares = area / math.fsum(area)
        intensity, self.log_quadrature_weights = gamma_rule(gamma_shape,gamma_rate,nodes)
        self.fallback = -np.expm1(-intensity[:,None]*self.shares)
        marginal = -np.expm1(-gamma_shape*np.log1p(self.shares/gamma_rate))
        self.initial_trust = initial_trust
        self.local_prior = initial_trust*self.structural+(1-initial_trust)*marginal
        self.channel = channel
        self.sites = {}
        self.captures = {}
        self.assessed = set()

    def apply(self, capture, patch, recipe, reading):
        """A failed acquisition has reading None. A conflicting capture cannot modify the posterior."""
        if not isinstance(capture,str) or not capture or patch not in self.positions:
            raise ValueError("unknown source or patch")
        recipe = as_recipe(recipe)
        signature = (patch,recipe,reading)
        if capture in self.captures:
            if self.captures[capture] != signature:
                raise ValueError("conflicting content or target for one physical capture")
            return False
        if reading is not None:
            factors = self.sites.get(patch)
            if factors is None:
                factors = SiteFactors()
            factors.include(self.channel,recipe,reading)
            self.sites[patch] = factors
            if getattr(reading,"shape","unassessed") != "unassessed":
                self.assessed.add(patch)
        self.captures[capture] = signature
        return reading is not None

    def snapshot(self, *, include_branches=False):
        l0, l1 = np.ones((2,len(self.ids)))
        for patch,factors in self.sites.items():
            i = self.positions[patch]
            l0[i], l1[i] = factors.conditional(self.channel)
        def condition(prior):
            numerator = prior*l1
            density = (1-prior)*l0+numerator
            return numerator/density, np.log(density).sum(axis=-1)
        s, log_s = condition(self.structural)
        f, log_nodes = condition(self.fallback)
        log_terms = self.log_quadrature_weights+log_nodes
        log_f = logsumexp(log_terms)
        node_posterior = np.exp(log_terms-log_f)
        f_mean = node_posterior@f
        local, _ = condition(self.local_prior)
        with np.errstate(divide="ignore"):
            any_s = -np.expm1(np.log1p(-s).sum())
            any_f = node_posterior @ -np.expm1(np.log1p(-f).sum(axis=1))
        trust = mixture_weight(self.initial_trust,log_s,log_f)
        def combine(w):
            return dict(patch=w*s+(1-w)*f_mean, any=float(w*any_s+(1-w)*any_f), trust=w)
        result = dict(fixed=combine(self.initial_trust), adaptive=combine(trust), local=dict(patch=local),
                      shape_assessed=sorted(self.assessed), engineering_declaration=None)
        if include_branches:
            result["branches"] = dict(structural=s, fallback=f_mean)
        return result
