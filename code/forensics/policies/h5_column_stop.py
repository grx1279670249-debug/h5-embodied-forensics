"""First-stop proposals for a single registered column. Only acquired public readings enter this API."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from forensics.inference.h5_prior_trust import ColumnPriorTrust, SiteFactors
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.policies.h5_view_allocation import as_recipe

METHODS = ("first", "vote", "independent", "h5", "fixed")
PROBABILITY_METHODS = METHODS[2:]


@lru_cache(maxsize=16384)
def _single_likelihood(channel, recipe, report):
    factors = SiteFactors()
    factors.include(channel, recipe, report)
    return factors.conditional(channel)


class IndependentFactors:
    """Marginalize optical nuisance states anew for each genuinely new acquisition."""
    def __init__(self):
        self.masses = np.ones(2)

    def include(self, channel, recipe, reading):
        masses = self.masses * _single_likelihood(channel, recipe, reading)
        scale = float(masses.max())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("independent reports outside model")
        self.masses = masses / scale

    def conditional(self, channel):
        return self.masses


class IndependentColumn(ColumnPriorTrust):
    def apply(self, capture, patch, recipe, reading):
        new_site = (capture not in self.captures and reading is not None and
                    patch in self.positions and patch not in self.sites)
        if new_site:
            self.sites[patch] = IndependentFactors()
        try:
            return super().apply(capture, patch, recipe, reading)
        except (ValueError, ArithmeticError):
            if new_site:
                del self.sites[patch]
            raise


class ColumnStopper:
    def __init__(self, method, structural, areas, channel, *, belief=None):
        if method not in METHODS:
            raise ValueError("unregistered stopping method")
        self.method = method
        self.scope = frozenset(areas)
        self.captures = {}
        self.cues = defaultdict(list)
        self.clear = set()
        self.seen = set()
        self.local_negative = set()
        self.integrity_error = None
        self.last = None
        self.belief = belief
        if belief is not None and (method not in PROBABILITY_METHODS or set(belief.ids) != self.scope):
            raise ValueError("an injected belief must match the registered probability method and column")
        if method in PROBABILITY_METHODS and self.belief is None:
            model = IndependentColumn if method == "independent" else ColumnPriorTrust
            self.belief = model(structural, areas, channel)

    @classmethod
    def from_progression(cls, method, geometry, agent_cfg, channel, *, table=None):
        from forensics.inference.h5_progression_prior import create_progression_belief
        geometry = tuple(geometry)
        if len({z.column_id for z in geometry}) != 1:
            raise ValueError("a stopping proposal applies to one registered column")
        areas = {z.patch_id: z.area for z in geometry}
        belief = (create_progression_belief(geometry, agent_cfg, channel,
                  ordinary=method == "independent", table=table) if method in PROBABILITY_METHODS else None)
        return cls(method, None, areas, channel, belief=belief)

    def observe_far(self, record):
        """A far report may reweight an existing proposal; only a near cue can create one."""
        from forensics.inference.h5_progression_prior import FAR_FIELDS, FAR_SCHEMA, far_likelihood
        if self.integrity_error:
            return self.last
        try:
            if set(record) != FAR_FIELDS or record["schema"] != FAR_SCHEMA:
                raise ValueError("unsupported far report")
            capture, patch = record["capture_id"], record["patch_id"]
            if not isinstance(capture, str) or not capture or patch not in self.scope:
                return self._invalid("unbound_source_or_position")
            quality, report = record["quality"], record["report"]
            far_likelihood(quality, report)
            signature = (FAR_SCHEMA, patch, quality, report)
            if capture in self.captures:
                if self.captures[capture] != signature:
                    return self._invalid("inconsistent_capture_identity")
                return self.last
            if self.belief is not None and hasattr(self.belief, "apply_far_record"):
                self.belief.apply_far_record(record)
            self.captures[capture] = signature
        except (TypeError, KeyError, ValueError):
            return self._invalid("unverifiable_far_report")
        self.last = self._best()
        return self.last

    def observe(self, capture, patch, pose, recipe, report):
        """Return the best admissible claim at this prefix, independent of the eventual threshold."""
        if self.integrity_error:
            return self.last
        if not isinstance(capture,str) or not capture or not isinstance(pose,str) or not pose or patch not in self.scope:
            return self._invalid("unbound_source_or_position")
        try:
            recipe = as_recipe(recipe)
            reading = None if report is None else SurfaceReport.from_wire(report)
        except (TypeError,ValueError,KeyError,IndexError):
            return self._invalid("unverifiable_report")
        signature = (patch, pose, recipe, reading)
        if capture in self.captures:
            if self.captures[capture] != signature:
                return self._invalid("inconsistent_capture_identity")
            return self.last
        self.captures[capture] = signature
        if self.belief is not None:
            self.belief.apply(capture, patch, recipe, reading)
        if reading is not None:
            if reading.exposure == "seen":
                self.seen.add(patch)
            if reading.local_negative:
                self.local_negative.add(patch)
            if reading.shape == "clear":
                self.clear.add(patch)
            if reading.shape == "cue":
                self.cues[patch].append((capture,pose))
        self.last = self._best()
        return self.last

    def _invalid(self, reason):
        self.integrity_error = reason
        self.last = {"transfer": reason}
        return self.last

    def _best(self):
        if not self.cues:
            return None
        if self.belief is not None:
            key = "fixed" if self.method == "fixed" else "adaptive"
            if hasattr(self.belief, "patch_probabilities"):
                values = self.belief.patch_probabilities(key)
            else:
                branch = self.belief.snapshot()[key]
                if branch is None:
                    return self._invalid("positive_fixed_trust_in_zero_likelihood_branch")
                values = branch["patch"]
            patch = min(self.cues, key=lambda p:(-values[self.belief.positions[p]],p))
            value = float(values[self.belief.positions[patch]])
            roots = [c for c,_ in self.cues[patch]]
        else:
            for patch in sorted(self.cues):
                choices = self.cues[patch]
                roots = [choices[0][0]]
                if self.method == "vote":
                    second = next((c for c,pose in choices[1:] if pose != choices[0][1]),None)
                    if second is None:
                        continue
                    roots.append(second)
                break
            else:
                return None
            value = 1.
        return dict(patch=patch, score=value, support=roots,
                    conflicting_shape=patch in self.clear,
                    conflicting_exposure=patch in self.local_negative and patch in self.seen)


def decision(proposal, cutoff):
    if proposal and "transfer" in proposal:
        return "transferred"
    if proposal and cutoff is not None and proposal["score"] >= cutoff / 100:
        return "positive"
    return "continue"
