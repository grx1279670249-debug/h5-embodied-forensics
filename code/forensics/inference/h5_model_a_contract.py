"""Public input contract for the approved visual-only Model A development path.

Small complete partitions are admitted for mathematical unit checks; the
execution adapter separately requires the frozen full 144-position geometry.
The legacy visual and V/Q contracts are never broadened by this module.
"""
from __future__ import annotations

import copy
from collections import Counter
from decimal import Decimal, localcontext

from .h5_contract import InputError, OutOfScope, decimal_value, validate_payload as validate_legacy

SCHEMA_VERSION = "h5.model_a.v1"
OBSERVATION_SCHEMA = "h5.observation_a.v1"
NOISE_DISTRIBUTIONS = {
    "center": ("0.50", "0.05", "0.40", "0.05"),
    "eta025": ("0.25", "0.075", "0.60", "0.075"),
    "eta075": ("0.75", "0.025", "0.20", "0.025"),
    "uniform": ("0.25", "0.25", "0.25", "0.25"),
}
ILLUMINATIONS = (Decimal("0"), Decimal("0.20"), Decimal("0.60"), Decimal("1"))
MAX_POSITIONS = 144
MAX_REPORTS_PER_POSITION = 32
MAX_REPORTS = MAX_POSITIONS * MAX_REPORTS_PER_POSITION


def _keys(value, fields, name):
    if type(value) is not dict or set(value) != set(fields):
        raise InputError(f"{name}: unexpected or missing fields")


def probability(value, name="probability"):
    result = decimal_value(value, name)
    if not 0 <= result <= 1:
        raise InputError(f"{name}: outside [0,1]")
    return result


def quality_fraction(quality):
    """Return exact Decimal f(q); below-gate inputs never become reports."""
    q = probability(quality, "quality")
    if q <= Decimal("0.30"):
        raise OutOfScope("q<=0.30 is precondition failure, not a visual report")
    with localcontext() as context:
        context.prec = max(100, len(q.as_tuple().digits) + 8)
        return min(Decimal(1), (q - Decimal("0.30")) / Decimal("0.50"))


def validate_observation_model(model):
    _keys(model, ("schema_version", "illumination", "noise_distribution"), "observation model")
    if model["schema_version"] != OBSERVATION_SCHEMA:
        raise InputError("unsupported observation-model schema")
    illumination = probability(model["illumination"], "illumination")
    if illumination not in ILLUMINATIONS:
        raise OutOfScope("illumination must be 0 (mathematics only), .20, .60 or 1")
    raw = model["noise_distribution"]
    if type(raw) is not list or len(raw) != 4:
        raise InputError("four joint noise probabilities required")
    noise = tuple(probability(value, "noise probability") for value in raw)
    with localcontext() as context:
        context.prec = max(100, sum(len(v.as_tuple().digits) for v in noise) + 4)
        if sum(noise) != 1:
            raise InputError("joint noise probabilities must sum exactly to one")
    allowed = {tuple(Decimal(v) for v in values) for values in NOISE_DISTRIBUTIONS.values()}
    if noise not in allowed:
        raise OutOfScope("only the four approved synthetic noise settings are supported")
    return illumination, noise


def validate_payload(payload):
    _keys(payload, ("schema_version", "scope", "prior", "model", "reports", "observation_model"), "model A input")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise InputError("unsupported Model A schema")
    validate_observation_model(payload["observation_model"])
    if type(payload["reports"]) is not list:
        raise InputError("reports must be a list")
    if len(payload["reports"]) > MAX_REPORTS:
        raise OutOfScope("Model A mathematical report cap exceeded")
    # Reuse the old PUBLIC structural validator on a separate compatibility
    # view. New report quality is validated before substituting reference q;
    # the user's input and the old validator remain unchanged.
    legacy = copy.deepcopy({key: value for key, value in payload.items() if key != "observation_model"})
    legacy["schema_version"] = "h5.offline.v1"
    for original, report in zip(payload["reports"], legacy["reports"]):
        if type(original) is not dict or "quality" not in original:
            raise InputError("report quality required")
        quality_fraction(original["quality"])
        report["quality"] = "0.80"
    validate_legacy(legacy)
    if len(payload["scope"]["patches"]) > MAX_POSITIONS:
        raise OutOfScope("at most 144 positions are supported")
    if decimal_value(payload["prior"]["gamma_rate"]) != 1:
        raise OutOfScope("Model A development requires Gamma shape=rate=1")
    counts = Counter(report["patch_id"] for report in payload["reports"])
    if counts and max(counts.values()) > MAX_REPORTS_PER_POSITION:
        raise OutOfScope("at most 32 mathematical reports per position are supported")


def adapt_payload(old, illumination="1", noise="center"):
    """Deep-copy a legacy payload into Model A; no prior is reconstructed."""
    if type(old) is not dict or old.get("schema_version") != "h5.offline.v1":
        raise InputError("adapt_payload requires an explicit legacy visual payload")
    if isinstance(noise, str):
        if noise not in NOISE_DISTRIBUTIONS:
            raise InputError("unknown noise configuration name")
        noise = NOISE_DISTRIBUTIONS[noise]
    result = copy.deepcopy(old)
    result["schema_version"] = SCHEMA_VERSION
    result["observation_model"] = {
        "schema_version": OBSERVATION_SCHEMA,
        "illumination": illumination,
        "noise_distribution": list(noise),
    }
    validate_payload(result)
    return result
