"""Private, same-model reference world for the approved sequential H5 pilot.

This is a synthetic generator, not an engineering calibration or an evidence
validator.  ``observe`` returns only a reported qualification and outcome.
``snapshot`` is a private runner/auditor interface and must never be passed to
the provenance projection, inference input, or an action policy.
"""
from __future__ import annotations

import copy
import math
from decimal import Decimal, InvalidOperation, localcontext

from forensics.inference.h5_contract import InputError, OutOfScope, validate_payload
from forensics.sim.bridge_damage import rng_for


OUTCOMES = ("buckling_cue", "suspected", "local_no_detection")
JOINT_OUTCOMES = ((False, "indeterminate"),) + tuple((True, y) for y in OUTCOMES)
STAGES = (
    "eligibility_rejection",
    "eligible_mimic_trigger",
    "base_classification",
    "ineligible_mimic_trigger",
    "ordinary_admission",
    "background_classification",
)
RNG_NAMESPACE = "h5_reference_v1"

_CENTRE = {
    "exposure_probability": "0.55",
    "column_mimic_probability": "0.10",
    "source_degraded_probability": "0.10",
    "false_admission": "0.05",
    "false_rejection": "0.10",
    "joint_mimic_trigger": "0.50",
    "eligible_mimic_trigger": "0.80",
    "visual_table": {
        "normal": {"absent": ["0.02", "0.05", "0.93"],
                   "present": ["0.90", "0.05", "0.05"]},
        "degraded": {"absent": ["0.10", "0.15", "0.75"],
                     "present": ["0.60", "0.15", "0.25"]},
    },
    "background": ["0.10", "0.80", "0.10"],
}


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise InputError(f"{name}: finite decimal number required")
    try:
        exact = Decimal(str(value))
    except InvalidOperation as exc:
        raise InputError(f"{name}: invalid decimal number") from exc
    if not exact.is_finite():
        raise InputError(f"{name}: finite decimal number required")
    number = float(exact)
    if not math.isfinite(number) or (exact != 0 and number == 0):
        raise InputError(f"{name}: value is not representable as a finite float")
    if 0 < exact < 1 and number == 1:
        raise InputError(f"{name}: float conversion erased the positive complement")
    return number


def _prob(value, name):
    number = _number(value, name)
    if not 0 <= number <= 1:
        raise InputError(f"{name}: probability outside [0,1]")
    return number


def _model_numbers(model):
    """Validate an isolated probability table without using inference formulas."""
    if not isinstance(model, dict) or set(model) != set(_CENTRE):
        raise InputError("model: unexpected or missing fields")
    values = {key: _prob(value, key) for key, value in model.items()
              if key not in ("visual_table", "background")}
    table = model["visual_table"]
    if not isinstance(table, dict) or set(table) != {"normal", "degraded"}:
        raise InputError("visual table requires normal and degraded states")

    def row(value):
        if not isinstance(value, list) or len(value) != 3:
            raise InputError("classification requires three probabilities")
        converted = [_prob(p, "classification probability") for p in value]
        with localcontext() as ctx:
            ctx.prec = 100
            if sum(Decimal(str(p)) for p in value) != 1:
                raise InputError("classification probabilities must sum to one")
        return converted

    values["visual_table"] = {}
    for state, rows in table.items():
        if not isinstance(rows, dict) or set(rows) != {"absent", "present"}:
            raise InputError("visual table requires absent and present rows")
        values["visual_table"][state] = {key: row(value) for key, value in rows.items()}
    values["background"] = row(model["background"])
    return values


def _bit(value, name):
    if type(value) not in (bool, int) or value not in (0, 1):
        raise InputError(f"{name}: boolean or integer 0/1 required")
    return bool(value)


def joint_probabilities(model, *, b, e, m, c):
    """Return the four joint probabilities in ``JOINT_OUTCOMES`` order.

    This explicit path-sum calculation is independent of the inference
    likelihood helper. The actual observer below separately executes the
    qualification, trigger, and classification stages.
    """
    b, e, m, c = (_bit(value, name) for value, name in
                  ((b, "b"), (e, "e"), (m, "m"), (c, "c")))
    p = _model_numbers(model)
    if e:
        rejected = p["false_rejection"]
        admitted = 1.0 - rejected
        trigger = p["eligible_mimic_trigger"] if m else 0.0
        base = p["visual_table"]["degraded" if c else "normal"]["present" if b else "absent"]
        classes = [admitted * (1.0 - trigger) * value for value in base]
        classes[0] += admitted * trigger
    else:
        trigger = p["joint_mimic_trigger"] if m else 0.0
        ordinary_path = (1.0 - trigger) * p["false_admission"]
        rejected = (1.0 - trigger) * (1.0 - p["false_admission"])
        classes = [ordinary_path * value for value in p["background"]]
        classes[0] += trigger
    return (rejected, *classes)


def _equal_numbers(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected)
                and all(_equal_numbers(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_equal_numbers(a, b) for a, b in zip(actual, expected)))
    return Decimal(actual) == Decimal(expected)


class ReferenceWorld:
    """Private static states and capture-keyed report residuals.

    Only the approved centre is executable here. Arbitrary positive partitions
    are allowed for isolated unit checks; the pilot environment separately
    enforces the actual complete 144-position geometry and public prior.
    Fixture overrides use ``{patch_id: {"b": bool, "e": bool, "m": bool}}``.
    They are disclosed in private snapshots and do not alter public priors.
    """

    def __init__(self, base_payload, seed: int, *, cell_overrides=None,
                 source_degraded_override=None):
        validate_payload(base_payload)
        if base_payload["reports"]:
            raise InputError("reference world requires an empty report history")
        if type(seed) is not int:
            raise InputError("private scene seed must be an integer")
        prior = base_payload["prior"]
        if not (_equal_numbers(base_payload["model"], _CENTRE)
                and Decimal(prior["mixture_weight"]) == Decimal("0.5")
                and Decimal(prior["gamma_shape"]) == 1
                and Decimal(prior["gamma_rate"]) == 1):
            raise OutOfScope("sequential reference world supports the approved centre only")
        if source_degraded_override is not None and type(source_degraded_override) is not bool:
            raise InputError("source fixture override must be an explicit boolean")
        overrides = {} if cell_overrides is None else copy.deepcopy(cell_overrides)
        ids = {p["id"] for p in base_payload["scope"]["patches"]}
        if not isinstance(overrides, dict) or not set(overrides) <= ids:
            raise InputError("cell fixture overrides contain an unknown position")
        for value in overrides.values():
            if not isinstance(value, dict) or not set(value) <= {"b", "e", "m"}:
                raise InputError("cell fixture overrides require b/e/m fields")
            if any(type(bit) is not bool for bit in value.values()):
                raise InputError("cell fixture overrides must be explicit booleans")

        self._seed = seed
        self._model = _model_numbers(base_payload["model"])
        self._cache = {}
        self._audits = []
        world_audit = {}

        def bernoulli(name, probability, *keys):
            draw = rng_for(seed, RNG_NAMESPACE, "world", name, *keys).random()
            result = draw < probability
            return result, {"status": "executed", "uniform": draw,
                            "probability": probability, "sampled": result}

        structural, world_audit["branch"] = bernoulli("branch", float(prior["mixture_weight"]))
        intensity = None
        world_audit["lambda"] = {"status": "not_executed", "reason": "structural_branch"}
        if not structural:
            uniform = rng_for(seed, RNG_NAMESPACE, "world", "lambda").random()
            intensity = -math.log1p(-uniform) / float(prior["gamma_rate"])
            world_audit["lambda"] = {
                "status": "executed", "uniform": uniform, "value": intensity,
                "distribution": "Gamma(shape=1, rate=1)",
                "method": "inverse_exponential_cdf",
            }
        source, world_audit["source"] = bernoulli(
            "source", self._model["source_degraded_probability"])
        world_audit["source"]["override"] = source_degraded_override
        if source_degraded_override is not None:
            source = source_degraded_override
        world_audit["source"]["effective"] = source

        rows = base_payload["scope"]["patches"]
        areas = {row["id"]: _number(row["area_m2"], "area") for row in rows}
        area_sum = math.fsum(areas.values())
        if not math.isfinite(area_sum) or area_sum <= 0:
            raise InputError("finite positive total area required")
        cells = {}
        world_audit["cells"] = {}
        for pid in sorted(ids):
            share = areas[pid] / area_sum
            if not share > 0:
                raise InputError("area normalization erased positive support")
            p_event = (_prob(prior["structural_probabilities"][pid], "structural probability")
                       if structural else -math.expm1(-intensity * share))
            p_mimic = -math.expm1(math.log1p(-self._model["column_mimic_probability"]) * share)
            probabilities = {"b": p_event, "e": self._model["exposure_probability"], "m": p_mimic}
            cell = {"area_share": share, "event_probability": p_event,
                    "mimic_probability": p_mimic}
            audit = {}
            for name, probability in probabilities.items():
                value, audit[name] = bernoulli(name, probability, pid)
                audit[name]["override"] = overrides.get(pid, {}).get(name)
                cell[name] = overrides.get(pid, {}).get(name, value)
                audit[name]["effective"] = cell[name]
            cells[pid] = cell
            world_audit["cells"][pid] = audit
        self._private = {
            "schema_version": "h5.reference_world.private.v1",
            "origin": "same_model_synthetic_reference",
            "seed": seed, "rng_namespace": RNG_NAMESPACE,
            "branch": "S" if structural else "F", "lambda": intensity,
            "source_degraded": source, "cells": cells,
            "world_draw_audit": world_audit,
            "fixture_overrides": {"cells": overrides, "source_degraded": source_degraded_override},
            "observation_audits": self._audits,
        }

    def observe(self, acquisition_id, patch_id, quality, *, uniform_overrides=None):
        """Produce one public R/Y for an already successful synthetic capture.

        The environment is responsible for establishing the capture and
        freezing its processing request before calling this method. Repeating
        the same capture/position reuses its report; a changed quality or
        fixture declaration is an error, never a fresh observation.
        """
        if not isinstance(acquisition_id, str) or not acquisition_id:
            raise InputError("nonempty acquisition ID required")
        if not isinstance(patch_id, str) or patch_id not in self._private["cells"]:
            raise InputError("unknown reference-world position")
        quality_number = _prob(quality, "quality")
        quality_exact = Decimal(str(quality))
        if quality_exact < Decimal("0.80"):
            raise OutOfScope("reference observer is defined only for q>=0.80")
        controls = {} if uniform_overrides is None else copy.deepcopy(uniform_overrides)
        if not isinstance(controls, dict) or not set(controls) <= set(STAGES):
            raise InputError("unknown observation uniform override stage")
        controls = {name: _number(value, name) for name, value in controls.items()}
        if any(not 0 <= value < 1 for value in controls.values()):
            raise InputError("observation uniform overrides must lie in [0,1)")
        cache_key = (acquisition_id, patch_id)
        signature = (quality_exact, controls)
        if cache_key in self._cache:
            cached_signature, report = self._cache[cache_key]
            if signature != cached_signature:
                raise InputError("same capture/position cannot change quality or sampler overrides")
            return copy.deepcopy(report)

        stages = {name: {"status": "not_executed", "reason": "not_on_realized_path"}
                  for name in STAGES}
        cell = self._private["cells"][patch_id]

        def uniform(stage):
            draw = (controls[stage] if stage in controls else
                    rng_for(self._seed, RNG_NAMESPACE, "observation",
                            acquisition_id, patch_id, stage).random())
            stages[stage] = {"status": "executed", "uniform": draw,
                             "uniform_origin": "fixture" if stage in controls else "rng"}
            return draw

        def event(stage, probability):
            result = uniform(stage) < probability
            stages[stage].update(probability=probability, result=result)
            return result

        def classify(stage, row):
            draw = uniform(stage)
            if draw < row[0]:
                result = OUTCOMES[0]
            elif draw < row[0] + row[1]:
                result = OUTCOMES[1]
            else:
                result = OUTCOMES[2]
            stages[stage].update(probabilities=list(row), result=result)
            return result

        if cell["e"]:
            if event("eligibility_rejection", self._model["false_rejection"]):
                report = {"qualification": False, "outcome": "indeterminate"}
                path = "eligible_rejected"
            else:
                trigger = False
                if cell["m"]:
                    trigger = event("eligible_mimic_trigger", self._model["eligible_mimic_trigger"])
                else:
                    stages["eligible_mimic_trigger"]["reason"] = "static_mimic_absent"
                if trigger:
                    outcome, path = "buckling_cue", "eligible_mimic_trigger"
                else:
                    row = self._model["visual_table"][
                        "degraded" if self._private["source_degraded"] else "normal"][
                        "present" if cell["b"] else "absent"]
                    outcome = classify("base_classification", row)
                    path = "eligible_base_classification"
                report = {"qualification": True, "outcome": outcome}
        else:
            trigger = False
            if cell["m"]:
                trigger = event("ineligible_mimic_trigger", self._model["joint_mimic_trigger"])
            else:
                stages["ineligible_mimic_trigger"]["reason"] = "static_mimic_absent"
            if trigger:
                report = {"qualification": True, "outcome": "buckling_cue"}
                path = "ineligible_joint_mimic_trigger"
            elif event("ordinary_admission", self._model["false_admission"]):
                report = {"qualification": True,
                          "outcome": classify("background_classification", self._model["background"])}
                path = "ineligible_ordinary_admission"
            else:
                report = {"qualification": False, "outcome": "indeterminate"}
                path = "ineligible_rejected"
        self._audits.append({
            "acquisition_id": acquisition_id, "patch_id": patch_id,
            "quality": str(quality_exact), "quality_float": quality_number,
            "uniform_overrides": controls, "stages": stages, "path": path,
            "report": copy.deepcopy(report),
        })
        self._cache[cache_key] = (signature, copy.deepcopy(report))
        return copy.deepcopy(report)

    def snapshot(self):
        """Deep-copy private states and actual sampler paths for audit only."""
        return copy.deepcopy(self._private)
