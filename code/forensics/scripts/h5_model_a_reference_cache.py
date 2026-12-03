"""Read-only reuse of verified references from one explicitly selected old run.

Only unchanged independent-reference results may be reused.  The float routes
and every comparison must be executed again by the calling delivery runner.
This module never calls a model, writes an archive, or scans sibling run trees.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import sys

import mpmath

from .h5_offline_delivery import _compare


_REFERENCE_RELATIVE = "code/forensics/inference/h5_model_a_reference.py"
_CURRENT_REFERENCE = Path(__file__).resolve().parents[1]/"inference/h5_model_a_reference.py"
_POSITIVE_METHOD = "independent_model_a_positive_tanh_sinh"
_ANALYTIC_METHOD = "independent_model_a_laplace"
_HEX = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False)+"\n").encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _json(path):
    def reject_constant(token):
        raise ValueError("nonfinite JSON constant: "+token)
    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


class HistoricalReferences:
    """Verify and load same-input references from exactly ``previous_output``.

    The caller is responsible for passing its own pipeline's predecessor;
    there is deliberately no automatic fallback to a sibling's archive.
    Source/environment mismatch is a hard constructor error.  An individual
    incomplete, corrupt or incompatible record is a cache miss and is logged
    in ``rejections`` using only its computation ID and a reason.
    """
    def __init__(self, previous_output):
        self.previous_output = Path(previous_output).resolve()
        current_hash = hashlib.sha256(_CURRENT_REFERENCE.read_bytes()).hexdigest()
        frozen = self.previous_output/"frozen_source"/_REFERENCE_RELATIVE
        frozen_hash = hashlib.sha256(frozen.read_bytes()).hexdigest()
        declared = _json(self.previous_output/"source_hashes.json")
        if type(declared) is not dict or declared.get(_REFERENCE_RELATIVE) != frozen_hash:
            raise ValueError("historical reference source does not match its frozen manifest")
        if frozen_hash != current_hash:
            raise ValueError("historical independent-reference source differs from current source")
        environment = _json(self.previous_output/"environment.json")
        expected = {"python": sys.version, "mpmath": mpmath.__version__}
        if type(environment) is not dict or any(environment.get(k) != v for k, v in expected.items()):
            raise ValueError("historical Python/mpmath environment differs from current environment")
        self.reference_source_sha256 = current_hash
        self.reference_environment_sha256 = _digest(expected)
        self._frozen_path = frozen
        self._by_input = {}
        index = _json(self.previous_output/"numerical_checks/index.json")
        if type(index) is not dict or type(index.get("rows")) is not list:
            raise ValueError("historical numerical index is missing its rows")
        for row in index["rows"]:
            if type(row) is not dict:
                raise ValueError("invalid historical numerical index row")
            computation = row.get("computation_id")
            payload_hash = row.get("input_sha256")
            # Resource-only unstarted rows may have no archived computation.
            if computation is None or payload_hash is None:
                continue
            if (type(computation) is not str or not _HEX.fullmatch(computation)
                    or type(payload_hash) is not str or not _HEX.fullmatch(payload_hash)):
                raise ValueError("historical numerical identities must be SHA256 values")
            self._by_input.setdefault(payload_hash, set()).add(computation)
        self.rejections = {}
        self.hits = self.misses = 0

    def _unchanged_source(self):
        if (hashlib.sha256(_CURRENT_REFERENCE.read_bytes()).hexdigest() != self.reference_source_sha256
                or hashlib.sha256(self._frozen_path.read_bytes()).hexdigest() != self.reference_source_sha256):
            raise ValueError("reference source changed after historical cache validation")
        if self.reference_environment_sha256 != _digest({"python": sys.version, "mpmath": mpmath.__version__}):
            raise ValueError("reference environment changed after historical cache validation")

    @staticmethod
    def _route(routes, name, precision, subdivided, analytic=False):
        route = routes.get(name)
        if type(route) is not dict or type(route.get("result")) is not dict:
            raise ValueError("missing completed reference route "+name)
        value = route["result"]
        diagnostics = value.get("diagnostics")
        if (value.get("status") != "ok" or type(diagnostics) is not dict
                or diagnostics.get("precision") != precision
                or diagnostics.get("subdivided") is not subdivided
                or diagnostics.get("method") != (_ANALYTIC_METHOD if analytic else _POSITIVE_METHOD)):
            raise ValueError("reference route identity/status mismatch: "+name)
        return value

    def load(self, payload, analytic=False):
        """Return ``(reference, provenance)`` or None; never compute a model."""
        if type(analytic) is not bool:
            raise ValueError("analytic must be boolean")
        self._unchanged_source()
        supplied = _canonical(payload)
        payload_hash = hashlib.sha256(supplied).hexdigest()
        for computation in sorted(self._by_input.get(payload_hash, ())):
            try:
                folder = self.previous_output/"numerical_checks"/computation
                archived_input = _json(folder/"input.json")
                if _canonical(archived_input) != supplied:
                    raise ValueError("archived input differs from requested canonical input")
                reference = _json(folder/"reference.json")
                if (type(reference) is not dict or reference.get("complete") is not True
                        or "error" in reference or "traceback" in reference):
                    raise ValueError("historical reference is incomplete or failed")
                routes = reference.get("routes")
                if type(routes) is not dict:
                    raise ValueError("historical reference lacks routes")
                p60 = self._route(routes, "precision60", 60, False)
                p80 = self._route(routes, "precision80", 80, False)
                divided = self._route(routes, "subdivided80", 80, True)
                patches = payload.get("scope", {}).get("patches")
                if type(patches) is not list or not patches:
                    raise ValueError("requested payload has no complete patch scope")
                pids = {row["id"] for row in patches}
                if len(pids) != len(patches):
                    raise ValueError("duplicate requested patch identity")
                checks = {"60_80": _compare(p60, p80, "1e-30", pids),
                          "80_subdivided": _compare(p80, divided, "1e-30", pids)}
                if analytic:
                    exact = self._route(routes, "analytic80", 80, False, analytic=True)
                    checks["analytic_80"] = _compare(exact, p80, "1e-30", pids)
                if not all(value.get("passed") is True for value in checks.values()):
                    raise ValueError("historical independent routes fail strict numerical comparison")
                # Canonical serialisability is checked for the complete archive;
                # the result digest excludes wall/CPU counters so the two own-run
                # histories retain comparable, path-independent provenance.
                _canonical(reference)
                wanted = ("precision60", "precision80", "subdivided80") + (("analytic80",) if analytic else ())
                provenance = {
                    "kind": "verified_same_input_historical_reference",
                    "reused": True,
                    "old_computation_id": computation,
                    "input_sha256": payload_hash,
                    "reference_results_sha256": _digest({name: routes[name]["result"] for name in wanted}),
                    "reference_source_sha256": self.reference_source_sha256,
                    "reference_environment_sha256": self.reference_environment_sha256,
                    "validated_routes": list(wanted),
                    "threshold": "1e-30",
                    "historical_main_result_required": False,
                    "historical_cpu_recounted": False,
                }
                self.hits += 1
                return copy.deepcopy(reference), provenance
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.rejections[computation] = str(exc)
        self.misses += 1
        return None
