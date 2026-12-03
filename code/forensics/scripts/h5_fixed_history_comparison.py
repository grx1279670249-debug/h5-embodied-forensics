"""Frozen model-A history comparison; no world generation or shared-model rerun.

The archive argument is one accepted ``lineage_*/assembled`` directory. Private
truth is read only by the scoring phase, after predictions have been completed.
This is a paired, descriptive development comparison of old discrete-patch B
semantics. The separate finite-event mapping prototype is not used here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback


VERSION = "h5.fixed_history_comparison.v1"
METHODS = ("prior", "independent", "source_mean", "shared_cached")
LIGHTS = ("1", "0.60", "0.20")
NOISES = ("center", "eta25", "eta75", "uniform")
TOLERANCE = 1e-9
SUBSETS = ("full_scope", "observed_positions", "unobserved_positions")
PAIRS = (("independent", "shared_cached"), ("source_mean", "shared_cached"),
         ("prior", "shared_cached"), ("source_mean", "independent"),
         ("independent", "prior"), ("source_mean", "prior"))


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def load(path):
    def invalid(value):
        raise ValueError("nonfinite JSON constant: " + value)
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value))


def write_csv(path, rows):
    """Wide raw plotting table; an empty field represents an undefined metric."""
    require(bool(rows), "nonempty CSV table required")
    fields = list(rows[0])
    require(all(set(row) == set(fields) for row in rows), "CSV row schema differs")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    base = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), base/"inference/h5_fixed_history_baselines.py",
             base/"inference/h5_model_a.py", base/"inference/h5_model_a_contract.py",
             base/"inference/h5_offline.py", base/"inference/h5_contract.py"]
    return {str(p.relative_to(base)): file_sha(p) for p in paths}


def protocol():
    return dict(schema_version=VERSION, methods=list(METHODS),
        scope="old model-A fixed public histories; no new finite-event truth or observation likelihood",
        methods_module="forensics.inference.h5_fixed_history_baselines",
        independent="same joint damage prior; each report marginalizes E/M/C separately",
        source_mean="same joint damage prior; arithmetic mean of report log likelihoods within each current-prefix (patch, source) group",
        prior="same complete damage prior with reports ignored",
        shared_cached="accepted shared E/M/C model output from the exact same public input",
        refinement_tolerance=TOLERANCE,
        refinement_fields=["patches.*.event", "global.any_event", "global.branch_structural"],
        scoring_prefixes="start and each completed action; end checked but never scored again",
        natural_aggregation="average 12 light/noise derivatives within each base, then equal-weight mean over eight bases; condition-specific summaries also shown",
        paired_differences=[dict(left=a, right=b, direction="left minus right") for a,b in PAIRS],
        local_subsets=list(SUBSETS),
        mechanisms="sixteen directed fixtures individually; never pooled with natural means",
        scientific_claims=["descriptive belief-quality comparison only", "no statistical significance or stopping-risk claim",
            "no new-event-mapping validation", "matched-generator shared model is a reference, not proof of robust innovation"],
        timing="new method infer-only CPU/wall measured locally; cached shared output has no comparable fresh inference time",
        private_truth_interface="scorer only; no private record passed to infer", high_precision_rerun=False,
        world_generation=False, parameter_selection=False, stopping_decisions=False)


def _validate_prediction(result, pids):
    require(result.get("status") == "ok", "inference did not return status=ok")
    require(set(result.get("patches", {})) == set(pids), "prediction patch scope differs")
    values = {"global."+key: result["global"][key] for key in ("any_event", "branch_structural")}
    values.update({"patches."+pid+".event": result["patches"][pid]["event"] for pid in pids})
    for key, value in values.items():
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                "invalid probability: " + key)
    return values


def compare_predictions(left, right, pids):
    a, b = _validate_prediction(left, pids), _validate_prediction(right, pids)
    worst = max(a, key=lambda k: abs(a[k]-b[k]))
    difference = abs(a[worst]-b[worst])
    return dict(passed=difference <= TOLERANCE, max_absolute_difference=difference,
                worst_field=worst, probability_count=len(a), threshold=TOLERANCE)


def _report_content(reports):
    fields = ("patch_id", "source_group", "repeat_group", "modality", "quality", "qualification", "outcome")
    return Counter(tuple(row[key] for key in fields) for row in reports)


def prepare(archive, out):
    require(not out.exists(), "new output directory required (or use --run-prepared)")
    out.mkdir(parents=True)
    recorded_files = {}

    def read(relative):
        path = archive/relative
        recorded_files[str(relative)] = dict(sha256=file_sha(path), bytes=path.stat().st_size)
        return load(path)

    frozen = read(Path("private/frozen_plan.json"))
    index = read(Path("numerical_checks/index.json"))
    completion = read(Path("numerical_completion.json"))
    frozen_sources = read(Path("source_hashes.json"))
    environment = read(Path("environment.json"))
    code_prefix = "code/forensics/"
    signature_sources = {name.removeprefix(code_prefix): value for name, value in frozen_sources.items()
        if name.endswith(".py") and (name.startswith(code_prefix+"inference/h5_model_a") or
                                      name.startswith(code_prefix+"scripts/h5_model_a"))}
    expected_signature = digest(dict(files=signature_sources, **{key:environment[key]
        for key in ("python", "numpy", "scipy", "mpmath")}))
    require(index["implementation_signature"] == expected_signature, "archive implementation signature differs from its frozen sources/environment")
    for rel, current in sources().items():
        if rel.startswith("inference/") and rel != "inference/h5_fixed_history_baselines.py":
            require(frozen_sources[code_prefix+rel] == current, "shared mathematical dependency changed: "+rel)
    require(completion["complete"] and completion["all_passed"] and completion["input_rows"] == 2060,
            "archive must have the complete accepted numerical batch")
    require(len(index["rows"]) == 2060 and all(r["status"] == "PASS" for r in index["rows"]),
            "archive numerical index is incomplete")
    by_name = {row["name"]: row for row in index["rows"]}
    require(len(by_name) == 2060, "duplicate numerical names")
    natural, mechanisms = frozen["natural"], frozen["mechanisms"]
    require(len(natural) == 96 and len(mechanisms) == 16, "all 96 natural and 16 mechanism items required")
    require({r["id"] for r in natural} == {f"episode_{i:04d}" for i in range(96)}, "natural IDs differ")
    require({r["id"] for r in mechanisms} == {f"mechanism_{i:04d}" for i in range(16)}, "mechanism IDs differ")
    groups = defaultdict(list)
    for item in natural:
        require(item["split"] == "train", "only existing development train groups allowed")
        groups[item["base_scene_id"]].append(item)
    require(len(groups) == 8, "eight base scenes required")
    for rows in groups.values():
        require(len(rows) == 12 and {(r["illumination"], r["noise"]) for r in rows} ==
                {(light, noise) for light in LIGHTS for noise in NOISES}, "paired condition set differs")
        require(len({r["pair_group"] for r in rows}) == 1, "base pairing differs")
    require(len({rows[0]["pair_group"] for rows in groups.values()}) == 8, "base group IDs overlap")
    entries, episodes, unique = [], [], {}
    common_actions, common_pids = None, None
    for kind, folder, plans in (("natural_development", "natural", natural),
                                 ("directed_mechanism_fixture", "mechanisms", mechanisms)):
        for item in plans:
            eid = item["id"]
            public_path = Path(folder)/eid/"public/episode.json"
            private_path = Path(folder)/eid/"private/audit.json"
            public = read(public_path)
            # Freeze private-file integrity without parsing its truth fields.
            private_file = archive/private_path
            recorded_files[str(private_path)] = dict(sha256=file_sha(private_file), bytes=private_file.stat().st_size)
            actions = public["actions"]
            action_ids = [a["execution"]["action_id"] for a in actions]
            require(len(actions) == 8 and action_ids == item["actions"], "fixed action sequence differs")
            common_actions = action_ids if common_actions is None else common_actions
            require(action_ids == common_actions, "comparison histories use different planned actions")
            metadata = dict(id=eid, kind=kind, public_path=str(public_path), private_path=str(private_path),
                            base_scene_id=item.get("base_scene_id"), pair_group=item.get("pair_group"),
                            illumination=item["illumination"], noise=item["noise"],
                            simulated_s=public["end"]["simulated_s"], actions=action_ids)
            ep_entries, cumulative = [], []
            checkpoints = [public["start"], *actions, public["end"]]
            for prefix, point in enumerate(checkpoints):
                if 1 <= prefix <= 8:
                    cumulative.extend(point["reports"])
                snap = point["provenance_snapshot"]
                require(snap["current"] and snap["projection"]["status"] == "ready" and not snap.get("execution_gate"),
                        "unexpected blocked comparison prefix; fail closed, never filter it")
                payload = snap["projection"]["payload"]
                require(_report_content(payload["reports"]) == _report_content(cumulative), "projection differs from executed report history")
                require(len({r["id"] for r in payload["reports"]}) == len(payload["reports"]), "duplicate projected report ID")
                pids = sorted(p["id"] for p in payload["scope"]["patches"])
                require(len(pids) == len(set(pids)) == 144, "full 144-position scope required")
                common_pids = pids if common_pids is None else common_pids
                require(pids == common_pids, "comparison patch scope changed")
                name = f"{eid}_prefix{prefix:03d}"
                row = by_name[name]
                input_hash = digest(payload)
                require(row["input_sha256"] == input_hash and row["reference_complete"], "accepted input identity differs")
                ident = row["computation_id"]
                require(ident == digest(dict(payload=payload, analytic=False, legacy=None,
                    implementation_signature=index["implementation_signature"])), "computation identity does not bind this full input/version")
                new_hash = input_hash not in unique
                if new_hash:
                    input_file = Path("numerical_checks")/ident/"input.json"
                    float_file = Path("numerical_checks")/ident/"float.json"
                    check_file = Path("numerical_checks")/ident/"check.json"
                    require(digest(read(input_file)) == input_hash, "cached input content differs")
                    shared = read(float_file)["main"]
                    check = read(check_file)
                    require(check["status"] == "PASS" and check["reference_complete"] and
                            check["input_sha256"] == input_hash and check["computation_id"] == ident,
                            "shared cached computation is not a complete PASS")
                    _validate_prediction(shared, pids)
                    write(out/"inputs"/(input_hash+".json"), payload)
                    write(out/"cached_shared"/(input_hash+".json"), shared)
                    unique[input_hash] = dict(input_sha256=input_hash, computation_id=ident,
                        input_path=f"inputs/{input_hash}.json", shared_path=f"cached_shared/{input_hash}.json",
                        shared_sha256=digest(shared), archive_float_path=str(float_file), names=[])
                else:
                    require(unique[input_hash]["computation_id"] == ident, "one input unexpectedly has different archive computation IDs")
                    shared = load(out/unique[input_hash]["shared_path"])
                agreement = compare_predictions(snap["posterior"], shared, pids)
                require(agreement["passed"], "accepted execution snapshot differs from shared reference")
                unique[input_hash]["names"].append(name)
                entry = dict(name=name, episode_id=eid, prefix=prefix, checkpoint="start" if prefix == 0 else "end" if prefix == 9 else "action",
                             score=prefix <= 8, input_sha256=input_hash, computation_id=ident,
                             report_count=len(payload["reports"]), observed_positions=len({r["patch_id"] for r in payload["reports"]}),
                             shared_snapshot_check=agreement)
                entries.append(entry)
                ep_entries.append(entry)
            require(ep_entries[-1]["input_sha256"] == ep_entries[-2]["input_sha256"], "end must not introduce extra evidence")
            metadata["end_alias_of_prefix"] = 8
            metadata["entries"] = [e["name"] for e in ep_entries]
            episodes.append(metadata)
    require(len(entries) == 1120 and sum(e["score"] for e in entries) == 1008, "complete fixed-history prefix set differs")
    manifest = dict(schema_version=VERSION, archive=str(archive), implementation_signature=index["implementation_signature"],
                    code_hashes=sources(), source_files=recorded_files, episodes=episodes, entries=entries,
                    unique_inputs=list(unique.values()), methods=list(METHODS),
                    counts=dict(natural_episodes=96, mechanism_episodes=16, natural_base_scenes=8,
                                named_prefixes=len(entries), scored_prefixes=1008, end_aliases=112,
                                unique_inputs=len(unique)), patch_ids=common_pids,
                    fixture_executions_excluded_from_comparison=True, new_event_semantics_used=False)
    write(out/"method_protocol.json", protocol())
    write(out/"manifest.json", manifest)
    base = Path(__file__).resolve().parents[1]
    for rel in manifest["code_hashes"]:
        target = out/"code_snapshot"/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write((base/rel).read_bytes())
    write(out/"preparation.json", dict(status="PREPARED", manifest_sha256=digest(manifest),
                                      protocol_sha256=digest(protocol()), inference_run=False,
                                      private_truth_parsed=False, counts=manifest["counts"]))
    return manifest


def verify_prepared(archive, out):
    preparation = load(out/"preparation.json")
    require(preparation["status"] == "PREPARED", "only PREPARED outputs can proceed")
    require(not (out/"predictions").exists() and not (out/"completion.json").exists() and not (out/"failure.json").exists(),
            "no overwrite or automatic retry of started runs")
    manifest = load(out/"manifest.json")
    require(digest(manifest) == preparation["manifest_sha256"] and manifest["archive"] == str(archive), "prepared archive/manifest changed")
    require(sources() == manifest["code_hashes"], "comparison source changed after preparation")
    for rel, expected in manifest["code_hashes"].items():
        require(file_sha(out/"code_snapshot"/rel) == expected, "prepared code snapshot changed: "+rel)
    require(digest(load(out/"method_protocol.json")) == preparation["protocol_sha256"] == digest(protocol()), "method protocol changed")
    for rel, expected in manifest["source_files"].items():
        path = archive/rel
        require(path.stat().st_size == expected["bytes"] and file_sha(path) == expected["sha256"], "frozen archive source changed: "+rel)
    for item in manifest["unique_inputs"]:
        require(digest(load(out/item["input_path"])) == item["input_sha256"], "prepared public input changed")
        require(digest(load(out/item["shared_path"])) == item["shared_sha256"], "prepared shared output changed")
    return manifest


def predict(manifest, out):
    from forensics.inference.h5_fixed_history_baselines import infer
    import numpy
    import scipy
    write(out/"run_environment.json", dict(python=sys.version, platform=platform.platform(),
        numpy=dict(version=numpy.__version__, path=numpy.__file__),
        scipy=dict(version=scipy.__version__, path=scipy.__file__),
        threads={key:os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        code_hashes=sources(), source_of_shared_predictions="frozen accepted archive; not recomputed in this environment"))
    pids = manifest["patch_ids"]
    records = []
    for number, item in enumerate(manifest["unique_inputs"], 1):
        payload = load(out/item["input_path"])
        input_hash = item["input_sha256"]
        require(digest(payload) == input_hash, "frozen public input changed before inference")
        for method in METHODS[:-1]:
            t, c = time.perf_counter(), time.process_time()
            result = infer(copy.deepcopy(payload), method=method)
            elapsed, cpu_s = time.perf_counter()-t, time.process_time()-c
            _validate_prediction(result, pids)
            destination = out/"predictions"/input_hash/(method+".json")
            write(destination, result)
            record = dict(input_sha256=input_hash, method=method, result_sha256=digest(result),
                          main_cpu_s=cpu_s, main_wall_s=elapsed)
            if method != "prior":
                t, c = time.perf_counter(), time.process_time()
                refined = infer(copy.deepcopy(payload), method=method, refined=True)
                record["refined_cpu_s"], record["refined_wall_s"] = time.process_time()-c, time.perf_counter()-t
                check = compare_predictions(result, refined, pids)
                write(out/"predictions"/input_hash/(method+"_refined_check.json"),
                      dict(**check, refined_result_sha256=digest(refined), refined_result=refined))
                require(check["passed"], "main/refined comparison failed for "+method+" "+input_hash)
                record["refinement"] = check
            else:
                record["refinement"] = None
            write(out/"predictions"/input_hash/(method+"_runtime.json"), record)
            records.append(record)
        if number % 100 == 0:
            print(json.dumps(dict(stage="predictions", completed_unique_inputs=number,
                                  total_unique_inputs=len(manifest["unique_inputs"]))), flush=True)
    write(out/"prediction_index.json", dict(complete=True, input_count=len(manifest["unique_inputs"]),
        rows=records, shared_cached_fresh_inference_time=None,
        timing_comparison_with_shared_allowed=False, high_precision_run=False))


def score_result(result, truth, areas, observed):
    _validate_prediction(result, areas)
    full_truth = any(truth.values())
    global_p = result["global"]["any_event"]
    local = {}
    for name, subset in (("full_scope", set(areas)), ("observed_positions", set(observed)),
                         ("unobserved_positions", set(areas)-set(observed))):
        if not subset:
            local[name] = None
            continue
        ordered = sorted(subset)
        total_area = math.fsum(areas[p] for p in ordered)
        values = {p: result["patches"][p]["event"] for p in ordered}
        squared = {p: (values[p]-int(truth[p]))**2 for p in ordered}
        metric = dict(positions=len(ordered), area_m2=total_area,
                      position_brier=math.fsum(squared.values())/len(ordered),
                      area_brier=math.fsum(areas[p]*squared[p] for p in ordered)/total_area)
        for label, flag in (("truth_positive", True), ("truth_negative", False)):
            selected = [p for p in ordered if truth[p] is flag]
            area = math.fsum(areas[p] for p in selected)
            metric[label] = dict(positions=len(selected), area_m2=area,
                mean_probability=math.fsum(values[p] for p in selected)/len(selected) if selected else None,
                area_weighted_mean_probability=math.fsum(areas[p]*values[p] for p in selected)/area if selected else None,
                position_brier=math.fsum(squared[p] for p in selected)/len(selected) if selected else None,
                area_brier=math.fsum(areas[p]*squared[p] for p in selected)/area if selected else None)
        local[name] = metric
    return dict(global_event=dict(truth=full_truth, probability=global_p, brier=(global_p-int(full_truth))**2), local=local)


def _metrics(score):
    g = score["global_event"]
    result = {"global_event.brier":g["brier"], "global_event.probability":g["probability"],
              "global_event.truth_positive_probability":g["probability"] if g["truth"] else None,
              "global_event.truth_negative_probability":g["probability"] if not g["truth"] else None,
              "global_event.truth_positive_brier":g["brier"] if g["truth"] else None,
              "global_event.truth_negative_brier":g["brier"] if not g["truth"] else None}
    for subset in SUBSETS:
        row = score["local"][subset]
        for key in ("position_brier", "area_brier"):
            result[subset+"."+key] = row[key] if row is not None else None
        for truth in ("truth_positive", "truth_negative"):
            for key in ("mean_probability", "area_weighted_mean_probability", "position_brier", "area_brier"):
                result[subset+"."+truth+"."+key] = row[truth][key] if row is not None else None
    return result


def aggregate(rows):
    """Equal derivative mean per base, then equal base mean; no frame pooling."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["base_scene_id"]].append(row)
    base_metrics, support = {}, {}
    for base, items in sorted(groups.items()):
        mappings = [_metrics(row["score"]) for row in items]
        base_metrics[base] = {}
        for key in mappings[0]:
            values = [m[key] for m in mappings if m[key] is not None]
            require(not values or len(values) == len(items), "metric support changed across paired derivatives")
            base_metrics[base][key] = math.fsum(values)/len(values) if values else None
        def support_view(score):
            return dict(global_truth=score["global_event"]["truth"], local={name:
                ({label: {k: row[label][k] for k in ("positions", "area_m2")}
                  for label in ("truth_positive", "truth_negative")} if row is not None else None)
                for name, row in score["local"].items()})
        first = support_view(items[0]["score"])
        require(all(support_view(row["score"]) == first for row in items), "paired scenes have different truth/observation support")
        support[base] = first
    metrics = {}
    for key in next(iter(base_metrics.values())):
        values = [row[key] for row in base_metrics.values() if row[key] is not None]
        metrics[key] = dict(mean=math.fsum(values)/len(values) if values else None,
                            base_scenes_with_defined_metric=len(values))
    support_totals = {}
    for subset in SUBSETS:
        support_totals[subset] = {label: dict(
            base_position_pairs=sum(row["local"][subset][label]["positions"] for row in support.values() if row["local"][subset] is not None),
            base_scenes_with_support=sum(row["local"][subset] is not None and row["local"][subset][label]["positions"] > 0 for row in support.values()))
            for label in ("truth_positive", "truth_negative")}
    return dict(base_scene_count=len(groups), episode_derivative_count=len(rows),
                derivatives_per_base={key:len(value) for key,value in sorted(groups.items())},
                metrics=metrics, base_metrics=base_metrics, support_by_base=support,
                support_totals=support_totals,
                global_support=dict(positive_base_scenes=sum(s["global_truth"] for s in support.values()),
                                    negative_base_scenes=sum(not s["global_truth"] for s in support.values())),
                aggregation="mean within base, then equal-weight mean across bases with defined metric; support counted once per base")


def aggregate_differences(rows):
    """Paired left-minus-right metric differences, with the same base weighting."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["base_scene_id"]].append(row)
    per_base = {}
    for base, items in sorted(groups.items()):
        per_base[base] = {}
        for key in items[0]["differences"]:
            values = [r["differences"][key] for r in items if r["differences"][key] is not None]
            require(not values or len(values) == len(items), "paired metric support changed within base")
            per_base[base][key] = math.fsum(values)/len(values) if values else None
    means = {}
    for key in next(iter(per_base.values())):
        values = [r[key] for r in per_base.values() if r[key] is not None]
        means[key] = dict(mean=math.fsum(values)/len(values) if values else None,
                          base_scenes_with_defined_metric=len(values))
    return dict(direction="left minus right", base_scene_count=len(groups),
                derivatives_per_base={k:len(v) for k,v in sorted(groups.items())},
                mean_differences=means, per_base_differences=per_base,
                significance_test_performed=False)


def plotting_row(episode, prefix, method, value):
    row = dict(episode_id=episode["id"], kind=episode["kind"],
               base_scene_id=episode["base_scene_id"], pair_group=episode["pair_group"],
               illumination=episode["illumination"], noise=episode["noise"],
               prefix=prefix, method=method, global_truth=int(value["global_event"]["truth"]),
               fixed_episode_cost_s=episode["simulated_s"])
    row.update(_metrics(value))
    for subset in SUBSETS:
        cell = value["local"][subset]
        row[subset+".positions"] = cell["positions"] if cell else 0
        for label in ("truth_positive", "truth_negative"):
            row[subset+"."+label+".positions"] = cell[label]["positions"] if cell else 0
            row[subset+"."+label+".area_m2"] = cell[label]["area_m2"] if cell else 0.
    return row


def score(manifest, archive, out):
    by_name = {row["name"]:row for row in manifest["entries"]}
    natural_rows, mechanism_files, plot_rows = [], [], []
    base_worlds, base_support = {}, {}
    for episode in manifest["episodes"]:
        private_path = archive/episode["private_path"]
        require(file_sha(private_path) == manifest["source_files"][episode["private_path"]]["sha256"], "private evaluation source changed")
        private = load(private_path)
        cells = private["world"]["cells"]
        require(set(cells) == set(manifest["patch_ids"]) and all(type(c["b"]) is bool for c in cells.values()), "private B truth scope/type differs")
        truth = {pid:cell["b"] for pid,cell in cells.items()}
        if episode["kind"] == "natural_development":
            base = episode["base_scene_id"]
            static = {key:private["world"][key] for key in ("branch", "lambda", "cells", "source_degraded", "world_draw_audit")}
            if base in base_worlds:
                require(static == base_worlds[base], "paired natural derivatives do not share the same static world")
            else:
                base_worlds[base] = static
        checkpoints = []
        for name in episode["entries"]:
            entry = by_name[name]
            if not entry["score"]:
                continue
            input_hash = entry["input_sha256"]
            payload = load(out/"inputs"/(input_hash+".json"))
            areas = {p["id"]:float(p["area_m2"]) for p in payload["scope"]["patches"]}
            require(all(math.isfinite(x) and x > 0 for x in areas.values()), "invalid scoring areas")
            observed = {r["patch_id"] for r in payload["reports"]}
            results = {}
            for method in METHODS:
                path = out/"cached_shared"/(input_hash+".json") if method == "shared_cached" else out/"predictions"/input_hash/(method+".json")
                results[method] = score_result(load(path), truth, areas, observed)
                plot_rows.append(plotting_row(episode, entry["prefix"], method, results[method]))
                if episode["kind"] == "natural_development":
                    natural_rows.append(dict(episode_id=episode["id"], base_scene_id=episode["base_scene_id"],
                        illumination=episode["illumination"], noise=episode["noise"], prefix=entry["prefix"],
                        method=method, score=results[method]))
            checkpoints.append(dict(prefix=entry["prefix"], name=name, input_sha256=input_hash,
                                    report_count=entry["report_count"], observed_positions=len(observed), methods=results))
        if episode["kind"] == "natural_development" and episode["base_scene_id"] not in base_support:
            require(all(type(cell[k]) is bool for cell in cells.values() for k in ("b", "e", "m")), "private support types differ")
            base_support[episode["base_scene_id"]] = dict(
                source_degraded=private["world"]["source_degraded"],
                whole_scope={k:sum(cell[k] for cell in cells.values()) for k in ("b", "e", "m")},
                final_observed={k:sum(cells[pid][k] for pid in observed) for k in ("b", "e", "m")},
                global_event=any(truth.values()), base_scene_count=1)
        require(len(checkpoints) == 9, "each comparison episode needs exactly start plus eight scored actions")
        result = dict(schema_version=VERSION+".private_scores", role="private_evaluation_only",
                      episode={k:v for k,v in episode.items() if k != "entries"},
                      checkpoints=checkpoints, end_repeats_prefix=8, end_scored=False,
                      note="no thresholds, stopping decision, E/M/C score, or new finite-event truth")
        if episode["kind"] == "directed_mechanism_fixture":
            controls = private["fixture_overrides"]
            result["private_mechanism_controls"] = {k:controls[k] for k in ("cell_overrides", "source_degraded_override")}
        path = out/"scores"/"episodes"/(episode["id"]+".json")
        write(path, result)
        if episode["kind"] != "natural_development":
            mechanism_files.append(dict(episode_id=episode["id"], path=str(path.relative_to(out)), sha256=file_sha(path)))
    per_prefix = []
    per_condition = []
    for prefix in range(9):
        for method in METHODS:
            rows = [r for r in natural_rows if r["prefix"] == prefix and r["method"] == method]
            require(len(rows) == 96, "natural aggregation dropped derivatives")
            combined = aggregate(rows)
            require(combined["base_scene_count"] == 8 and set(combined["derivatives_per_base"].values()) == {12}, "natural base weighting differs")
            per_prefix.append(dict(prefix=prefix, method=method, **combined))
            for light in LIGHTS:
                for noise in NOISES:
                    selected = [r for r in rows if r["illumination"] == light and r["noise"] == noise]
                    require(len(selected) == 8, "condition-specific base count differs")
                    per_condition.append(dict(prefix=prefix, method=method, illumination=light, noise=noise, **aggregate(selected)))
    lookup = {(r["episode_id"],r["prefix"],r["method"]):r for r in natural_rows}
    differences, paired_prefix, paired_condition, paired_csv = [], [], [], []
    for episode in manifest["episodes"]:
        if episode["kind"] != "natural_development":
            continue
        for prefix in range(9):
            for left, right in PAIRS:
                a = _metrics(lookup[(episode["id"],prefix,left)]["score"])
                b = _metrics(lookup[(episode["id"],prefix,right)]["score"])
                require(all((a[k] is None) == (b[k] is None) for k in a), "paired comparison metric support differs")
                delta = {k:a[k]-b[k] if a[k] is not None else None for k in a}
                row = dict(episode_id=episode["id"], base_scene_id=episode["base_scene_id"],
                           illumination=episode["illumination"], noise=episode["noise"],
                           prefix=prefix, left=left, right=right)
                differences.append(dict(**row, differences=delta))
                paired_csv.append(dict(**row, **delta))
    for prefix in range(9):
        for left, right in PAIRS:
            rows = [r for r in differences if r["prefix"] == prefix and r["left"] == left and r["right"] == right]
            require(len(rows) == 96, "paired differences dropped natural derivatives")
            paired_prefix.append(dict(prefix=prefix, left=left, right=right, **aggregate_differences(rows)))
            for light in LIGHTS:
                for noise in NOISES:
                    selected = [r for r in rows if r["illumination"] == light and r["noise"] == noise]
                    require(len(selected) == 8, "paired condition has fewer than eight base scenes")
                    paired_condition.append(dict(prefix=prefix, left=left, right=right,
                        illumination=light, noise=noise, **aggregate_differences(selected)))
    write(out/"scores"/"natural_summary.json", dict(statistical_unit="independent base scene",
        natural_base_scenes=8, natural_derivatives=96, by_prefix=per_prefix, by_condition=per_condition,
        paired_by_prefix=paired_prefix, paired_by_condition=paired_condition,
        base_support=base_support,
        caveats=["Matched reference generator; shared-model performance is not robust-method proof.",
                 "Natural worlds contain no persistent mimic M; directed fixtures are separate.",
                 "All actions are fixed, so action-cost or autonomous-completion improvement is not measured.",
                 "Positive/negative position support is base-position pairs, not independent samples."]))
    require(len(mechanism_files) == 16, "mechanism fixture set incomplete")
    write(out/"scores"/"mechanisms.json", dict(aggregation="none; individual directed cases only", episodes=mechanism_files))
    write_csv(out/"scores"/"episode_metrics.csv", plot_rows)
    write_csv(out/"scores"/"natural_paired_differences.csv", paired_csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run-prepared", action="store_true")
    args = parser.parse_args()
    archive, out = args.archive.resolve(), args.output.resolve()
    require(archive.is_dir() and not out.is_relative_to(archive), "output must be outside the frozen archive")
    may_record_failure = not out.exists() or (args.run_prepared and (out/"preparation.json").is_file())
    try:
        manifest = verify_prepared(archive, out) if args.run_prepared else prepare(archive, out)
        if args.prepare_only:
            print(json.dumps(dict(status="PREPARED", **manifest["counts"])), flush=True)
            return
        if not args.run_prepared:
            manifest = verify_prepared(archive, out)
        predict(manifest, out)
        score(manifest, archive, out)
        require(sources() == manifest["code_hashes"], "comparison source changed during the run")
        hashes = {str(p.relative_to(out)):file_sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
        write(out/"completion.json", dict(status="PASS", complete=True, manifest_sha256=digest(manifest),
            counts=manifest["counts"], methods=list(METHODS), file_hashes=hashes,
            scope="fixed-history descriptive development comparison, not M3/M4/M5 completion",
            full_shared_recomputed=False, high_precision_rerun=False, new_event_mapping_used=False))
        print(json.dumps(dict(status="PASS", **manifest["counts"])), flush=True)
    except BaseException as exc:
        if may_record_failure and out.exists() and not (out/"failure.json").exists() and not (out/"completion.json").exists():
            write(out/"failure.json", dict(status="FAIL", error=repr(exc), traceback=traceback.format_exc(),
                                           partial_outputs_retained=True, no_failed_item_dropped=True))
        raise


if __name__ == "__main__":
    main()
