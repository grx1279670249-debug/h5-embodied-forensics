"""Private, read-only evaluation of the bounded three-policy feedback trial.

No simulator, policy, or inference implementation is imported. Policy utility U
is never used as an outcome score. Full-scope Brier and whole-column Brier are
the common outcomes; policy-selected observed subsets are diagnostics only.
Technical failures and missing pairs cannot improve a mean by being omitted.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import random


VERSION = "h5.feedback.evaluation.v1"
POLICIES = ("fixed8", "static_belief_greedy", "feedback_belief_greedy")
LIGHTS = ("1", "0.20")
PRIMARY = ("full_scope.area_brier", "global_event.brier")
COST_KEYS = ("request_checks", "movement", "preparation", "acquisition", "processing")
PAIRINGS = (("feedback_belief_greedy", "static_belief_greedy"),
            ("feedback_belief_greedy", "fixed8"),
            ("static_belief_greedy", "fixed8"))
TIME_TOL = 1e-9
PROB_TOL = 1e-9
INFERENCE_FAILURE_STATUSES = frozenset(("numerical_failure", "model_unsupported", "input_error", "out_of_scope"))


class EvaluationError(ValueError):
    pass


def _need(condition, message):
    if not condition:
        raise EvaluationError(message)


def _number(value, label, nonnegative=False):
    _need(not isinstance(value, bool), label+": Boolean is not a number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvaluationError(label+": finite number required") from exc
    _need(math.isfinite(number) and (not nonnegative or number >= 0), label+": invalid number")
    return number


def _prob(value, label):
    number = _number(value, label)
    _need(0 <= number <= 1, label+": probability outside [0,1]; never clipped")
    return number


def _same_number(left, right, label):
    _need(abs(left-right) <= TIME_TOL, label)


def _hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _light(value):
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise EvaluationError("invalid illumination") from exc
    _need(parsed.is_finite() and parsed in (Decimal("1"), Decimal(".20")), "illumination outside this trial")
    return "1" if parsed == 1 else "0.20"


def _metadata(public, private):
    _need(isinstance(public, dict) and isinstance(private, dict), "episode artifacts must be objects")
    meta = private.get("meta")
    _need(isinstance(meta, dict), "private pairing metadata required")
    for key in ("episode_id", "policy_id", "base_scene_id", "illumination"):
        _need(key in meta, "missing private pairing field: "+key)
    _need(meta["policy_id"] in POLICIES, "unexpected policy")
    _need(isinstance(meta["base_scene_id"], str) and meta["base_scene_id"], "base scene id required")
    _need(isinstance(meta["episode_id"], str) and meta["episode_id"], "episode id required")
    for key in ("episode_id", "policy_id"):
        _need(public.get(key) == meta[key], "public/private metadata differ: "+key)
    light = _light(meta["illumination"])
    _need(_light(public.get("illumination")) == light, "public/private illumination differs")
    return dict(episode_id=meta["episode_id"], policy_id=meta["policy_id"],
                base_scene_id=meta["base_scene_id"], illumination=light,
                replicate_id=meta.get("replicate_id"))


def _reports(snapshot, pids):
    projection = snapshot.get("projection")
    _need(isinstance(projection, dict) and isinstance(projection.get("payload"), dict),
          "snapshot must retain its public projection payload")
    reports = projection["payload"].get("reports")
    _need(isinstance(reports, list), "projected reports must be a list")
    identities = set()
    for report in reports:
        _need(isinstance(report, dict) and report.get("patch_id") in pids, "report outside complete scope")
        rid = report.get("id")
        _need(isinstance(rid, str) and rid and rid not in identities, "duplicate/invalid projected report id")
        identities.add(rid)
        _need(report.get("source_group") == "visual_0", "unexpected report source")
        q = _prob(report.get("quality"), "report quality")
        _need(q > .30, "below-gate item cannot be a model report")
        qualification, outcome = report.get("qualification"), report.get("outcome")
        _need(type(qualification) is bool and
              ((not qualification and outcome == "indeterminate") or
               (qualification and outcome in ("buckling_cue", "suspected", "local_no_detection"))),
              "inconsistent R/Y report")
    return reports


def _report_map(reports):
    return {r["id"]: _hash(r) for r in reports}


def _diagnostics(reports, cells, areas):
    counts = Counter(r["patch_id"] for r in reports)
    seen = set(counts)
    quality = [_number(r["quality"], "quality") for r in reports]
    support = {}
    for label, subset in (("full_scope", set(cells)), ("observed_positions", seen),
                          ("unobserved_positions", set(cells)-seen)):
        support[label] = dict(positions=len(subset), area_m2=math.fsum(areas[i] for i in subset),
            true_b_positions=sum(cells[i]["b"] for i in subset),
            false_b_positions=sum(not cells[i]["b"] for i in subset),
            true_m_positions=sum(cells[i]["m"] for i in subset),
            eligible_positions=sum(cells[i]["e"] for i in subset),
            b_and_m_positions=sum(cells[i]["b"] and cells[i]["m"] for i in subset))
    true_reports = [r for r in reports if cells[r["patch_id"]]["b"]]
    return dict(report_count=len(reports), observed_positions=len(seen),
        unreported_patch_ids=sorted(set(cells)-seen),
        no_qualified_report_patch_ids=sorted(set(cells)-{r["patch_id"] for r in reports if r["qualification"]}),
        report_counts_by_patch=dict(sorted(counts.items())),
        repeat_count_histogram={str(n):sum(counts.get(i, 0) == n for i in cells)
                                for n in sorted({0, *counts.values()})},
        repeated_positions=sum(n > 1 for n in counts.values()),
        report_outcomes=dict(sorted(Counter(r["outcome"] for r in reports).items())),
        quality=dict(count=len(quality), mean=math.fsum(quality)/len(quality) if quality else None,
                     minimum=min(quality) if quality else None, maximum=max(quality) if quality else None,
                     reference_quality_reports=sum(q >= .80 for q in quality),
                     below_reference_reports=sum(q < .80 for q in quality),
                     true_b_reports=len(true_reports),
                     true_b_reference_quality_reports=sum(float(r["quality"]) >= .80 for r in true_reports)),
        support=support, repeat_semantics="distinct received acquisition reports, not statistical independence")


def score_prediction(prediction, truth_cells, areas, observed_ids=()):
    """Score one already-produced posterior; truth is evaluator-only.

    This helper permits a small complete scope for deterministic scorer tests.
    score_episode independently requires the approved full 144-position scope.
    """
    _need(isinstance(prediction, dict) and prediction.get("status") == "ok", "posterior is not valid")
    pids = set(areas)
    _need(pids and set(truth_cells) == pids and set(prediction.get("patches", {})) == pids,
          "posterior/truth must cover exactly the same complete scope")
    area = {i:_number(areas[i], "area", True) for i in pids}
    _need(all(a > 0 for a in area.values()), "strictly positive patch areas required")
    for cell in truth_cells.values():
        _need(all(type(cell.get(key)) is bool for key in ("b", "e", "m")), "Boolean private B/E/M required")
    observed = set(observed_ids)
    _need(observed <= pids, "observed ids outside scope")
    probabilities = {i:_prob(prediction["patches"][i]["event"], "B posterior") for i in pids}
    any_probability = _prob(prediction["global"]["any_event"], "whole-column posterior")
    truth = any(truth_cells[i]["b"] for i in pids)

    def values(subset):
        ordered = sorted(subset)
        if not ordered:
            return dict(positions=0, area_m2=0., mean_probability=None,
                        area_weighted_probability=None, position_brier=None, area_brier=None)
        total = math.fsum(area[i] for i in ordered)
        loss = {i:(probabilities[i]-int(truth_cells[i]["b"]))**2 for i in ordered}
        return dict(positions=len(ordered), area_m2=total,
                    mean_probability=math.fsum(probabilities[i] for i in ordered)/len(ordered),
                    area_weighted_probability=math.fsum(area[i]*probabilities[i] for i in ordered)/total,
                    position_brier=math.fsum(loss.values())/len(ordered),
                    area_brier=math.fsum(area[i]*loss[i] for i in ordered)/total)

    local = {}
    for label, subset in (("full_scope", pids), ("observed_positions", observed),
                          ("unobserved_positions", pids-observed)):
        entry = values(subset)
        entry["truth_positive"] = values(i for i in subset if truth_cells[i]["b"])
        entry["truth_negative"] = values(i for i in subset if not truth_cells[i]["b"])
        entry["mimic_present"] = values(i for i in subset if truth_cells[i]["m"])
        entry["mimic_absent"] = values(i for i in subset if not truth_cells[i]["m"])
        local[label] = entry
    return dict(global_event=dict(truth=truth, probability=any_probability,
                                  brier=(any_probability-int(truth))**2), local=local)


def _headline(score):
    if score is None:
        return {key:None for key in (*PRIMARY, "global_event.probability")}
    return {"full_scope.area_brier":score["local"]["full_scope"]["area_brier"],
            "global_event.brier":score["global_event"]["brier"],
            "global_event.probability":score["global_event"]["probability"]}


def _point(snapshot, prefix, elapsed, label, cells, areas, technical=False):
    _need(isinstance(snapshot, dict), "public snapshot required")
    reports = _reports(snapshot, set(areas))
    ready = snapshot.get("status") == "ready" and snapshot.get("current") is True
    inference_failure_status = None
    if ready:
        _need(snapshot["projection"].get("status") == "ready" and not snapshot.get("execution_gate"),
              "ready posterior contradicts public projection/execution gate")
        score = score_prediction(snapshot.get("posterior"), cells, areas,
                                 (r["patch_id"] for r in reports))
    else:
        posterior = snapshot.get("posterior")
        if posterior is not None:
            # ModelALedger preserves an explicit failed infer() result. It is
            # diagnostic evidence of failure, not a usable or stale posterior.
            # In particular, never accept status=ok under current=False.
            _need(isinstance(posterior, dict) and posterior.get("status") in INFERENCE_FAILURE_STATUSES,
                  "blocked snapshot must not publish a stale posterior")
            _need(snapshot.get("current") is False and posterior.get("global") is None
                  and posterior.get("patches") is None and posterior.get("log_evidence") is None,
                  "failed inference diagnostic cannot contain usable probabilities")
            inference_failure_status = posterior["status"]
        score = None
    if technical:
        score = None
    return dict(prefix=prefix, time_s=elapsed, source=label,
                status="ready" if score is not None else "technical_failure" if technical else "blocked",
                current=score is not None, score=score, metrics=_headline(score),
                inference_failure_status=inference_failure_status,
                diagnostics=_diagnostics(reports, cells, areas))


def _failure_placeholder(meta, reason):
    terminal = dict(prefix=0, time_s=0., source="end", status="technical_failure", current=False,
                    score=None, metrics=_headline(None), diagnostics=None)
    return dict(schema_version=VERSION, role="private_evaluation_only", **meta,
        status="INCOMPLETE", run_status="FAIL", technical_failure=True,
        missing_artifact_reason=reason, scope_sha256=None, static_world_sha256=None,
        truth_support=None, checkpoints=[], terminal=terminal,
        end_alias_of_prefix=None, end_scored_again=False, termination="artifact_incomplete",
        total_cost_s=None, cost_by_stage_s=None, action_count=None, action_diagnostics=[],
        policy_utility_used_for_scoring=False, engineering_completion_assessed=False)


def score_episode(public, private):
    """Consume driver public/private artifacts, never an env or policy object."""
    meta = _metadata(public, private)
    run_status = public.get("run_status", private["meta"].get("run_status"))
    _need(run_status in ("PASS", "FAIL"), "explicit final driver run_status PASS/FAIL required")
    start, actions, end = public.get("start"), public.get("actions"), public.get("end")
    environment = private.get("environment")
    if not (isinstance(start, dict) and {"episode_id","base_payload","provenance_snapshot"} <= set(start)
            and isinstance(actions, list) and isinstance(end, dict)
            and {"episode_id","actions","simulated_s","provenance_snapshot"} <= set(end)
            and isinstance(environment, dict) and isinstance(environment.get("world"), dict)):
        _need(run_status == "FAIL", "successful artifact cannot omit execution/truth records")
        return _failure_placeholder(meta, "driver failed before complete execution artifacts were available")
    _need(start.get("episode_id") == end.get("episode_id") == meta["episode_id"], "episode identity mismatch")
    base = start.get("base_payload")
    _need(isinstance(base, dict) and not base.get("reports"), "initial empty public payload required")
    _need(_light(base["observation_model"]["illumination"]) == meta["illumination"], "base illumination differs")
    rows = base["scope"]["patches"]
    _need(len(rows) == 144 and len({r["id"] for r in rows}) == 144, "complete 144 unique public patches required")
    areas = {r["id"]:_number(r["area_m2"], "area", True) for r in rows}
    _need(all(a > 0 for a in areas.values()), "positive area required")
    world = environment["world"]
    cells = world.get("cells")
    _need(isinstance(cells, dict) and set(cells) == set(areas), "private cells do not match scope")
    _need(type(world.get("source_degraded")) is bool, "private source condition required")
    for cell in cells.values():
        _need(all(type(cell.get(k)) is bool for k in ("b", "e", "m")), "Boolean private states required")
    _need(len(actions) <= 8 and end.get("actions") == len(actions), "request count differs from executed tape")
    _need(end.get("completion_claim") is None and end.get("full_task_complete") is False,
          "this trial cannot claim engineering completion")
    technical = run_status == "FAIL"
    checkpoints = [_point(start["provenance_snapshot"], 0, 0., "start", cells, areas)]
    previous_reports = _report_map(_reports(start["provenance_snapshot"], set(areas)))
    _need(not previous_reports, "initial snapshot already contains acquired reports")
    previous_time, stage_totals, action_details = 0., {k:0. for k in COST_KEYS}, []
    action_geometries = Counter()
    failures = Counter()
    for prefix, action in enumerate(actions, 1):
        execution = action["execution"]
        _need(execution.get("episode_id") == meta["episode_id"] and execution.get("step_index") == prefix,
              "executed request order/identity differs")
        costs = execution.get("cost_s")
        _need(isinstance(costs, dict) and set(costs) == set(COST_KEYS), "complete stage costs required")
        values = {k:_number(costs[k], "paid "+k, True) for k in COST_KEYS}
        delta = math.fsum(values.values())
        elapsed = _number(execution["cumulative_s"], "cumulative cost", True)
        _same_number(delta, _number(execution["elapsed_s"], "request cost", True), "request stage sum differs")
        _same_number(elapsed, previous_time+delta, "cumulative execution cost differs")
        _need(elapsed >= previous_time, "execution times are not monotone")
        for key in COST_KEYS:
            stage_totals[key] += values[key]
        pose = execution.get("nominal_camera_pose")
        _need(isinstance(pose, dict) and "position_m" in pose and "forward" in pose, "executed nominal geometry required")
        _need(all(isinstance(pose[key], (list,tuple)) and len(pose[key]) == 3
                  for key in ("position_m","forward")), "three-dimensional camera geometry required")
        # Python numerical tuple equality treats 0 and -0.0 as the same pose.
        # Normalize that representation before hashing instead of allowing an
        # action alias to evade the geometry-level request cap.
        normalized_pose = {}
        for key in ("position_m","forward"):
            normalized_pose[key] = [0. if _number(x,"camera coordinate") == 0
                                    else _number(x,"camera coordinate") for x in pose[key]]
        geometry_key = _hash(normalized_pose)
        action_geometries[geometry_key] += 1
        _need(action_geometries[geometry_key] <= 3, "same camera geometry requested more than three times")
        snapshot = action["provenance_snapshot"]
        report_map = _report_map(_reports(snapshot, set(areas)))
        _need(all(report_map.get(rid) == content for rid,content in previous_reports.items()),
              "received history dropped or rewrote earlier evidence")
        point = _point(snapshot, prefix, elapsed, "action", cells, areas)
        point["action_id"] = execution["action_id"]
        checkpoints.append(point)
        _need(type(execution.get("acquisition_success")) is bool and
              type(execution.get("processing_completed")) is bool, "explicit capture/processing flags required")
        new_reports = [r for r in _reports(snapshot,set(areas)) if r["id"] not in previous_reports]
        new_quality = [float(r["quality"]) for r in new_reports]
        failure = execution.get("failure_reason")
        if failure is not None:
            failures[str(failure)] += 1
        action_details.append(dict(prefix=prefix, action_id=execution["action_id"],
            cumulative_s=elapsed, request_cost_s=delta, cost_by_stage_s=values,
            travelled_distance_m=_number(execution.get("travelled_distance_m", 0), "travelled distance", True),
            acquisition_success=execution.get("acquisition_success") is True,
            processing_completed=execution.get("processing_completed") is True,
            failure_reason=failure, received_new_report_count=len(report_map)-len(previous_reports),
            new_report_quality=dict(count=len(new_quality),
                mean=math.fsum(new_quality)/len(new_quality) if new_quality else None,
                reference_quality_reports=sum(q >= .80 for q in new_quality)),
            same_geometry_request_number=action_geometries[geometry_key], posterior_current=point["current"]))
        previous_reports, previous_time = report_map, elapsed
    total = _number(end["simulated_s"], "terminal cost", True)
    _same_number(total, previous_time, "end charges an unrecorded action/cost")
    _same_number(total, math.fsum(stage_totals.values()), "end stage totals differ")
    _need(total <= 600+TIME_TOL, "declared 600-second execution budget exceeded")
    terminal_reports = _report_map(_reports(end["provenance_snapshot"], set(areas)))
    _need(terminal_reports == previous_reports, "end adds or removes unexecuted observations")
    terminal = _point(end["provenance_snapshot"], len(actions), total, "end", cells, areas, technical)
    latest = checkpoints[-1]
    if latest["current"] and terminal["current"]:
        a, b = (start if not actions else actions[-1])["provenance_snapshot"]["posterior"], end["provenance_snapshot"]["posterior"]
        differences = [abs(float(a["global"]["any_event"])-float(b["global"]["any_event"]))]
        differences += [abs(float(a["patches"][i]["event"])-float(b["patches"][i]["event"])) for i in areas]
        _need(max(differences) <= PROB_TOL, "end changes posterior without new evidence")
    elif terminal["current"]:
        raise EvaluationError("end cannot silently repair a blocked current posterior")
    static = dict(cells={i:{k:cells[i][k] for k in ("b", "e", "m")} for i in sorted(cells)},
                  source_degraded=world["source_degraded"], branch=world.get("branch"), intensity=world.get("lambda"))
    truth_support = dict(full_positions=144, true_b_positions=sum(c["b"] for c in cells.values()),
        true_m_positions=sum(c["m"] for c in cells.values()), eligible_positions=sum(c["e"] for c in cells.values()),
        any_event=any(c["b"] for c in cells.values()), any_mimic=any(c["m"] for c in cells.values()),
        source_degraded=world["source_degraded"])
    return dict(schema_version=VERSION, role="private_evaluation_only", **meta,
        status="PASS" if not technical and terminal["current"] else "INCOMPLETE",
        run_status=run_status, technical_failure=technical,
        scope_sha256=_hash({r["id"]:str(r["area_m2"]) for r in rows}),
        static_world_sha256=_hash(static), truth_support=truth_support,
        checkpoints=checkpoints, terminal=terminal, end_alias_of_prefix=len(actions), end_scored_again=False,
        termination=end.get("driver_end_reason") or end.get("end_reason"),
        engine_end_reason=end.get("engine_end_reason", end.get("end_reason")),
        total_cost_s=total, cost_by_stage_s=stage_totals, action_count=len(actions),
        action_diagnostics=action_details, action_failure_counts=dict(sorted(failures.items())),
        same_geometry_request_max=max(action_geometries.values(), default=0),
        policy_utility_used_for_scoring=False, engineering_completion_assessed=False)


def cost_curves_for_group(scores):
    """Right-continuous public-publication curves on a three-policy cost union.

    A blocked publication is a tombstone: do not search backwards for an older
    ready posterior. End is not another scored observation, but its blocking or
    completion status supersedes the last action at that same cost coordinate.
    """
    _need(len(scores) == 3 and {s["policy_id"] for s in scores} == set(POLICIES), "three unique policies required")
    _need(len({(s["base_scene_id"],s["illumination"]) for s in scores}) == 1, "curves require a paired world/light")
    _need(all(s.get("schema_version") == VERSION for s in scores), "unexpected score schema")
    traces, times = {}, {0.}
    for score in scores:
        points = [*score["checkpoints"], score["terminal"]]
        _need(all(points[i]["time_s"] <= points[i+1]["time_s"] for i in range(len(points)-1)), "curve time decreases")
        traces[score["policy_id"]] = (score, points, [p["time_s"] for p in points])
        times.update(p["time_s"] for p in points)
    curve = []
    for time_s in sorted(times):
        policies = {}
        for policy in POLICIES:
            score, points, clock = traces[policy]
            index = bisect_right(clock,time_s)-1
            _need(index >= 0, "missing initial public checkpoint")
            point = points[index]
            ended = time_s >= score["terminal"]["time_s"]
            policies[policy] = dict(status=point["status"], current=point["current"],
                source_prefix=point["prefix"], source_publication_cost_s=point["time_s"],
                source=point["source"], metrics=dict(point["metrics"]), ended=ended,
                post_termination_extension=time_s > score["terminal"]["time_s"],
                final_incurred_cost_s=score["total_cost_s"] if ended else None)
        curve.append(dict(cost_axis_s=time_s,policies=policies))
    return dict(base_scene_id=scores[0]["base_scene_id"], illumination=scores[0]["illumination"],
        time_basis="union of actual action-completion and end cumulative simulated costs",
        publication_rule="latest public publication at or before x; blocked states never backfilled",
        end_is_new_observation=False, curves=curve)


def _quantile(sorted_values, probability):
    position = (len(sorted_values)-1)*probability
    lower = int(math.floor(position)); upper = int(math.ceil(position))
    return sorted_values[lower]+(sorted_values[upper]-sorted_values[lower])*(position-lower)


def _aggregate(values, expected, indices=None):
    defined = [x for x in values if x is not None]
    complete = len(values) == expected and len(defined) == expected
    result = dict(expected_base_scenes=expected, defined_base_scenes=len(defined),
                  mean=math.fsum(defined)/expected if complete and expected else None,
                  complete=complete, ci95_world_bootstrap=None)
    if complete and expected and indices is not None:
        samples = sorted(math.fsum(defined[i] for i in row)/expected for row in indices)
        result["ci95_world_bootstrap"] = [_quantile(samples,.025),_quantile(samples,.975)]
    return result


def _terminal_metrics(score):
    if score is None:
        return {key:None for key in (*PRIMARY,"simulated_cost_s","requests")}
    return {**{key:score["terminal"]["metrics"][key] for key in PRIMARY},
            "simulated_cost_s":score["total_cost_s"], "requests":score["action_count"]}


def summarize(scores, *, bootstrap_replicates=2000, bootstrap_seed=20261029,
              expected_worlds=200, expected_base_ids=None):
    """Paired world-level development summaries, preserving every missing/failure row.

    expected_base_ids can be supplied from the frozen runner manifest. Reruns
    used for verification must not be mixed with the 1200 primary episodes.
    """
    _need(type(expected_worlds) is int and expected_worlds > 0, "positive expected world count required")
    _need(type(bootstrap_replicates) is int and 1 <= bootstrap_replicates <= 2000,
          "bootstrap replicates must be 1..2000")
    _need(type(bootstrap_seed) is int and scores, "fixed bootstrap seed and nonempty scores required")
    lookup, episodes = {}, set()
    for score in scores:
        _need(score.get("schema_version") == VERSION, "unexpected score schema")
        key = score["base_scene_id"],score["illumination"],score["policy_id"]
        _need(key[1] in LIGHTS and key[2] in POLICIES, "undeclared policy/condition")
        _need(key not in lookup and score["episode_id"] not in episodes, "duplicate paired episode; reruns are not new samples")
        lookup[key] = score; episodes.add(score["episode_id"])
    observed_worlds = {key[0] for key in lookup}
    if expected_base_ids is None:
        worlds = sorted(observed_worlds)
        _need(len(worlds) <= expected_worlds, "more worlds than the frozen design")
    else:
        worlds = sorted(expected_base_ids)
        _need(len(worlds) == len(set(worlds)) == expected_worlds and observed_worlds <= set(worlds),
              "scores do not belong to the declared frozen worlds")
    scopes = {s["scope_sha256"] for s in scores if s["scope_sha256"] is not None}
    _need(len(scopes) <= 1, "different policy scopes/area weights cannot be pooled")
    world_truth = {}
    for world in worlds:
        group = [s for key,s in lookup.items() if key[0] == world and s["static_world_sha256"] is not None]
        _need(len({s["static_world_sha256"] for s in group}) <= 1, "paired policies/lights have different static private worlds")
        if group:
            world_truth[world] = group[0]["truth_support"]
    missing = [dict(base_scene_id=w,illumination=l,policy_id=p)
               for w in worlds for l in LIGHTS for p in POLICIES if (w,l,p) not in lookup]
    technical = [dict(episode_id=s["episode_id"],base_scene_id=s["base_scene_id"],
                      illumination=s["illumination"],policy_id=s["policy_id"],termination=s["termination"])
                 for s in scores if s["technical_failure"]]
    unavailable = [s["episode_id"] for s in scores if not s["terminal"]["current"]]
    complete = len(worlds) == expected_worlds and not missing and not technical and not unavailable
    rng = random.Random(bootstrap_seed)
    indices = (tuple(tuple(rng.randrange(expected_worlds) for _ in range(expected_worlds))
                     for _ in range(bootstrap_replicates)) if len(worlds) == expected_worlds else None)
    keys = (*PRIMARY,"simulated_cost_s","requests")

    def value(world, policy, light, metric):
        if light != "all":
            return _terminal_metrics(lookup.get((world,light,policy)))[metric]
        both = [_terminal_metrics(lookup.get((world,l,policy)))[metric] for l in LIGHTS]
        return math.fsum(both)/2 if all(x is not None for x in both) else None

    policy_rows, paired_rows, pair_detail = [], [], []
    for light in (*LIGHTS,"all"):
        for policy in POLICIES:
            policy_rows.append(dict(illumination=light,policy_id=policy,
                metrics={metric:_aggregate([value(w,policy,light,metric) for w in worlds],expected_worlds)
                         for metric in keys}))
        for left,right in PAIRINGS:
            metrics, per_world = {}, {}
            for world in worlds:
                per_world[world] = {}
                for metric in keys:
                    a,b = value(world,left,light,metric),value(world,right,light,metric)
                    per_world[world][metric] = a-b if a is not None and b is not None else None
                pair_detail.append(dict(base_scene_id=world,illumination=light,left=left,right=right,
                                        differences=per_world[world]))
            for metric in keys:
                metrics[metric] = _aggregate([per_world[w][metric] for w in worlds],expected_worlds,indices)
            paired_rows.append(dict(illumination=light,left=left,right=right,direction="left minus right",
                                    metrics=metrics,per_world_differences=per_world))
    strata = []
    for name,key,flag in (("true_event","any_event",True),("no_event","any_event",False),
                          ("mimic_present","any_mimic",True),("mimic_absent","any_mimic",False),
                          ("source_degraded","source_degraded",True),("source_normal","source_degraded",False)):
        selected = [w for w in worlds if w in world_truth and world_truth[w][key] is flag]
        for light in (*LIGHTS,"all"):
            for policy in POLICIES:
                metrics = {metric:_aggregate([value(w,policy,light,metric) for w in selected],len(selected))
                           for metric in keys}
                if len(world_truth) != expected_worlds:
                    for result in metrics.values():
                        result.update(mean=None,complete=False,ci95_world_bootstrap=None,
                                      unavailable_reason="private truth unavailable for one or more declared worlds")
                strata.append(dict(stratum=name,illumination=light,policy_id=policy,
                    base_scene_support=len(selected),truth_support_complete=len(world_truth)==expected_worlds,
                    metrics=metrics))
    curves = []
    for world in worlds:
        for light in LIGHTS:
            group = [lookup[(world,light,p)] for p in POLICIES if (world,light,p) in lookup]
            if len(group) == 3:
                curves.append(cost_curves_for_group(group))
    termination_counts = {policy:dict(sorted(Counter(s["termination"] for s in scores if s["policy_id"]==policy).items()))
                          for policy in POLICIES}
    summary = dict(schema_version=VERSION+".summary",status="PASS" if complete else "INCOMPLETE",
        complete=complete,statistical_unit="independent base world; both illumination derivatives grouped within world",
        expected_worlds=expected_worlds,received_worlds=len(observed_worlds),expected_episodes=expected_worlds*6,
        received_episodes=len(scores),missing_paired_episodes=missing,
        entirely_missing_world_count=max(0,expected_worlds-len(observed_worlds)),
        technical_failures=technical,undefined_terminal_scores=unavailable,
        primary_metrics=list(PRIMARY),terminal_by_policy=policy_rows,paired_terminal=paired_rows,
        descriptive_true_condition_strata=strata,truth_support_once_per_world=world_truth,
        termination_counts=termination_counts,
        bootstrap=dict(replicates=bootstrap_replicates,seed=bootstrap_seed,unit="world",
                       interval="percentile 95%; shared resample indices; no significance test"),
        failure_policy="incomplete primary means/intervals are null; no silent complete-case filtering",
        policy_utility_used_for_scoring=False,observed_subset_used_to_decide_winner=False,
        caveats=["Development comparison, not formal M5 or an engineering reliability claim.",
                 "No calibrated stopping or completion claim is evaluated.",
                 "Simulated execution costs and CPU/wall measurements are different units.",
                 "Cost curves do not fill blocked states with old or future posteriors.",
                 "Old Model A truth/likelihood; finite-event mapping has not been connected."])
    return dict(summary=summary,paired_differences=pair_detail,cost_curves=curves)
