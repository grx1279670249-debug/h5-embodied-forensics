"""Public-context feedback driver over the unchanged model-A execution engine.

The policy receives JSON data only, never the environment, world seed, private
world name, obstacles, or evaluation labels. ``raw_engine`` preserves the old
engine's fixed-sequence metadata as an historical engine contract; ``public``
uses a new wrapper identity and states which selector actually chose actions.

This module does not issue an engineering completion claim. Refined numerical
checks validate all 439 SH probability leaves on every distinct ready public
input. Duplicate inputs (including end aliases and failed acquisitions with no
new report) are checked against their earlier validated result without another
inference. Simulated execution time and computational runtime remain separate.
"""
from __future__ import annotations

from collections import Counter
import copy
from decimal import Decimal, localcontext
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

from forensics.sim.h5_model_a_env import ModelAEnv, ModelAConfig
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.scripts.h5_model_a_design import base_payload


VERSION = "h5.model_a_feedback_episode.v1"
POLICIES = ("fixed8", "static_belief_greedy", "feedback_belief_greedy")
REFINEMENT_TOLERANCE = Decimal("1e-9")
_COMPILED = {}
_GEOMETRY_BINDINGS = {}


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False)+"\n").encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def json_copy(value):
    return json.loads(canonical(value))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value, name):
    require(isinstance(value, str) and bool(value.strip()), name+" must be a nonempty string")
    return value


def _finite(value):
    require(type(value) in (int,float) and math.isfinite(value), "finite ordinary numeric value required")
    return float(value)


def _timed(runtime, category, function, *args, **kwargs):
    start, cpu = time.perf_counter(), time.process_time()
    try:
        return function(*args, **kwargs)
    finally:
        runtime["calls"].append(dict(category=category,cpu_s=time.process_time()-cpu,
                                     wall_s=time.perf_counter()-start))


def build_public_catalog(geometry=None):
    """Freeze nominal opportunities from public geometry only, without reset."""
    from forensics.policies.h5_feedback_policy import build_catalog, pose_group_id
    geometry = get_geometry() if geometry is None else geometry
    require(len(geometry.actions) == 402 and len(geometry.patches) == 144,
            "feedback production catalog requires all 402 actions and 144 patches")
    total = math.fsum(float(p["area_m2"]) for p in geometry.patches.values())
    require(math.isfinite(total) and total > 0, "positive full-column area required")
    patches = {pid:dict(area_fraction=float(p["area_m2"])/total)
               for pid,p in sorted(geometry.patches.items())}
    actions = []
    for aid, candidate in sorted(geometry.actions.items()):
        # No private obstacle list is passed: these are planning opportunities.
        quality = geometry.quality_rows(aid)
        require(len(quality) == 144 and {r["patch_id"] for r in quality} == set(patches),
                "nominal quality table must retain the full patch scope")
        position, forward = list(candidate["camera_position_m"]),list(candidate["forward"])
        support = [dict(patch_id=r["patch_id"],quality=r["quality_proxy"])
                   for r in quality if r["model_scope_supported"]]
        actions.append(dict(action_id=aid,pose_group_id=pose_group_id(position,forward),
            node_id=candidate["node_id"],camera_position_m=position,forward=forward,support=support))
    return build_catalog(patches,actions,geometry.fixed_sequence())


def _catalog_selector(catalog, geometry):
    from forensics.policies.h5_feedback_policy import CompiledCatalog
    require(len(catalog["patches"]) == 144 and len(catalog["actions"]) == 402,
            "complete production catalog required")
    require(set(catalog["patches"]) == set(geometry.patches), "catalog patch scope differs from engine")
    require({a["action_id"] for a in catalog["actions"]} == set(geometry.actions),
            "catalog action set differs from engine")
    for action in catalog["actions"]:
        original = geometry.actions[action["action_id"]]
        require(action["node_id"] == original["node_id"] and
                action["camera_position_m"] == list(original["camera_position_m"]) and
                action["forward"] == list(original["forward"]), "catalog pose differs from public engine geometry")
    key = digest(catalog)
    binding = (id(geometry),key)
    if binding not in _GEOMETRY_BINDINGS:
        require(build_public_catalog(geometry) == catalog,
                "catalog support/area/pose data do not match nominal public geometry")
        # Retain the public geometry reference so Python cannot recycle its id.
        # Like the underlying engine, callers treat this nominal data as immutable.
        _GEOMETRY_BINDINGS[binding] = geometry
    if key not in _COMPILED:
        _COMPILED[key] = CompiledCatalog(json_copy(catalog))
    return _COMPILED[key]


def _probability_view(result, patch_ids):
    require(isinstance(result,dict) and result.get("status") == "ok", "SH result is not status=ok")
    require(set(result.get("patches",{})) == set(patch_ids), "SH posterior patch scope differs")
    glob = result.get("global",{})
    require(set(glob) == {"any_event","branch_structural","source_degraded","branch_source"}, "SH global probability fields differ")
    require(set(glob["branch_source"]) == {"S_normal","S_degraded","F_normal","F_degraded"},
            "SH branch/source probability fields differ")
    values = {"global/"+k:glob[k] for k in ("any_event","branch_structural","source_degraded")}
    values.update({"global/branch_source/"+k:v for k,v in glob["branch_source"].items()})
    for pid in sorted(patch_ids):
        row = result["patches"][pid]
        require(set(row) == {"event","eligible","mimic"}, "SH patch probability fields differ")
        values.update({f"patches/{pid}/{k}":v for k,v in row.items()})
    for key,value in values.items():
        require(type(value) in (float,int) and math.isfinite(value) and 0 <= value <= 1,
                "nonfinite or out-of-range SH probability: "+key)
    require(len(values) == 439, "all 439 probability leaves required")
    _finite(result["log_evidence"])
    return values


def _compare_probabilities(left, right, patch_ids):
    a,b = _probability_view(left,patch_ids),_probability_view(right,patch_ids)
    with localcontext() as ctx:
        ctx.prec = 110
        def exact(value):
            return Decimal.from_float(value) if isinstance(value,float) else Decimal(value)
        differences = {key:abs(exact(a[key])-exact(b[key])) for key in a}
        worst = max(differences,key=differences.get)
        log_difference = abs(exact(left["log_evidence"])-exact(right["log_evidence"]))
    return dict(passed=differences[worst] <= REFINEMENT_TOLERANCE,
        probability_leaf_count=len(a),max_probability_absolute_difference=str(differences[worst]),
        worst_probability_path=worst,threshold=str(REFINEMENT_TOLERANCE),
        log_evidence_absolute_difference=str(log_difference),
        log_evidence_is_diagnostic_not_additional_acceptance_threshold=True)


def _ready(snapshot):
    return (isinstance(snapshot,dict) and snapshot.get("current") is True
            and snapshot.get("status") == "ready" and snapshot.get("projection",{}).get("status") == "ready"
            and not snapshot.get("execution_gate") and isinstance(snapshot.get("posterior"),dict)
            and snapshot["posterior"].get("status") == "ok")


def _verify_snapshot(snapshot, label, validation, cache, runtime, patch_ids):
    if not _ready(snapshot):
        row = dict(checkpoint=label,status="BLOCKED",posterior_ready=False,
                   snapshot_status=snapshot.get("status"),current=snapshot.get("current"),
                   execution_gate=snapshot.get("execution_gate"))
        validation["checkpoints"].append(row)
        return row
    payload = snapshot["projection"]["payload"]
    require(len(payload["scope"]["patches"]) == 144, "ready input omitted part of scope")
    identity = digest(payload)
    main = snapshot["posterior"]
    _probability_view(main,patch_ids)
    if identity in cache:
        old = cache[identity]
        check = _compare_probabilities(main,old["main"],patch_ids)
        require(check["passed"], "same public input has incompatible SH probability output")
        require(digest(main) == digest(old["main"]), "same-input engine alias changed its stored posterior")
        row = dict(checkpoint=label,status="PASS",posterior_ready=True,input_sha256=identity,
                   refined_recomputed=False,alias_of=old["checkpoint"],same_input_comparison=check,
                   same_input_posterior_identical=True)
    else:
        from forensics.inference.h5_model_a import infer
        refined = _timed(runtime,"refined_check",infer,copy.deepcopy(payload),refined=True)
        artifact = dict(first_checkpoint=label,input_sha256=identity,main_sha256=digest(main),
                        refined=refined,comparison=None)
        validation["refined_by_input"][identity] = artifact
        comparison = _compare_probabilities(main,refined,patch_ids)
        artifact["comparison"] = comparison
        require(comparison["passed"], "SH main/refined full-probability comparison failed")
        cache[identity] = dict(checkpoint=label,main=copy.deepcopy(main))
        row = dict(checkpoint=label,status="PASS",posterior_ready=True,input_sha256=identity,
                   refined_recomputed=True,alias_of=None,comparison=comparison)
    validation["checkpoints"].append(row)
    return row


def report_counts_from_snapshot(snapshot, patch_ids):
    """Count distinct validated capture roots, not deliveries or independent draws."""
    require(_ready(snapshot), "report counts require a current ready ledger projection")
    projection = snapshot["projection"]
    reports,selected = projection["payload"]["reports"],projection["selected"]
    require(len(selected) == len(reports), "selected capture/report cardinality differs")
    by_id = {r["id"]:r for r in reports}
    require(len(by_id) == len(reports), "duplicate projected report identity")
    roots,seen_reports = {},set()
    for item in selected:
        report = item["report"]
        require(report["id"] in by_id and report == by_id[report["id"]], "selected report is not the projected report")
        require(report["id"] not in seen_reports, "duplicate selected report")
        seen_reports.add(report["id"])
        unit = item["unit"]
        require(len(unit) == 4 and len(unit[0]) == 1 and unit[2] == report["patch_id"],
                "one validated acquisition root per patch proposition required")
        pid,source = report["patch_id"],report["source_group"]
        require(pid in patch_ids and source == "visual_0", "unexpected report scope/source")
        key = (unit[0][0],pid,source)
        require(key not in roots, "one acquisition/patch/source cannot count twice")
        roots[key] = report["id"]
    counts = Counter(pid for _,pid,_ in roots)
    return {pid:counts.get(pid,0) for pid in sorted(patch_ids)}


def _belief(snapshot, patch_ids):
    require(_ready(snapshot), "policy cannot use a stale/blocked belief")
    _probability_view(snapshot["posterior"],patch_ids)
    return {pid:snapshot["posterior"]["patches"][pid]["event"] for pid in sorted(patch_ids)}


def public_context(initial_belief, snapshot, *, geometry, catalog, current_node,
                   current_position_m, elapsed_s, requests_used, time_budget_s,
                   illumination, pose_attempts):
    """Build the sole selector input from public completed-action state."""
    require(type(requests_used) is int and 0 <= requests_used <= 8, "invalid request count")
    require(sum(pose_attempts.values()) == requests_used, "every requested pose must count, including failed capture")
    patch_ids = set(catalog["patches"])
    costs = {}
    for candidate in catalog["actions"]:
        aid = candidate["action_id"]
        quote = geometry.nominal_action_costs(aid,current_node) if current_node is not None else None
        costs[aid] = None if quote is None else quote["total"]
    ready = _ready(snapshot)
    state = dict(schema_version="h5.feedback.context.v1",initial_belief=copy.deepcopy(initial_belief),
        current_belief=_belief(snapshot,patch_ids) if ready else None,
        illumination=float(illumination),remaining_budget_s=max(0.,float(time_budget_s)-float(elapsed_s)),
        remaining_requests=8-requests_used,requests_used=requests_used,current_node=current_node,
        current_position_m=list(current_position_m),
        report_counts=report_counts_from_snapshot(snapshot,patch_ids) if ready else {pid:0 for pid in sorted(patch_ids)},
        pose_attempts=dict(pose_attempts),action_costs=costs,snapshot_ready=ready)
    return json_copy(state)


def _specification(spec):
    required = {"episode_id","base_scene_id","seed","policy_id","illumination"}
    allowed = required|{"max_actions","time_budget_s","replicate_id"}
    require(isinstance(spec,dict) and required <= set(spec) <= allowed, "episode specification fields differ")
    for key in ("episode_id","base_scene_id","policy_id"):
        _text(spec[key],key)
    require(type(spec["seed"]) is int, "private integer world seed required")
    require(spec["policy_id"] in POLICIES, "undeclared feedback selector")
    require(str(spec["illumination"]) in {"1","1.0","0.20","0.2"}, "only approved bright/weak illumination arms allowed")
    require(spec.get("max_actions",8) == 8 and type(spec.get("max_actions",8)) is int,
            "this policy contract always has eight request slots")
    budget = spec.get("time_budget_s",600.)
    ModelAConfig(max_actions=8,time_budget_s=budget)
    return "1" if float(spec["illumination"]) == 1 else "0.20",float(budget)


def _new_task(raw_task, policy, catalog):
    task = copy.deepcopy(raw_task)
    task["engine_schema_version"] = task["schema_version"]
    task["engine_task_id"] = task["id"]
    task["schema_version"] = "h5.feedback.task.v1"
    task["id"] = "p2_c1_belief_feedback_development_v1"
    task["selection_protocol"] = "current_or_initial_B_uncertainty_quality_repeat_cost.v1"
    task["policy_id"] = policy
    task["posterior_feedback_enabled"] = policy == "feedback_belief_greedy"
    task["completion_rule_enabled"] = False
    task["effective_confirmation_evaluation_enabled"] = False
    task["baseline_reference_script"] = task.pop("main_script")
    task["planned_script"] = list(catalog["fixed8"]) if policy == "fixed8" else None
    task["policy_catalog_sha256"] = catalog["catalog_sha256"]
    task["max_requests_per_nominal_pose"] = 3
    task["nominal_quality_is_not_acquired_evidence"] = True
    return task


def run_episode(spec, *, geometry=None, catalog=None, private_controls=None):
    """Return separated JSON artifacts; the caller writes them and accounts CPU.

    ``spec.seed`` and ``spec.base_scene_id`` are private runner inputs, and are
    never sent to the policy. Reduced time budgets/private controls are for the
    declared functional fixtures; the main schedule uses 8 requests / 600 s.
    A technical failure returns status=FAIL with partial records, not a filtered
    or silently substituted episode. A caller must retain it and fail the batch.
    """
    started,started_cpu = time.perf_counter(),time.process_time()
    illumination,budget = _specification(spec)
    policy = spec["policy_id"]
    runtime = dict(calls=[],timing_basis={
        "decision":"pure public selector only",
        "public_context":"public routing/cost and context preparation",
        "engine_reset/step/finish":"unchanged engine call including its ledger/SH work, not pure inference",
        "refined_check":"additional SH refined inference, never an action or simulated cost"})
    raw = dict(start=None,actions=[],end=None,deliveries=[])
    public = dict(schema_version=VERSION,episode_id=spec["episode_id"],policy_id=policy,
                  illumination=illumination,run_status="RUNNING",start=None,actions=[],end=None,deliveries=[],
                  decisions=[],publication_events=[])
    meta = {k:copy.deepcopy(spec[k]) for k in ("episode_id","base_scene_id","policy_id")}
    meta["illumination"] = illumination
    if "replicate_id" in spec:
        meta["replicate_id"] = copy.deepcopy(spec["replicate_id"])
    private = dict(meta=meta,environment=None)
    validation = dict(passed=False,full_probability_leaf_count=439,threshold=str(REFINEMENT_TOLERANCE),
                      checkpoints=[],refined_by_input={},end_is_alias=False,
                      private_context_fields_exposed=False)
    cache,pose_attempts = {},Counter()
    env = None
    driver_end_reason = None
    failure = None
    try:
        geometry = get_geometry() if geometry is None else geometry
        catalog = build_public_catalog(geometry) if catalog is None else json_copy(catalog)
        selector = _catalog_selector(catalog,geometry)
        public["catalog_sha256"] = catalog["catalog_sha256"]
        public["geometry_revision"] = geometry.geometry.config.geometry_revision
        public["experiment"] = dict(protocol=VERSION,policy_id=policy,
            posterior_feedback_enabled=policy == "feedback_belief_greedy",judgment_model="unchanged model A SH",
            prior_mismatch_applied=False,completion_rule_enabled=False,
            pair_randomness="private world seed / request slot / patch / stage; not action-keyed",
            catalog_sha256=catalog["catalog_sha256"])
        controls = {} if private_controls is None else copy.deepcopy(private_controls)
        require(isinstance(controls,dict) and set(controls) <= {
            "cell_overrides","source_degraded_override","execution_uniform_overrides",
            "observation_uniform_overrides","obstacles","start_node","no_path_action_ids","route_overrides"},
            "unknown private fixture control")
        env = ModelAEnv(base_payload(illumination,"center"),
                        config=ModelAConfig(max_actions=8,time_budget_s=budget),geometry=geometry)
        start = _timed(runtime,"engine_reset",env.reset,spec["seed"],episode_id=spec["episode_id"],**controls)
        raw["start"] = copy.deepcopy(start)
        public["start"] = copy.deepcopy(start)
        public["start"]["engine_schema_version"] = start["schema_version"]
        public["start"]["schema_version"] = VERSION
        public["start"]["task"] = _new_task(start["task"],policy,catalog)
        public["task"] = copy.deepcopy(public["start"]["task"])
        patch_ids = set(catalog["patches"])
        check = _verify_snapshot(start["provenance_snapshot"],"start",validation,cache,runtime,patch_ids)
        public["publication_events"].append(dict(at_simulated_s=0.,state_ref="start",posterior_ready=check["posterior_ready"],
                                                  checkpoint="start",input_sha256=check.get("input_sha256")))
        require(check["status"] == "PASS", "initial SH belief is blocked")
        initial_belief = _belief(start["provenance_snapshot"],patch_ids)
        snapshot = start["provenance_snapshot"]
        current_node,current_position = start["agent"]["node_id"],start["agent"]["actual_position_m"]
        elapsed,requests_used = 0.,0
        while requests_used < 8:
            context = _timed(runtime,"public_context",public_context,initial_belief,snapshot,
                geometry=geometry,catalog=catalog,current_node=current_node,current_position_m=current_position,
                elapsed_s=elapsed,requests_used=requests_used,time_budget_s=budget,
                illumination=illumination,pose_attempts=pose_attempts)
            unchanged_context = digest(context)
            decision = _timed(runtime,"decision",selector.choose,context,policy)
            require(digest(context) == unchanged_context, "selector mutated its public input")
            decision = json_copy(decision)
            trace = dict(request_slot=requests_used+1,context_before=context,
                         driver_context_sha256=unchanged_context,decision=decision)
            public["decisions"].append(trace)
            if decision["status"] != "chosen":
                driver_end_reason = decision.get("termination_reason") or decision["status"]
                if decision["status"] == "blocked":
                    raise ValueError("policy blocked on invalid current public state")
                require(decision["status"] == "terminated" and decision["action_id"] is None,
                        "unknown policy decision status")
                break
            aid = decision["action_id"]
            candidate = next(a for a in catalog["actions"] if a["action_id"] == aid)
            require(decision["pose_group_id"] == candidate["pose_group_id"], "selected pose identity differs")
            # Count the valid requested pose before execution, even if capture
            # fails. It does not increase the acquired-report count n_i.
            pose_attempts[candidate["pose_group_id"]] += 1
            require(pose_attempts[candidate["pose_group_id"]] <= 3, "policy exceeded the approved repeated-pose request cap")
            step = _timed(runtime,"engine_step",env.step,{"action_id":aid})
            raw["actions"].append(copy.deepcopy(step))
            wrapped = copy.deepcopy(step)
            wrapped.update(engine_schema_version=step["schema_version"],schema_version=VERSION,
                           context_before=context,decision=decision,decision_trace_index=len(public["decisions"])-1)
            public["actions"].append(wrapped)
            execution = step["execution"]
            require(execution["step_index"] == requests_used+1, "engine request slots changed")
            requests_used += 1
            require(execution["cumulative_s"] >= elapsed, "executed time went backwards")
            elapsed = execution["cumulative_s"]
            current_node,current_position = execution["actual_node"],execution["actual_position_m"]
            snapshot = step["provenance_snapshot"]
            check = _verify_snapshot(snapshot,f"action_{requests_used:02d}",validation,cache,runtime,patch_ids)
            public["publication_events"].append(dict(at_simulated_s=elapsed,state_ref=f"actions/{requests_used-1}",
                posterior_ready=check["posterior_ready"],checkpoint=f"action_{requests_used:02d}",
                input_sha256=check.get("input_sha256")))
            if step["ended"]:
                driver_end_reason = "engine:"+str(step["end_reason"])
                if step["end_reason"] == "analysis_blocked":
                    raise ValueError("engine numerical/interface analysis is blocked")
                break
            require(check["status"] == "PASS", "nonterminal step has no verified current belief")
        if driver_end_reason is None:
            driver_end_reason = "request_cap_reached"
    except BaseException as exc:
        failure = dict(type=type(exc).__name__,message=repr(exc),traceback=traceback.format_exc())
        driver_end_reason = driver_end_reason or "technical_failure"
    finally:
        if env is not None:
            try:
                if raw["start"] is not None:
                    raw["end"] = _timed(runtime,"engine_finish",env.finish)
                    raw["deliveries"] = env.deliveries()
                    private["environment"] = env.private_snapshot()
                    # finish adds no report; require the exact current payload
                    # to alias a prior validated input rather than running more.
                    end_snapshot = raw["end"]["provenance_snapshot"]
                    if failure is None:
                        if _ready(end_snapshot):
                            identity = digest(end_snapshot["projection"]["payload"])
                            require(identity in cache,"end unexpectedly introduced a new public inference input")
                        end_check = _verify_snapshot(end_snapshot,"end",validation,cache,runtime,set(catalog["patches"]))
                        validation["end_is_alias"] = bool(end_check.get("alias_of"))
                        if _ready(end_snapshot):
                            require(end_check["refined_recomputed"] is False,"end repeated numerical inference")
            except BaseException as exc:
                if failure is None:
                    failure = dict(type=type(exc).__name__,message=repr(exc),traceback=traceback.format_exc())
                driver_end_reason = "technical_finalization_failure"
        public["deliveries"] = copy.deepcopy(raw["deliveries"])
        public["end"] = copy.deepcopy(raw["end"])
        if public["end"] is not None:
            public["end"].update(engine_schema_version=raw["end"]["schema_version"],schema_version=VERSION,
                driver_end_reason=driver_end_reason,engine_end_reason=raw["end"]["end_reason"],
                completion_claim=None,full_task_complete=False)
        else:
            public["end"] = dict(driver_end_reason=driver_end_reason,engine_end_reason=None,
                                 completion_claim=None,full_task_complete=False)
        status = "FAIL" if failure is not None else "PASS"
        public["run_status"] = private["meta"]["run_status"] = status
        validation["passed"] = failure is None
        validation["new_refined_inferences"] = len(validation["refined_by_input"])
        validation["validated_same_input_aliases"] = sum(row.get("alias_of") is not None for row in validation["checkpoints"])
        if failure is not None:
            # Detailed exceptions can contain private reset/fixture information.
            # Only their type and a neutral termination code enter public data.
            private["technical_failure"] = failure
            public["technical_failure"] = dict(type=failure["type"],reason=driver_end_reason)
        runtime["totals"] = {category:dict(cpu_s=math.fsum(row["cpu_s"] for row in runtime["calls"] if row["category"] == category),
                                          wall_s=math.fsum(row["wall_s"] for row in runtime["calls"] if row["category"] == category))
                             for category in sorted({row["category"] for row in runtime["calls"]})}
        runtime.update(total_cpu_snapshot_s=time.process_time()-started_cpu,total_wall_s=time.perf_counter()-started,
                       simulated_seconds_are_not_added_to_cpu=True,shared_cached_time_not_claimed_as_speedup=True)
    return json_copy(dict(status=status,public=public,private=private,raw_engine=raw,
                          validation=validation,runtime=runtime))


def write_episode(directory, artifacts):
    """Write deterministic gzip JSON without changing any logical artifact.

    Receipt ``files`` hashes the physical .json.gz bytes; the separate logical
    hashes bind the exact canonical JSON bytes used before storage compression.
    """
    directory = Path(directory)
    require(not directory.exists(), "episode output already exists")
    directory.mkdir(parents=True)
    names = {"public":"public/episode.json","private":"private/audit.json",
             "raw_engine":"raw_engine/episode.json","validation":"validation/numerics.json",
             "runtime":"runtime.json"}
    hashes,logical_hashes,logical_to_physical = {},{},{}
    for field,name in names.items():
        physical_name = name+".gz"
        path = directory/physical_name
        path.parent.mkdir(parents=True,exist_ok=True)
        data = canonical(artifacts[field])
        with path.open("xb") as stream:
            with gzip.GzipFile(filename="",mode="wb",compresslevel=1,
                               fileobj=stream,mtime=0) as compressed:
                compressed.write(data)
        hashes[physical_name] = hashlib.sha256(path.read_bytes()).hexdigest()
        logical_hashes[name] = hashlib.sha256(data).hexdigest()
        logical_to_physical[name] = physical_name
    receipt = dict(status=artifacts["status"],episode_id=artifacts["public"]["episode_id"],
                   storage_version="h5.feedback.episode_storage.deterministic_gzip.v1",
                   files=hashes,logical_content_sha256=logical_hashes,
                   logical_to_physical=logical_to_physical,
                   compression=dict(format="gzip",level=1,mtime=0,filename=""),
                   scope="feedback driver episode; not engineering completion")
    with (directory/"receipt.json").open("xb") as stream:
        stream.write(canonical(receipt))
    return receipt
