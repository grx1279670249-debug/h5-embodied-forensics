"""Frozen single-target prior-mismatch mechanism experiment.

prepare: freeze public method inputs and separate private evaluation inputs.
cell: calculate exactly one of eighteen independent cells into a new directory.
summarize: verify all cells, assemble prefix trajectories and regress to old A.

No world, robot action, private label sampling or training is performed. Method
functions receive only their frozen public payload. The independent Decimal
reference is called by the validation/scoring phase after method outputs exist.
Resource limits and at-most-four-process scheduling belong to the external run
supervisor; this module creates no workers and never retries a failed cell.
"""
from __future__ import annotations

import argparse
import copy
import csv
from decimal import Decimal, localcontext
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback


VERSION = "h5.prior_mismatch.v1"
TARGET = "P2_C1:shell:r02:s0_0"
SOURCE_SHA = "4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297"
METHODS = ("prior", "independent", "source_mean", "shared", "structural_only")
KAPPAS = ("0.25", "1", "4")
CONDITIONS = (("reference", "0.80", "1"), ("weak", "0.45", "0.20"))
OUTCOMES = ((False, "indeterminate"), (True, "buckling_cue"),
            (True, "suspected"), (True, "local_no_detection"))
NOISE = ["0.50", "0.05", "0.40", "0.05"]
GROUPS = ("unconditional", "target_B0", "target_B1", "branch_S", "branch_F")
QUERIES = ("target_event", "any_event")
TOL = Decimal("1e-9")
ROOT = Path(__file__).resolve().parents[3]


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False)+"\n").encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def invalid(value):
        raise ValueError("nonfinite JSON value: "+value)
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(not isinstance(value, bool), "Boolean is not a numeric probability")
    result = Decimal(str(value))
    require(result.is_finite(), "nonfinite numeric value")
    return result


def probability(value):
    result = number(value)
    require(0 <= result <= 1, "probability outside [0,1]")
    return result


def json_decimals(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key:json_decimals(child) for key,child in value.items()}
    if isinstance(value, (tuple,list)):
        return [json_decimals(child) for child in value]
    return value


def current_sources():
    package = Path(__file__).resolve().parents[1]
    files = ("scripts/h5_prior_mismatch.py", "inference/h5_prior_mismatch_reference.py",
             "inference/h5_fixed_history_baselines.py", "inference/h5_model_a.py",
             "inference/h5_model_a_contract.py", "inference/h5_offline.py", "inference/h5_contract.py")
    return {name:sha(package/name) for name in files}


def history_id(history):
    return "".join(map(str,history)) if history else "empty"


def set_history(base, condition, history):
    _, quality, light = condition
    result = copy.deepcopy(base)
    result["schema_version"] = "h5.model_a.v1"
    result["observation_model"] = dict(schema_version="h5.observation_a.v1", illumination=light,
                                        noise_distribution=list(NOISE))
    result["reports"] = [dict(id=f"mathematical_report_{i:02d}", patch_id=TARGET,
        source_group="visual_0", repeat_group="visual_0:"+TARGET, modality="visual", quality=quality,
        qualification=OUTCOMES[category][0], outcome=OUTCOMES[category][1])
        for i,category in enumerate(history)]
    return result


def mismatch_prior(base, kappa):
    require(kappa in KAPPAS, "undeclared mismatch multiplier")
    result = copy.deepcopy(base)
    if kappa == "1":
        # Preserve the accepted centre probability texts exactly.
        return result
    with localcontext() as ctx:
        ctx.prec = 90
        multiplier = Decimal(kappa)
        for pid, value in base["prior"]["structural_probabilities"].items():
            s = probability(value)
            require(0 < s < 1, "this batch requires strictly interior centre probabilities")
            shifted = 1-((1-s).ln()*multiplier).exp()
            require(0 < shifted < 1, "hazard transform lost positive support")
            result["prior"]["structural_probabilities"][pid] = str(shifted)
    return result


def _store_payload(out, folder, payload, known):
    identity = digest(payload)
    relative = f"{folder}/{identity}.json"
    if relative not in known:
        write(out/relative, payload)
        known[relative] = identity
    return dict(path=relative, sha256=identity)


def prepare(out, base_input, previous_a, spec):
    require(not out.exists(), "prepare requires a new output directory")
    require(sha(base_input) == SOURCE_SHA, "accepted centre input bytes differ")
    base = read(base_input)
    require(len(base["scope"]["patches"]) == 144 and TARGET in base["prior"]["structural_probabilities"],
            "full scope and fixed target required")
    require(probability(base["prior"]["mixture_weight"]) == Decimal("0.5") and
            number(base["prior"]["gamma_shape"]) == number(base["prior"]["gamma_rate"]) == 1,
            "original centre mixture/Gamma parameters required")
    base["reports"] = []
    old_rows = read(previous_a)
    old_selected = [r for r in old_rows if r["noise"] == "center" and
                    (r["quality"],r["illumination"]) in {(q,g) for _,q,g in CONDITIONS}]
    require(len(old_selected) == 6 and {int(r["k"]) for r in old_selected} == {1,2,3}, "six previous A regression cells required")
    out.mkdir(parents=True)
    (out/"cells").mkdir()
    known, cells, initial = {}, [], {}
    for condition in CONDITIONS:
        name, q, g = condition
        central_empty = set_history(base, condition, ())
        evaluation_empty = _store_payload(out,"private_reference_inputs",central_empty,known)
        for kappa in KAPPAS:
            public_base = mismatch_prior(base,kappa)
            empty = set_history(public_base,condition,())
            empty_structural = copy.deepcopy(empty)
            empty_structural["prior"]["mixture_weight"] = "1"
            initial_key = name+"_kappa"+kappa
            initial[initial_key] = dict(
                public=_store_payload(out,"public_inputs",empty,known),
                structural_only=_store_payload(out,"public_inputs",empty_structural,known),
                private_evaluation=evaluation_empty)
            for k in (1,2,3):
                histories = []
                for sequence in product(range(4),repeat=k):
                    public = set_history(public_base,condition,sequence)
                    structural = copy.deepcopy(public)
                    structural["prior"]["mixture_weight"] = "1"
                    correct = set_history(base,condition,sequence)
                    histories.append(dict(id=history_id(sequence), categories=list(sequence),
                        reports=[OUTCOMES[i][1] for i in sequence],
                        public=_store_payload(out,"public_inputs",public,known),
                        structural_only=_store_payload(out,"public_inputs",structural,known),
                        private_evaluation=_store_payload(out,"private_reference_inputs",correct,known)))
                cells.append(dict(cell_id=len(cells),condition=name,quality=q,illumination=g,
                                  noise="center",kappa=kappa,k=k,initial_key=initial_key,histories=histories))
    require(len(cells) == 18 and sum(len(c["histories"]) for c in cells) == 504, "frozen experiment cardinality differs")
    manifest = dict(schema_version=VERSION,status="PREPARED",target=TARGET,methods=list(METHODS),
        conditions=[dict(id=n,quality=q,illumination=g,noise="center") for n,q,g in CONDITIONS],
        kappas=list(KAPPAS),cells=cells,initial=initial,payload_hashes=known,code_hashes=current_sources(),
        original_centre_sha256=SOURCE_SHA,spec_sha256=sha(spec),previous_a_source_sha256=sha(previous_a),
        counts=dict(cells=18,history_input_combinations=504,distinct_observation_histories=168,
                    public_payload_files=sum(p.startswith("public_inputs/") for p in known),
                    private_reference_payload_files=sum(p.startswith("private_reference_inputs/") for p in known)),
        robot_actions_executed=False,worlds_generated=False,parameter_selection=False,
        private_reference_policy="validation/scorer only; never an argument to a tested method",
        resource_policy="external supervisor; maximum four processes, two aggregate CPU hours, no automatic retries")
    write(out/"previous_a_six_cells.json",old_selected)
    with (out/"specification.md").open("xb") as stream:
        stream.write(Path(spec).read_bytes())
    package = Path(__file__).resolve().parents[1]
    for rel in manifest["code_hashes"]:
        dest = out/"code_snapshot"/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as stream:
            stream.write((package/rel).read_bytes())
    write(out/"manifest.json",manifest)
    write(out/"preparation.json",dict(status="PREPARED",manifest_sha256=digest(manifest),
        previous_a_selected_sha256=digest(old_selected),inference_run=False,counts=manifest["counts"]))
    print(json.dumps(dict(status="PREPARED",**manifest["counts"])),flush=True)


def _verified_manifest(out):
    manifest = read(out/"manifest.json")
    prepared = read(out/"preparation.json")
    require(prepared["status"] == "PREPARED" and prepared["manifest_sha256"] == digest(manifest), "prepared manifest changed")
    require(manifest["code_hashes"] == current_sources(), "calculation code changed after input freeze")
    require(sha(out/"specification.md") == manifest["spec_sha256"], "frozen specification changed")
    require(digest(read(out/"previous_a_six_cells.json")) == prepared["previous_a_selected_sha256"], "previous A regression data changed")
    for rel,expected in manifest["code_hashes"].items():
        require(sha(out/"code_snapshot"/rel) == expected, "code snapshot changed")
    return manifest


def payload(out, record):
    value = read(out/record["path"])
    require(digest(value) == record["sha256"], "frozen payload changed: "+record["path"])
    return value


def prediction_view(result):
    require(result.get("status") == "ok", "method/reference status is not ok")
    return dict(target_event=probability(result["patches"][TARGET]["event"]),
                any_event=probability(result["global"]["any_event"]),
                branch_structural=probability(result["global"]["branch_structural"]))


def compare(left,right):
    a,b = prediction_view(left),prediction_view(right)
    for key, left_value, right_value in (
        ("target_eligible",left["patches"][TARGET].get("eligible"),right["patches"][TARGET].get("eligible")),
        ("target_mimic",left["patches"][TARGET].get("mimic"),right["patches"][TARGET].get("mimic")),
        ("source_degraded",left["global"].get("source_degraded"),right["global"].get("source_degraded"))):
        require((left_value is None)==(right_value is None),"latent diagnostic applicability differs: "+key)
        if left_value is not None:
            a[key],b[key]=probability(left_value),probability(right_value)
    differences = {key:abs(a[key]-b[key]) for key in a}
    return dict(passed=max(differences.values()) <= TOL, threshold=str(TOL),
                differences={k:str(v) for k,v in differences.items()},
                maximum=str(max(differences.values())))


def _invoke(public_payload, method, refined=False):
    # This boundary receives no evaluation reference, true branch, or private
    # conditioning label. SH-S's sole change is already frozen in public input.
    if method in ("shared","structural_only"):
        from forensics.inference.h5_model_a import infer
        return infer(copy.deepcopy(public_payload),refined=refined)
    from forensics.inference.h5_fixed_history_baselines import infer
    return infer(copy.deepcopy(public_payload),method=method,refined=refined)


def _calculate_methods(out,cell_dir,record,relative):
    results = {}
    for method in METHODS:
        source = record["structural_only"] if method == "structural_only" else record["public"]
        require(source["path"].startswith("public_inputs/"), "method cannot read private evaluation input")
        public = payload(out,source)
        before = digest(public)
        t,c = time.perf_counter(),time.process_time()
        main = _invoke(public,method)
        refined = _invoke(public,method,refined=True)
        result = dict(method=method,public_input_sha256=before,main=main,refined=refined,
                      cpu_s=time.process_time()-c,wall_s=time.perf_counter()-t)
        try:
            main_refined = compare(main,refined)
        except BaseException as exc:
            write(cell_dir/relative/(method+".json"),dict(**result,validation_error=repr(exc)))
            raise
        result["main_refined"] = main_refined
        write(cell_dir/relative/(method+".json"),result)
        require(digest(public) == before and main_refined["passed"], "public mutation or main/refined probability failure")
        results[method] = result
    return results


def evaluation_groups(value):
    require(value.get("status") == "ok", "private true evaluation failed")
    groups = {"unconditional":value["unconditional"],"target_B0":value["by_target"]["B0"],
              "target_B1":value["by_target"]["B1"],"branch_S":value["by_branch"]["S"],
              "branch_F":value["by_branch"]["F"]}
    result = {}
    for name, row in groups.items():
        require(row.get("status") == "ok", "zero/invalid condition or history in "+name)
        result[name] = {key:probability(row[key]) for key in
                       ("history_probability","target_event","any_event","prior_condition_probability")}
    return result


def binary_risk(predicted,truth_probability):
    p,r = probability(predicted),probability(truth_probability)
    return r*(1-p)**2+(1-r)*p**2


def cell_score(evaluated,initial_predictions,true_initial):
    """Private expected risks; each conditional distribution has its own weights."""
    initial = evaluation_groups(true_initial)
    totals = {group:{method:{query:dict(loss=Decimal(0),reference_risk=Decimal(0),
        excess_loss=Decimal(0),mean_probability=Decimal(0),second_moment=Decimal(0),
        minimum_probability=None,maximum_probability=None,_weighted_values=[]) for query in QUERIES}
        for method in METHODS} for group in GROUPS}
    weights = {g:Decimal(0) for g in GROUPS}
    with localcontext() as ctx:
        ctx.prec = 70
        require(all(abs(initial[g]["history_probability"]-1) <= TOL for g in GROUPS),
                "empty history must have unit probability under every true condition")
        for pair in (("target_B0","target_B1"),("branch_S","branch_F")):
            require(abs(sum((initial[g]["prior_condition_probability"] for g in pair),Decimal(0))-1) <= TOL,
                    "true condition prior probabilities do not partition the population")
        for history in evaluated:
            reference = evaluation_groups(history["true_reference"])
            require(reference["target_B0"]["target_event"] == 0 and
                    reference["target_B1"]["target_event"] == reference["target_B1"]["any_event"] == 1,
                    "target-conditioned posterior violates the declared event")
            for pair in (("target_B0","target_B1"),("branch_S","branch_F")):
                marginal = sum((reference[g]["history_probability"]*initial[g]["prior_condition_probability"]
                                for g in pair),Decimal(0))
                require(abs(marginal-reference["unconditional"]["history_probability"]) <= TOL,
                        "conditional history weights do not recover the marginal history probability")
                for query in QUERIES:
                    joint = sum((reference[g]["history_probability"]*initial[g]["prior_condition_probability"]*
                                 reference[g][query] for g in pair),Decimal(0))
                    require(abs(joint-reference["unconditional"]["history_probability"]*
                                reference["unconditional"][query]) <= TOL,
                            "conditional event posteriors do not recover the marginal event mass")
            for group in GROUPS:
                ref = reference[group]
                w = ref["history_probability"]
                weights[group] += w
                require(abs(ref["prior_condition_probability"]-initial[group]["prior_condition_probability"]) <= TOL,
                        "private condition prior probability changed across histories")
                for method in METHODS:
                    view = prediction_view(history["predictions"][method]["main"])
                    for query in QUERIES:
                        p,r = view[query],ref[query]
                        target = totals[group][method][query]
                        target["loss"] += w*binary_risk(p,r)
                        target["reference_risk"] += w*r*(1-r)
                        target["excess_loss"] += w*(p-r)**2
                        target["mean_probability"] += w*p
                        target["second_moment"] += w*p*p
                        target["_weighted_values"].append((w,p))
                        if w > 0:
                            target["minimum_probability"] = p if target["minimum_probability"] is None else min(p,target["minimum_probability"])
                            target["maximum_probability"] = p if target["maximum_probability"] is None else max(p,target["maximum_probability"])
        for group in GROUPS:
            require(abs(weights[group]-1) <= TOL, "conditional histories do not sum to one: "+group)
            for method in METHODS:
                p0 = prediction_view(initial_predictions[method]["main"])
                for query in QUERIES:
                    target = totals[group][method][query]
                    r0 = initial[group][query]
                    own_initial = binary_risk(p0[query],r0)
                    require(abs(target["loss"]-target["reference_risk"]-target["excess_loss"]) <= TOL,
                            "conditional Brier decomposition differs")
                    # Positive weighted squared deviations avoid subtracting
                    # nearly equal moments, without clipping a negative result.
                    variance = sum((w*(p-target["mean_probability"])**2
                                    for w,p in target.pop("_weighted_values")),Decimal(0))
                    target.update(initial_prediction=p0[query],true_initial_probability=r0,
                                  own_initial_risk=own_initial,
                                  observation_gain=own_initial-target["loss"],
                                  loss_change_vs_own_initial=target["loss"]-own_initial,
                                  variance=variance)
    return json_decimals(dict(groups=totals,history_weight_sums=weights,
        condition_prior_probabilities={g:initial[g]["prior_condition_probability"] for g in GROUPS},
        note="conditional history weights and conditional event references; own initial risk is evaluated against the unchanged true condition"))


def run_cell(out,cell_id):
    manifest = _verified_manifest(out)
    require(type(cell_id) is int and 0 <= cell_id < 18, "cell-id must be 0 through 17")
    specification = manifest["cells"][cell_id]
    require(specification["cell_id"] == cell_id, "cell indexing differs")
    folder = out/"cells"/f"cell_{cell_id:02d}"
    require(not folder.exists(), "cell output already exists; automatic retry/overwrite forbidden")
    folder.mkdir()
    started_wall,started_cpu = time.perf_counter(),time.process_time()
    try:
        import numpy
        import scipy
        write(folder/"environment.json",dict(python=sys.version,platform=platform.platform(),
            numpy=numpy.__version__,scipy=scipy.__version__,code_hashes=current_sources(),
            threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}))
        initial_record = manifest["initial"][specification["initial_key"]]
        initial_predictions = _calculate_methods(out,folder,initial_record,Path("initial"))
        outputs = {}
        for history in specification["histories"]:
            outputs[history["id"]] = _calculate_methods(out,folder,history,Path("histories")/history["id"])
        # Only after tested predictions are saved does the evaluation side open
        # the unchanged true-centre inputs and the independent reference module.
        from forensics.inference.h5_prior_mismatch_reference import reference,true_evaluation
        true_initial = true_evaluation(payload(out,initial_record["private_evaluation"]),target=TARGET,precision=60)
        write(folder/"private_evaluation"/"initial.json",true_initial)
        evaluation_groups(true_initial)
        independent_checks = []
        for method in METHODS:
            source = initial_record["structural_only"] if method == "structural_only" else initial_record["public"]
            exact = reference(payload(out,source),method=method,target=TARGET,precision=60)
            write(folder/"initial"/(method+"_independent_reference.json"),exact)
            checks = dict(main=compare(initial_predictions[method]["main"],exact),
                          refined=compare(initial_predictions[method]["refined"],exact))
            write(folder/"initial"/(method+"_independent.json"),dict(reference=exact,checks=checks))
            require(all(v["passed"] for v in checks.values()), "independent empty-history check failed")
            independent_checks.append(dict(history="empty",method=method,**checks))
        evaluated = []
        for history in specification["histories"]:
            hid = history["id"]
            correct = true_evaluation(payload(out,history["private_evaluation"]),target=TARGET,precision=60)
            write(folder/"private_evaluation"/(hid+".json"),correct)
            evaluation_groups(correct)
            for method in METHODS:
                source = history["structural_only"] if method == "structural_only" else history["public"]
                exact = reference(payload(out,source),method=method,target=TARGET,precision=60)
                write(folder/"histories"/hid/(method+"_independent_reference.json"),exact)
                checks = dict(main=compare(outputs[hid][method]["main"],exact),
                              refined=compare(outputs[hid][method]["refined"],exact))
                write(folder/"histories"/hid/(method+"_independent.json"),dict(reference=exact,checks=checks))
                require(all(v["passed"] for v in checks.values()), "independent history check failed: "+hid+" "+method)
                independent_checks.append(dict(history=hid,method=method,**checks))
            evaluated.append(dict(history_id=hid,categories=history["categories"],
                                  true_reference=correct,predictions=outputs[hid]))
        scores = cell_score(evaluated,initial_predictions,true_initial)
        write(folder/"scores.json",dict(cell={k:v for k,v in specification.items() if k != "histories"},**scores))
        write(folder/"independent_checks.json",dict(passed=True,rows=independent_checks))
        require(current_sources() == manifest["code_hashes"], "source changed during cell computation")
        hashes = {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
        write(folder/"completion.json",dict(status="PASS",complete=True,cell_id=cell_id,
            manifest_sha256=digest(manifest),history_count=len(specification["histories"]),
            method_count=5,independent_probability_checks=len(independent_checks),
            file_hashes=hashes,cpu_s=time.process_time()-started_cpu,wall_s=time.perf_counter()-started_wall,
            zero_probability_histories_dropped=False,robot_execution=False))
        print(json.dumps(dict(status="PASS",cell_id=cell_id,history_count=len(specification["histories"]))),flush=True)
    except BaseException as exc:
        if not (folder/"failure.json").exists():
            write(folder/"failure.json",dict(status="FAIL",error=repr(exc),traceback=traceback.format_exc(),
                cpu_s=time.process_time()-started_cpu,wall_s=time.perf_counter()-started_wall,partial_outputs_preserved=True))
        raise


def trajectory_view(result):
    result_view = {k:str(v) for k,v in prediction_view(result).items()}
    result_view["branch_fallback"] = str(1-number(result_view["branch_structural"]))
    result_view.update({key:result["patches"][TARGET].get(key) for key in ("eligible","mimic")})
    result_view["source_degraded"] = result["global"].get("source_degraded")
    return result_view


def csv_write(path,rows):
    require(bool(rows), "nonempty CSV rows required")
    with path.open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    manifest = _verified_manifest(out)
    destination = out/"summary"
    require(not destination.exists(), "summary output must be new")
    destination.mkdir()
    try:
        for rel,expected in manifest["payload_hashes"].items():
            require(sha(out/rel) == expected, "frozen input changed before summarization: "+rel)
        scores,results,initial,completions = {},{},{},[]
        common_environment = None
        for cell in manifest["cells"]:
            cid = cell["cell_id"]
            directory = out/"cells"/f"cell_{cid:02d}"
            complete = read(directory/"completion.json")
            require(complete["status"] == "PASS" and complete["complete"] and complete["cell_id"] == cid and
                    complete["manifest_sha256"] == digest(manifest) and complete["history_count"] == 4**cell["k"],
                    "missing or inconsistent completed cell")
            require(not (directory/"failure.json").exists(), "completed cell retains unexplained failure")
            actual_files = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()} - {"completion.json"}
            require(actual_files == set(complete["file_hashes"]), "cell artifact set differs")
            for rel,expected in complete["file_hashes"].items():
                require(sha(directory/rel) == expected, "cell artifact hash differs")
            environment=read(directory/"environment.json")
            signature={key:environment[key] for key in ("python","numpy","scipy","threads","code_hashes")}
            if common_environment is None:
                common_environment=signature
            require(signature==common_environment,"cell numerical environment differs")
            scores[cid] = read(directory/"scores.json")
            completions.append(dict(cell_id=cid,sha256=sha(directory/"completion.json")))
            key = (cell["condition"],cell["kappa"])
            initials = {m:read(directory/"initial"/(m+".json"))["main"] for m in METHODS}
            if key in initial:
                require(all(compare(initial[key][m],initials[m])["passed"] for m in METHODS), "same-condition empty histories disagree")
            else:
                initial[key] = initials
            for history in cell["histories"]:
                result_key = (*key,tuple(history["categories"]))
                require(result_key not in results, "duplicate full history result")
                results[result_key] = dict(cell_id=cid,history=history,
                    predictions={m:read(directory/"histories"/history["id"]/(m+".json"))["main"] for m in METHODS},
                    evaluation=read(directory/"private_evaluation"/(history["id"]+".json")))
        require(len(results) == 504 and len(completions) == 18, "experiment not complete")
        regression = []
        old = read(out/"previous_a_six_cells.json")
        for cell in manifest["cells"]:
            if cell["kappa"] != "1":
                continue
            matching = [r for r in old if r["quality"] == cell["quality"] and r["illumination"] == cell["illumination"] and int(r["k"]) == cell["k"]]
            require(len(matching) == 1, "missing unique old A condition")
            current = scores[cell["cell_id"]]["groups"]["unconditional"]
            diffs = {}
            for method in METHODS[:-1]:
                for query,old_key in (("target_event","target"),("any_event","global_event")):
                    difference = abs(number(current[method][query]["loss"])-number(matching[0]["expected_brier"][method][old_key]))
                    diffs[method+":"+query] = str(difference)
            require(all(number(v) <= TOL for v in diffs.values()), "kappa=1 old A regression failed")
            regression.append(dict(cell_id=cell["cell_id"],differences=diffs,passed=True))
        require(len(regression) == 6, "old A regression needs six conditions")
        write(destination/"old_a_regression.json",dict(passed=True,threshold=str(TOL),cells=regression,
            excluded_method="structural_only was not present in old A; its own empty baseline is separately saved"))
        loss_rows,trajectory_rows,trajectories,examples = [],[],[],[]
        for cell in manifest["cells"]:
            score = scores[cell["cell_id"]]
            for group in GROUPS:
                for method in METHODS:
                    for query in QUERIES:
                        loss_rows.append(dict(cell_id=cell["cell_id"],condition=cell["condition"],quality=cell["quality"],
                            illumination=cell["illumination"],kappa=cell["kappa"],k=cell["k"],method=method,
                            evaluation_condition=group,query=query,history_weight_sum=score["history_weight_sums"][group],
                            condition_prior_probability=score["condition_prior_probabilities"][group],
                            **score["groups"][group][method][query]))
            for history in cell["histories"]:
                sequence = tuple(history["categories"])
                key = (cell["condition"],cell["kappa"])
                initial_record=manifest["initial"][cell["initial_key"]]
                points = [dict(prefix=0,report_count=0,public_input=initial_record["public"],
                    structural_only_input=initial_record["structural_only"],
                    methods={m:trajectory_view(initial[key][m]) for m in METHODS})]
                for k in range(1,len(sequence)+1):
                    source = results[(*key,sequence[:k])]
                    points.append(dict(prefix=k,report_count=k,history_id=history_id(sequence[:k]),source_cell_id=source["cell_id"],
                                       public_input=source["history"]["public"],
                                       structural_only_input=source["history"]["structural_only"],
                                       methods={m:trajectory_view(source["predictions"][m]) for m in METHODS}))
                full = dict(cell_id=cell["cell_id"],condition=cell["condition"],kappa=cell["kappa"],
                            history_id=history["id"],categories=list(sequence),reports=history["reports"],
                            public_input=history["public"],structural_only_input=history["structural_only"],trajectory=points)
                trajectories.append(full)
                if len(set(sequence)) == 1 and sequence[0] in (0,1,3) or sequence in ((1,3),(3,1),(1,3,1),(3,1,3)):
                    examples.append(full)
                for method in METHODS:
                    trajectory_rows.append(dict(cell_id=cell["cell_id"],condition=cell["condition"],kappa=cell["kappa"],
                        history_id=history["id"],k=len(sequence),method=method,**points[-1]["methods"][method]))
        write(destination/"loss_table.json",dict(schema_version=VERSION,rows=loss_rows,
            statistical_unit="enumerated mathematical histories, not independent bridge scenarios"))
        csv_write(destination/"loss_table.csv",loss_rows)
        write(destination/"all_history_trajectories.json",dict(histories=trajectories,count=504,
            role="mathematical report-prefix ledger, not an executed acquisition ledger"))
        csv_write(destination/"terminal_probabilities.csv",trajectory_rows)
        write(destination/"predeclared_examples.json",dict(selection="all positive, all local-no-detection, all indeterminate and both declared conflict orders; no outcome selection",histories=examples))
        write(destination/"cell_completions.json",dict(cells=completions,common_environment=common_environment))
        hashes = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
        write(destination/"completion.json",dict(status="PASS",complete=True,manifest_sha256=digest(manifest),
            cells=18,history_input_combinations=504,methods=5,scored_conditions=list(GROUPS),
            old_a_regression_passed=True,file_hashes=hashes,worlds_generated=False,robot_actions_executed=False,
            scope="synthetic overall structural-hazard mismatch only; not full robustness or calibrated stopping"))
        print(json.dumps(dict(status="PASS",cells=18,histories=504,score_rows=len(loss_rows))),flush=True)
    except BaseException as exc:
        write(destination/"failure.json",dict(status="FAIL",error=repr(exc),traceback=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase",required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--base-input",type=Path,default=ROOT/"code/forensics/fixtures/h5_offline_v1/public/case_0001.json")
    p.add_argument("--previous-a",type=Path,default=ROOT/"M3_交付记录/2026-10-28_期望收益估计/remote_run_v1/results/part_a.json")
    p.add_argument("--spec",type=Path,default=ROOT/"任务协议/P2_C1先验失配与共享证据机制对照_执行确认版_v0.1.md")
    p = sub.add_parser("cell")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cell-id",type=int,required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.phase == "prepare":
        prepare(out,args.base_input,args.previous_a,args.spec)
    elif args.phase == "cell":
        run_cell(out,args.cell_id)
    else:
        summarize(out)


if __name__ == "__main__":
    main()
