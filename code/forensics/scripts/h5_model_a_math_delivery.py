"""Predeclared Model A kernel, gate and uninformative-factor mathematics.

No scene, action, acquisition or private truth is generated. The mixed-g
identity is an algebraic block check, never a payload changing a running
episode's constant illumination. Optional NumericalChecks uses the caller's
single batch budget for independent positive-integral cross-checks.
"""
from __future__ import annotations

import copy
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path

from mpmath import mp

from forensics.inference.h5_model_a import infer, joint_report_probability
from forensics.inference.h5_model_a_reference import _parse, _reference_kernel, infer_analytic
from .h5_model_a_design import NOISES, OUTCOMES, SOURCE_SHA256, base_payload, digest, json_bytes, report
from .h5_offline_delivery import _compare, _numerical_view


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(data))


def build_manifest():
    """All parameters and cases are fixed before any mathematical evaluation."""
    qualities = ("0.300001", "0.40", "0.55", "0.70", "0.80", "0.90")
    illuminations = ("0", "0.20", "0.60", "1")
    kernels = []
    for noise, illumination, quality, bits in product(NOISES, illuminations, qualities,
                                                     product((0,1), repeat=4)):
        kernels.append({"id":f"kernel_{len(kernels):04d}", "noise":noise,
                        "illumination":illumination, "quality":quality,
                        "b":bits[0], "e":bits[1], "m":bits[2], "c":bits[3]})
    invalid = [
        {"id":"q_zero", "quality":"0", "status":"out_of_scope"},
        {"id":"q_gate", "quality":"0.30", "status":"out_of_scope"},
        {"id":"q_negative", "quality":"-0.1", "status":"input_error"},
        {"id":"q_too_large", "quality":"1.01", "status":"input_error"},
        {"id":"q_nan", "quality":"NaN", "status":"input_error"},
        {"id":"q_infinity", "quality":"Infinity", "status":"input_error"},
        {"id":"q_float", "quality":0.8, "status":"input_error"},
        {"id":"q_null", "quality":None, "status":"input_error"},
        {"id":"q_missing", "missing_quality":True, "status":"input_error"},
    ]
    actual_inputs, algebra_inputs = [], []
    for noise in NOISES:
        payload = base_payload("0", noise)
        ids = sorted(p["id"] for p in payload["scope"]["patches"])
        actual_inputs.append({"id":f"zero_{noise}_empty", "payload":copy.deepcopy(payload)})
        payload["reports"] = [report(ids[i%2], i, i, "0.55", prefix="zero") for i in range(4)]
        actual_inputs.append({"id":f"zero_{noise}_four_reports", "payload":payload})
        informative = base_payload("1", noise)
        informative["reports"] = [report(ids[0],0,1,"0.80",prefix="informative"),
                                   report(ids[1],1,3,"0.55",prefix="informative")]
        algebra_inputs.append({"id":f"informative_{noise}", "payload":informative,
                               "appended_constant_kernel_categories":[0,1,2,3],
                               "appended_block_position_ids":[ids[i%2] for i in range(4)],
                               "operation":"algebra_only_no_change_to_episode_illumination"})
    return {"schema_version":"h5.model_a.math_manifest.v1", "prior_source_sha256":SOURCE_SHA256,
            "outcome_order":[{"qualification":r,"outcome":y} for r,y in OUTCOMES],
            "noise_distributions":copy.deepcopy(NOISES), "qualities":list(qualities),
            "illuminations":list(illuminations), "kernel_cases":kernels,
            "invalid_quality_cases":invalid, "actual_zero_inputs":actual_inputs,
            "algebra_inputs":algebra_inputs,
            "thresholds":{"kernel_float_absolute":"1e-14", "reference_normalization":"1e-70",
                          "posterior_float_absolute":"1e-8", "log_evidence_float_absolute":"1e-8",
                          "posterior_reference_absolute":"1e-30", "log_evidence_reference_absolute":"1e-30"},
            "counts":{"kernel_settings":1536,"kernel_probabilities":6144,
                      "invalid_quality":9,"actual_zero_inputs":8,"algebra_inputs":4}}


def _direct_routes(payload):
    return {"main":infer(copy.deepcopy(payload)),
            "refined":infer(copy.deepcopy(payload),refined=True),
            "analytic60":infer_analytic(copy.deepcopy(payload),precision=60),
            "analytic80":infer_analytic(copy.deepcopy(payload),precision=80)}


def _route_checks(routes, pids):
    return {name:_compare(routes[a],routes[b],limit,pids) for name,a,b,limit in (
        ("main_refined","main","refined","1e-9"),
        ("main_analytic80","main","analytic80","1e-8"),
        ("refined_analytic80","refined","analytic80","1e-8"),
        ("analytic60_80","analytic60","analytic80","1e-30"))}


def _identity(after, before, pids, shift, tolerance):
    row = {"passed":False,"threshold":tolerance,"expected_log_evidence_increment":str(shift)}
    try:
        values_a, log_a = _numerical_view(after,pids)
        values_b, log_b = _numerical_view(before,pids)
        with localcontext() as context:
            context.prec = 110
            maximum = max(abs(values_a[k]-values_b[k]) for k in values_a)
            log_error = abs(log_a-log_b-shift)
        row.update(max_posterior_error=str(maximum),log_evidence_error=str(log_error),
                   passed=maximum<=Decimal(tolerance) and log_error<=Decimal(tolerance))
    except (ValueError,KeyError,TypeError) as exc:
        row["error"] = str(exc)
    return row


def run_kernel_checks(output, numerical_checks=None):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    manifest = build_manifest()
    manifest_path = output/"manifest.json"
    if manifest_path.exists() and manifest_path.read_bytes()!=json_bytes(manifest):
        raise ValueError("existing mathematical manifest differs; refusing overwrite")
    _write(manifest_path,manifest)
    # Freeze EVERY payload before any kernel or inference call.
    for item in manifest["actual_zero_inputs"]+manifest["algebra_inputs"]:
        _write(output/"inputs"/(item["id"]+".json"),item["payload"])
    base = base_payload()
    ids = sorted(p["id"] for p in base["scope"]["patches"])
    invalid_payloads = []
    for item in manifest["invalid_quality_cases"]:
        payload = copy.deepcopy(base)
        payload["reports"] = [report(ids[0],0,1,"0.80",prefix="invalid")]
        if item.get("missing_quality"):
            del payload["reports"][0]["quality"]
        else:
            payload["reports"][0]["quality"] = item["quality"]
        invalid_payloads.append(payload)
        _write(output/"inputs"/(item["id"]+".json"),payload)

    context = mp.clone()
    context.dps = 100
    reference_models = {}
    for noise, illumination in product(NOISES,manifest["illuminations"]):
        parsed = _parse(base_payload(illumination,noise),context)
        reference_models[noise,illumination] = parsed[3],parsed[4]
    kernel_results = []
    for item in manifest["kernel_cases"]:
        bits = {key:item[key] for key in ("b","e","m","c")}
        actual = [joint_report_probability(base["model"],**bits,qualification=r,outcome=y,
                  quality=item["quality"],illumination=item["illumination"],noise=NOISES[item["noise"]])
                  for r,y in OUTCOMES]
        model, noise = reference_models[item["noise"],item["illumination"]]
        rho = min(context.one,(context.mpf(item["quality"])-context.mpf(".30"))/context.mpf(".50"))*context.mpf(item["illumination"])
        ref = _reference_kernel(context,model,**bits)
        expected = [rho*r+(1-rho)*v for r,v in zip(ref,noise)]
        differences = [abs(context.mpf(a)-b) for a,b in zip(actual,expected)]
        norm = abs(context.fsum(expected)-1)
        zero_identity = all(b==v for b,v in zip(expected,noise)) if item["illumination"]=="0" else True
        support = all((a>0)==(b>0) for a,b in zip(actual,expected))
        passed = (abs(sum(actual)-1)<=1e-14 and norm<=context.mpf("1e-70")
                  and max(differences)<=context.mpf("1e-14") and support and zero_identity)
        kernel_results.append({"id":item["id"],"main":actual,
                               "independent_reference":[context.nstr(v,90) for v in expected],
                               "max_absolute_difference":context.nstr(max(differences),90),
                               "reference_normalization_error":context.nstr(norm,90),
                               "support_preserved":support,"zero_information_identity":zero_identity,
                               "passed":bool(passed)})
    _write(output/"kernel_results.json",kernel_results)
    rejections=[]
    for item,payload in zip(manifest["invalid_quality_cases"],invalid_payloads):
        actual = infer(payload)
        independent = infer_analytic(payload,precision=80)
        rejections.append({"id":item["id"],"expected_status":item["status"],
                           "main":actual,"independent":independent,
                           "passed":actual["status"]==independent["status"]==item["status"]})
    _write(output/"quality_rejections.json",rejections)

    numerical_rows, direct, identities = [],{},[]
    pids=set(ids)
    for item in manifest["actual_zero_inputs"]+manifest["algebra_inputs"]:
        routes = _direct_routes(item["payload"])
        checks = _route_checks(routes,pids)
        direct[item["id"]] = {"routes":routes,"checks":checks,
                              "passed":all(check["passed"] for check in checks.values())}
        _write(output/"direct"/(item["id"]+".json"),direct[item["id"]])
        if numerical_checks is not None:
            numerical_rows.append(numerical_checks.check("math_"+item["id"],item["payload"],analytic=True))
    for noise, values in NOISES.items():
        with localcontext() as dc:
            dc.prec=110
            factor=Decimal(1)
            for value in values:
                factor*=Decimal(value)
            shift=factor.ln()
        before=direct[f"zero_{noise}_empty"]["routes"]
        after=direct[f"zero_{noise}_four_reports"]["routes"]
        for route in before:
            threshold="1e-30" if route.startswith("analytic") else "1e-8"
            identities.append({"id":f"actual_zero_{noise}_{route}",
                               **_identity(after[route],before[route],pids,shift,threshold)})
        baseline=direct[f"informative_{noise}"]["routes"]["analytic80"]
        algebra={"id":f"constant_block_after_informative_{noise}","passed":False,
                 "operation":"multiply_complete_joint_density_by_state_independent_constant",
                 "constant_factor":str(factor),"log_evidence_increment":str(shift),
                 "episode_illumination_changed":False,
                 "claim":"all latent kernels equal N at g=0; multiplying every joint mass by the same positive constant cancels in every normalized marginal"}
        try:
            values_, log_z = _numerical_view(baseline,pids)
            with localcontext() as dc:
                dc.prec=110
                errors=[abs((p*factor)/(p*factor+(1-p)*factor)-p) for p in values_.values()]
                z=log_z.exp()
                log_error=abs((z*factor).ln()-log_z-shift)
                algebra.update(max_posterior_error=str(max(errors)),log_evidence_error=str(log_error),
                               passed=max(errors)<=Decimal("1e-30") and log_error<=Decimal("1e-30"))
        except (ValueError,KeyError,ArithmeticError) as exc:
            algebra["error"]=str(exc)
        identities.append(algebra)
    _write(output/"zero_information_identities.json",identities)
    passed = (all(row["passed"] for row in kernel_results+rejections+identities)
              and all(row["passed"] for row in direct.values())
              and all(row["status"]=="PASS" for row in numerical_rows))
    result={"schema_version":"h5.model_a.math_delivery.v1","manifest_sha256":digest(manifest),
            "passed":bool(passed),"counts":{**manifest["counts"],"zero_information_identities":len(identities)},
            "positive_integral_checks_requested":numerical_checks is not None,
            "positive_integral_check_count":len(numerical_rows),
            "positive_integral_results":[{"name":row["name"],"status":row["status"],
                                         "input_sha256":row["input_sha256"]} for row in numerical_rows],
            "scope":"mathematical_only_no_world_action_or_acquisition"}
    _write(output/"summary.json",result)
    return result
