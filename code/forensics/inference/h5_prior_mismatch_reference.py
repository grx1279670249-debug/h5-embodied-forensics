"""Independent Decimal/Laplace reference for the bounded prior-mismatch pack.

Standard library only. This module imports no production parser, likelihood,
inference, simulator, or scoring code, and reads no files. It independently
enumerates the sixteen target B/E/M/C states. Unobserved locations are
analytically marginalized under the supplied complete 144-position prior.

``true_evaluation`` is evaluator-only: its caller supplies the frozen generating
payload, not a tested method's perturbed prior. Its conditional references must
never be inserted into a method input.
"""
from __future__ import annotations

from decimal import Decimal, DecimalException, InvalidOperation, localcontext
from fractions import Fraction
from itertools import product
import hashlib
import json


TARGET = "P2_C1:shell:r02:s0_0"
METHODS = ("prior", "independent", "source_mean", "shared", "structural_only")
VERSION = "h5.prior_mismatch.decimal_reference.v1"
ZERO, ONE = Decimal(0), Decimal(1)
OUTCOMES = ("indeterminate", "buckling_cue", "suspected", "local_no_detection")
NOISES = tuple(tuple(map(Decimal, row)) for row in (
    (".50", ".05", ".40", ".05"),
    (".25", ".075", ".60", ".075"),
    (".75", ".025", ".20", ".025"),
    (".25", ".25", ".25", ".25")))


class InputError(ValueError):
    pass


class ScopeError(ValueError):
    pass


class NumericalError(ArithmeticError):
    pass


def _keys(value, expected, label):
    if type(value) is not dict or set(value) != set(expected):
        raise InputError(label+": unexpected or missing fields")


def _decimal(raw, label, probability=False):
    if type(raw) is not str:
        raise InputError(label+": original decimal text required")
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise InputError(label+": invalid decimal") from exc
    if not value.is_finite() or (probability and not ZERO <= value <= ONE):
        raise InputError(label+": finite value in the declared range required")
    return value


def _row(raw, size, label):
    if type(raw) is not list or len(raw) != size:
        raise InputError(label+": wrong categorical row size")
    values = tuple(_decimal(x, label, True) for x in raw)
    if sum((Fraction(x) for x in values), Fraction(0)) != 1:
        raise InputError(label+": probabilities must sum exactly to one")
    return values


def _precision(value):
    if type(value) is not int or value < 30:
        raise InputError("precision must be an integer of at least 30 digits")
    return value


def _product(values):
    result = ONE
    for value in values:
        before = result
        result *= value
        if not result.is_finite() or (before > 0 and value > 0 and result == 0):
            raise NumericalError("positive product lost support")
    return result


def _sum(values):
    result = sum(values, ZERO)
    if not result.is_finite() or result < 0:
        raise NumericalError("invalid nonnegative sum")
    return result


def _union(probabilities):
    """Positive disjoint-first-event sum, without subtracting a near-one tail."""
    absent = ONE
    terms = []
    for probability in probabilities:
        terms.append(_product((absent, probability)))
        absent = _product((absent, ONE-probability))
    return _sum(terms), absent


def _probability(numerator, denominator):
    if not denominator.is_finite() or denominator <= 0 or numerator < 0 or numerator > denominator:
        raise NumericalError("invalid probability masses; no clipping is permitted")
    result = numerator/denominator
    if not ZERO <= result <= ONE or (numerator > 0 and result == 0):
        raise NumericalError("probability ratio lost support or left [0,1]")
    return result


def _close(left, right, precision, message):
    tolerance = Decimal(10)**(-precision+6)
    if abs(left-right) > tolerance:
        raise NumericalError(message)


def _parse(payload, target):
    _keys(payload, ("schema_version", "scope", "prior", "model", "reports", "observation_model"), "payload")
    if payload["schema_version"] != "h5.model_a.v1":
        raise InputError("Model A schema required")
    _keys(payload["scope"], ("component_id", "patches"), "scope")
    if payload["scope"]["component_id"] != "P2_C1":
        raise ScopeError("only P2_C1 is in this reference scope")
    rows = payload["scope"]["patches"]
    if type(rows) is not list or len(rows) != 144:
        raise ScopeError("the complete 144-position scope is required")
    areas = {}
    for row in rows:
        _keys(row, ("id", "area_m2"), "patch")
        pid = row["id"]
        if type(pid) is not str or not pid or pid in areas:
            raise InputError("invalid or duplicate patch identity")
        area = _decimal(row["area_m2"], "area")
        if area <= 0:
            raise InputError("positive area required")
        areas[pid] = area
    if type(target) is not str or target not in areas:
        raise InputError("target must identify one of the complete public patches")
    area_total = _sum(areas.values())
    share = areas[target]/area_total
    if not ZERO < share < ONE:
        raise NumericalError("target area fraction lost target/complement support")
    raw_prior = payload["prior"]
    _keys(raw_prior, ("structural_probabilities", "mixture_weight", "gamma_shape", "gamma_rate"), "prior")
    if type(raw_prior["structural_probabilities"]) is not dict or set(raw_prior["structural_probabilities"]) != set(areas):
        raise InputError("structural probabilities must cover the complete scope")
    structural = {pid:_decimal(raw_prior["structural_probabilities"][pid], "structural probability", True)
                  for pid in sorted(areas)}
    pi = _decimal(raw_prior["mixture_weight"], "mixture weight", True)
    if (_decimal(raw_prior["gamma_shape"], "Gamma shape") != ONE
            or _decimal(raw_prior["gamma_rate"], "Gamma rate") != ONE):
        raise ScopeError("only Gamma shape=rate=1 is supported")
    scalars = ("exposure_probability", "column_mimic_probability", "source_degraded_probability",
               "false_admission", "false_rejection", "joint_mimic_trigger", "eligible_mimic_trigger")
    raw_model = payload["model"]
    _keys(raw_model, (*scalars, "visual_table", "background"), "model")
    model = {key:_decimal(raw_model[key],key,True) for key in scalars}
    model["background"] = _row(raw_model["background"],3,"background")
    _keys(raw_model["visual_table"], ("normal","degraded"), "visual table")
    table = []
    for source in ("normal","degraded"):
        _keys(raw_model["visual_table"][source], ("absent","present"), "source table")
        table.append(tuple(_row(raw_model["visual_table"][source][state],3,"classification")
                           for state in ("absent","present")))
    model["visual_table"] = tuple(table)
    obs = payload["observation_model"]
    _keys(obs,("schema_version","illumination","noise_distribution"),"observation model")
    if obs["schema_version"] != "h5.observation_a.v1":
        raise InputError("observation Model A schema required")
    illumination = _decimal(obs["illumination"],"illumination",True)
    if illumination not in tuple(map(Decimal,("0",".2",".6","1"))):
        raise ScopeError("illumination outside approved Model A values")
    noise = _row(obs["noise_distribution"],4,"noise")
    if noise not in NOISES:
        raise ScopeError("noise outside approved Model A values")
    reports = payload["reports"]
    if type(reports) is not list:
        raise InputError("reports must be an ordered list")
    if len(reports) > 3:
        raise ScopeError("this single-target reference supports at most three reports")
    parsed_reports, identities = [], set()
    for report in reports:
        _keys(report,("id","patch_id","source_group","repeat_group","modality","quality","qualification","outcome"),"report")
        rid = report["id"]
        if type(rid) is not str or not rid or rid in identities:
            raise InputError("invalid or duplicate report identity")
        identities.add(rid)
        if report["patch_id"] != target:
            raise ScopeError("all reports must address the one declared target")
        if report["source_group"] != "visual_0" or report["modality"] != "visual":
            raise ScopeError("one visual_0 source is supported")
        if report["repeat_group"] != "visual_0:"+target:
            raise InputError("repeat group differs from target/source")
        quality = _decimal(report["quality"],"quality",True)
        if quality <= Decimal(".30"):
            raise ScopeError("quality <= .30 is not a report")
        if type(report["qualification"]) is not bool:
            raise InputError("reported qualification must be Boolean")
        outcome = report["outcome"]
        if ((not report["qualification"] and outcome != OUTCOMES[0])
                or (report["qualification"] and outcome not in OUTCOMES[1:])):
            raise InputError("inconsistent joint qualification/outcome")
        rho = min(ONE,(quality-Decimal(".30"))/Decimal(".50"))*illumination
        parsed_reports.append((rho,OUTCOMES.index(outcome)))
    mimic_total = model["column_mimic_probability"]
    mimic = mimic_total
    if mimic_total not in (ZERO,ONE):
        mimic = ONE-((ONE-mimic_total).ln()*share).exp()
        if not ZERO < mimic < ONE:
            raise NumericalError("positive target mimic prior/complement lost precision")
    return dict(target=target, area=share, structural=structural, pi=pi,
                model=model, mimic=mimic, noise=noise, reports=tuple(parsed_reports))


def _kernel(b,e,m,c,rho,category,model,noise):
    """Independent complete R/Y formula; qualification is outcome category 0."""
    if e:
        rejection = model["false_rejection"]
        if category == 0:
            value = rejection
        else:
            trigger = model["eligible_mimic_trigger"] if m else ZERO
            ordinary = model["visual_table"][c][b][category-1]
            value = (ONE-rejection)*((ONE-trigger)*ordinary+(trigger if category == 1 else ZERO))
    else:
        trigger = model["joint_mimic_trigger"] if m else ZERO
        admission = model["false_admission"]
        if category == 0:
            value = (ONE-trigger)*(ONE-admission)
        else:
            value = (trigger if category == 1 else ZERO)+(ONE-trigger)*admission*model["background"][category-1]
    answer = rho*value+(ONE-rho)*noise[category]
    if not answer.is_finite() or not ZERO <= answer <= ONE:
        raise NumericalError("invalid independent report kernel")
    return answer


def _paths(parsed):
    model, mimic, noise = parsed["model"],parsed["mimic"],parsed["noise"]
    pe,pc = model["exposure_probability"],model["source_degraded_probability"]
    rows = []
    for b,e,m,c in product((0,1),repeat=4):
        weight = _product(((pe if e else ONE-pe),(mimic if m else ONE-mimic),(pc if c else ONE-pc)))
        factors = tuple(_kernel(b,e,m,c,rho,category,model,noise) for rho,category in parsed["reports"])
        rows.append(dict(b=b,e=e,m=m,c=c,nuisance_weight=weight,
                         report_factors=factors,history_factor=_product(factors)))
    return rows


def _likelihoods(rows, method, length):
    if method == "prior":
        return (ONE,ONE)
    result = []
    for b in (0,1):
        selected = [row for row in rows if row["b"] == b]
        if method in ("shared","structural_only"):
            result.append(_sum(_product((row["nuisance_weight"],row["history_factor"])) for row in selected))
        else:
            marginals = [_sum(_product((row["nuisance_weight"],row["report_factors"][i])) for row in selected)
                         for i in range(length)]
            value = _product(marginals)
            if method == "source_mean" and length and value:
                value = (value.ln()/Decimal(length)).exp()
            result.append(value)
    return tuple(result)


def _prior_masses(parsed,pi):
    target, a = parsed["target"],parsed["area"]
    s = parsed["structural"][target]
    others_any,others_none = _union(value for pid,value in parsed["structural"].items() if pid != target)
    sb = (ONE-s,s)
    fb = (ONE/(ONE+a),a/(ONE+a))
    s_none = _product((ONE-s,others_none))
    s_other = _product((ONE-s,others_any))
    f_none = ONE/2
    f_other = (ONE-a)/(2*(ONE+a))
    b = tuple(pi*sb[i]+(ONE-pi)*fb[i] for i in (0,1))
    none = pi*s_none+(ONE-pi)*f_none
    other = pi*s_other+(ONE-pi)*f_other
    return dict(b=b,structural_b=tuple(pi*x for x in sb),none=none,other=other,
                pi=pi,s_b=sb,f_b=fb,s_none=s_none,s_other=s_other)


def _combine(prior,likelihoods,precision):
    l0,l1 = likelihoods
    b0,b1 = (_product((prior["b"][i],likelihoods[i])) for i in (0,1))
    none = _product((prior["none"],l0))
    other = _product((prior["other"],l0))
    any_mass = _sum((other,b1))
    normalizer = _sum((b0,b1))
    _close(prior["b"][0]+prior["b"][1],ONE,precision,"target prior mass is not normalized")
    _close(prior["none"]+prior["other"],prior["b"][0],precision,"B=0 prior decomposition fails")
    if prior["none"] > prior["b"][0] or none > b0:
        raise NumericalError("all-column-none mass exceeds target-B0 mass")
    _close(any_mass+none,normalizer,precision,"whole-column masses do not close")
    if normalizer == 0:
        return None
    smass = _sum(_product((prior["structural_b"][i],likelihoods[i])) for i in (0,1))
    fmass = _sum(_product(((ONE-prior["pi"])*prior["f_b"][i],likelihoods[i])) for i in (0,1))
    _close(smass+fmass,normalizer,precision,"branch masses do not close")
    return dict(normalizer=normalizer,target_event=_probability(b1,normalizer),
                target_no_event=_probability(b0,normalizer),
                any_event=_probability(any_mass,any_mass+none),
                no_event=_probability(none,any_mass+none),
                branch_structural=_probability(smass,smass+fmass),
                b0_mass=b0,b1_mass=b1,none_mass=none,other_mass=other)


def _text(value,precision):
    if value is None:
        return None
    with localcontext() as context:
        context.prec=precision
        return str(+value)


def _log_text(value,precision):
    return _text(value.ln(),precision) if value > 0 else None


def _failure(status,message,method,target,precision):
    return {"schema_version":VERSION,"status":status,"method":method,"target":target,
            "global":None,"patches":None,"evidence":None,"log_evidence":None,
            "normalizer":None,"log_normalizer":None,
            "diagnostics":dict(message=str(message),precision=precision,method="independent_decimal_single_target_laplace")}


def reference(payload,method="shared",target=TARGET,precision=60):
    """Return Decimal strings for target B, full-column any, and S probability.

    For shared/structural_only only, also return target E/M and shared-source C.
    The prior and source_mean normalizers are not history probabilities.
    """
    try:
        _precision(precision)
        if type(method) is not str or method not in METHODS:
            raise InputError("unknown comparison method")
        with localcontext() as context:
            context.prec=precision+20
            parsed = _parse(payload,target)
            pi = ONE if method == "structural_only" else parsed["pi"]
            prior = _prior_masses(parsed,pi)
            rows = _paths(parsed) if method != "prior" else []
            likelihoods = _likelihoods(rows,method,len(parsed["reports"]))
            combined = _combine(prior,likelihoods,precision)
            if combined is None:
                result = _failure("model_unsupported","no prior-supported state explains this history",method,target,precision)
                result["normalizer"]="0"
                return result
            latent = dict(e=None,m=None,c=None)
            if method in ("shared","structural_only"):
                masses = [_product((prior["b"][r["b"]],r["nuisance_weight"],r["history_factor"])) for r in rows]
                denominator = _sum(masses)
                _close(denominator,combined["normalizer"],precision,"sixteen-state evidence mismatch")
                latent = {key:_probability(_sum(value for row,value in zip(rows,masses) if row[key]),denominator)
                          for key in latent}
            generating = method in ("shared","structural_only","independent")
            result = {"schema_version":VERSION,"status":"ok","method":method,"target":target,
                "global":{"any_event":_text(combined["any_event"],precision),
                          "branch_structural":_text(combined["branch_structural"],precision),
                          "source_degraded":_text(latent["c"],precision)},
                "patches":{target:{"event":_text(combined["target_event"],precision),
                                   "eligible":_text(latent["e"],precision),"mimic":_text(latent["m"],precision)}},
                "normalizer":_text(combined["normalizer"],precision),
                "log_normalizer":_log_text(combined["normalizer"],precision),
                "evidence":_text(combined["normalizer"],precision) if generating else None,
                "log_evidence":_log_text(combined["normalizer"],precision) if generating else None,
                "diagnostics":{"precision":precision,"working_precision":precision+20,
                    "method":"independent_decimal_single_target_laplace","enumerated_states":16,
                    "scope_positions":144,"report_count":len(parsed["reports"]),
                    "target_area_share":_text(parsed["area"],precision),
                    "target_prior_probability":_text(prior["b"][1],precision),
                    "none_prior_probability":_text(prior["none"],precision),
                    "supplied_mixture_weight":str(parsed["pi"]),"effective_mixture_weight":str(pi),
                    "local_history_factors":[_text(x,precision) for x in likelihoods],
                    "target_no_event":_text(combined["target_no_event"],precision),
                    "no_event":_text(combined["no_event"],precision),
                    "log_target_event":_log_text(combined["target_event"],precision),
                    "log_target_no_event":_log_text(combined["target_no_event"],precision),
                    "log_any_event":_log_text(combined["any_event"],precision),
                    "log_no_event":_log_text(combined["no_event"],precision),
                    "normalizer_is_history_probability":generating,
                    "source_mean_current_group_size":len(parsed["reports"]) if method=="source_mean" else None,
                    "production_implementation_imported":False,"quadrature_performed":False}}
            return result
    except ScopeError as exc:
        return _failure("out_of_scope",exc,method,target,precision)
    except InputError as exc:
        return _failure("input_error",exc,method,target,precision)
    except (DecimalException,ArithmeticError,ValueError) as exc:
        return _failure("numerical_failure",exc,method,target,precision)


evaluate = reference


def true_evaluation(center_payload,target=TARGET,precision=60):
    """Evaluator-only generating-history probabilities and conditional truths.

    Branch entries are explicit S/F generating submodels. Target-B entries
    use P(h|B=b), not unconditional P(h). An impossible condition/history is
    marked and has no invented posterior. No method prediction enters here.
    """
    try:
        _precision(precision)
        with localcontext() as context:
            context.prec=precision+20
            parsed=_parse(center_payload,target)
            rows=_paths(parsed)
            likelihoods=_likelihoods(rows,"shared",len(parsed["reports"]))
            prior=_prior_masses(parsed,parsed["pi"])
            combined=_combine(prior,likelihoods,precision)

            def entry(result,prior_condition):
                return dict(status="ok" if result is not None else "history_unsupported",
                    prior_condition_probability=_text(prior_condition,precision),
                    history_probability=_text(result["normalizer"],precision) if result else "0",
                    target_event=_text(result["target_event"],precision) if result else None,
                    any_event=_text(result["any_event"],precision) if result else None,
                    branch_structural=_text(result["branch_structural"],precision) if result else None)

            branches={name:entry(_combine(_prior_masses(parsed,weight),likelihoods,precision),condition)
                      for name,weight,condition in (("S",ONE,parsed["pi"]),("F",ZERO,ONE-parsed["pi"]))}
            by_target={}
            for b in (0,1):
                condition=prior["b"][b]
                h=likelihoods[b]
                status="condition_zero_prior_probability" if condition==0 else "history_unsupported" if h==0 else "ok"
                if status=="ok":
                    # B1 implies whole-column any. B0 does not imply healthy:
                    # its numerator retains events at every unobserved patch.
                    if b==0:
                        mass=_product((condition,h))
                        none=_product((prior["none"],h))
                        if none>mass:
                            raise NumericalError("conditional all-none mass exceeds B0 mass")
                        other=_product((prior["other"],h))
                        _close(other+none,mass,precision,"conditional B0 whole-column decomposition fails")
                        any_event=_probability(other,other+none)
                    else:
                        any_event=ONE
                    branch_probability=_probability(prior["structural_b"][b],condition)
                else:
                    any_event=branch_probability=None
                by_target["B"+str(b)]=dict(status=status,
                    prior_condition_probability=_text(condition,precision),
                    history_probability=_text(h,precision) if condition>0 else None,
                    target_event=str(b) if status=="ok" else None,
                    any_event=_text(any_event,precision),
                    branch_structural=_text(branch_probability,precision))
            raw=(json.dumps(center_payload,sort_keys=True,ensure_ascii=False,separators=(",",":"))+"\n").encode()
            return dict(schema_version=VERSION+".evaluation",status="ok",target=target,
                unconditional=entry(combined,ONE),by_branch=branches,by_target=by_target,
                diagnostics=dict(precision=precision,working_precision=precision+20,
                    input_sha256=hashlib.sha256(raw).hexdigest(),role="private_evaluation_only",
                    generating_prior_supplied_by_caller=True,method_prediction_consumed=False,
                    branch_condition_semantics="explicit S/F generating submodel",
                    target_condition_semantics="P(history|target B), not unconditional history weights",
                    production_implementation_imported=False,quadrature_performed=False))
    except ScopeError as exc:
        return dict(status="out_of_scope",diagnostics=dict(message=str(exc),precision=precision))
    except InputError as exc:
        return dict(status="input_error",diagnostics=dict(message=str(exc),precision=precision))
    except (DecimalException,ArithmeticError,ValueError) as exc:
        return dict(status="numerical_failure",diagnostics=dict(message=str(exc),precision=precision))
