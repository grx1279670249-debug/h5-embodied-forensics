"""Independent fixed-domain quadrature and exhaustive threshold checks on original factual records."""
import csv
import math
from collections import Counter, defaultdict
import numpy as np
from scipy.special import roots_laguerre
from common import COMP, METHODS, OUTPUT, PACKAGE, WORKFLOW, history_rows, read, require, save, source_file

def table(name):
    with (OUTPUT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

class Reference:
    """Integrate the archived Gamma(1,1) branch directly by Gauss-Laguerre quadrature."""
    def __init__(self,payload,ids):
        prior=payload["prior"]; model=payload["model"]
        require(float(prior["gamma_shape"])==float(prior["gamma_rate"])==1. and
                float(model["column_mimic_probability"])==float(model["source_degraded_probability"])==0. and
                float(model["exposure_probability"])==float(payload["observation_model"]["illumination"])==1.,"quadrature domain")
        areas={x["id"]:float(x["area_m2"]) for x in payload["scope"]["patches"]}
        areas=np.array([areas[p] for p in ids]);areas=areas/areas.sum()
        struct=np.array([float(prior["structural_probabilities"][p]) for p in ids])
        weight=float(prior["mixture_weight"])
        nodes,weights=roots_laguerre(96)
        self.p=np.vstack((struct,-np.expm1(-nodes[:,None]*areas)))
        self.weights=np.r_[weight,(1-weight)*weights]
        self.noevent=weight*np.prod(1-struct)+(1-weight)*.5
        t=model["visual_table"]["normal"]
        self.log_ratios={"indeterminate":0.}
        for result,l1,l0 in zip(("buckling_cue","suspected","local_no_detection"),t["present"],t["absent"]):
            self.log_ratios[result]=math.log(float(l1)/float(l0))

    def posterior(self,log_ratio):
        ratios=np.exp(log_ratio)
        denominator=(1-self.p)+self.p*ratios
        mix=self.weights*np.exp(np.log(denominator).sum(axis=1))
        total=mix.sum()
        local=((mix[:,None]/total)*(self.p*ratios/denominator)).sum(axis=0)
        return np.r_[local,1.-self.noevent/total]

def main():
    source=read(PACKAGE/"inputs/sources.json.gz")
    cases=table("all_cases.csv");case_map=defaultdict(list)
    for case in cases:
        case_map[case["episode_id"],case["method"]].append(case)
    worlds={}; counts=Counter(); maxdiff=0.; measured=0
    expected_curve=defaultdict(Counter);expected_times=defaultdict(list); expected_misses={}
    world_rows={(r["episode_id"],r["method"]):r for r in table("world_results.csv")}
    method_matches=Counter(); alert_disagreements=[]
    for row in history_rows():
        eid=row["episode_id"];ep=WORKFLOW/row["public_history_directory"]; hashes=source["episodes"][eid]
        def src(name):
            return source_file(ep/name,hashes[name])
        run=read(OUTPUT/"episodes"/(eid+".json.gz"))
        facts=src("facts.json.gz")
        raw_truth=src("initial_private.json.gz");world=raw_truth["global_world_seed"]
        truth={k for k,v in raw_truth["worlds"][COMP]["cells"].items() if v["b"]}
        require(worlds.setdefault(world,truth)==truth,"truth across arms")
        views=src("numerical.json.gz")["views"]
        base=views[src("start.json.gz")["snapshot"]["components"][COMP]["numerical_ref"]]["projection"]["payload"]
        ids=run["patch_ids"];ind={p:i for i,p in enumerate(ids)};ref=Reference(base,ids)
        n=len(ids); totals=np.zeros(n);num=np.zeros(n); eligible=set();outcomes=defaultdict(list)
        q0=ref.posterior(totals);prefixes=[];trace=iter(run["points"])
        def compare(p,primary,rw):
            nonlocal maxdiff,measured
            for m,vals in [("prior",q0),("independent",primary),("shared",primary),("source_mean",rw)]:
                error=float(np.max(np.abs(np.array(p["values"][m])-vals)))
                maxdiff=max(maxdiff,error);measured+=len(vals)
                require(error<=1e-9,"independent marginal drift "+str((eid,p["step"],m,error)))
        compare(next(trace),q0,q0)
        times={x["id"]:(x["step_index"],x["cumulative_s"]) for x in facts["executions"]}
        actions={a["step"]:a for a in run["actions"]}
        require(len(actions)==sum(x["task_id"]=="severe:"+COMP for x in facts["executions"]),"all target actions")
        checked_reports=set()
        for obs in facts["observations"]:
            if obs["task_id"]!="severe:"+COMP or not obs["reports"]:
                continue
            step,t=times[obs["execution_id"]];p=next(trace)
            require((p["step"],p["time_s"],p["root"])==(step,t,obs["capture_root"]),"timed prefix")
            require(actions[step]["reports"]==obs["reports"],"factual report mismatch")
            for raw in obs["reports"]:
                patch=raw["patch_id"];i=ind[patch];r=raw["outcome"]
                require(raw["id"] not in checked_reports and float(raw["quality"])>=.8 and raw["source_group"]=="visual_0","outside audited measurement contract")
                require(raw["qualification"]==(r!="indeterminate"),"classification/qualification")
                checked_reports.add(raw["id"]);outcomes[patch].append(r)
                totals[i]+=ref.log_ratios[r];num[i]+=1
                if raw["qualification"] and raw["assessment"]=="assessed" and r=="buckling_cue":
                    eligible.add(patch)
            ib=ref.posterior(totals);rw=ref.posterior(totals/np.maximum(1,num));compare(p,ib,rw)
            best={}
            for method in METHODS[1:]:
                # Use saved full-precision predictions for first crossings, independently verified above.
                v=p["values"][method]
                if eligible:
                    choice=min(eligible,key=lambda name:(-v[ind[name]],name))
                    best[method]=(choice,v[ind[choice]])
            prefixes.append((step,t,best))
        require(next(trace,None) is None and len(checked_reports)==run["actual_reports"],"complete prefix/terminal replay")
        for method in METHODS:
            wr=world_rows[eid,method];terminal=run["points"][-1]["values"][method]
            require(abs(float(wr["column_brier"])-(terminal[-1]-bool(truth))**2)<1e-14,"terminal probability score")
            if method=="prior":
                require(wr["first_patch_at_50"]=="","prior promised an alert")
                continue
            group=sorted(case_map[eid,method],key=lambda x:int(x["level_pct"]))
            require([int(x["level_pct"]) for x in group]==list(range(101)),"missing threshold")
            for threshold,case in enumerate(group):
                outcome="证据不足";chosen=None
                for step,t,opts in prefixes:
                    if method not in opts or opts[method][1]<threshold/100:
                        continue
                    chosen=opts[method][0]
                    require(chosen==case["patch"] and t==float(case["time_s"]) and step==int(case["step"]),"earliest alert")
                    require(case["support_report"] in checked_reports and int(case["support_step"])<=step,"support source/time")
                    raw=next(r for r in actions[int(case["support_step"])]["reports"] if r["id"]==case["support_report"])
                    require(raw["patch_id"]==chosen and raw["outcome"]=="buckling_cue" and raw["qualification"],"supported location")
                    outcome="正确提示" if chosen in truth else ("真屈曲场景指错位置" if truth else "无屈曲场景误报")
                    break
                if chosen is None:
                    require(not case["step"] and not case["time_s"] and not case["patch"],"invented alert")
                require(outcome==case["result"] and float(case["terminal_s"])==run["end_time_s"],"truth classification or terminal cost")
                k=(row["policy"],row["budget_s"],method,threshold);expected_curve[k][outcome]+=1
                counts[outcome]+=1
                if outcome=="正确提示":
                    expected_times[k].append(t)
                for patch in truth:
                    rs=outcomes[patch]
                    if chosen==patch: reason="正确提示此处"
                    elif not rs: reason="该处没有取得局部报告"
                    elif all(r=="indeterminate" for r in rs): reason="该处报告均不可判读"
                    elif "buckling_cue" not in rs: reason="有合格报告但没有屈曲线索"
                    elif chosen: reason="真实位置已有或后来取得线索，首次提示在别处"
                    else: reason="该处有合格线索，记录结束仍未触发提示"
                    expected_misses[(eid,method,threshold,patch)]=reason
        for threshold,(ib,sh) in enumerate(zip(case_map[eid,"independent"],case_map[eid,"shared"])):
            same=(ib["patch"],ib["time_s"])==(sh["patch"],sh["time_s"])
            method_matches[same]+=1
            if not same:
                alert_disagreements.append(dict(episode_id=eid,level_pct=threshold,independent=ib["patch"],shared=sh["patch"]))
    for r in table("threshold_curve.csv"):
        k=(r["policy"],int(r["budget_s"]),r["method"],int(r["level_pct"]));c=expected_curve.pop(k)
        require([c[x] for x in ("正确提示","无屈曲场景误报","真屈曲场景指错位置","证据不足")]==[int(r[x]) for x in ("correct","false_on_negative","wrong_location_on_positive","no_alert")],"curve counts")
        require(sum(c.values())==int(r["worlds"])==12 and (int(r["positive"]),int(r["negative"]))==(4,8),"denominators")
        valid=sum(c.values())-c["证据不足"];incorrect=c["无屈曲场景误报"]+c["真屈曲场景指错位置"]
        require((not r["incorrect_given_alert"]) if valid==0 else abs(float(r["incorrect_given_alert"])-incorrect/valid)<1e-12,"conditional risk")
        ts=expected_times[k]
        require(not r["median_correct_first_s"] if not ts else abs(float(r["median_correct_first_s"])-float(np.median(ts)))<1e-8,"median time")
    require(not expected_curve,"incomplete curves")
    for r in table("true_position_outcomes.csv"):
        require(expected_misses.pop((r["episode_id"],r["method"],int(r["level_pct"]),r["true_patch"]))==r["reason"],"omission trace")
    require(not expected_misses and len(worlds)==12 and sum(bool(x) for x in worlds.values())==4,"coverage of ground truth")
    save(OUTPUT/"independent_audit.json",dict(status="PASS",threshold_count=101,episode_count=48,
        reference="96-node Gauss-Laguerre integration and direct finite structural mixture; no production inference functions",
        probability_values_checked=measured,maximum_absolute_difference=maxdiff,threshold_cases=len(cases),classification_counts=dict(counts),
        ib_shared_first_alert_agreements=method_matches[True],ib_shared_first_alert_disagreements=alert_disagreements,
        absence_and_misdirection_rows_verified=True,public_time_and_support_checked=True,worlds=12))
    print("independent audit",measured,"marginals",maxdiff,flush=True)

if __name__=="__main__":
    main()
