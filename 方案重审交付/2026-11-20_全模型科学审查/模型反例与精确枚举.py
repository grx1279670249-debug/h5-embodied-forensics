"""Read-only model audit. Exact finite-history enumeration, route counterexamples and archived data checks."""
import copy
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"code"))
from forensics.inference.h5_surface_evidence import VERSION, SurfaceChannel, SurfaceEvidence, SurfaceReport
from forensics.inference.h5_view_evidence import B_MASK, STATES, US_RECIPE
from forensics.policies.h5_view_allocation import as_recipe
from forensics.sim.h5_view_inspection import Inspection,ObservationService,make_surface_world
from forensics.sim.h5_view_opportunities import Access

BASE=ROOT/"M3_交付记录"
V1=BASE/"2026-11-18_视角相关取证与超声分配"
V2=BASE/"2026-11-20_P2_C1表面与露筋报告修复"
PRE=BASE/"2026-11-20_P2_C1先验与假象错设回放"
CAT=BASE/"2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json"
ROUTE=BASE/"2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json"
QUAL=BASE/"2026-11-15_质量与预算可辨识性诊断/结果验收_2026-11-17/recovered/workflow_v1"
COL="P2_C1"
TASK="severe:"+COL
PID="P2_C1:shell:r00:s1_0"
MODES=("coarse","surface","exposure","full")


def read(p):
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:return json.load(f)


def rows(p):
    with (gzip.open(p,"rt",encoding="utf-8-sig",newline="") if p.suffix==".gz" else p.open(encoding="utf-8-sig",newline="")) as f:
        yield from csv.DictReader(f)


def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def config(name):
    p1,p0={"independent":(.55,.55),"positive":(.70,.40)}[name]
    return dict(read(V1/"protocol.json"),surface_observation=dict(schema=VERSION,components=[COL],
                exposure_if_buckled=p1,exposure_if_not_buckled=p0,exposure_sensitivity=.9,exposure_specificity=.95))


def view_key(report,mode):
    c=report.coarsen()
    if mode=="coarse":return c
    if mode=="surface":return (c,report.surface_mask)
    if mode=="exposure":return (c,report.surface_mask,report.exposure)
    return (c,report.surface_mask,report.exposure,report.contour_mask)


def enumerate_views():
    geometry=read(V2/"results/geometry.json")
    recipes={name:as_recipe(v["recipe"]) for name,v in geometry["views"].items()}
    models={name:SurfaceChannel.from_protocol(config(name)) for name in ("independent","positive")}
    ch=models["positive"]
    a,ma=ch.law(recipes["near"])
    outputs=[]
    indistinguishable={}
    for v,r in recipes.items():
        b,mb=ch.law(r)
        histories=[]
        for j,k in itertools.product(range(len(a)),range(len(b))):
            w=ma[j]*mb[k]
            if np.any(w):
                histories.append((a[j],b[k],w))
        for g,i in itertools.product(models,repeat=2):
            truth,estimate=models[g].initial(.5),models[i].initial(.5)
            masses=[]
            for x,y,w in histories:
                t=truth*w
                z=estimate*w
                masses.append((x,y,float(t.sum()),float(t[B_MASK].sum()),float(z.sum()),float(z[B_MASK].sum())))
            assert abs(math.fsum(row[2] for row in masses)-1)<1e-12
            results={};posts={}
            for mode in MODES:
                totals=defaultdict(lambda:[0.,0.])
                keys=[]
                for x,y,_,__,p,pb in masses:
                    k=(view_key(x,mode),view_key(y,mode));keys.append(k)
                    totals[k][0]+=p;totals[k][1]+=pb
                post=[totals[k][1]/totals[k][0] for k in keys]
                risk=math.fsum((mass-bmass)*q*q+bmass*(1-q)**2 for (_,__,mass,bmass,___,____),q in zip(masses,post))
                results[mode]=risk;posts[mode]=post
            var=math.fsum(row[2]*(a-b)**2 for row,a,b in zip(masses,posts["full"],posts["coarse"]))
            floor=math.fsum(min(row[3],row[2]-row[3]) for row in masses)
            outputs.append(dict(view=v,generator=g,observer=i,risks=results,full_information_gain=results["coarse"]-results["full"],
                increment_surface=results["coarse"]-results["surface"],increment_exposure=results["surface"]-results["exposure"],
                increment_contour=results["exposure"]-results["full"],squared_posterior_change=var,
                bayes_identity_residual=(results["coarse"]-results["full"])-var if g==i else None,
                known_model_error_for_forced_binary_decisions=floor))
    for v,r in {**recipes,"us":US_RECIPE}.items():
        _,m=ch.law(r)
        max_diff=0.
        for lip,internal,contact in itertools.product(range(3),range(2),range(2)):
            true=np.where(np.all(STATES==[1,1,lip,0,internal,contact],axis=1))[0][0]
            fake=np.where(np.all(STATES==[0,1,lip,2,internal,contact],axis=1))[0][0]
            max_diff=max(max_diff,float(np.max(np.abs(m[:,true]-m[:,fake]))))
        indistinguishable[v]=max_diff
    return outputs,indistinguishable,recipes


def belief_checks(recipes):
    config_pos=config("positive")
    st=SurfaceEvidence({PID:.5,"P2_C1:untouched":.2},config_pos)
    ch=st.visual_channel
    equality=[]; example={}
    for v,r in recipes.items():
        labs,law=ch.law(r)
        for j,label in enumerate(labs):
            if label.shape!="suspected":continue
            clear=SurfaceReport(label.surface_mask,label.exposure,label.contour_mask,"clear")
            k=labs.index(clear)
            one=SurfaceEvidence({PID:.5},config_pos);two=SurfaceEvidence({PID:.5},config_pos)
            one.update(PID,"n",r,label);two.update(PID,"n",r,clear)
            equality.append([v,float(np.max(abs(law[k]-9*law[j]))),abs(one.probability(PID)-two.probability(PID))])
            if v=="near" and label.surface_mask==511:
                example={"suspected":one.probability(PID),"clear":two.probability(PID),"prior":.5,
                         "probability_ratio_suspected_to_clear_for_each_supported_state":1/9}
    rec=recipes["near"];other_before=st.probability("P2_C1:untouched");trace=[]
    for j,label in enumerate([SurfaceReport(511,"seen",7,"clear"),SurfaceReport(511,"not_seen"),
                              SurfaceReport(511,"not_seen"),SurfaceReport(511,"not_seen")]):
        st.update(PID,f"cap{j}",rec,label)
        trace.append(dict(B=st.probability(PID),E=float(st.weights(PID)[STATES[:,1]==1].sum()),
                         conflict=PID in st.surface_summary()["exposure_conflicts"],checked=PID in st.surface_summary()["local_exposure_checked"]))
    private={(r["sample"],r["stream"]):int(r["lip"]) for r in rows(V2/"results/private_samples.csv.gz")}
    seen=Counter();rejected=0;correct=0
    masks=recipes["near"][3]
    for r in rows(V2/"results/public_pairs.csv.gz"):
        if r["stream"]!="independent" or r["view"]!="near":continue
        report=json.loads(r["first"]);lip=private[r["sample"],r["stream"]]
        seen[str(report["surface_mask"])]+=1
        correct+=int(masks.index(report["surface_mask"])==lip)
        rejected+=int(report["exposure"]=="unknown")
    return dict(posterior_equivalence=example,compared_candidate_shapes=len(equality),
                max_likelihood_difference_after_scaling=max(x[1] for x in equality),max_posterior_difference=max(x[2] for x in equality),
                untouched_before=other_before,untouched_after=st.probability("P2_C1:untouched"),
                partial_sequence_conflict_trace=trace,three_qualified_conflict_if_unexposed=1-.95**3-.05**3,
                exact_mask_lookup=dict(first_reports=sum(seen.values()),correct=correct,by_mask=seen,readout_rejected=rejected))


def bridge_checks():
    old=read(V1/"prepared/private/W01.json.gz")
    tape=read(V1/"prepared/observations/W01.json.gz");priors=read(V1/"prepared/public_prior.json")
    c=config("positive");cat=read(CAT);route=read(ROUTE)["steps"]
    acc=Access(cat,route,c,read(V1/"prepared/view_catalogue.json.gz"))
    world=make_surface_world(old,[COL],(.7,.4))
    def runner(tb=tape):
        return Inspection(acc,ObservationService(world,tb,c),priors,c,"B",12663)
    kinds=Counter((a["task_kind"],aid in tape) for aid,a in cat["actions"].items())
    omissions=[]
    for kind in ("bearing","inventory"):
        r=runner()
        aid=next(k for k,a in cat["actions"].items() if a["task_kind"]==kind and k not in tape and r.admissible(k))
        before=(r.now,r.node,len(r.events))
        try:res=r.execute(aid,"audit_counterexample");error=None
        except Exception as exc:error=type(exc).__name__+": "+str(exc);res=None
        omissions.append(dict(task=kind,action=aid,admissible=True,error=error,return_value=res,before=before,after=(r.now,r.node,len(r.events))))
    value_probes=[]
    for kind in ("bearing","inventory"):
        def interesting(k,val):
            if cat["actions"][k]["task_kind"]!=kind or not val["success"]:return False
            ob=val["observation"]
            return bool(ob["measures"] if kind=="bearing" else ob["detections"])
        aid,entry=next((k,v) for k,v in tape.items() if interesting(k,v))
        alt=copy.deepcopy(entry);ob=alt["observation"]
        if kind=="bearing":
            original=dict(ob["measures"]);ob["measures"]={key:val+.02 for key,val in original.items()}
            modified=ob["measures"]
        else:
            original=len(ob["detections"]);ob["detections"]=[];modified=0
        alt["source_sha"]=digest(ob)
        left=runner();right=runner({**tape,aid:alt})
        assert left.execute(aid,"semantic_fixture") and right.execute(aid,"semantic_fixture")
        value_probes.append(dict(task=kind,action=aid,original=original,modified=modified,
                            identical_summary=left.summary()==right.summary(),
                            distinct_event_provenance=left.events[-1]["old_observation"]!=right.events[-1]["old_observation"]))
    r=runner()
    known=next(k for k,entry in tape.items() if cat["actions"][k]["task_kind"]=="bearing" and entry["success"] and "retry" not in entry)
    r.execute(known,"first")
    try: r.execute(known,"repeat");repeat_error=None
    except Exception as exc:repeat_error=type(exc).__name__+": "+str(exc)
    sig=[];denom=Counter();cross_track=[]
    indices=read(V1/"prepared/receipt.json")["receipts"]
    for group in indices:
        wid=group["world"]
        orig=read(V1/f"prepared/private/{wid}.json.gz")
        gens={key:make_surface_world(orig,[COL],rel) for key,rel in (("independent",(.55,.55)),("positive",(.70,.40)))}
        dig={key:digest(v["cells"]) for key,v in gens.items()}
        col={k:v for k,v in orig["cells"].items() if k.startswith(COL+":")}
        pos=sum(x[0] for x in col.values());denom.update(sites=len(col),positive_sites=pos,positive_worlds=int(pos>0),
                       all_bridge_sites=len(orig["cells"]),all_bridge_positive=sum(x[0] for x in orig["cells"].values()))
        sig.append(dict(world=wid,base_ok=orig["truth_digest"]==digest(orig["cells"]),
                        copied_digest=gens["positive"]["truth_digest"],recomputed_digest=dig["positive"],
                        unchanged_digest_across_conditions=gens["positive"]["truth_digest"]==gens["independent"]["truth_digest"],
                        different_cells_across_conditions=dig["positive"]!=dig["independent"],
                        changed_positions=sum(v[1]!=gens["positive"]["cells"][k][1] for k,v in col.items())))
        mixed=read(QUAL/f'main/episodes/{group["source"]}/initial_private.json.gz')["mixed_world"]["inventory"][COL]["instances"]
        cross_track.append(dict(world=wid,P2_C1_buckled=pos,inventory_instances=len(mixed),spalls=sum(x["category"]=="spall" for x in mixed),
            spalls_flagged_exposure=sum(x["attributes"].get("exposed_rebar",False) for x in mixed),
            simulated_positive_relation_exposed_sites=sum(gens["positive"]["cells"][k][1] for k in col)))
    opportunities={}
    pids=cat["tasks"][TASK]["patches"]
    for source in ("extras","extras_and_catalogue"):
        bars=defaultdict(lambda:[set(),set(),set()]);surfaces=defaultdict(lambda:[set(),set(),set()])
        def consider(k,p,recipe):
            _,_,bar,surf=recipe
            for lip in range(3):
                if bar[lip]==7 and surf[lip]:bars[p][lip].add(k)
                if surf[lip]==511:surfaces[p][lip].add(k)
        for aid,op in acc.options.items():
            if op["cid"]==COL and op["mode"]=="visual":consider(aid,op["pid"],as_recipe(op["recipe"]))
        if source=="extras_and_catalogue":
            for aid in cat["tasks"][TASK]["action_ids"]:
                for pid,recipe in acc.base_recipes(aid):consider(aid,pid,recipe)
        def stats(tab):
            return dict(sites=len(pids),any_lip=sum(any(tab[p]) for p in pids),
                        all_three_lip_types=sum(all(tab[p]) for p in pids),
                        sites_by_lip_type=[sum(bool(tab[p][j]) for p in pids) for j in range(3)])
        opportunities[source]={"all_three_contour_points":stats(bars),"all_nine_surface_points":stats(surfaces)}
    return dict(catalogued_actions=len(cat["actions"]),recorded_action_ids=len(tape),
                task_counts=dict(Counter(a["task_kind"] for a in cat["tasks"].values())),
                action_support_by_kind={k:{"bound":kinds[k,True],"unbound":kinds[k,False]} for k in ("bearing","inventory","severe")},
                unbound_actions=omissions,unbound_repeat={"action":known,"error":repeat_error},
                nonsevere_summary_mutation=value_probes,world_identity=sig,
                collected_base_world_counts=dict(denom),cross_track=cross_track,public_opportunities=opportunities)


def archive_crosschecks():
    per=read(BASE/"2026-11-14_合成损伤与位置先验归因/结果验收_2026-11-14/analysis_review/individual_instances.json")
    cnt=defaultdict(lambda:[0,0])
    for r in per:
        n=cnt[r["condition"]+" "+r["arm"]];n[0]+=int(r["stages"]["terminal_matched"]);n[1]+=1
    q=read(QUAL/"report/per_world_results.json")["records"]
    quality=defaultdict(Counter)
    for r in q:
        g=quality[r["policy"]+" "+str(r["budget_s"])]
        g.update({k:r["metrics"][k] for k in ("matched","truth","unmatched_candidates","required_attributes","compared_attributes")})
        g["world_runs"]+=1
    u=list(rows(BASE/"2026-11-19_超声候选与跨墩名额分配/results/group_results.csv"))
    us={r["arm"]:{k:int(r[k]) for k in ("worlds","us_requests","hidden_locations","hidden_nominal","hidden_selectable","hidden_selected","us_true_D_referrals","us_false_D_referrals","supported_correct")}
        for r in u if r["prior"]=="declared" and r["budget"]=="12663" and r["threshold"]=="0.5"}
    older=next(r for r in rows(PRE/"results/paired_differences.csv") if r["prior"]=="0.5" and r["assumed_mimic"]=="0.04" and r["view"]=="near")
    lo=float(older["difference_no_buckling"]);hi=float(older["difference_buckling"])
    return dict(inventory_matches={g:dict(matched=n[0],true=n[1]) for g,n in cnt.items()},
                quality_budget=quality,ultrasound_long_declared=us,
                previous_shared_vs_independent=dict(delta_if_truth0=lo,delta_if_truth1=hi,
                equal_weight=(hi+lo)/2,illustrative_five_percent_positive=(.05*hi+.95*lo),
                positive_weight_at_zero=-lo/(hi-lo),interpretation="Reweight the same recorded class losses at fixed predictions, not a new field prevalence or recalibrated prior."))


def main():
    if hasattr(os,"sched_setaffinity"):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    e,ident,recipes=enumerate_views()
    result=dict(audit_scope="analytic model diagnostics, immutable archive recount and bounded in-memory action fixtures",
                exact_report_comparisons=e,indistinguishable_latent_pair_max_abs_difference=ident,
                belief_and_masks=belief_checks(recipes),archives=archive_crosschecks(),bridge=bridge_checks(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/"科学反例与精确枚举.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print("completed",len(e),"analytic comparisons, bridge fixtures and archived counts")


if __name__=="__main__":
    main()
