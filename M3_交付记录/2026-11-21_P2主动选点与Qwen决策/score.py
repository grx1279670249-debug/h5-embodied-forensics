"""Join hidden labels after execution; resample complete worlds together for every contrast."""
from collections import defaultdict,Counter
import numpy as np
from study import *
from run_a import guarded


def measures(run,world,panel,priors,T):
    cp=run["checkpoints"][str(T)];events=run["events"][:cp["steps"]];cells=world["cells"]
    positives={p for p,v in cells.items() if v[0]};seen={e["patch"] for e in events};readable=set();cues=set()
    for e in events:
        if e["report"] and e["report"]["shape"]!="unassessed":
            readable.add(e["patch"])
            if e["report"]["shape"]=="cue":cues.add(e["patch"])
    eligible={a["patch"] for a in panel.values() if a["recipe"][2][cells[a["patch"]][2]]==7}
    timely_cues=[e for e in events if e["patch"] in positives and e["report"] and e["report"]["shape"]=="cue"]
    valid=positives&cues;false=cues-positives;times=run["timing"] if T==240 else (events[-1]["timing"] if events else {})
    result=dict(pos=len(positives),eligible_pos=len(eligible&positives),hit=len(valid),eligible_hit=len(valid&eligible),
                hit_positive_world=int(bool(valid)),healthy_cues=len(false),zero_false=int(not positives and bool(false)),
                zero_world=int(not positives),inspected=len(seen),shape_sites=len(readable),pending=288-len(readable),
                targeted_true=len(positives&seen),shape_true=len(positives&readable),actions=len(events),
                failed=sum(not e["success"] for e in events),first_cue_s=timely_cues[0]["effective_s"] if timely_cues else None,
                first_cue_phys_s=timely_cues[0]["physical_s"] if timely_cues else None,
                first_cue_restricted_s=(timely_cues[0]["effective_s"] if timely_cues else float(T)) if positives else None,
                physical_s=cp["sim_s"],evidence_ready_s=cp["wall_adjusted_s"],processing=times,
                final_decision_inclusive_s=run["effective_s"] if T==240 else cp["wall_adjusted_s"],
                host_episode_wall_s=run["host_episode_wall_s"] if T==240 else None,
                columns={},heavy_obstruction={})
    for name,low in (("lip",True),("no_lip",False)):
        pool={p for p in positives if bool(cells[p][2])==low}
        result["heavy_obstruction"][name]=dict(pos=len(pool),hit=len(pool&cues))
    for method in ("fixed","adaptive"):
        anyloss=[];patchloss=[]
        for c in COLS:
            ids=sorted(priors[c]["area"]);y=np.array([int(p in positives) for p in ids])
            z=cp["belief"][c][method];a=float((z["any"]-y.max())**2)
            b=float(np.average((np.array(z["patch"])-y)**2,weights=[priors[c]["area"][p] for p in ids]))
            anyloss.append(a);patchloss.append(b)
            result["columns"].setdefault(c,dict(branch=world["branch"][c],positive_sites=int(y.sum()),
                      hit=sum(k.startswith(c+":") for k in valid)))[method]=dict(any_brier=a,patch_brier=b,trust=z["trust"])
        result[method]=dict(any_brier=float(np.mean(anyloss)),patch_brier=float(np.mean(patchloss)))
    return result


def ratio(n,d):return n/d if d else None


def summarize(rs):
    n=len(rs);total=lambda k:sum(r[k] for r in rs)
    mean=lambda k:total(k)/n
    times=[r["first_cue_restricted_s"] for r in rs if r["pos"]]
    infer=[r["processing"].get("inference_s",0.) for r in rs]
    return dict(worlds=n,all_true=total("pos"),hit=total("hit"),recall=ratio(total("hit"),total("pos")),
        eligible_true=total("eligible_pos"),eligible_recall=ratio(total("eligible_hit"),total("eligible_pos")),
        healthy_cues_per_world=mean("healthy_cues"),zero_worlds=total("zero_world"),
        zero_false_worlds=total("zero_false"),coverage=mean("inspected"),mean_shape_sites=mean("shape_sites"),
        pending_per_world=mean("pending"),true_sites_reached=total("targeted_true"),true_sites_shape_read=total("shape_true"),
        damaged_worlds=len(times),worlds_with_true_cue=total("hit_positive_world"),
        restricted_first_true_s=float(np.mean(times)) if times else None,mean_physical_s=mean("physical_s"),
        mean_end_including_decision_s=mean("final_decision_inclusive_s"),mean_inference_s=float(np.mean(infer)),
        mean_prepare_s=np.mean([r["processing"].get("prepare_s",0.) for r in rs]),
        mean_update_s=np.mean([r["processing"].get("update_s",0.) for r in rs]),mean_actions=mean("actions"),
        feedback_brier={m:{k:float(np.mean([r[m][k] for r in rs])) for k in ("any_brier","patch_brier")} for m in ("fixed","adaptive")},
        obstruction={k:dict(true=sum(r["heavy_obstruction"][k]["pos"] for r in rs),hit=sum(r["heavy_obstruction"][k]["hit"] for r in rs)) for k in ("lip","no_lip")},
        generating_branch={k:dict(columns=len(gr),true=sum(v["positive_sites"] for v in gr),hit=sum(v["hit"] for v in gr))
                           for k in ("S","F") for gr in [[v for r in rs for v in r["columns"].values() if v["branch"]==k]]})


def paired(a,b,draw):
    """Positive gain is better for recall, time and Brier; false-cue and coverage differences retain natural signs."""
    def vec(rs,k):
        return np.array([0. if r[k] is None else r[k] for r in rs],float)
    positive=vec(a,"pos");haspos=(positive>0).astype(float)
    def calc(arr,den):
        v=arr[draw].sum(1);d=den[draw].sum(1);good=d>0
        return dict(estimate=ratio(float(arr.sum()),float(den.sum())),ci95=np.quantile(v[good]/d[good],[.025,.975]).tolist() if good.any() else None)
    ones=np.ones(len(a))
    return dict(recall_gain=calc(vec(a,"hit")-vec(b,"hit"),positive),
                first_time_s_saved=calc(vec(b,"first_cue_restricted_s")-vec(a,"first_cue_restricted_s"),haspos),
                false_cue_delta=calc(vec(a,"healthy_cues")-vec(b,"healthy_cues"),ones),
                coverage_delta=calc(vec(a,"inspected")-vec(b,"inspected"),ones),
                shadow_fixed_minus_adaptive_brier=calc(np.array([r["fixed"]["any_brier"]-r["adaptive"]["any_brier"] for r in a]),ones))


def main():
    priors=load(PREV/"inputs/public/column_priors.json");panel=load(OUT/"public/panel.json.gz")["actions"]
    report={};comparisons={}
    for split,expected in (("development",12),("new",24)):
        worlds=sorted((OUT/split).glob("*/complete.json"));check(len(worlds)==expected,"missing paired worlds")
        groups=defaultdict(list);detailed=[]
        for flag in worlds:
            manifest=load(flag)
            check(all(sha(flag.parent/k)==v for k,v in manifest["files"].items()),"episode digest mismatch")
            w=load(flag.parent/"private/world.json.gz")
            for v in PRO["map_variants"]:
                for a in PRO["arms"]:
                    run=load(flag.parent/v/(a+".json.gz"))
                    for T in PRO["checkpoints_s"]:
                        row=measures(run,w,panel,priors,T);groups[v,a,T].append(row)
                        detailed.append(dict(world=flag.parent.name,variant=v,arm=a,time=T,**row))
        write(OUT/f"evaluation/{split}_rows.json.gz",detailed)
        draw=np.random.default_rng(PRO["bootstrap_seed"]).integers(0,expected,(PRO["pair_bootstrap_draws"],expected))
        report[split]={};comparisons[split]={}
        for v in PRO["map_variants"]:
            report[split][v]={};comparisons[split][v]={}
            for T in PRO["checkpoints_s"]:
                report[split][v][str(T)]={a:summarize(groups[v,a,T]) for a in PRO["arms"]}
                comparisons[split][v][str(T)]={aa+"__vs__"+bb:paired(groups[v,aa,T],groups[v,bb,T],draw) for aa,bb in (
                    ("coverage","reference"),("active_fixed","coverage"),("active_adaptive","coverage"),
                    ("active_adaptive","active_fixed"),("active_adaptive","active_masked"))}
    write(OUT/"results.json",report);write(OUT/"paired_contrasts.json",comparisons)


if __name__=="__main__":guarded("score",main)
