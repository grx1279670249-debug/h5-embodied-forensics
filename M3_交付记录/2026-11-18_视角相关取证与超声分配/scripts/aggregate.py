"""Summaries of all paired worlds, including adverse results and workload displacement."""
import csv
import statistics
from collections import defaultdict,Counter
from io_study import CONF,OUT,PREP,load,save,check,csvout
from matrix import cases

SUM=("true_locations","positive_columns","hidden_locations","supported_correct","false_location","true_but_support_unresolved",
     "unresolved_true","correct_first_column","wrong_first_column","columns_without_prompt","us_requests","us_without_visual_cue",
     "us_unreadable","us_unique_sites","us_true_D_referrals","us_false_D_referrals","us_referred_hidden_B","us_examined_hidden_B",
     "true_D_unreferred","internal_anomalies","indeterminate_hidden_to_review","true_seen_geo","true_readable",
     "true_locations_with_cue","frames_with_readings","paid_frames")
MEAN=("elapsed_s","movement_s","surface_points","bearing_obligations","tasks_touched","mandatory_actual","mandatory_total",
      "anchor_receipts","visual_positions","visual_readable")

def read_table(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def main():
    c=load(CONF);worlds=load(PREP/"receipt.json")["worlds"];g=defaultdict(list);rows=[];all_probs=0;maxdiff=0.
    for w in worlds:
        check(load(OUT/"audits"/(w+".json"))["status"]=="PASS","missing evaluation audit")
        data=read_table(OUT/"evaluated"/(w+".csv"))
        for raw in data:
            typed=dict(raw)
            for k in SUM:typed[k]=int(raw[k])
            for k in MEAN:typed[k]=float(raw[k])
            typed.update(threshold=float(raw["threshold"]),budget=int(raw["budget"]),frames=raw["frames"]=="True")
            if typed["threshold"]==.5:
                all_probs+=int(raw["technical_probability_values"]);maxdiff=max(maxdiff,float(raw["max_abs_error"]))
            g[typed["prior"],typed["budget"],typed["arm"],typed["frames"],typed["threshold"]].append(typed);rows.append(typed)
    check(len(rows)==len(worlds)*len(cases(c))*3 and len(g)==36*3,"registered matrix")
    groups=[]
    for (prior,b,arm,frames,level),rs in sorted(g.items()):
        check({v["world"] for v in rs}==set(worlds) and len(rs)==12,"paired world membership")
        groups.append(dict(prior=prior,budget=b,arm=arm,frames=frames,threshold=level,independent_worlds=len(rs),
                           **{k:sum(x[k] for x in rs) for k in SUM},**{k:statistics.mean(x[k] for x in rs) for k in MEAN}))
    csvout(OUT/"all_episode_scores.csv",rows);csvout(OUT/"group_results.csv",groups)
    contrasts=[("B","survey"),("survey","retry"),("survey","cue_photo"),("survey","fixed_us"),("survey","cue_us"),
               ("cue_photo","adaptive_visual"),("adaptive_visual","adaptive_both"),("fixed_us","adaptive_both"),("cue_us","adaptive_both")]
    metrics=("supported_correct","false_location","us_true_D_referrals","us_false_D_referrals","us_referred_hidden_B",
             "mandatory_actual","bearing_obligations","surface_points","movement_s")
    diffs=[]
    def compare(left,right,label):
        by={x["world"]:x for x in left};desc=right[0]
        for k in metrics:
            d=[x[k]-by[x["world"]][k] for x in right]
            diffs.append(dict(prior=desc["prior"],budget=desc["budget"],threshold=desc["threshold"],contrast=label,metric=k,
                independent_worlds=len(d),sum_difference=sum(d),mean_difference=statistics.mean(d),
                lower=min(d),upper=max(d),positive_worlds=sum(x>1e-8 for x in d),ties=sum(abs(x)<=1e-8 for x in d),negative_worlds=sum(x<-1e-8 for x in d)))
    for prior in c["priors"]:
        for b in c["budgets_s"]:
            for level in c["review_display_thresholds"]:
                for a,z in contrasts:compare(g[prior,b,a,False,level],g[prior,b,z,False,level],z+" minus "+a)
                if b==c["keyframe_budget_s"]:
                    for a in c["keyframe_arms"]:compare(g[prior,b,a,False,level],g[prior,b,a,True,level],a+":with_frames minus no_frames")
    csvout(OUT/"paired_differences.csv",diffs)
    # Report cases from the nominal prior and short/long settings without selecting favorable worlds.
    examples={}
    def record(kind,row):
        if kind not in examples:examples[kind]=row
    for w in worlds:
        truth=load(PREP/"private"/(w+".json.gz"))["cells"]
        for rfile in sorted((OUT/"runs"/w).glob("*.json.gz")):
            r=load(rfile)
            if r["prior"]!="declared" or r["arm"]!="adaptive_both" or r["frames"]:continue
            for a in r["actions"]:
                if a["mode"]!="us":continue
                for item in a["readings"]:
                    pid,_,obs,p,_=item;b,e,_,_,d,contact=truth[pid]
                    x=dict(episode=r["episode_id"],world=w,target=pid,step=a["i"],time_s=a["time"],reading=obs,
                           true_buckling=bool(b),exposed=bool(e),true_internal_anomaly=bool(d),actual_contact_eligible=bool(contact),
                           had_prior_visual_cue=a["reason"]["had_cue"],charge=a["fees"],posterior_B=p)
                    if b and not e and obs=="us:abnormal":record("hidden_b_and_internal_alarm",x)
                    if not b and d and obs=="us:abnormal":record("internal_alarm_without_buckling",x)
                    if b and obs=="us:clear":record("buckling_with_negative_internal_scan",x)
                    if obs=="us:unknown":record("inadequate_contact",x)
                    if not x["had_prior_visual_cue"]:record("selected_without_visual_alarm",x)
    save(OUT/"summary.json",dict(status="PASS",worlds=len(worlds),runs=432,field_specimens=0,per_threshold_rows=len(rows),
        groups=len(groups),main=384,frames_ablation=48,posterior_values_independently_checked=all_probs,max_abs_difference=maxdiff,
        case_examples=examples,scope="paired synthetic development on one bridge geometry, no calibrated engineering confirmation"))
    print("PASS",len(rows),len(groups),maxdiff)
if __name__=="__main__":main()
