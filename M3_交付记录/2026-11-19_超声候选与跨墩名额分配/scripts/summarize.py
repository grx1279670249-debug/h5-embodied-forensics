"""Paired site, pier, workload and threshold results for the four registered interventions."""
import csv
from collections import Counter, defaultdict
from itertools import product
from statistics import mean
from io19 import SPEC, OUT, PKG, check, csvout, load, save

SUM = ("true_locations","hidden_locations","hidden_nominal","hidden_listed","hidden_listed_quota_open","hidden_selectable",
       "hidden_selected","hidden_readable_us","hidden_true_internal_alarm","hidden_incidental_internal_alarm","hidden_prompted",
       "supported_correct","false_location","true_but_support_unresolved","unresolved_true","correct_first_column",
       "wrong_first_column","columns_without_prompt","us_requests","us_without_visual_cue","us_unreadable",
       "us_unique_sites","us_true_D_referrals","us_false_D_referrals","us_referred_hidden_B","us_examined_hidden_B",
       "internal_anomalies","true_D_unreferred","appropriate_review_sites","misdirected_review_sites","outstanding_review_sites",
       "unspent_us","unspent_shared","unspent_reserved","total_windows","windows_with_no_choice")
AVERAGE = ("elapsed_s","movement_s","us_action_cost_s","mandatory_actual","mandatory_total","bearing_obligations",
           "surface_points","tasks_touched","visual_positions","visual_readable")
CONTRAST_FIELDS = ("hidden_listed","hidden_listed_quota_open","hidden_selectable","hidden_selected","hidden_readable_us",
                   "hidden_true_internal_alarm","us_requests","us_true_D_referrals","us_false_D_referrals","appropriate_review_sites",
                   "misdirected_review_sites","supported_correct","false_location","unspent_us","movement_s","us_action_cost_s",
                   "mandatory_actual","surface_points","bearing_obligations")


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def main():
    conf=load(SPEC);tables=defaultdict(list);audits=[];rc=Counter()
    for w in conf["worlds"]:
        folder=OUT/"evaluated"/w;receipt=load(folder/"audit.json")
        check(receipt["status"]=="PASS" and receipt["settings"]==16,w)
        audits.append(receipt)
        completion=load(OUT/"worlds"/w/"receipt.json")
        rc.update({k:completion[k] for k in ("registered","new","reused","reference_reruns","windows","candidate_rows")})
        for key in ("episodes","hidden_positions","hidden_windows","window_summary","pier_allocations"):
            tables[key].extend(read_csv(folder/(key+".csv")))
    for key,rows in tables.items():csvout(OUT/(key+".csv"),rows)
    grouped=defaultdict(dict)
    for row in tables["episodes"]:
        key=row["prior"],int(row["budget"]),row["arm"],float(row["threshold"])
        check(row["world"] not in grouped[key],"duplicate episode score")
        grouped[key][row["world"]]=row
    groups=[]
    for (prior,budget,arm,level),by_world in sorted(grouped.items()):
        check(set(by_world)==set(conf["worlds"]),"incomplete paired group")
        group=list(by_world.values())
        groups.append(dict(prior=prior,budget=budget,arm=arm,threshold=level,worlds=len(group),
                           **{k:sum(int(x[k]) for x in group) for k in SUM},
                           **{k:mean(float(x[k]) for x in group) for k in AVERAGE}))
    check(len(groups)==48 and len(tables["episodes"])==576 and rc["registered"]==192,"factorial matrix")
    csvout(OUT/"group_results.csv",groups)

    # Each world has all four treatments. The interaction is (both-reserved) - (expanded-original).
    contrasts={"expand_if_shared":{"expanded":1,"original":-1},"reserve_if_shortlist":{"reserved":1,"original":-1},
               "expand_if_reserved":{"combined":1,"reserved":-1},"reserve_if_expanded":{"combined":1,"expanded":-1},
               "both_minus_original":{"combined":1,"original":-1},
               "interaction":{"combined":1,"reserved":-1,"expanded":-1,"original":1}}
    diffs=[];world_diffs=[]
    for prior,budget,level in product(conf["priors"],conf["budgets"],conf["thresholds"]):
        for name,coefs in contrasts.items():
            stat=defaultdict(list)
            for w in conf["worlds"]:
                row=dict(prior=prior,budget=budget,threshold=level,contrast=name,world=w)
                for metric in CONTRAST_FIELDS:
                    d=sum(c*float(grouped[prior,budget,k,level][w][metric]) for k,c in coefs.items())
                    row[metric]=d;stat[metric].append(d)
                world_diffs.append(row)
            for metric,values in stat.items():
                diffs.append(dict(prior=prior,budget=budget,threshold=level,contrast=name,metric=metric,
                       independent_worlds=len(values),sum_delta=sum(values),mean_delta=mean(values),min_delta=min(values),
                       max_delta=max(values),positive=sum(x>1e-7 for x in values),ties=sum(abs(x)<=1e-7 for x in values),
                       negative=sum(x<-1e-7 for x in values)))
    csvout(OUT/"paired_differences.csv",diffs)
    csvout(OUT/"world_differences.csv",world_diffs)

    per_pier=defaultdict(list)
    for x in tables["pier_allocations"]:per_pier[x["prior"],int(x["budget"]),x["arm"],x["pier"]].append(x)
    out=[]
    for (p,b,a,pier),rows in sorted(per_pier.items()):
        check(len(rows)==12,"pier allocation denominator")
        out.append(dict(prior=p,budget=b,arm=a,pier=pier,worlds=len(rows),
                    **{k:sum(int(x[k]) for x in rows) for k in ("us_requests","shared_spent","failed_capture","poor_contact",
                        "nominal_sites_selected","true_internal_referrals","false_internal_referrals")},
                    dedicated_used=sum(int(x["dedicated_used"]) for x in rows) if rows[0]["dedicated_used"] else None,
                    unused_dedicated=sum(int(x["unused_dedicated"]) for x in rows) if rows[0]["unused_dedicated"] else None,
                    mean_seconds=mean(float(x["scan_action_seconds"]) for x in rows)))
    csvout(OUT/"pier_groups.csv",out)
    stages=Counter((x["prior"],int(x["budget"]),x["arm"],x["stage"]) for x in tables["hidden_positions"])
    csvout(OUT/"hidden_stages.csv",[dict(prior=p,budget=b,arm=a,stage=s,count=count)
           for (p,b,a,s),count in sorted(stages.items())])
    n_windows=sum(a["windows"] for a in audits);n_rows=sum(a["candidate_rows"] for a in audits)
    check(len(tables["window_summary"])==rc["windows"]==n_windows and n_rows==rc["candidate_rows"],"complete decision log")
    check(len(tables["hidden_positions"])==16*32 and sum(x["nominal_contact"]=="True" for x in tables["hidden_positions"])==16*8,
          "all hidden positions accounted for")
    save(OUT/"summary.json",dict(status="PASS",worlds=12,execution=dict(rc),factorial_settings=192,
         scored_thresholds=len(tables["episodes"]),paired_summary_rows=len(groups),all_hidden_position_rows=len(tables["hidden_positions"]),
         physically_contactable_hidden_rows=16*8,decision_windows=n_windows,empty_decision_windows=sum(x["empty_windows"] for a in audits for x in a["per_episode"]),
         audited_candidate_rows=n_rows,checked_probability_values=sum(a["readings_checked"] for a in audits),
         maximum_gain_difference=max(a["max_gain_error"] for a in audits),
         maximum_rate_difference=max(a["max_rate_error"] for a in audits),
         maximum_probability_difference=max(a["max_probability_error"] for a in audits),
         maximum_path_cost_difference=max(a["max_quote_error"] for a in audits),
         rollup="all four arms paired by world and prior/budget; same physical labels and observation channels"))
    print("PASS",dict(rc),flush=True)

if __name__=="__main__":
    main()
