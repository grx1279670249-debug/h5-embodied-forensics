"""Verify one or more complete worlds after their public action traces are frozen."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from io19 import (OUT, SPEC, OLD_CONF, CAT, ROUTE, PREP, PARENT, PKG, load, save, check, digest,
                  fhash, csvout, paths, eid, load_effective)
from audit_choices import (IndependentDistances, IndependentGains, PrefixAudit, validate_books, OLD_SCORE)
from funnel import joined_funnel, score_piers
from forensics.sim.h5_view_inspection import public_prior
from forensics.sim.h5_view_opportunities import Access


def main(worlds):
    import csv
    spec=load(SPEC);conf=load(OLD_CONF)
    g=Access(load(CAT),load(ROUTE)["steps"],conf,load(PREP/"view_catalogue.json.gz"))
    legend=load(OUT/"catalogue_legend.json")
    options={c:v["option_ids"] for c,v in legend["columns"].items()}
    ip=IndependentGains(conf)
    priors={key:public_prior(load(PREP/"public_prior.json"),g,key) for key in spec["priors"]}
    with (PARENT/"results/all_episode_scores.csv").open(encoding="utf-8-sig",newline="") as f:
        old_scores={(r["world"],r["prior"],int(r["budget"]),float(r["threshold"])):r
                    for r in csv.DictReader(f) if r["arm"]=="adaptive_both" and r["frames"]=="False"}
    for world in worlds:
        folder=OUT/"worlds"/world
        record=load(folder/"receipt.json");check(record["status"]=="PASS","world not complete")
        files=sorted((folder/"runs").glob("*.json.gz"));runs=[load_effective(f) for f in files]
        check(len(runs)==16 and {(x["prior"],x["budget"],x["arm"]) for x in runs}==
              set(product(spec["priors"],spec["budgets"],spec["arms"])),"registered world coverage")
        books=load(folder/"quote_books.json.gz")
        distance=IndependentDistances(g,runs,books,options)
        quote_error=validate_books(g,distance,books,options,conf)
        labels=load(PREP/"private"/(world+".json.gz"));tape=load(PREP/"observations"/(world+".json.gz"))
        check(labels["environment_seed"]==load(OLD_CONF)["world_seeds"][spec["worlds"].index(world)],"world/seed binding")
        truth=labels["cells"];B={p for p,v in truth.items() if v[0]};D={p for p,v in truth.items() if v[4]}
        episode_rows=[];hidden_rows=[];hidden_windows=[];window_rows=[];piers=[];checks=[]
        books_used=set()
        for run in runs:
            identity=run["episode_id"];arm=run["arm"];prior=priors[run["prior"]]
            check(run["world_binding"]==digest(truth) and run["public_prior_digest"]==digest(prior) and
                  run["factors"]==spec["arms"][arm] and run["world"]==world,"input or switch binding")
            _,trace=paths(world,identity);tr=load(trace);ws=tr["windows"]
            check(tr["episode"]==identity and run["window_count"]==len(ws),"window binding")
            books_used.update(w["quotes"] for w in ws)
            independent=PrefixAudit(run,ws,books,g,distance,ip,options,prior,conf).audit()
            checks.append(dict(episode=identity,**independent))
            rs=OLD_SCORE.exercise(run,g,labels,tape,prior,ip.solver,distance,conf)
            cells,details,summary=joined_funnel(run,ws,options,truth)
            hidden_rows.extend(cells);hidden_windows.extend(details);window_rows.extend(summary)
            pier=score_piers(run,truth);piers.extend(pier)
            internal=set(run["summary"]["public_internal_referrals"])
            hidden={p for p in B if not truth[p][1]}
            for r in rs:
                if arm=="original":
                    old=old_scores[world,run["prior"],run["budget"],r["threshold"]]
                    for k,v in r.items():
                        if k in ("episode","arm","max_abs_error"):continue
                        if isinstance(v,(float,int)) and not isinstance(v,bool):
                            check(abs(float(old[k])-v)<1e-7,"previous scored component "+k)
                        else:check(str(v)==old[k],"previous output "+k)
                alerts={p for p,t,_,_,_ in run["summary"]["prompts"] if t==r["threshold"]}
                refer=alerts|internal
                r.update(exec_source=run["execution_kind"],hidden_nominal=sum(s["nominal_contact"] for s in cells),
                         hidden_listed=sum(s["windows_listed"]>0 for s in cells),
                         hidden_listed_quota_open=sum(s["windows_listed_with_open_quota"]>0 for s in cells),
                         hidden_selectable=sum(s["windows_selectable"]>0 for s in cells),
                         hidden_selected=sum(s["requested"]>0 for s in cells),hidden_readable_us=sum(s["readable_scans"]>0 for s in cells),
                         hidden_true_internal_alarm=len(hidden&internal&D),hidden_incidental_internal_alarm=len((hidden&internal)-D),
                         hidden_prompted=len(alerts&hidden),appropriate_review_sites=len(refer&(B|D)),
                         misdirected_review_sites=len(refer-(B|D)),outstanding_review_sites=len((B|D)-refer),
                         unspent_us=conf["us_limit_per_bridge"]-r["us_requests"],
                         unspent_shared=run["quota_final"]["shared_remaining"],unspent_reserved=sum(run["quota_final"]["dedicated_remaining"]),
                         us_action_cost_s=sum(s["scan_action_seconds"] for s in pier),total_windows=len(ws),
                         windows_with_no_choice=independent["empty_windows"])
                episode_rows.append(r)
        check(books_used==set(books) and len(episode_rows)==48,"quote book and scores closure")
        dest=OUT/"evaluated"/world
        for name,rows in [("episodes",episode_rows),("hidden_positions",hidden_rows),("hidden_windows",hidden_windows),
                          ("window_summary",window_rows),("pier_allocations",piers)]:
            # Some development worlds do not contain any hidden target; keep an explicit empty file.
            if rows:csvout(dest/(name+".csv"),rows)
            else:
                dest.mkdir(exist_ok=True,parents=True);(dest/(name+".csv")).write_text("",encoding="utf-8")
        save(dest/"audit.json",dict(status="PASS",world=world,settings=16,rows=48,
            candidate_rows=sum(x["candidate_rows"] for x in checks),windows=sum(x["windows"] for x in checks),
            readings_checked=sum(x["technical_probability_values"] for x in episode_rows if x["threshold"]==.5),
            max_quote_error=quote_error,max_probability_error=max(x["max_abs_error"] for x in episode_rows),
            max_gain_error=max(x["max_gain_error"] for x in checks),max_rate_error=max(x["max_score_error"] for x in checks),
            reference_scores_verified=4,per_episode=checks,unique_precomputed_distances=len(distance.values)))
        print(world,"PASS",sum(x["windows"] for x in checks),"windows",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("worlds",nargs="+");main(parser.parse_args().worlds)
