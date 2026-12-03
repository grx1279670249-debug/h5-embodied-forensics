"""Independent raw-event counts, heap shortest paths and exact replay of real GPU outputs."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import heapq
import json
import math
from pathlib import Path
import statistics
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"2026-11-21_P2主动选点与Qwen决策"
RES=HERE/"results"


def read(p):
    with (gzip.open if p.suffix==".gz" else open)(p,"rt") as f:
        return json.load(f)


def verify_a():
    spec=read(HERE/"protocol.json")
    original=read(OLD/"artifacts/public/panel.json.gz")["actions"]
    public=read(RES/"public/panel.json.gz")
    enlarged=public["actions"]
    cat=read(next(HERE.parent.glob("2026-11-07_*/public_preflight_v2/catalog.json")))
    graph=cat["nominal_graph"]
    edges=defaultdict(list)
    for e in graph["edges"]:
        edges[e["start"]].append((e["end"],e["length_m"]))
    speed=cat["execution_parameters"]["time_multiplier"]/cat["execution_parameters"]["speed_m_s"]
    @lru_cache(maxsize=512)
    def dist(source):
        best={source:0.};heap=[(0.,source)]
        while heap:
            cost,node=heapq.heappop(heap)
            if cost>best[node]:
                continue
            for dst,w in edges[node]:
                arrival=cost+w
                if arrival<best.get(dst,math.inf):
                    best[dst]=arrival;heapq.heappush(heap,(arrival,dst))
        return best
    for aid,row in original.items():
        assert all(enlarged[aid][k]==v for k,v in row.items() if k!="route_rank")
    seeds=set(read(OLD/"protocol.json")["new_world_seeds"])
    for w in next(HERE.parent.glob("2026-11-18_视角相关*/prepared/private")).glob("W*.json.gz"):
        seeds.add(read(w)["environment_seed"])
    ids=set()
    split_results={}
    for split in ("development","holdout"):
        summary=read(RES/split/"summary.json"); counters=Counter(); groups=defaultdict(list); max_err=0.
        dirs=sorted((RES/split).glob("world_*"))
        assert len(dirs)==spec[split]["count"]
        for idx,folder in enumerate(dirs):
            meta=read(folder/"record.json.gz");world=read(folder/"private.json.gz");cells=world["cells"]
            assert world["seed"]==spec[split]["start"]+idx and world["seed"] not in seeds and world["identity"] not in ids
            seeds.add(world["seed"]);ids.add(world["identity"])
            true={p for p,c in cells.items() if c[0]}
            for design,panel in (("original",original),("expanded",enlarged)):
                feasible=defaultdict(list)
                for a,r in panel.items():
                    p=r["patch"]
                    t=dist(graph["start"])[r["node"]]*speed+r["fixed_s"]
                    if p in true and r["recipe"][2][cells[p][2]]==7 and t<=240:
                        feasible[p].append(t)
                op=meta["opportunity"][design]
                assert (op["targetable"],op["geometric"],op["exposed_geometric"]) == (
                        len(true & {r["patch"] for r in panel.values()}), len(feasible),sum(bool(cells[p][1]) for p in feasible))
                if true:
                    shortest=min((t for ts in feasible.values() for t in ts),default=240.)
                    assert abs(shortest-op["ideal_first"])<1e-8
            data={(r["group"],r["time"]):r for r in meta["rows"]}
            for group in sorted({k[0] for k in data}):
                panel=original if group=="original_coverage" else enlarged
                trace=read(folder/(group.replace("/","_")+".json.gz"))
                counters["trajectories"]+=1
                counters["raw_actions"]+=len(trace["events"])
                physical=0.;src=graph["start"]
                for i,event in enumerate(trace["events"]):
                    assert event["capture"]==f"capture-{i+1}" and event["src"]==src
                    row=panel[event["action"]];end=row["node"];assert event["dst"]==end and row["patch"]==event["patch"]
                    fees=event["fees"];move=dist(src)[end]*speed
                    max_err=max(max_err,abs(move-fees["movement"]));physical+=sum(fees.values());src=end
                    extras=sum(event["timing"].get(k,0) for k in ("prepare_s","inference_s","validation_s","update_s"))
                    assert abs(physical-event["physical_s"])<1e-7 and abs(physical+extras-event["effective_s"])<1e-7
                    if event["report"] and event["report"]["shape"]!="unassessed":
                        assert event["report"]["exposure"]=="seen" and event["report"]["contour_mask"]==7
                assert max_err<1e-7
                for t in spec["budgets_s"]:
                    events=[e for e in trace["events"] if e["effective_s"]<=t]
                    cp=trace["checkpoints"][str(t)]
                    assert len(events)==cp["steps"]
                    checked={e["patch"] for e in events}
                    readable={e["patch"] for e in events if e["report"] and e["report"]["shape"]!="unassessed"}
                    cues=[e for e in events if e["report"] and e["report"]["shape"]=="cue"]
                    cue_sites={e["patch"] for e in cues}
                    hit=true&cue_sites
                    first=next((e["effective_s"] for e in cues if e["patch"] in true),t)
                    rec=data[group,t]
                    assert (len(true),len(hit),len(cue_sites-true),len(checked),len(checked&true),len(readable&true)) == (
                            rec["pos"],rec["hit"],rec["healthy_cues"],rec["inspected"],rec["targeted_true"],rec["shape_true"])
                    assert rec["first_cue_restricted_s"]==(first if true else None)
                    scores={}
                    for method in ("fixed","adaptive"):
                        scores[method]=statistics.mean((cp["belief"][c][method]["any"]-int(any(p.startswith(c+":") for p in true)))**2
                                                       for c in spec_columns)
                        assert abs(scores[method]-rec[method]["any_brier"])<1e-12
                    if t!=240:continue
                    opportunity={e["patch"] for e in events if e["patch"] in true and
                                 panel[e["action"]]["recipe"][2][cells[e["patch"]][2]]==7}
                    groups[group].append(dict(pos=len(true),hit=len(hit),site_set=sorted(hit),false=len(cue_sites-true),
                         clock=first if true else None,geometry_used=len(opportunity),
                         genuinely_exposed_geometry_used=sum(cells[p][1] for p in opportunity),
                         true_checked=len(true&checked),true_readable=len(readable&true),exposed_hits=sum(cells[p][1] for p in hit),
                         fixed_minus_dynamic=scores["fixed"]-scores["adaptive"],world=world["seed"]))
        totals={g:{name:sum(r[name] for r in rs) for name in ("pos","hit","false","true_checked","geometry_used",
                  "genuinely_exposed_geometry_used","true_readable","exposed_hits")} for g,rs in groups.items()}
        for group,values in totals.items():
            reported=summary["groups"][group+"/240"]
            assert values["hit"]==reported["hit"] and values["pos"]==reported["all_true"]
            assert abs(values["false"]/len(dirs)-reported["healthy_cues_per_world"])<1e-10
        contrasts={}
        for variant in (("declared",) if split=="development" else tuple(spec["maps"])):
            cov=groups[variant+"/coverage"]
            n=len(cov)
            draw=np.random.default_rng(spec["bootstrap_seed"]).integers(0,n,size=(spec["bootstrap_draws"],n))
            def metric(arr,den):
                a,b=np.asarray(arr),np.asarray(den)
                d=b[draw].sum(1);valid=d>0
                return [float(a.sum()/b.sum()),*np.quantile(a[draw].sum(1)[valid]/d[valid],[.025,.975]).tolist()]
            contrasts[variant+"/same_coverage_history_brier"]=metric([r["fixed_minus_dynamic"] for r in cov],np.ones(n))
            for key in (("diagnostic",) if split=="development" else ("diagnostic",variant+"/active_adaptive")):
                rr=groups[key]
                recall=metric([a["hit"]-b["hit"] for a,b in zip(rr,cov)],[a["pos"] for a in rr])
                relative=metric([(b["clock"] or 0)-(a["clock"] or 0) for a,b in zip(rr,cov)],[b["clock"] or 0 for b in cov])
                contrasts[key+"--"+variant+"/coverage"]=dict(recall=recall,relative_first_time_saved=relative,
                    discordant_worlds=sum(a["site_set"]!=b["site_set"] for a,b in zip(rr,cov)))
                direct=summary["contrasts"].get(key+"--"+variant+"/coverage/240")
                if direct:
                    assert np.max(np.abs(np.array(recall)-np.array([direct["recall_gain"]["estimate"],*direct["recall_gain"]["ci95"]])))<1e-12
        split_results[split]=dict(raw_counts=dict(counters),max_motion_clock_error_s=max_err,totals=totals,contrasts=contrasts)
    return split_results


class ReceiptReplay:
    def __init__(self,folder):
        self.by_name={r["purpose"]:r for r in (read(p) for p in sorted(folder.glob("request-*.json")))}
        self.used=set()
    def ask(self,name,system,user,schema,max_tokens):
        r=self.by_name[name]
        assert r["status"]=="OK" and json.loads(r["raw"])==r["response"] and name not in self.used
        prompt=f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        assert (r["prompt"],r["schema"],r["max_tokens"])==(prompt,schema,max_tokens)
        assert r["model"]["device"]=="CUDA" and r["model"]["gpu_layers"]==r["model"]["total_layers"]>0
        self.used.add(name);self.last=r
        return r["response"]


def verify_b():
    import run_b2 as b
    q=ReceiptReplay(RES/"B2/receipts")
    with tempfile.TemporaryDirectory(prefix="p2-replay-") as tmp:
        tmp=Path(tmp);exp,_,_=b.make_experiment()
        jobs=b.task_trials(q,tmp);rows=b.feedback_trials(q,exp,tmp)
        assert q.used==set(q.by_name)
        source=read(RES/"B2/summary.json")
        assert jobs==source["tasks"]
        for a,z in zip(rows,source["feedback"]):
            assert {k:v for k,v in a.items() if k not in ("effective_s","decision_s","rule_s")}=={
                k:v for k,v in z.items() if k not in ("effective_s","decision_s","rule_s")}
        for item in jobs:
            if item["compiled"]:
                fn=item["name"]+"_trajectory.json.gz"
                assert read(tmp/fn)==read(RES/"B2"/fn)
    return dict(real_receipts_replayed=len(q.used),exact_prompts_and_schemas=True,matched_jobs=jobs,
                raw_feedback_matches=sum(x["raw_match"] for x in rows),executed_feedback_matches=sum(x["actual_match"] for x in rows),
                interventions=sum(x["override"] for x in rows),new_model_calls=0)


def verify_dispatch():
    import run_dispatch as dispatch
    q=ReceiptReplay(RES/"dispatch/receipts")
    # Numerical integration libraries differ across hosts. Every field outside posterior floats must be exact.
    deviations=[]
    def compare(x,y,path=()):
        assert type(x) is type(y)
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:compare(x[k],y[k],path+(k,))
        elif isinstance(x,list):
            assert len(x)==len(y)
            for a,b in zip(x,y):compare(a,b,path)
        elif x!=y:
            assert isinstance(x,float) and "posterior" in path and abs(x-y)<1e-12
            deviations.append(abs(x-y))
    with tempfile.TemporaryDirectory(prefix="p2-dispatch-replay-") as tmp:
        d=Path(tmp)
        rows=dispatch.trials(q,d)
        assert rows==read(RES/"dispatch/summary.json")["tasks"] and q.used==set(q.by_name)
        for row in rows:
            filename=row["name"]+"_trace.json.gz"
            if row["compiled"]:
                pair=read(d/filename)
                compare(pair,read(RES/"dispatch"/filename))
                assert pair["actions"]==["visual_action_0004","condition_action_0004"]
                assert len(pair["deliveries"])==row["deliveries"]
            else:
                assert not (RES/"dispatch"/filename).exists()
    return dict(real_receipts_replayed=len(q.used),exact_prompts_and_schemas=True,
                valid_orders=sum(r["compiled"] for r in rows if r["expected"]),
                rejected_unsupported=sum(not r["compiled"] for r in rows if not r["expected"]),
                steps=sum(r["steps"] for r in rows),deliveries=sum(r["deliveries"] for r in rows),
                author_citation_rebindings=sum(r["source_rebindings"] for r in rows),new_model_calls=0,
                differing_posterior_float_fields=len(deviations),max_posterior_absolute_difference=max(deviations,default=0.))


def verify_projection():
    from context import Episode, PairedSensor, digest, make_experiment, new_world
    from forensics.policies.h5_active_inspection import rule_choice
    exp,counts,_=make_experiment()
    assert digest(exp.panel)==digest(read(RES/"public/panel.json.gz")["actions"])
    seed=read(HERE/"protocol.json")["holdout"]["start"]
    w,truth=new_world(exp,seed)
    wd=RES/"holdout/world_001"
    assert truth["identity"]==read(wd/"private.json.gz")["identity"]
    old=read(wd/"declared_active_adaptive.json.gz")
    ep=Episode(exp,PairedSensor(w,{},exp.conf),"declared","active_adaptive")
    class ForbiddenSensor:
        def __getattr__(self,name):
            raise AssertionError("policy read the observation service: "+name)
    for i in range(min(10,len(old["events"]))):
        actual_sensor=ep.run.sensor
        expected_state=ep.public_state()
        ep.run.sensor=ForbiddenSensor()
        assert ep.public_state()==expected_state
        ep.run.sensor=actual_sensor
        assert rule_choice(expected_state,"active_adaptive")==old["events"][i]["action"]
        assert ep.step()
        new=ep.events[-1];ref=old["events"][i]
        assert new["action"]==ref["action"] and new["report"]==ref["report"] and new["fees"]==ref["fees"]
    return dict(local_panel_identical=True,counts=counts,world_identity_matches=True,normal_policy_steps=len(ep.events),
                forbidden_sensor_projections_matched=len(ep.events),matching_actions_observations_and_costs=True)


spec_columns=("P2_C1","P2_C2")
if __name__=="__main__":
    actions={"A":verify_a,"B":verify_b,"工单":verify_dispatch,"公开状态":verify_projection}
    args=argparse.ArgumentParser();args.add_argument("part",choices=tuple(actions));part=args.parse_args().part
    result=actions[part]()
    (HERE/("独立复算_"+part+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
