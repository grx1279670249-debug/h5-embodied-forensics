"""Read-only independent roll-up from physical events, private score labels and raw GPU receipts."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=ROOT/"M3_交付记录/2026-11-21_P2主动选点与Qwen决策"
ART=P/"artifacts"


def read(p):
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf-8-sig") as f:return json.load(f)


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def check_manifests():
    result={};remote=read(HERE/"远端只读核对.json")
    for name in ("服务器交付哈希.json","freeze.json","brain_freeze.json"):
        table=read(P/name);assert sha(P/name)==remote[name]["sha"] and remote[name]["mismatches"]==[]
        for k,h in table.items():assert sha(P/k)==h,k
        result[name]=dict(members=len(table),matched=len(table),sha256=sha(P/name),
                          bytes=sum((P/k).stat().st_size for k in table))
    assert all(sha(P/k)==h for k,h in remote["additional_sha"].items())
    assert all(sha(ROOT/k)==h for k,h in remote["normal"]["files"].items())
    assert all(r["verified"] for r in remote["model"].values())
    reg=P/"holdout_registration.sha256"
    for ln in reg.read_text().splitlines():
        h,name=ln.split();assert sha(P/name)==h
    starts=[(ART/"new"/f"N{i:02d}/private/world.json.gz").stat().st_mtime for i in range(1,25)]
    assert reg.stat().st_mtime<=min(starts)
    # The file table contains all the artifact files and the server final report.
    manifest=read(P/"服务器交付哈希.json")
    actual={str(f.relative_to(P)) for f in ART.rglob("*") if f.is_file() and not f.name.startswith(".")}|{"实施结果与验收.md"}
    assert actual==set(manifest)
    return dict(groups=result,normal_modules=len(remote["normal"]["files"]),registered_before_first_new_input_s=min(starts)-reg.stat().st_mtime)


def main_experiment():
    catalogue=read(ART/"public/panel.json.gz");panel=catalogue["actions"];targets={v["patch"] for v in panel.values()}
    from_start=catalogue["move_seconds"][catalogue["start"]]
    protocol=read(P/"protocol.json");summary=read(ART/"results.json");contrasts=read(ART/"paired_contrasts.json")
    before=ROOT/"M3_交付记录/2026-11-21_H5同历史先验纠偏/run_autodl/r02/public/target_registration.json"
    assert set(read(before)["actions"])<=set(panel)
    assert Counter(p.split(":")[0] for p in targets)=={"P2_C1":24,"P2_C2":24}
    hit=defaultdict(list);routes={};rows=defaultdict(list);counts=Counter();world_details=[];seeds={};halt=Counter()
    max_time_error=0.;world_ids=set();n14={};reported={"W":0,"N":0}
    for split,worldnames in (("development",protocol["development_worlds"]),("new",[f"N{i:02d}" for i in range(1,25)])):
        for label in worldnames:
            folder=ART/split/label;stamp=read(folder/"complete.json")
            assert len(stamp["files"])==11 and all(sha(folder/k)==v for k,v in stamp["files"].items())
            truth=read(folder/"private/world.json.gz");ys=truth["cells"];pos={k for k,x in ys.items() if x[0]}
            assert len(ys)==288 and not set(truth["branch"].values())-{"S","F"}
            assert truth["seed"] not in seeds and truth["identity"] not in world_ids
            seeds[truth["seed"]]=label;world_ids.add(truth["identity"])
            if split=="new":assert truth["seed"]==protocol["new_world_seeds"][int(label[1:])-1]
            feasible={r["patch"] for r in panel.values() if r["recipe"][2][ys[r["patch"]][2]]==7}
            if split=="new":
                direct={aid:from_start[r["node"]]+r["fixed_s"] for aid,r in panel.items()
                        if r["patch"] in pos and r["recipe"][2][ys[r["patch"]][2]]==7}
                world_details.append(dict(world=label,n_true=len(pos),in_panel=len(pos&targets),eligible=len(pos&feasible),
                    exposed_eligible=sum(ys[p][1] for p in pos&feasible),positions=sorted(pos&targets),
                    eligible_positions=sorted(pos&feasible),direct_s=direct,
                    optimistic_censored_first_s=min([240.,*direct.values()]) if pos else None))
            for variant in protocol["map_variants"]:
                for arm in protocol["arms"]:
                    run=read(folder/variant/(arm+".json.gz"));events=run["events"];counts["episodes"]+=1;counts["actions"]+=len(events)
                    routes[split,label,variant,arm]=[e["action"] for e in events];halt[run["stop"]]+=1
                    assert events and all(e["action"] in e["offered_ids"] for e in events)
                    physical=0.;prior=0.
                    for e in events:
                        physical+=math.fsum(e["fees"].values())
                        effective=physical+math.fsum(e["timing"][k] for k in ("prepare_s","inference_s","validation_s","update_s"))
                        max_time_error=max(max_time_error,abs(physical-e["physical_s"]),abs(effective-e["effective_s"]))
                        assert e["effective_s"]>=prior;prior=e["effective_s"]
                    for T in protocol["checkpoints_s"]:
                        trace=[e for e in events if e["effective_s"]<=T];s=run["checkpoints"][str(T)]
                        assert len(trace)==s["steps"];counts["checkpoints"]+=1
                        cues={e["patch"] for e in trace if e["success"] and e["report"]["contour_mask"]==7 and e["report"]["shape"]=="cue"}
                        qualified={e["patch"] for e in trace if e["success"] and e["report"]["shape"]!="unassessed"}
                        seen={e["patch"] for e in trace};tp=cues&pos
                        first=next((e["effective_s"] for e in trace if e["patch"] in tp and e["report"] and e["report"]["shape"]=="cue"),None)
                        d=dict(world=label,n=len(pos),tp=len(tp),fp=len(cues-pos),first=first,
                               rmst=(first if first is not None else T) if pos else None,
                               coverage=len(seen),true_seen=len(pos&seen),true_shape=len(pos&qualified))
                        rows[split,variant,T,arm].append(d)
                        if split=="new" and T==240 and tp:
                            hit[variant,arm].append([label,sorted(tp),first])
            reported[label[0]]+=1
    assert reported=={"W":12,"N":24} and max_time_error<1e-7
    digest_summary={};comparisons={}
    for (split,variant,T,arm),data in rows.items():
        ref=summary[split][variant][str(T)][arm];valid=[x["rmst"] for x in data if x["n"]]
        n=sum(x["n"] for x in data);num=sum(x["tp"] for x in data)
        calculated=dict(all_true=n,hit=num,recall=num/n,coverage=statistics.mean(x["coverage"] for x in data),
            healthy_cues_per_world=statistics.mean(x["fp"] for x in data),restricted_first_true_s=statistics.mean(valid),
            true_sites_reached=sum(x["true_seen"] for x in data),true_sites_shape_read=sum(x["true_shape"] for x in data))
        assert all(math.isclose(v,ref[k],abs_tol=1e-10) for k,v in calculated.items())
        if split=="new":
            digest_summary.setdefault(variant,{}).setdefault(str(T),{})[arm]=calculated
    for variant in protocol["map_variants"]:
        data=rows["new",variant,240,"active_adaptive"];control=rows["new",variant,240,"coverage"]
        positive=np.array([int(a["n"]>0) for a in data])
        gap=np.array([(b["rmst"]-a["rmst"]) if a["n"] else 0. for a,b in zip(data,control)])
        idx=np.random.default_rng(protocol["bootstrap_seed"]).integers(0,len(data),(protocol["pair_bootstrap_draws"],len(data)))
        mask=positive[idx].sum(1)>0;boot=gap[idx].sum(1)[mask]/positive[idx].sum(1)[mask]
        ci=np.quantile(boot,[.025,.975]);ref=contrasts["new"][variant]["240"]["active_adaptive__vs__coverage"]
        assert np.max(abs(ci-ref["first_time_s_saved"]["ci95"]))<1e-10
        count=lambda arm:sum(routes["new",v["world"],variant,arm]!=routes["new",v["world"],variant,"active_adaptive"] for v in data)
        comparisons[variant]=dict(first_saved_s=gap.sum()/positive.sum(),ci95=ci.tolist(),relative_saved=gap.sum()/sum(x["rmst"] or 0 for x in control),
            positives=int(positive.sum()),worlds_contributing_time_gain=[r["world"] for i,r in enumerate(data) if abs(gap[i])>1e-6],
            fixed_vs_adaptive_different_routes=count("active_fixed"),memory_mask_changes_routes=count("active_masked"),
            same_history_brier=ref["shadow_fixed_minus_adaptive_brier"],cue_cases_by_arm={a:hit[variant,a] for a in protocol["arms"]})
    total=sum(w["n_true"] for w in world_details);on_panel=sum(w["in_panel"] for w in world_details);eligible=sum(w["eligible"] for w in world_details)
    denom=dict(all_true=total,in_registered_targets=on_panel,eligible_contour=eligible,
               outside_targets=total-on_panel,inside_without_contour=on_panel-eligible,conditional_geometry=eligible/total,
               maximal_gain_vs_observed_coverage=(eligible-summary["new"]["declared"]["240"]["coverage"]["hit"])/total,
               diagnostic_worlds=[w for w in world_details if w["in_panel"]])
    # Generous lower bound: each world may go straight to its closest geometrically eligible true target,
    # spend no decision time and get a true positive on the first capture. Keep censoring in the other worlds.
    low=statistics.mean(w["optimistic_censored_first_s"] for w in world_details if w["n_true"])
    denom["optimistic_restricted_time_lower_bound_s"]=low;denom["time_gate"]={}
    for variant in protocol["map_variants"]:
        reference=summary["new"][variant]["240"]["coverage"]["restricted_first_true_s"]
        denom["time_gate"][variant]=dict(reference_s=reference,required_max_s=.9*reference,
            best_possible_fraction_saved=(reference-low)/reference,attainable=low<=.9*reference)
    return dict(counts=dict(counts),max_clock_error_s=max_time_error,candidate_actions=len(panel),candidate_sites=len(targets),
                unique_world_seeds=len(seeds),terminated=dict(halt),new_denominators=denom,new_summary=digest_summary,contrasts=comparisons)


def model():
    folder=ART/"qwen";gpu=read(folder/"gpu_backend.json");token=read(folder/"gpu_first_token.json");r=read(folder/"result.json")
    assert gpu["gpu_layers"]==gpu["total_layers"]==token["offloaded_layers"]==29 and gpu["device"]==token["device"]=="CUDA"
    assert "offloaded 29/29 layers to GPU" in (folder/gpu["load_log"]).read_text(errors="replace")
    requests=[read(p) for p in sorted((folder/"receipts").glob("request-*.json"))]
    assert [x["number"] for x in requests]==list(range(1,12)) and len(requests)<=12
    for x in requests:
        wire=x["schema"];assert json.loads(x["raw"])==x["response"] and x["status"]=="OK" and x["external_api_cost_CNY"]==0
        assert set(x["response"])==set(wire["required"]) and all(v in wire["properties"][k]["enum"] for k,v in x["response"].items())
        assert x["model"]["gpu_layers"]==29 and 0<x["ttft_s"]<=x["service_s"] and x["decode_eval_steps"]>0
        m=json.dumps([x["purpose"],x["prompt"],wire,x["max_tokens"]],sort_keys=True,ensure_ascii=False).encode()
        assert hashlib.sha256(m).hexdigest()==x["key"]
    tr=[x for x in requests if x["purpose"].startswith("pretask")];dec=[x for x in requests if not x["purpose"].startswith("pretask")]
    assert len(tr)==2 and not (folder/"compiled_task.json.gz").exists() and not (folder/"compiled_trajectory.json.gz").exists()
    assert all(x["response"]["damage"]=="crack_length" and x["response"]["surface_negative"]=="declare_healthy" for x in tr)
    assert requests[2]["prompt"]==requests[-1]["prompt"] and requests[2]["schema"]==requests[-1]["schema"] and requests[2]["response"]==requests[-1]["response"]
    time=lambda lst:[v["service_s"] for v in lst]
    wall=np.array(time(requests));expected=r["timing"]
    assert abs(statistics.median(wall)-expected["median_s"])<1e-10 and abs(np.quantile(wall,.95)-expected["p95_s"])<1e-10
    result={}
    for case in ("blocked_contour","readable_cue"):
        data=read(folder/(case+".json.gz"));llm=data["qwen"];rule=data["strong_rule"]
        for k,z in (("qwen",llm),("rule",rule)):
            assert len(z["events"])==2 and z["events"][1]["state"]["latest"]["report"]==z["events"][0]["report"]
            assert all(e["action"] in e["offered_ids"] for e in z["events"])
        first,second=llm["events"]
        result[case]=dict(first_shape=first["report"]["shape"],first_exposure=first["report"]["exposure"],
            expected=data["expected_second"],qwen_second=second["action"],qwen_selected_as_expected=second["action"]==data["expected_second"],
            same_state_rule_second=llm["decisions"][1]["rule"],rule_episode_second=rule["events"][1]["action"],
            qwen_first_true_cue_s=llm["first_true_cue_s"],rule_first_true_cue_s=rule["first_true_cue_s"],
            qwen_physical_s=llm["sim_s"],rule_physical_s=rule["sim_s"],qwen_total_s=llm["effective_s"],rule_total_s=rule["effective_s"],
            physical_difference_s=llm["sim_s"]-rule["sim_s"],two_decisions_s=llm["timing"]["inference_s"])
    return dict(requests=len(requests),translation_failures=[x["response"] for x in tr],structured_requests_valid=len(requests),
                state_probes=len(read(folder/"archive_probes.json")),strong_agreement=r["archived_rule_agreement"],repeat_identical=True,
                half_decision_pass=sum(v["qwen_selected_as_expected"] for v in result.values()),cases=result,
                whole_request_median_s=statistics.median(wall),whole_request_p95_s=float(np.quantile(wall,.95)),request_time_sum_s=sum(wall),
                translation_request_s=time(tr),decision_only_including_repeat_median_s=statistics.median(time(dec)),
                prespecified_eight_decisions_median_s=statistics.median(time(dec[:-1])),first_request_first_token_s=token["ttft_s"],cold_load_s=gpu["load_s"])


if __name__=="__main__":
    out=dict(integrity=check_manifests(),A=main_experiment(),B=model())
    (HERE/"原始记录复算结果.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(out["A"]["counts"],out["A"]["new_denominators"]["maximal_gain_vs_observed_coverage"],out["B"]["half_decision_pass"])
