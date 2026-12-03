"""Freeze all public alerts, then score them against isolated per-world truth."""
import csv
import statistics
from collections import Counter, defaultdict
from common import COMP, METHODS, OUTPUT, PACKAGE, WORKFLOW, file_hash, history_rows, read, require, save, source_file

LABELS=("正确提示","无屈曲场景误报","真屈曲场景指错位置","证据不足")
NAMES={"prior":"仅工程先验","independent":"逐条更新","source_mean":"同源重复降权","shared":"共享误差模型"}
CHOICES=METHODS[1:]

def write_csv(path, rows):
    require(bool(rows),"empty table "+str(path))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)

def qualified(report):
    return report["assessment"]=="assessed" and report["qualification"] is True

def public_alerts(run):
    patches=run["patch_ids"]; indices={p:i for i,p in enumerate(patches)}
    admissible={};last_outcomes=defaultdict(set); eligible_counts=Counter()
    records={m:[None]*101 for m in CHOICES}
    pending={m:0 for m in CHOICES}
    actions={a["step"]:a for a in run["actions"]}
    for point in run["points"][1:]:
        for r in actions[point["step"]]["reports"]:
            if not qualified(r):
                continue
            patch=r["patch_id"];last_outcomes[patch].add(r["outcome"])
            if r["outcome"]=="buckling_cue":
                admissible.setdefault(patch,dict(report_id=r["id"],support_root=r["capture_root"],support_step=point["step"]))
                eligible_counts[patch]+=1
        if not admissible:
            continue
        ids=sorted(admissible)
        for method in CHOICES:
            values=point["values"][method]
            best=max(ids,key=lambda p:values[indices[p]])
            probability=values[indices[best]]
            while pending[method]<=100 and probability>=pending[method]/100:
                level=pending[method]
                records[method][level]=dict(step=point["step"],time_s=point["time_s"],patch=best,
                    p=probability,whole_p=values[-1],decision_root=point["root"],**admissible[best],
                    cue_count=eligible_counts[best],different_assessed_outcomes=len(last_outcomes[best])>1,
                    cue_and_no_detection="local_no_detection" in last_outcomes[best])
                pending[method]+=1
    return dict(episode_id=run["episode_id"],alerts=records,cue_patches=sorted(admissible))

def classify(alert,truth):
    if alert is None:
        return LABELS[3]
    if alert["patch"] in truth:
        return LABELS[0]
    return LABELS[2] if truth else LABELS[1]

def public_evidence(run):
    by_patch=defaultdict(list)
    for action in run["actions"]:
        for report in action["reports"]:
            by_patch[report["patch_id"]].append(report)
    return by_patch

def omission(truth_patch, reports, alert):
    if alert and alert["patch"]==truth_patch:
        return "正确提示此处"
    cues=[r for r in reports if qualified(r) and r["outcome"]=="buckling_cue"]
    if not reports:
        return "该处没有取得局部报告"
    if not cues:
        if not any(qualified(r) for r in reports):
            return "该处报告均不可判读"
        return "有合格报告但没有屈曲线索"
    if alert:
        return "真实位置已有或后来取得线索，首次提示在别处"
    return "该处有合格线索，记录结束仍未触发提示"

def main():
    require(read(OUTPUT/"matrix_receipt.json")["status"]=="PASS","matrix incomplete")
    rows=history_rows()
    source=read(PACKAGE/"inputs/sources.json.gz")
    for row in rows:
        eid=row["episode_id"]
        run=read(OUTPUT/"episodes"/(eid+".json.gz"))
        save(OUTPUT/"public_alerts"/(eid+".json.gz"),public_alerts(run))
    public_hashes={r["episode_id"]:file_hash(OUTPUT/"public_alerts"/(r["episode_id"]+".json.gz")) for r in rows}
    save(OUTPUT/"public_alerts_frozen.json",public_hashes)
    registered={r["episode_id"]:r for r in source_file(WORKFLOW/"registered_matrix.json",source["archive_files"]["workflow_v1/registered_matrix.json"])["runs"]}
    world_truth={};alert_rows=[];world_rows=[];loss_rows=[];evidence_rows=[]
    stats=defaultdict(list);prob_stats=defaultdict(list);capture_stats=defaultdict(Counter)
    for row in rows:
        eid=row["episode_id"];reg=registered[eid];world=reg["seed"]
        ep=WORKFLOW/row["public_history_directory"]
        private=source_file(ep/"initial_private.json.gz",source["episodes"][eid]["initial_private.json.gz"])
        er=private["worlds"][COMP];truth={p for p,c in er["cells"].items() if c["b"]}
        require(private["global_world_seed"]==world,"world binding")
        require(world_truth.setdefault(world,(truth,er["world_payload_sha256"]))==(truth,er["world_payload_sha256"]),"four-cell truth mismatch")
        run=read(OUTPUT/"episodes"/(eid+".json.gz")); pub=source_file(OUTPUT/"public_alerts"/(eid+".json.gz"),public_hashes[eid])
        patches=run["patch_ids"]
        by_patch=public_evidence(run);points=run["points"]
        identity=dict(world=world,policy=run["policy"],budget_s=run["budget_s"],episode_id=eid)
        group=(identity["policy"],identity["budget_s"])
        cs=capture_stats[group]
        cs["worlds"]+=1; cs["reports"]+=run["actual_reports"]; cs["captures"]+=run["actual_captures"]
        cs["truth_patches"]+=len(truth);cs["truth_patches_with_cue"]+=len(truth.intersection(pub["cue_patches"]))
        cs["unique_eligible_patches"]+=len(pub["cue_patches"]);cs["false_cue_patches"]+=len(set(pub["cue_patches"])-truth)
        cs["worlds_with_any_cue"]+=bool(pub["cue_patches"]); cs["worlds_with_true_cue"]+=bool(truth.intersection(pub["cue_patches"]))
        for patch,reps in by_patch.items():
            q=[r for r in reps if qualified(r)]
            outcomes=set(r["outcome"] for r in q)
            cs["two_distinct_assessed_captures"]+=len({r["capture_root"] for r in q})>=2
            cs["different_assessed_outcomes"]+=len(outcomes)>=2
            cs["cue_and_negative"]+=({"buckling_cue","local_no_detection"}<=outcomes)
        for patch in sorted(truth):
            reps=by_patch.get(patch,[])
            evidence_rows.append(dict(**identity,true_patch=patch,reports=len(reps),assessed=sum(qualified(x) for x in reps),
                true_location_cues=sum(qualified(x) and x["outcome"]=="buckling_cue" for x in reps),
                report_ids="|".join(x["id"] for x in reps)))
        for method in METHODS:
            values=points[-1]["values"][method]
            col_error=(values[-1]-bool(truth))**2
            local_sq=[(values[i]-int(p in truth))**2 for i,p in enumerate(patches)]
            before=points[0]["values"][method]
            positive=[local_sq[i] for i,p in enumerate(patches) if p in truth]
            summary=dict(**identity,method=method,method_zh=NAMES[method],column_truth=int(bool(truth)),true_locations=len(truth),
                         column_initial=before[-1],column_terminal=values[-1],column_brier=col_error,
                         local_brier_unweighted=statistics.mean(local_sq),local_positive_brier=statistics.mean(positive) if positive else None,
                         reports=run["actual_reports"],captures=run["actual_captures"],end_s=run["end_time_s"])
            prob_stats[(*group,method)].append({"column_brier":col_error,"truth":bool(truth)})
            sample=pub["alerts"][method][50] if method in CHOICES else None
            world_rows.append(dict(**summary,display_level_pct=50 if method in CHOICES else None,
                first_result_at_50=classify(sample,truth) if method in CHOICES else "起点，不发提示",
                first_patch_at_50=sample["patch"] if sample else None,first_s_at_50=sample["time_s"] if sample else None))
            if method=="prior":
                continue
            for threshold,alert in enumerate(pub["alerts"][method]):
                result=classify(alert,truth)
                out=dict(**identity,method=method,level_pct=threshold,positive_world=int(bool(truth)),result=result,
                         step=alert["step"] if alert else None,time_s=alert["time_s"] if alert else None,
                         patch=alert["patch"] if alert else None,local_p=alert["p"] if alert else None,
                         column_p=alert["whole_p"] if alert else None,decision_root=alert["decision_root"] if alert else None,
                         support_report=alert["report_id"] if alert else None,support_step=alert["support_step"] if alert else None,
                         different_assessed_outcomes=alert["different_assessed_outcomes"] if alert else None,
                         cue_and_no_detection=alert["cue_and_no_detection"] if alert else None,
                         terminal_s=run["end_time_s"],terminal_reason=run["end_reason"])
                alert_rows.append(out);stats[(*group,method,threshold)].append(out)
                for patch in sorted(truth):
                    why=omission(patch,by_patch.get(patch,[]),alert)
                    loss_rows.append(dict(**identity,method=method,level_pct=threshold,true_patch=patch,
                                      first_alert_position=alert["patch"] if alert else None,reason=why))
    curves=[]
    for (policy,budget,method,level),items in sorted(stats.items()):
        c=Counter(x["result"] for x in items);decl=len(items)-c[LABELS[3]];incorrect=c[LABELS[1]]+c[LABELS[2]]
        pos=sum(x["positive_world"] for x in items);neg=len(items)-pos
        times=[x["time_s"] for x in items if x["result"]==LABELS[0]]
        curves.append(dict(policy=policy,budget_s=budget,method=method,level_pct=level,worlds=len(items),
            positive=pos,negative=neg,correct=c[LABELS[0]],false_on_negative=c[LABELS[1]],wrong_location_on_positive=c[LABELS[2]],
            no_alert=c[LABELS[3]],positive_no_alert=sum(x["positive_world"] and x["result"]==LABELS[3] for x in items),
            negative_no_alert=sum(not x["positive_world"] and x["result"]==LABELS[3] for x in items),
            incorrect_all=incorrect/len(items),incorrect_given_alert=incorrect/decl if decl else None,
            median_correct_first_s=statistics.median(times) if times else None))
    pstats=[]
    for (policy,budget,method),items in sorted(prob_stats.items()):
        pstats.append(dict(policy=policy,budget_s=budget,method=method,worlds=len(items),
            column_brier=statistics.mean(x["column_brier"] for x in items),
            positive_column_brier=statistics.mean(x["column_brier"] for x in items if x["truth"]),
            negative_column_brier=statistics.mean(x["column_brier"] for x in items if not x["truth"])))
    require(len(rows)==48 and len(world_truth)==12 and sum(bool(v[0]) for v in world_truth.values())==4,"world census")
    require(len(alert_rows)==48*3*101 and len(curves)==4*3*101 and len(world_rows)==48*4,"score counts")
    write_csv(OUTPUT/"world_results.csv",world_rows)
    write_csv(OUTPUT/"all_cases.csv",alert_rows)
    write_csv(OUTPUT/"threshold_curve.csv",curves)
    write_csv(OUTPUT/"true_position_evidence.csv",evidence_rows)
    write_csv(OUTPUT/"true_position_outcomes.csv",loss_rows)
    write_csv(OUTPUT/"probability_scores.csv",pstats)
    examples={k:next((x for x in sorted(alert_rows,key=lambda x:(abs(x["level_pct"]-50),x["level_pct"],x["episode_id"],x["method"])) if x["result"]==k),None) for k in LABELS}
    save(OUTPUT/"score_summary.json",dict(status="PASS",worlds=12,positive_worlds=4,negative_worlds=8,true_patches=sum(len(v[0]) for v in world_truth.values()),
        episodes=48,world_method_rows=len(world_rows),method_threshold_cases=len(alert_rows),curve_rows=len(curves),true_position_threshold_rows=len(loss_rows),
        groups=[dict(policy=p,budget_s=b,**counts) for (p,b),counts in sorted(capture_stats.items())],
        examples=examples,case_counts=dict(Counter(x["result"] for x in alert_rows)),
        probabilities=pstats,public_prediction_hashes=file_hash(OUTPUT/"public_alerts_frozen.json"),
        basis="12 matched synthetic development worlds; fixed-history first review alert, no physical stopping"))
    print("scored",len(alert_rows),"threshold cases",flush=True)

if __name__=="__main__":
    main()
