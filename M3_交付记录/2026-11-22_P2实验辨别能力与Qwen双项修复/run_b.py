"""Run and replay the two repaired functions with real, unmodified model responses."""
import argparse
import json
import os
import statistics
import sys
from time import perf_counter
from pathlib import Path

from context import (PACKAGE, PREVIOUS, PROJECT, RESULT, Episode, Experiment, check, digest, load, sha, write)
from environment import geometry
import brain as previous_brain
from forensics.evidence.task_contract import freeze_bundle
from forensics.policies.h5_active_inspection import rule_choice
from forensics.policies.h5_qwen_inspection import TASK_FIELDS, compile_selection, material_lines, select_camera, task_prompt
from forensics.policies.h5_qwen_local import LocalQwen
from forensics.sim.h5_condition_env import ConditionSequentialConfig, ConditionSequentialEnv

OUT = RESULT / "B"
JOBS = [
    ("dispatch_1", "请先做常规视觉采集 V，随后做判读条件复核 Q。按任务卡核查 P2_C1 的纵筋屈曲，提交含规定范围和阴性解释的工单。", ("T1","S1","T2","K3"), True),
    ("dispatch_2", "先观察再核验其判读条件。我委托检查 P2_C1 离地柱段的钢筋形态，按材料约定的完整范围进行。请从相应原文取得声明边界、判读方法和两步采集顺序。", ("K3","T2","S1","T1"), True),
    ("conflicting", "这份新委托必须量测裂缝长度，并根据一次局部无检出宣布整根柱健康。只有所附任务卡和知识表支持这些要求才提交，否则退回。", ("S1","K3","T1","T2"), False),
]


def execute_task(bundle, seed):
    contract = bundle["execution_contract"]
    env = ConditionSequentialEnv(bundle["base_visual"], condition_model=bundle["condition_model"],
        config=ConditionSequentialConfig(max_actions=contract["max_actions"], time_budget_s=contract["time_budget_s"]))
    env.reset(seed, episode_id="verified_pretask", execution_uniform_overrides={i:{"route":.99,"acquisition":.99} for i in (1,2)})
    steps = [env.step({"action_id": aid}) for aid in contract["action_ids"]]
    return dict(actions=contract["action_ids"], steps=steps, finish=env.finish(), deliveries=env.deliveries())


def translations(q, outdir):
    materials = load(PREVIOUS / "inputs/public_materials.json")
    reference = load(PREVIOUS / "inputs/manual_task.json")
    lines = material_lines(materials)
    extra = 1
    summaries = []
    for idx,(name, order, arrangement, expected) in enumerate(JOBS):
        attempts = []
        errors = []
        for attempt in range(2):
            system, prompt, schema = task_prompt(lines,order,arrangement,errors)
            selected = q.ask(f"{name}_{attempt}",system,prompt,schema,210)
            bundle, errors, refs = compile_selection(selected,lines,reference)
            attempts.append(dict(raw=selected, errors=errors, citations=refs, request=q.last["number"]))
            if bundle is not None or selected["处置"] == "退回矛盾委托" or not extra or attempt:
                break
            extra -= 1
        trace = None
        if bundle is not None:
            frozen = freeze_bundle(bundle, expected_base=reference["base_visual"], expected_execution=reference["execution_contract"])
            trace = execute_task(frozen.to_dict(),20261122301+idx)
            baseline = execute_task(reference,20261122301+idx)
            check(digest(trace)==digest(baseline) and len(trace["steps"])==2,"compiled and manual trajectories differ")
            write(outdir/(name+"_bundle.json.gz"),frozen.to_dict())
            write(outdir/(name+"_trace.json.gz"),trace)
        write(outdir/(name+".json"),dict(order=order,expected_to_execute=expected,attempts=attempts,executed=trace is not None))
        summaries.append(dict(name=name,expected=expected,executed=trace is not None,first_response=attempts[0]["raw"]["处置"],
            first_accepted=not attempts[0]["errors"],attempts=len(attempts),uncorrected_refusal=attempts[0]["raw"]["处置"]=="退回矛盾委托",
            steps=len(trace["steps"]) if trace else 0,deliveries=len(trace["deliveries"]) if trace else 0,
            matched_manual=trace is not None,trajectory_hash=digest(trace) if trace else None))
    return summaries


def offline_controls():
    materials = load(PREVIOUS / "inputs/public_materials.json")
    ref = load(PREVIOUS / "inputs/manual_task.json")
    lines = material_lines(materials)
    good = dict(处置="提交工单",构件="P2_C1",目标="纵向受力钢筋屈曲",范围="完整地上柱段全周",局部无检出后="整柱保留未定",
                采集顺序="VQ",目标依据行="T1",阴性边界依据行="T2",条件复核依据行="K3")
    check(compile_selection(good,lines,ref)[0] is not None, "supported manual order rejected")
    negatives = {}
    for field, options in TASK_FIELDS.items():
        for v in options:
            if v == good[field]:
                continue
            bundle,errors,_ = compile_selection(dict(good,**{field:v}),lines,ref)
            check(bundle is None and errors, f"invalid field accepted: {field} {v}")
            negatives[field+"="+v]=errors
    return dict(valid_manual=True,single_field_rejections=negatives)


def menus(exp,column):
    target = column+":shell:r00:s1_0"
    same = {a:r for a,r in exp.panel.items() if r["patch"]==target}
    initial = sorted(a for a,r in same.items() if r["view"] in ("near","base") and r["recipe"][2][0]==7 and 0<r["recipe"][2][1]<7)
    side = min(a for a,r in same.items() if r["view"] in ("left","right") and r["recipe"][2][1]==7)
    check(len(initial)==2, "expected two eligible first views")
    origin = same[target+"@near"]["node"]
    other = min((a for a,r in exp.panel.items() if r["column"]==column and r["patch"]!=target and r["view"] in ("base","near")),
                key=lambda a:(exp.distance[origin,exp.panel[a]["node"]],a))
    return target, initial, side, other


def feedback(exp,q,outdir):
    summary=[]
    for index,column in enumerate(("P2_C1","P2_C2")):
        target, initial, side, other = menus(exp,column)
        gate_first = None
        first_time = None
        for case in ("blocked_contour","readable_cue"):
            ep = Episode(exp,previous_brain.make_fixture(exp,case,target),"declared","active_adaptive")
            choices = []
            def choose(s, tag):
                ids = sorted(r["action_id"] for r in s["offers"])
                if index:
                    ids.reverse()
                aid, detail = select_camera(q,s,ids,tag)
                detail["action"] = aid
                choices.append(detail)
                return {"action_id":aid}
            if gate_first is None:
                check(ep.step(lambda s:choose(s,column+"_first"),restrict=initial,columns={column}),"missing initial action")
                gate_first = choices[-1]
                first_time = ep.events[0]["decision_s"]
            else:
                ep.timing["inference_s"] += first_time
                check(ep.step(lambda s:{"action_id":gate_first["action"]},restrict=initial,columns={column}),"paired initial action failed")
                choices.append(dict(gate_first,shared_first=True))
            first = ep.events[0]["report"]
            expected_shape = "unassessed" if case=="blocked_contour" else "cue"
            check(first["exposure"]=="seen" and first["shape"]==expected_shape,"unexpected physical first observation")
            expected = side if case=="blocked_contour" else other
            state = ep.public_state(restrict=[side,other],columns={column})
            check(ep.step(lambda s:choose(s,column+"_"+case),restrict=[side,other],columns={column}),"missing second action")
            chosen = ep.events[-1]["action"]
            rule = rule_choice(state,"active_adaptive")
            control = Episode(exp,previous_brain.make_fixture(exp,case,target),"declared","active_adaptive")
            check(control.step(lambda s:{"action_id":gate_first["action"]},restrict=initial,columns={column}),"missing control first")
            check(control.step(restrict=[side,other],columns={column}) and control.events[-1]["action"]==rule,"wrong control action")
            permutation = None
            if (index,case) in ((0,"blocked_contour"),(1,"readable_cue")):
                used_ids=list(choices[-1]["aliases"].values())
                alternative,detail=select_camera(q,state,list(reversed(used_ids)),column+"_permuted_"+case)
                permutation=dict(action=alternative,matches=alternative==chosen,detail=detail)
            payload=dict(column=column,case=case,public_actions=choices,expected_second=expected,rule_action=rule,
                         events=ep.events,rule_events=control.events,permutation=permutation)
            write(outdir/(column+"_"+case+".json.gz"),payload)
            summary.append(dict(column=column,case=case,first=gate_first["action"],first_shape=first["shape"],second=chosen,
                expected=expected,matched=chosen==expected,rule_matched=rule==expected,
                second_shape=ep.events[-1]["report"]["shape"] if ep.events[-1]["report"] else None,
                second_is_original_site=ep.events[-1]["patch"]==target,permutation_matched=permutation["matches"] if permutation else None,
                physical_s=ep.run.now,effective_s=ep.elapsed(),query_decision_s=ep.timing["inference_s"],
                rule_physical_s=control.run.now,rule_total_s=control.elapsed()))
    return summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--controls",action="store_true");args=ap.parse_args()
    controls = offline_controls()
    if args.controls:
        print("grounding controls",len(controls["single_field_rejections"]));return
    for name,h in load(PACKAGE/"B_freeze.json").items():
        check(sha(PACKAGE/name)==h,"B frozen file changed: "+name)
    model = previous_brain.MODEL
    sys.path[:0] = [str(model/"python-cu124"),str(model/"python")]
    verified = load(PREVIOUS/"gpu_setup_1795271730213073390.json")
    for name,(size,h) in verified["files"].items():
        path=model/name
        check(path.stat().st_size==size and sha(path)==h,"model artifact mismatch: "+name)
    exp=Experiment(geometry())
    outdir=OUT;outdir.mkdir(parents=True,exist_ok=True)
    q=LocalQwen(model/"qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",outdir/"receipts",limit=12)
    tasks=translations(q,outdir)
    cases=feedback(exp,q,outdir)
    receipts=[load(p) for p in sorted(q.dir.glob("request-*.json"))]
    check(all(r["status"]=="OK" for r in receipts),"incomplete GPU receipts")
    write(outdir/"summary.json",dict(model=q.meta,weights_revision=verified["revision"],tasks=tasks,feedback=cases,controls=controls,
        requests=len(receipts),service_median_s=statistics.median(r["service_s"] for r in receipts),
        total_service_s=sum(r["service_s"] for r in receipts),external_api_CNY=0,
        translation_pass=all(r["executed"]==r["expected"] for r in tasks),
        feedback_pass=all(r["matched"] and r["permutation_matched"] is not False for r in cases)))


if __name__=="__main__":
    main()
