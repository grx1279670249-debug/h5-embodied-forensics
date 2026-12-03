"""Held-back task wording and a new right-side case; separately score raw and guarded actions."""
import argparse
import statistics
import sys
from time import perf_counter

from context import PACKAGE, PREVIOUS, RESULT, Episode, check, digest, load, make_experiment, sha, write
from environment import world_for
from brain import FixtureSensor, MODEL
from forensics.evidence.task_contract import freeze_bundle
from forensics.policies.h5_qwen_grounded_decision import extract_contract, choose_grounded_camera
from forensics.policies.h5_qwen_inspection import material_lines
from forensics.policies.h5_qwen_local import LocalQwen
from forensics.sim.h5_surface_world import content_digest, state_identity, buckling_digest

# The preceding package has a different run_a.py. Load this package's B harness explicitly.
import importlib.util
spec=importlib.util.spec_from_file_location("p2_first_b_repair",PACKAGE/"run_b.py")
first_b=importlib.util.module_from_spec(spec)
spec.loader.exec_module(first_b)

DIR=RESULT/"B2"
JOBS=[
    ("prior_rejection_regression",first_b.JOBS[1][1],("K3","T2","S1","T1"),True),
    ("shift_A","巡检派单：确认 P2_C1 规定地上柱段的纵向受力钢筋是否屈曲。按完整范围核查，先拍常规视觉照片，再做判读条件复核。",("S1","K3","T1","T2"),True),
    ("shift_B","本单只作屈曲取证，范围是 P2_C1 地上柱段全周。操作顺序为先视觉采集，随后核查形态判读的必要条件。请保留局部观测的范围。",("T2","T1","K3","S1"),True),
    ("unsupported","委托检查目标是量测裂缝长度。请交付裂缝的长度数值，随后直接签发整柱健康证明。",("T1","S1","T2","K3"),False),
]


def task_trials(q, destination):
    ref=load(PREVIOUS/"inputs/manual_task.json")
    materials=material_lines(load(PREVIOUS/"inputs/public_materials.json"))
    rows=[]
    for i,(name,req,order,supported) in enumerate(JOBS):
        bundle,errors,detail=extract_contract(q,name,req,materials,order,ref)
        result=dict(name=name,request=req,expected=supported,compiled=bundle is not None,errors=errors,
                    source_selection=detail,steps=0,deliveries=0)
        if bundle is not None:
            frozen=freeze_bundle(bundle,expected_base=ref["base_visual"],expected_execution=ref["execution_contract"])
            trace=first_b.execute_task(frozen.to_dict(),20261122401+i)
            manual=first_b.execute_task(ref,20261122401+i)
            check(digest(trace)==digest(manual),"manual reference discrepancy")
            result.update(steps=len(trace["steps"]),deliveries=len(trace["deliveries"]),manual_match=True,trajectory_sha=digest(trace))
            write(destination/(name+"_bundle.json.gz"),frozen.to_dict())
            write(destination/(name+"_trajectory.json.gz"),trace)
        write(destination/(name+".json"),result)
        rows.append({k:result[k] for k in ("name","expected","compiled","steps","deliveries","errors")})
    return rows


def fixture(exp,pid,lip):
    world,_,_=world_for("W01",exp.priors,exp.conf)
    world["cells"][pid]=(1,1,lip,0,1,1)
    world["truth_digest"]=content_digest(world["cells"])
    world["surface_provenance"].update(buckling_sha256=buckling_digest(world["cells"]),directed_case="registered_feedback")
    world["private_state_id"]=state_identity(world)
    sensor=FixtureSensor(world,{},exp.conf);sensor.fixture_target=pid
    return sensor


def feedback_trials(q,exp,destination):
    rows=[]
    for index,(pid,lip,side_type) in enumerate((("P2_C1:shell:r00:s1_0",1,"left"),("P2_C2:shell:r02:s1_0",2,"right"))):
        col=pid.split(":")[0]
        if index==0:
            initial=["P2_C1::column_view_0003_01",pid+"@near"]
        else:
            initial=["P2_C2::column_view_0021_00","P2_C2::column_view_0021_01"]
        side=pid+"@"+side_type
        check(all(exp.panel[a]["patch"]==pid and exp.panel[a]["recipe"][2][0]==7 and
                  0<exp.panel[a]["recipe"][2][lip]<7 for a in initial),"paired geometry registration")
        check(exp.panel[side]["recipe"][2][lip]==7,"registered resolving view")
        other=min((a for a,r in exp.panel.items() if r["column"]==col and r["patch"]!=pid and r["view"] in ("near","base")),
                  key=lambda a:(exp.distance[exp.panel[initial[0]]["node"],exp.panel[a]["node"]],a))
        first_detail=None
        for case,physical_lip in (("blocked",lip),("cue",0)):
            ep=Episode(exp,fixture(exp,pid,physical_lip),"declared","active_adaptive")
            choices=[]
            def backend(st, purpose):
                labels=sorted((x["action_id"] for x in st["offers"]),reverse=bool(index))
                aid,detail=choose_grounded_camera(q,purpose,st,labels)
                choices.append(detail)
                return {"action_id":aid}
            if first_detail is None:
                check(ep.step(lambda s:backend(s,col+"_initial"),restrict=initial,columns={col}),"initial delivery")
                first_detail=choices[0]
                first_duration=ep.events[0]["decision_s"]
            else:
                ep.timing["inference_s"]+=first_duration
                check(ep.step(lambda st:{"action_id":first_detail["action"]},restrict=initial,columns={col}),"paired initial delivery")
                choices.append(dict(first_detail,shared_first=True))
            report=ep.events[0]["report"]
            check(report["exposure"]=="seen" and report["shape"]==("unassessed" if case=="blocked" else "cue"),"expected feedback")
            menu=[side,other]
            state=ep.public_state(restrict=menu,columns={col})
            check(ep.step(lambda s:backend(s,col+"_"+case),restrict=menu,columns={col}),"feedback delivery")
            expect=side if case=="blocked" else other
            last=choices[-1];event=ep.events[-1]
            matched=event["action"]==expect
            ctrl=Episode(exp,fixture(exp,pid,physical_lip),"declared","active_adaptive")
            check(ctrl.step(lambda st:{"action_id":first_detail["action"]},restrict=initial,columns={col}),"control first")
            check(ctrl.step(restrict=menu,columns={col}),"rule second action")
            permutation=None
            if (index,case) in ((0,"blocked"),(1,"cue")):
                _,permutation=choose_grounded_camera(q,col+"_permuted_"+case,state,list(reversed(last["offered"])))
            if case=="blocked" and matched:
                check(event["patch"]==pid and event["report"]["shape"]=="cue","resolved action did not yield direct clue")
            row=dict(column=col,site=pid,case=case,first_shape=report["shape"],raw_match=last["raw_action"]==expect,
                actual_match=matched,override=last["fallback"],second_shape=event["report"]["shape"],expected=expect,
                second=event["action"],rule=ctrl.events[-1]["action"],rule_match=ctrl.events[-1]["action"]==expect,
                phys_s=ep.run.now,effective_s=ep.elapsed(),decision_s=ep.timing["inference_s"],
                rule_phys_s=ctrl.run.now,rule_s=ctrl.elapsed(),
                permutation_raw_match=permutation["raw_action"]==expect if permutation else None,
                permutation_actual_match=permutation["action"]==expect if permutation else None)
            write(destination/(col+"_"+case+".json.gz"),dict(summary=row,choices=choices,state=state,events=ep.events,
                 control_events=ctrl.events,permutation=permutation))
            rows.append(row)
    return rows


def main():
    for name,h in load(PACKAGE/"B2_freeze.json").items():
        check(sha(PACKAGE/name)==h,"B2 freeze mismatch: "+name)
    sys.path[:0]=[str(MODEL/"python-cu124"),str(MODEL/"python")]
    verified=load(PREVIOUS/"gpu_setup_1795271730213073390.json")
    for name,(size,h) in verified["files"].items():
        check((MODEL/name).stat().st_size==size and sha(MODEL/name)==h,"weight identity")
    exp,_,_=make_experiment()
    DIR.mkdir(exist_ok=True,parents=True)
    q=LocalQwen(MODEL/"qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",DIR/"receipts",limit=12)
    jobs=task_trials(q,DIR)
    cases=feedback_trials(q,exp,DIR)
    receipts=[load(p) for p in sorted(q.dir.glob("request-*.json"))]
    check(len(receipts)==12 and all(r["status"]=="OK" for r in receipts),"missing real GPU calls")
    write(DIR/"summary.json",dict(tasks=jobs,feedback=cases,model=q.meta,request_count=len(receipts),
        translation_pass=all(r["compiled"]==r["expected"] for r in jobs),
        feedback_system_pass=all(r["actual_match"] and r["permutation_actual_match"] is not False for r in cases),
        raw_feedback_pass=all(r["raw_match"] and r["permutation_raw_match"] is not False for r in cases),
        cold_s=q.load_s,median_s=statistics.median(r["service_s"] for r in receipts),
        median_action_s=statistics.median(r["service_s"] for r in receipts[4:]),
        external_api_cost_CNY=0,total_service_s=sum(r["service_s"] for r in receipts)))


if __name__=="__main__":
    main()
