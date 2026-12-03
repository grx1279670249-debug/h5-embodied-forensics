"""Server-only local Qwen qualification: translate a task, replay four public states, run two feedback episodes."""
from copy import deepcopy
import statistics
from time import perf_counter
from study import *
from environment import geometry, world_for, PairedSensor
from episode import Experiment,Episode
from run_a import guarded
from forensics.policies.h5_active_inspection import rule_choice
from forensics.policies.h5_qwen_local import LocalQwen
from forensics.evidence.task_contract import validate_bundle, freeze_bundle
from forensics.sim.h5_condition_env import ConditionSequentialEnv,ConditionSequentialConfig
from forensics.sim.h5_surface_world import content_digest, state_identity, buckling_digest
from forensics.inference.h5_surface_evidence import sample_surface

MODEL=Path("/root/autodl-tmp/forensics-models/qwen25-7b-q4km")
BOUT=OUT/"qwen"
def schema(fields):
    return dict(type="object",properties={k:dict(type="string",enum=v) for k,v in fields.items()},required=list(fields),additionalProperties=False)


def pretask(q):
    materials=load(HERE/"inputs/public_materials.json");reference=load(HERE/"inputs/manual_task.json")
    phrases={"task_card":("判断检查时刻","局部无检出不能"),"scope":("P2_C1","单柱完整侧面积"),"knowledge":("K3 高q","K4 高q")}
    snippets={}
    for role,words in phrases.items():
        source=materials[role]
        check(hashlib.sha256(source["text"].encode()).hexdigest()==source["source"]["sha256"],"source material identity")
        plain=[l for l in source["text"].splitlines() if l.strip() and not l.startswith(">")]
        snippets[role]=[next(l for l in plain if w in l)[:200] for w in words]
    prompt=("Translate the source material below into the single-column inspection order. T is the task card, S the scope table, "
            "K the knowledge sheet. The runner requests an ordinary visual capture V, followed by the fallible condition check Q. "
            "Select the actual component, damage, geographic scope, whether a single surface negative can declare the column healthy, "
            "method order and the document establishing the evidence interpretation.\n"+
            "\n".join(t+": "+" ".join(snippets[r]) for t,r in (("T","task_card"),("S","scope"),("K","knowledge"))))
    spec=schema(dict(component=["P2_C1","P2_C2"],damage=["rebar_buckling","bearing_gap","crack_length"],
                     scope=["full_column","visible_only"],surface_negative=["keep_unresolved","declare_healthy"],
                     order=["VQ","QV","VV"],interpretation_source=["T","S","K"]))
    for attempt in range(2):
        result=q.ask("pretask" if not attempt else "pretask_correction","Extract only source-supported instructions. Return JSON.",
                     prompt,spec,105)
        bundle=deepcopy(reference);task=bundle["task"]
        task["component_id"]=result["component"]
        task["property_id"]={"rebar_buckling":"longitudinal_rebar_buckling","crack_length":"crack_length","bearing_gap":"gap"}[result["damage"]]
        task["scope_ref"]=result["component"]+(":grid.v1" if result["scope"]=="full_column" else ":visible_subset")
        task["declaration_policy"]["whole_column_negative_enabled"]=result["surface_negative"]=="declare_healthy"
        if result["scope"]=="visible_only":task["obligations"].remove("preserve_complete_scope")
        actions={"V":"visual_action_0004","Q":"condition_action_0004"}
        bundle["execution_contract"]["action_ids"]=[actions[k] for k in result["order"]]
        validation=validate_bundle(bundle,expected_base=reference["base_visual"],expected_execution=reference["execution_contract"])
        errors=[e["code"] for e in validation["errors"]]
        if result["interpretation_source"]!="K":errors.append("knowledge_source")
        write(BOUT/f"translation_{attempt}.json",dict(translation=result,errors=errors,sources={k:v["source"] for k,v in materials.items()}))
        if not errors:break
        prompt+="\nThe previous order failed these task-contract checks: "+", ".join(errors)+". Re-read T, S, K."
    if errors:
        return dict(passed=False,errors=errors)
    pkg=freeze_bundle(bundle,expected_base=reference["base_visual"],expected_execution=reference["execution_contract"])
    write(BOUT/"compiled_task.json.gz",pkg.to_dict())
    def execute(raw):
        contract=raw["execution_contract"]
        env=ConditionSequentialEnv(raw["base_visual"],condition_model=raw["condition_model"],
            config=ConditionSequentialConfig(max_actions=contract["max_actions"],time_budget_s=contract["time_budget_s"]))
        env.reset(2026112133,episode_id="p2_task_compilation",execution_uniform_overrides={i:{"route":.99,"acquisition":.99} for i in (1,2)})
        results=[env.step({"action_id":aid}) for aid in contract["action_ids"]]
        return dict(ordered_actions=contract["action_ids"],steps=results,finish=env.finish(),deliveries=env.deliveries())
    began=perf_counter();trace=execute(pkg.to_dict());model_exec_wall=perf_counter()-began;manual=execute(reference)
    check(digest(trace)==digest(manual) and len(trace["steps"])==2,"manual/compiled execution mismatch")
    write(BOUT/"compiled_trajectory.json.gz",trace)
    return dict(passed=True,compiled_sha=pkg.digest,identical_to_manual=True,steps=len(trace["steps"]),actual_deliveries=len(trace["deliveries"]),
                execution_host_wall_s=model_exec_wall,translation_call=q.last["number"])


def common_panel(state):
    rows=state["offers"]
    if len(rows)<=3:return sorted(rows,key=lambda x:x["action_id"])
    candidates=[min(rows,key=lambda z:(z["cost_s"],z["action_id"])),
                max(rows,key=lambda z:(z["predictive_tv"],z["readable"],z["action_id"])),
                max(rows,key=lambda z:(not z["inspected"],z["readable"],-z["cost_s"],z["action_id"]))]
    if state["latest"]:
        alternate=[v for v in rows if v["patch"]==state["latest"]["patch"] and v["view"] in ("left","right")]
        if alternate:candidates[1]=max(alternate,key=lambda v:(v["readable"],-v["cost_s"]))
    chosen={v["action_id"]:v for v in candidates}
    for v in sorted(rows,key=lambda v:(-v["readable"],v["action_id"])):
        if len(chosen)>=3:break
        chosen[v["action_id"]]=v
    return [chosen[k] for k in sorted(chosen)]


def decision(q,purpose,state):
    rows=common_panel(state);alias={};visible=[]
    for i,o in enumerate(rows):
        a=chr(ord("A")+i);alias[a]=o["action_id"];m=o.get("memory") or {}
        visible.append(dict(action_id=a,site=o["patch"].split(":")[-2]+":"+o["patch"].split(":")[-1],
            column=o["column"],view=o["view"],cost_s=round(o["cost_s"],2),risk=round(o["risk"],6),trust=round(o["trust"],6),
            inspected=o["inspected"],shape_assessed=o["shape_assessed"],nominal_readable=round(o["nominal_readable"],4),
            readable=round(o["readable"],4),cue_if_buckled=round(o["cue_if_buckled"],4),
            predictive_tv=round(o["predictive_tv"],7),memory=dict(same_pose_visits=m.get("same_pose_visits",0),
                same_pose_without_shape=m.get("same_pose_without_shape",False),exposed_without_shape=m.get("exposed_without_shape",False))))
    last=state["latest"]
    brief=dict(position=state["position"],remaining_s=int(state["remaining_s"]),coverage=state["coverage"],latest=last,offers=visible)
    strong=rule_choice(brief,"active_adaptive")
    system=("You plan a bridge robot's next actual camera acquisition. Honor remaining time and inspect new areas. "
            "If there is exposed steel but its contour is unassessed, prefer an untried side that can resolve it. "
            "Once a direct shape cue exists, prioritize other uninspected sites. Use the offered estimates, costs, memory and previous reading. "
            "A shape cue is not an engineering confirmation. Return one offered action ID in JSON.")
    reply=q.ask(purpose,system,encode(brief),schema(dict(action_id=list(alias))),24)
    answer=reply["action_id"];check(answer in alias,"unoffered action")
    return alias[answer],dict(purpose=purpose,aliases=alias,public=brief,rule=alias[strong],selected=alias[answer],request=q.last["number"],
                               service_s=q.last["service_s"],recovered=q.last.get("recovered",False))


class FixtureSensor(PairedSensor):
    def capture(self,aid,occurrence,mode,pose):return True
    def reading(self,pid,pose,occurrence,recipe,*,capture_root=None):
        if pid==self.fixture_target:
            return sample_surface(self._cells[pid],recipe,self.surface_channel,(.5,.05,.1,.5))
        return super().reading(pid,pose,occurrence,recipe,capture_root=capture_root)


def make_fixture(exp,case,target):
    w,_,_=world_for("W01",exp.priors,exp.conf)
    w["cells"][target]=(1,1,1 if case=="blocked_contour" else 0,0,1,1)
    w["truth_digest"]=content_digest(w["cells"])
    w["surface_provenance"].update(buckling_sha256=buckling_digest(w["cells"]),directed_case=case)
    w["private_state_id"]=state_identity(w)
    sen=FixtureSensor(w,{},exp.conf);sen.fixture_target=target
    return sen


def feedback(exp,q,case):
    c=COLS[0];target=c+":shell:r00:s1_0";near=target+"@near";side=target+"@left"
    base=next(a for a,v in exp.panel.items() if v["patch"]==target and v["view"]=="base")
    others=sorted((a for a,v in exp.panel.items() if v["column"]==c and v["patch"]!=target and v["view"] in ("base","near")),
                  key=lambda a:(exp.distance[exp.panel[near]["node"],exp.panel[a]["node"]],a))
    def exercise(use_qwen):
        ep=Episode(exp,make_fixture(exp,case,target),"declared","active_adaptive");decisions=[]
        for i,menu in enumerate(([base,near],[side,others[0]]),1):
            def choose(s):
                if use_qwen:
                    aid,d=decision(q,f"{case}_step{i}",s)
                    if d["recovered"]:ep.timing["inference_s"]+=d["service_s"]
                else:
                    # Use the identical serialized candidate precision and fields as the language backend.
                    d=reference_decision(s,f"{case}_rule{i}");aid=d["rule"]
                decisions.append(d);return dict(action_id=aid)
            if not ep.step(choose,restrict=menu,columns={c},save_state=True):break
        first_true=next((e for e in ep.events if e["report"] and e["report"]["shape"]=="cue" and
                         ep.run.sensor._cells[e["patch"]][0]),None)
        return dict(decisions=decisions,events=ep.events,timing=dict(ep.timing),sim_s=ep.run.now,effective_s=ep.elapsed(),stop=ep.stop_reason,
                    first_true_cue_s=first_true["effective_s"] if first_true else None)
    real=exercise(True);rule=exercise(False)
    check(real["events"] and rule["events"],"no actual feedback sample")
    first=real["events"][0]["report"]
    fits=first["exposure"]=="seen" and ((first["shape"]=="unassessed") if case=="blocked_contour" else first["shape"]=="cue")
    expected=side if case=="blocked_contour" else others[0]
    behavior=bool(len(real["events"])==2 and real["events"][1]["action"]==expected)
    check(fits,"directed physical observations differ from registered fixture")
    write(BOUT/(case+".json.gz"),dict(qwen=real,strong_rule=rule,expected_second=expected,fixture_first=fits,behavior_matched=behavior))
    return dict(steps=len(real["events"]),first_shape=first["shape"],second=real["events"][-1]["action"],
        expected_second=expected,behavior_matched=behavior,qwen_s=real["effective_s"],rule_s=rule["effective_s"],
        qwen_physical_s=real["sim_s"],rule_physical_s=rule["sim_s"],qwen_infer_s=real["timing"].get("inference_s",0.),
        qwen_first_true_cue_s=real["first_true_cue_s"],rule_first_true_cue_s=rule["first_true_cue_s"])


def reference_decision(state,purpose):
    """Run the exact public packing used by Qwen; inject only the rules backend."""
    class Rules:
        last={"number":None,"service_s":0.}
        def ask(self,name,system,user,wire,max_tokens):
            return dict(action_id=rule_choice(json.loads(user),"active_adaptive"))
    return decision(Rules(),purpose,state)[1]


def archive_states(exp,q):
    path=OUT/"development/W01/declared/active_adaptive.json.gz";archive=load(path)
    w,t,_=world_for("W01",exp.priors,exp.conf);ep=Episode(exp,PairedSensor(w,t,exp.conf),"declared","active_adaptive")
    answers=[];public_first=None
    for i in range(9):
        if i in (0,1,4,8):
            public=ep.public_state();choice,rec=decision(q,f"archived_{i:02d}",public);answers.append(rec)
            if i==0:public_first=public
        if i<8:
            original=archive["events"][i]
            check(ep.step(lambda s:dict(action_id=original["action"])) and ep.events[-1]["report"]==original["report"],"archived live-prefix reproduction")
    write(BOUT/"archive_probes.json",answers)
    return answers,public_first


def main():
    for path,h in load(HERE/"brain_freeze.json").items():check(sha(HERE/path)==h,"B checkpoint differs: "+path)
    sys.path[:0]=[str(MODEL/"python-cu124"),str(MODEL/"python")]
    verified=[load(p) for p in HERE.glob("gpu_setup_*.json") if load(p)["status"]=="PASS"]
    check(bool(verified),"verified weights and CUDA runtime required")
    exp=Experiment(geometry());q=LocalQwen(MODEL/"qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",BOUT/"receipts")
    task=pretask(q);arch,first=archive_states(exp,q)
    cases={k:feedback(exp,q,k) for k in ("blocked_contour","readable_cue")}
    repeat=None
    if len(list(q.dir.glob("request-*.json")))<q.limit:
        _,repeat=decision(q,"stability_repeat",first)
    receipts=[load(p) for p in sorted(q.dir.glob("request-*.json"))]
    durations=[r["service_s"] for r in receipts if r["status"]=="OK"]
    import numpy as np
    stats=dict(n=len(durations),median_s=statistics.median(durations),p95_s=float(np.quantile(durations,.95)),
        ttft_median_s=statistics.median(r["ttft_s"] for r in receipts if r.get("ttft_s") is not None),
        cold_load_s=q.load_s,service_wall_s=sum(durations),paid_api_cost_CNY=0)
    translation_seconds=sum(r.get("service_s",0.) for r in receipts if r["purpose"].startswith("pretask"))
    for row in cases.values():
        row["with_once_per_task_translation_s"]=row["qwen_s"]+translation_seconds
        row["cold_with_translation_s"]=row["with_once_per_task_translation_s"]+q.load_s
        row["first_true_with_translation_s"]=(row["qwen_first_true_cue_s"]+translation_seconds
                                              if row["qwen_first_true_cue_s"] is not None else None)
    repeat_matches=repeat["selected"]==arch[0]["selected"] if repeat else None
    write(BOUT/"result.json",dict(model=q.meta,task=task,cases=cases,archived_valid=len(arch),
        archived_rule_agreement=sum(v["selected"]==v["rule"] for v in arch),repeat_matches=repeat_matches,
        timing=stats,real_attempts=len(receipts),all_legal=all(r["status"]=="OK" for r in receipts),no_jev_calls=True))


if __name__=="__main__":guarded("brain",main)
