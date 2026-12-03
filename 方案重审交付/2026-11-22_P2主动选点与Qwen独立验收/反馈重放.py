"""Replay archived model outputs through the real validators and simulator, without loading an LLM."""
import json,os,sys
from pathlib import Path

pkg=Path(os.environ["P2_AUDIT_PACKAGE"])
sys.path.insert(0,str(pkg))
import brain
from environment import world_for, PairedSensor
from episode import Episode
from forensics.policies.h5_active_inspection import invoke_decider,rule_choice


class ReceiptReplies:
    def __init__(self):
        self.rows={r["purpose"]:r for f in sorted((pkg/"artifacts/qwen/receipts").glob("*.json"))
                   for r in [json.loads(f.read_text())]}
        self.comparisons=[]
    def ask(self,purpose,system,user,schema,max_tokens):
        receipt=self.rows[purpose]
        head=f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
        end="<|im_end|>\n<|im_start|>assistant\n"
        assert receipt["prompt"].startswith(head) and receipt["prompt"].endswith(end)
        original=receipt["prompt"][len(head):-len(end)]
        exact=original==user;delta=None
        if not exact:
            actual,archived=json.loads(user),json.loads(original)
            delta=actual.pop("remaining_s")-archived.pop("remaining_s")
            assert archived==actual and abs(delta)<=1
        assert schema==receipt["schema"] and receipt["max_tokens"]==max_tokens
        answer=json.loads(receipt["raw"]);assert answer==receipt["response"]
        self.last=dict(receipt,recovered=True)
        self.comparisons.append(dict(purpose=purpose,exact_prompt=exact,clock_rounding_s=delta))
        return answer


def main():
    brain.BOUT=pkg/"audit_offline_replay";model=ReceiptReplies()
    exp=brain.Experiment(brain.geometry());translation=brain.pretask(model)
    probes,initial=brain.archive_states(exp,model)
    cases={c:brain.feedback(exp,model,c) for c in ("blocked_contour","readable_cue")}
    _,repeat=brain.decision(model,"stability_repeat",initial)
    assert not translation["passed"] and repeat["selected"]==probes[0]["selected"]
    bycase={}
    for name in cases:
        here=brain.load(brain.BOUT/(name+".json.gz"));archive=brain.load(pkg/"artifacts/qwen"/(name+".json.gz"))
        checks=[]
        for who in ("qwen","strong_rule"):
            for a,b in zip(here[who]["events"],archive[who]["events"],strict=True):
                assert all(a[k]==b[k] for k in ("action","patch","report","success","src","dst","fees","capture"))
                checks.append([who,a["action"],a["report"]["shape"]])
        # Reproduce Qwen's first action and then execute the specified alternative from that exact state.
        old=archive["qwen"]["events"];target=old[0]["patch"];expected=archive["expected_second"]
        sandbox=Episode(exp,brain.make_fixture(exp,name,target),"declared","active_adaptive")
        for aid,event in ((old[0]["action"],old[0]),(expected,old[1])):
            assert sandbox.step(lambda state:dict(action_id=aid),restrict=event["offered_ids"],columns={"P2_C1"})
        assert sandbox.events[0]["report"]==old[0]["report"]
        bycase[name]=dict(reproduced_actions=checks,expected_second=expected,
                          qwen_second=old[1]["action"],qwen_second_report=old[1]["report"],
                          alternative_report=sandbox.events[1]["report"],alternative_physical_s=sandbox.run.now,
                          qwen_physical_s=old[1]["physical_s"])
    # Check that the policy can run with the private sensor completely unavailable at decision time.
    class Sealed:
        def __getattr__(self,k):raise RuntimeError("private sensor access: "+k)
    w,t,_=world_for("W01",exp.priors,exp.conf);real=PairedSensor(w,t,exp.conf)
    ep=Episode(exp,real,"declared","active_adaptive")
    replay=brain.load(pkg/"artifacts/development/W01/declared/active_adaptive.json.gz")["events"]
    cases_checked=0
    for i in range(9):
        if i in (0,1,4,8):
            a=ep.public_state();masked=ep.public_state(arm="active_masked")
            assert [o["action_id"] for o in a["offers"]]==[o["action_id"] for o in masked["offers"]]
            assert all("memory" in o for o in a["offers"]) and all("memory" not in o and "attempts_on_action" not in o for o in masked["offers"])
            ep.run.sensor=Sealed()
            assert a==ep.public_state() and masked==ep.public_state(arm="active_masked")
            assert rule_choice(a,"active_adaptive") in {o["action_id"] for o in a["offers"]}
            try:invoke_decider(a,lambda state:dict(action_id="unoffered"))
            except ValueError: pass
            else:raise ValueError("invalid choice passed")
            ep.run.sensor=real;cases_checked+=1
        if i<8:assert ep.step(lambda s:dict(action_id=replay[i]["action"]))
    brain.write(pkg/"audit_receipt_replay.json",dict(new_model_calls=0,translation=translation,probes=len(probes),
                receipt_comparisons=model.comparisons,feedback=bycase,public_sensor_isolation_states=cases_checked))
    print("Archived model responses replayed",len(model.comparisons),"; public/private isolation states",cases_checked)


if __name__=="__main__":main()
