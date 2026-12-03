"""Exercise the typed adapter and paired feedback fixtures without issuing a model request."""
import json,os,time
import brain
from forensics.policies.h5_active_inspection import rule_choice


class DeterministicFixture:
    last={"number":None,"service_s":0.,"recovered":False}
    def ask(self,name,system,user,wire,max_tokens):
        if "component" in wire["properties"]:
            return dict(component="P2_C1",damage="rebar_buckling",scope="full_column",surface_negative="keep_unresolved",
                        order="VQ",interpretation_source="K")
        return dict(action_id=rule_choice(json.loads(user),"active_adaptive"))


if __name__=="__main__":
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});t=time.process_time()
    brain.BOUT=brain.HERE/"offline_contract";q=DeterministicFixture();x=brain.Experiment(brain.geometry())
    task=brain.pretask(q);cases={k:brain.feedback(x,q,k) for k in ("blocked_contour","readable_cue")}
    brain.write(brain.BOUT/"verification.json",dict(cpu_s=time.process_time()-t,cases=cases,task=task,
               real_model_calls=0,kind="deterministic contract test"))
    print(task,cases)
