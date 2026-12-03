"""One genuine execution loop. Policies receive a projection; evaluation truth is never in that projection."""
from collections import Counter, defaultdict
from functools import lru_cache
from time import perf_counter
import numpy as np
from study import *
from forensics.inference.h5_prior_trust import ColumnPriorTrust, SiteFactors
from forensics.inference.h5_surface_evidence import SurfaceChannel, SurfaceReport
from forensics.inference.h5_view_evidence import B_MASK
from forensics.policies.h5_active_inspection import coverage_gate, rule_choice, invoke_decider
from forensics.policies.h5_view_allocation import as_recipe
from forensics.sim.h5_view_inspection import Inspection


class Forecast:
    def __init__(self,ch):
        self.ch=ch;self.start=ch.initial(.5)

    @lru_cache(maxsize=30000)
    def conditional(self,recipe,history):
        factors=SiteFactors()
        for r,o in history:factors.include(self.ch,r,o)
        labels,law=self.ch.law(recipe);m=self.start*factors.values
        empty=m*(~B_MASK);damaged=m*B_MASK
        pp0=law@(empty/empty.sum());pp1=law@(damaged/damaged.sum())
        valid=np.array([s.shape!="unassessed" for s in labels]);cue=np.array([s.shape=="cue" for s in labels])
        return (float(pp0[valid].sum()),float(pp1[valid].sum()),float(pp1[cue].sum()),float(abs(pp1-pp0).sum()/2))


class Experiment:
    def __init__(self,geom):
        self.g,self.conf,self.priors,self.panel,self.distance=geom
        self.ch=SurfaceChannel.from_protocol(self.conf);self.forecast=Forecast(self.ch)
        self.default_prior=load(OLD/"prepared/public_prior.json")
        self.targets={c:{r["patch"] for r in self.panel.values() if r["column"]==c} for c in COLS}


class Episode:
    def __init__(self,exp,sensor,map_name,arm,budget=240.):
        self.exp=exp;self.arm=arm;self.budget=budget
        self.run=Inspection(exp.g,sensor,exp.default_prior,exp.conf,"B",budget)
        self.beliefs={c:ColumnPriorTrust(maps(exp.priors[c],map_name),exp.priors[c]["area"],exp.ch) for c in COLS}
        self.snap={c:b.snapshot(include_branches=True) for c,b in self.beliefs.items()}
        self.observed=defaultdict(list);self.visits=defaultdict(list);self.latest=None
        self.attempted=set();self.timing=Counter();self.events=[];self.stop_reason=None
        self.limit_steps={}
        self.record_prefix()

    def packed(self):
        return {c:{m:{"any":s[m]["any"],"trust":s[m]["trust"],"patch":s[m]["patch"].tolist()}
                      for m in ("fixed","adaptive")} for c,s in self.snap.items()}

    def record_prefix(self):
        t=self.elapsed()
        if t<=self.budget:
            snap=self.packed()
            for T in PRO["checkpoints_s"]:
                if t<=T:self.limit_steps[str(T)]=dict(steps=len(self.events),wall_adjusted_s=t,sim_s=self.run.now,belief=snap)

    def elapsed(self):
        return self.run.now + sum(self.timing[k] for k in ("prepare_s","inference_s","validation_s","update_s"))

    def public_state(self,*,restrict=None,arm=None,columns=None):
        x=self.exp;strategy=arm or self.arm;offers=[];remaining=self.budget-self.elapsed()
        for a in (restrict if restrict is not None else x.panel):
            z=x.panel[a];p=z["patch"];c=z["column"]
            if columns and c not in columns:continue
            cost=x.distance[self.run.node,z["node"]]+z["fixed_s"]
            if cost>remaining or self.run.attempts[a]>=x.conf["max_action_occurrences"]:continue
            if self.run.pose_counts["severe:"+c,z["pose"]]>=x.conf["coverage_camera_poses_limit"]:continue
            b=self.beliefs[c];i=b.positions[p];snap=self.snap[c]
            method="adaptive" if strategy in ("active_adaptive","active_masked","qwen") else "fixed"
            risk=float(snap[method]["patch"][i]);recipe=as_recipe(z["recipe"]);history=tuple(self.observed.get(p,()))
            if strategy=="active_masked":
                history=(history[-1],) if history and self.latest and self.latest["patch"]==p and self.latest["report"] is not None else ()
            f=x.forecast.conditional(recipe,history);nom=x.forecast.conditional(recipe,())
            visits=self.visits.get(p,());same=[v for v in visits if v["pose"]==z["pose"]]
            row=dict(action_id=a,column=c,patch=p,view=z["view"],pose=z["pose"],cost_s=cost,
                     route_rank=z["route_rank"],risk=risk,trust=snap[method]["trust"],inspected=bool(visits),shape_assessed=p in b.assessed,
                     nominal_readable=(nom[0]+nom[1])/2,readable=(1-risk)*f[0]+risk*f[1],cue_if_buckled=f[2],
                     predictive_tv=float(abs(snap["branches"]["structural"][i]-snap["branches"]["fallback"][i])*f[3]))
            if strategy!="active_masked":
                row["attempts_on_action"]=self.run.attempts[a]
                row["memory"]=dict(same_pose_visits=len(same),
                    same_pose_without_shape=bool(same and all(v["shape"]=="unassessed" for v in same)),
                    exposed_without_shape=any(v["exposure"]=="seen" and v["shape"]=="unassessed" for v in visits),
                    sources=[v["capture"] for v in visits],views=[v["view"] for v in visits],
                    failed=[v["capture"] for v in visits if not v["success"]])
            offers.append(row)
        offers=coverage_gate(offers,self.attempted)
        return dict(version="p2.public_decision.v1",position=self.run.node,remaining_s=max(0.,remaining),
                    task="locate qualified buckling clues; preserve unassessed obligations",
                    coverage={c:dict(attempted=len(self.exp.targets[c]&self.attempted),
                        shape_assessed=len(self.beliefs[c].assessed),registered=len(self.exp.targets[c])) for c in COLS if not columns or c in columns},
                    latest=self.latest,offers=offers)

    def step(self,backend=None,*,restrict=None,columns=None,save_state=False):
        begin=perf_counter();state=self.public_state(restrict=restrict,columns=columns)
        self.timing["prepare_s"]+=perf_counter()-begin
        if not state["offers"]:
            self.stop_reason="no_affordable_or_legal_action";return False
        choose=backend or (lambda public:dict(action_id=rule_choice(public,self.arm)))
        aid,infer,validate=invoke_decider(state,choose)
        self.timing["inference_s"]+=infer;self.timing["validation_s"]+=validate
        item=self.exp.panel[aid];p=item["patch"];c=item["column"]
        if self.elapsed()+item["fixed_s"]+self.exp.distance[self.run.node,item["node"]]>self.budget:
            self.stop_reason="decision_used_remaining_budget";return False
        start=perf_counter();success=self.run.execute(aid,"public_policy")
        check(success is not None,"policy rejected at actual execution")
        raw=self.run.events[-1];sim_wall=perf_counter()-start;self.timing["simulator_host_s"]+=sim_wall
        t=perf_counter();selected=[r for r in raw["readings"] if r[0]==p]
        check(len(selected)==int(success),"wrong designated-target cardinality")
        recipe=as_recipe(item["recipe"]);wire=selected[0][2] if success else None
        if selected:check(as_recipe(selected[0][1])==recipe,"acquired pose differs from public contract")
        report=SurfaceReport.from_wire(wire) if success else None;root=raw["root"]
        self.beliefs[c].apply(root,p,recipe,report)
        self.snap[c]=self.beliefs[c].snapshot(include_branches=True)
        if report:self.observed[p].append((recipe,report))
        self.visits[p].append(dict(pose=item["pose"],view=item["view"],capture=root,success=success,
            exposure=report.exposure if report else None,shape=report.shape if report else "unassessed"))
        self.attempted.add(p);self.latest=dict(capture=root,patch=p,action=aid,success=success,report=wire)
        update=perf_counter()-t;self.timing["update_s"]+=update
        e=dict(**self.latest,src=raw["src"],dst=raw["dst"],fees=raw["fees"],physical_s=self.run.now,
               effective_s=self.elapsed(),timing=dict(self.timing),decision_s=infer,update_s=update,
               offered=len(state["offers"]),offered_ids=[o["action_id"] for o in state["offers"]])
        if save_state:e["state"]=state
        self.events.append(e);self.record_prefix()
        return True

    def finish(self):
        while self.step():pass
        return dict(events=self.events,checkpoints=self.limit_steps,timing=dict(self.timing),
                    sim_s=self.run.now,effective_s=self.elapsed(),stop=self.stop_reason)
