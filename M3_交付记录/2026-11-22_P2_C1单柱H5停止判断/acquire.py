"""Deterministic physical route with a public, conditional offer of one side view per site."""
from collections import defaultdict
from time import perf_counter

from stop_common import BUDGET,COLUMN,PairedSensor,check
from forensics.sim.h5_view_inspection import Inspection
from forensics.policies.h5_active_inspection import action_score
from forensics.policies.h5_view_allocation import as_recipe
from forensics.inference.h5_prior_trust import SiteFactors
from forensics.inference.h5_surface_evidence import SurfaceReport


class Collector:
    def __init__(self,exp,world):
        initialized=perf_counter()
        self.exp=exp
        self.panel={aid:r for aid,r in exp.panel.items() if r["column"]==COLUMN}
        conf=dict(exp.conf,work_order={"severe:"+COLUMN:sorted(self.panel)})
        self.run=Inspection(exp.g,PairedSensor(world,{},conf),exp.default_prior,conf,"B",BUDGET)
        self.nominal={}
        for aid,row in self.panel.items():
            f=exp.forecast.conditional(as_recipe(row["recipe"]),())
            self.nominal[aid]=(f[0]+f[1])/2
        self.history=defaultdict(list)
        self.visits=defaultdict(set)
        self.assessed=set();self.triggered=set()
        self.pending=None
        self.events=[]
        self.common_compute=perf_counter()-initialized
        self.end_reason=None
        self.end_clock=None
        self.unavailable_reviews=[]

    def side_readability(self,aid):
        row=self.panel[aid];p=row["patch"];prior=self.exp.priors[COLUMN]
        share=prior["area"][p]/sum(prior["area"].values())
        prob=(prior["structural"][p]+share/(1+share))/2
        factors=SiteFactors()
        history=tuple(self.history[p])
        for recipe,reading in history:
            factors.include(self.exp.ch,recipe,reading)
        l0,l1=factors.conditional(self.exp.ch)
        posterior=prob*l1/((1-prob)*l0+prob*l1)
        f=self.exp.forecast.conditional(as_recipe(row["recipe"]),history)
        return (1-posterior)*f[0]+posterior*f[1]

    def choose(self,available_s):
        offers=[]
        legal_without_cost=0
        if len(self.run.events)>=self.exp.conf["slot_limit"]:
            return None,"transferred",0.
        for aid,r in self.panel.items():
            if self.run.attempts[aid]>=self.exp.conf["max_action_occurrences"]:
                continue
            if self.run.pose_counts["severe:"+COLUMN,r["pose"]]>=self.exp.conf["coverage_camera_poses_limit"]:
                continue
            legal_without_cost+=1
            cost=self.exp.distance[self.run.node,r["node"]]+r["fixed_s"]
            if cost<=available_s:
                offers.append((aid,cost))
        if not offers:
            return None,("budget" if legal_without_cost else "transferred"),0.
        if self.pending:
            patch,root=self.pending
            sides=[(a,c) for a,c in offers if self.panel[a]["patch"]==patch and
                   self.panel[a]["view"] in ("left","right") and self.panel[a]["pose"] not in self.visits[patch]]
            self.pending=None
            if sides:
                aid,cost=min(sides,key=lambda x:(-self.side_readability(x[0]),x[1],x[0]))
                return aid,"side_after_"+root,cost
            self.unavailable_reviews.append(root)
        def score(item):
            aid,cost=item;p=self.panel[aid]["patch"]
            row=dict(cost_s=cost,nominal_readable=self.nominal[aid],shape_assessed=p in self.assessed,
                     inspected=p in self.visits)
            return -action_score(row,"coverage"),aid
        aid,cost=min(offers,key=score)
        return aid,"coverage",cost

    def step(self,extra_s=0.):
        if self.end_reason is not None:
            raise RuntimeError("collector already terminated")
        begin=perf_counter()
        start=self.run.now+self.common_compute
        aid,why,quote=self.choose(BUDGET-start)
        self.common_compute+=perf_counter()-begin
        ready=self.run.now+self.common_compute
        if aid is None or ready+extra_s+quote>BUDGET:
            self.end_reason=why if aid is None else "budget"
            self.end_clock=ready
            return None
        row=self.panel[aid];p=row["patch"]
        success=self.run.execute(aid,why)
        check(success is not None,"selected action rejected")
        raw=self.run.events[-1]
        begin=perf_counter()
        selected=[x for x in raw["readings"] if x[0]==p]
        check(len(selected)==int(success),"designated reading count")
        report=selected[0][2] if selected else None
        self.visits[p].add(row["pose"])
        if report is not None:
            recipe=as_recipe(row["recipe"])
            check(as_recipe(selected[0][1])==recipe,"actual capture geometry")
            reading=SurfaceReport.from_wire(report)
            self.history[p].append((recipe,reading))
            if reading.shape!="unassessed":self.assessed.add(p)
            if p not in self.triggered and (reading.shape=="cue" or
                    (reading.exposure=="seen" and reading.shape=="unassessed")):
                self.triggered.add(p);self.pending=(p,raw["root"])
        self.common_compute+=perf_counter()-begin
        event=dict(capture=raw["root"],action=aid,patch=p,pose=row["pose"],success=success,report=report,
                   src=raw["src"],dst=raw["dst"],fees=raw["fees"],reason=why,quote_s=quote,
                   physical_s=self.run.now,start_ready_s=ready,common_s=self.run.now+self.common_compute)
        self.events.append(event)
        return event

    def full_tape(self):
        while self.step() is not None:
            pass
        return dict(events=self.events,end_reason=self.end_reason,terminal_clock_s=self.end_clock,
            common_compute_s=self.common_compute,triggered_sites=sorted(self.triggered),
            unavailable_reviews=self.unavailable_reviews)
