"""Natural-rate evaluation is separate from deterministic counterexamples and balanced specimen fixtures."""
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
import json

import numpy as np
from stop_common import (METHODS,OUT,check,digest,load,make_stopper,public_inputs,study,write)
from forensics.evidence.h5_public_history import validate_paired_history
from forensics.inference.h5_prior_trust import SiteFactors
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.policies.h5_column_stop import IndependentFactors,decision
from forensics.policies.h5_view_allocation import as_recipe


def directed():
    panel,prior,ch=public_inputs()
    fixture=load(study.PREV/"inputs/public/fixture.json")
    pid=fixture["patch"];views=fixture["views"]
    aid=pid+"@near";side=pid+"@left"
    def event(view,root,report):
        return (root,pid,panel[aid if view=="near" else side]["pose"],views[view],report.to_wire())
    near=event("near","one",SurfaceReport(511,"seen",7,"cue"))
    again=("two",*near[1:])
    left=event("left","three",SurfaceReport(219,"seen",7,"cue"))
    clear=event("left","negative",SurfaceReport(219,"seen",7,"clear"))
    partial=event("near","partial",SurfaceReport(73,"seen",1,"unassessed"))
    absent=event("near","absent",SurfaceReport(511,"not_seen"))
    cases={}
    for method in METHODS:
        def run(seq):
            s=make_stopper(method,"declared",prior,ch)
            return [s.observe(*e) for e in seq]
        history=run([near,near,again,left,clear])
        check(history[0]==history[1],"retransmission changed proposal")
        if method=="vote":
            check(history[0] is None and history[2] is None and history[3]["support"]==["one","three"],
                  "two-pose criterion")
        else:
            check(history[0]["patch"]==pid,"eligible cue missing")
        check(history[-1]["conflicting_shape"],"dissent not retained")
        check(run([absent])[0] is None and run([partial])[0] is None,"unqualified assertion")
        blocked_then_side=run([partial,left])
        if method!="vote":
            check(blocked_then_side[-1]["support"]==["three"],"side capture attribution")
        corrupted=(near[0],*clear[1:])
        conflict=run([near,corrupted])[-1]
        check(decision(conflict,0)=="transferred","unverifiable source must transfer")
        # Same public record with two private interpretations must induce exactly the same decision.
        check(run([near,left])==run([near,left]),"same public cue history changed")
        cases[method]=dict(repeat_same_delivery=history[:2],fresh_same_pose=history[2],fresh_side=history[3],
            later_conflicting_shape=history[-1],blocked_then_side=blocked_then_side,
            concealed_clear_surface=run([absent])[0],source_integrity=conflict)
    check(abs(cases["h5"]["fresh_same_pose"]["score"]-cases["independent"]["fresh_same_pose"]["score"])>1e-6,
          "repeated shared evidence should distinguish the models")
    check(abs(cases["h5"]["repeat_same_delivery"][0]["score"]-cases["independent"]["repeat_same_delivery"][0]["score"])<1e-12,
          "single-reading likelihood differs")
    return cases


def specimen_stress():
    folder=study.PREV/"inputs"
    recipes={v:as_recipe(x) for v,x in load(folder/"public/fixture.json")["views"].items()}
    _,_,channel=public_inputs()
    @lru_cache(maxsize=16384)
    def probabilities(v1,report1,v2,report2):
        pair=[]
        for typ in (SiteFactors,IndependentFactors):
            f=typ()
            f.include(channel,recipes[v1],report1);f.include(channel,recipes[v2],report2)
            l0,l1=f.conditional(channel)
            pair.append(float(l1/(l0+l1)))
        return pair
    public=[]
    with gzip.open(folder/"public/paired_histories.jsonl.gz","rt") as f:
        for line in f:
            raw=json.loads(line);h=validate_paired_history(raw)
            first,second=h["observations"]
            p=probabilities(first["view"],SurfaceReport.from_wire(first["report"]),
                            second["view"],SurfaceReport.from_wire(second["report"]))
            public.append((digest(raw),p))
    truth=load(folder/"private/specimens.json.gz")
    groups=defaultdict(list)
    with gzip.open(folder/"private/pair_index.jsonl.gz","rt") as f:
        for i,(line,(h,p)) in enumerate(zip(f,public,strict=True)):
            idx=json.loads(line)
            check(idx["public_row"]==i and idx["public_sha256"]==h,"fixture pairing")
            y=truth[idx["sample"]]
            groups[idx["stream"]].append((idx["sample"],(p[0]-y)**2,(p[1]-y)**2))
    out={}
    for stream,rows in groups.items():
        per=defaultdict(list)
        for sid,a,b in rows:per[sid].append(b-a)
        subjects=sorted(per);values=np.array([np.mean(per[k]) for k in subjects])
        rng=np.random.default_rng(202611225)
        boots=[]
        for _ in range(20):
            selected=[np.flatnonzero([truth[k]==v for k in subjects]) for v in (0,1)]
            estimates=sum(values[rng.choice(idx,(250,len(idx)),replace=True)].sum(1) for idx in selected)/len(values)
            boots.extend(estimates.tolist())
        out[stream]=dict(subjects=len(subjects),paired_histories=len(rows),
            shared_brier=float(np.mean([r[1] for r in rows])),independent_brier=float(np.mean([r[2] for r in rows])),
            independent_minus_shared=float(values.mean()),paired_subject_ci95=np.quantile(boots,[.025,.975]).tolist())
    check(len(public)==16384 and set(out)=={"positive","independent"},"incomplete finite fixtures")
    return dict(assumed_exposure_relation=[.70,.40],local_fixture_prior=.5,groups=out,
                interpretation="balanced component stress; score is site Brier, not natural column stopping risk")


if __name__=="__main__":
    write(OUT/"directed.json",directed())
    write(OUT/"specimen_stress.json",specimen_stress())
