"""Reconstruct reference windows from public prefixes and execute the three interventions."""
import argparse
from itertools import product
import os
from pathlib import Path
import tempfile
import time

from io19 import (CAT, ROUTE, SPEC, OUT, PREP, NEW_POLICY, PKG, PARENT, OLD_CONF,
                  check, load, save, fhash, digest, eid, reference_path)
from forensics.sim.h5_view_opportunities import Access
from forensics.sim.h5_view_inspection import Inspection, ObservationService, public_prior
from forensics.policies.h5_ultrasound_quotas import CandidateQuotaAllocation, QuoteBook


class ReferenceMismatch(ValueError):
    """An original archive cannot be replayed from the matching public prefix."""


def same_reference(test, message):
    if not test:
        raise ReferenceMismatch(message)


class ArchivedReadings:
    """Release only the observed response for the requested, paid reference action."""
    def __init__(self, actions, tape):
        self.actions = actions
        self.tape = tape
        self.current = None
        self.reports = {}
        self.read_ids = set()

    def bind(self, step, action_id):
        same_reference(step < len(self.actions), "extra execution after reference end")
        event = self.actions[step]
        same_reference(event["action"] == action_id and not event["frames"], f"archived action mismatch at {step+1}")
        self.current = event
        self.reports = {r[0]:r for r in event["readings"]}
        self.read_ids.clear()

    def capture(self, aid, occurrence, mode, pose):
        event = self.current
        same_reference((event["action"],event["occ"],event["mode"],event["pose"]) ==
                       (aid,occurrence,mode,pose), "archived capture signature")
        return event["success"]

    def nonsevere(self, aid, occurrence):
        item = self.tape[aid] if occurrence == 1 else self.tape[aid]["retry"]
        same_reference(self.current["old_observation"][:2] == [item["source_capture"],item["source_sha"]],
                       "frozen external observation binding")
        return item.get("observation"), item["source_capture"], item["source_sha"]

    def reading(self, pid, pose, occurrence, recipe):
        event = self.current
        same_reference(event["pose"] == pose and event["pose_occ"] == occurrence and
                       pid in self.reports and pid not in self.read_ids, "archived reading identity")
        raw = self.reports[pid]
        same_reference((raw[1][0],raw[1][1],tuple(raw[1][2])) == recipe, "archived observation settings")
        self.read_ids.add(pid)
        return raw[2]


class TracedInspection(Inspection):
    def __init__(self, access, sensor, prior, conf, budget, factors, book):
        super().__init__(access, sensor, prior, conf, "adaptive_both", budget, frames=False)
        self.rule = CandidateQuotaAllocation(access, prior, conf, **factors)
        self.book = book
        self.windows = []
        self.reference_rule = not factors["expand"] and not factors["reserve"]

    def execute(self, aid, why):
        replay = isinstance(self.sensor, ArchivedReadings)
        if replay and self.admissible(aid):
            self.sensor.bind(len(self.events), aid)
        result = super().execute(aid, why)
        if replay and result is not None:
            # Includes all costs, times, mask/likelihood inputs, probabilities and report roots.
            same_reference(digest(self.events[-1])==digest(self.sensor.current),
                           f"archived event differs at {len(self.events)}")
        return result

    def _discretionary(self, cid, next_id):
        key, prices = self.book.quote(self, cid, next_id)
        prefix = len(self.events)
        current = self.now
        node = self.node
        context = dict(clock=current,budget=self.budget,pose_counts=self.pose_counts)
        choice, record = self.rule.select(cid,self.evidence,context,self.book,prices)
        if self.reference_rule:
            def available(aid):
                if not self.admissible(aid):
                    return False
                return next_id is None or self.now+self.bound(aid)+self.bound(next_id,self.g.details(aid)["node"])<=self.budget+1e-8
            def quote(aid):
                outbound = self.bound(aid)
                if next_id is None:
                    return outbound
                return max(self.fixed(aid),outbound+self.bound(next_id,self.g.details(aid)["node"])-self.bound(next_id))
            original = self.rule.choose(cid, self.evidence, available, quote, self.cue_actions)
            check(original == choice, "original frozen allocation and traced reference differ")
        record.update(index=len(self.windows)+1,after_step=prefix,column=cid,clock_s=current,
                      remaining_s=self.budget-current,node=node,next_action=next_id,quotes=key,execution=None)
        if choice is not None:
            result = self.execute(choice["action"],choice)
            check(result is not None, "selected action failed nominal admissibility")
            self.rule.accept(choice)
            event = self.events[-1]
            record["execution"] = {k:event[k] for k in ("i","root","task","mode","success","time","fees","readings")}
        record["quota_after"] = self.rule.quota()
        self.windows.append(record)


def study_digest():
    return digest({str(p.name):fhash(p) for p in (NEW_POLICY, Path(__file__), PKG/"scripts/io19.py", SPEC)})


def simulate_world(wid, access, priors, conf, spec, verified, world_binding):
    directory = OUT/"worlds"/wid
    stamp = study_digest()
    if directory.exists():
        old_receipt=load(directory/"receipt.json")
        check(old_receipt["status"]=="PASS" and old_receipt["study_code"]==stamp,"incompatible existing world")
        return
    staging_root=OUT/"staging"
    staging_root.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=wid+"-",dir=staging_root))
    private=load(PREP/"private"/(wid+".json.gz"))
    tape=load(PREP/"observations"/(wid+".json.gz"))
    check(digest(private["cells"])==world_binding["truth_sha"] and digest(tape)==world_binding["tape_sha"],"paired world changed")
    sensor=ObservationService(private,tape,conf)
    book=QuoteBook(access)
    stats=dict(registered=0,new=0,reused=0,reference_reruns=0,windows=0,candidate_rows=0)
    for prior,budget,name in product(spec["priors"],spec["budgets"],spec["arms"]):
        identity=eid(wid,prior,budget,name)
        factors=spec["arms"][name]
        sf=reference_path(wid,prior,budget)
        reference_hash=verified["bound_parent_files"][str(sf.relative_to(PARENT))]
        fallback=None
        ref=None
        if name=="original":
            check(fhash(sf)==reference_hash,"archived signature changed")
            ref=load(sf)
            check(ref["code_hash"]==verified["parent_code_hash"] and
                  ref["world_binding"]==world_binding["truth_sha"] and ref["protocol_sha"]==verified["source_protocol_sha256"] and
                  ref["public_prior_digest"]==digest(priors[prior]) and not ref["frames"],"reference condition mismatch")
        observer=ArchivedReadings(ref["actions"],tape) if ref else sensor
        env=TracedInspection(access,observer,priors[prior],conf,budget,factors,book)
        try:
            summary=env.run()
            if ref:
                same_reference(len(env.events)==len(ref["actions"]) and digest(summary)==digest(ref["summary"]),
                               "reference endpoint or total actions differs")
        except ReferenceMismatch as exc:
            if ref is None:
                raise
            fallback=str(exc)
            env=TracedInspection(access,sensor,priors[prior],conf,budget,factors,book)
            summary=env.run()
        reused=ref is not None and fallback is None
        receipt=dict(episode_id=identity,world=wid,prior=prior,budget=budget,arm=name,frames=False,
                     execution_kind="archived_observation_replay" if reused else "new_execution",
                     factors=factors,study_code=stamp,world_binding=world_binding["truth_sha"],
                     public_prior_digest=digest(priors[prior]),reference_sha256=reference_hash if ref else None,
                     fallback_reason=fallback,window_count=len(env.windows),quota_final=env.rule.quota(),
                     action_count=len(env.events),summary_digest=digest(summary),actions_digest=digest(env.events))
        if not reused:
            receipt.update(actions=env.events,summary=summary)
        save(stage/"runs"/(identity+".json.gz"),receipt)
        save(stage/"windows"/(identity+".json.gz"),dict(episode=identity,windows=env.windows))
        stats["registered"]+=1
        stats["new"]+=int(not reused)
        stats["reused"]+=int(reused)
        stats["reference_reruns"]+=int(fallback is not None)
        stats["windows"]+=len(env.windows)
        stats["candidate_rows"]+=sum(len(w["rows"]) for w in env.windows)
    save(stage/"quote_books.json.gz",book.tables)
    check(stats["registered"]==16,"incomplete factorial design in world")
    save(stage/"receipt.json",dict(status="PASS",world=wid,study_code=stamp,**stats))
    directory.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(directory)
    print(wid, stats, flush=True)


def main(worlds):
    spec=load(SPEC);conf=load(OLD_CONF);verified=load(OUT/"input_verification.json")
    check(verified["status"]=="PASS" and verified["policy_sha256"]==fhash(NEW_POLICY),"preflight required")
    registration=load(PREP/"receipt.json")
    bindings={r["world"]:r for r in registration["receipts"]}
    g=Access(load(CAT),load(ROUTE)["steps"],conf,load(PREP/"view_catalogue.json.gz"))
    priors={s:public_prior(load(PREP/"public_prior.json"),g,s) for s in spec["priors"]}
    for w in worlds:
        check(w in spec["worlds"],"unregistered development world")
        simulate_world(w,g,priors,conf,spec,verified,bindings[w])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("worlds",nargs="+")
    main(parser.parse_args().worlds)
