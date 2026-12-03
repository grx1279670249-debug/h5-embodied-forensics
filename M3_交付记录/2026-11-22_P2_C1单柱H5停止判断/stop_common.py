"""Paths, public projections and identical-history stopping traces."""
from collections import Counter
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRE = HERE.parent / "2026-11-22_P2实验辨别能力与Qwen双项修复"
sys.path.insert(0, str(PRE))
from context import make_experiment, new_world, PairedSensor, study, check, digest, load, sha, write
from forensics.inference.h5_surface_evidence import SurfaceChannel
from forensics.policies.h5_column_stop import ColumnStopper, METHODS, PROBABILITY_METHODS, decision

COLUMN = "P2_C1"
OUT = HERE / "results"
PRO = load(HERE / "protocol.json")
VARIANTS = ("declared","within_area_reversed")
BUDGET = PRO["budget_s"]
PUBLIC_PANEL = PRE / "results/public/panel.json.gz"
PUBLIC_PRIORS = study.PREV / "inputs/public/column_priors.json"


def public_inputs():
    return (load(PUBLIC_PANEL)["actions"],load(PUBLIC_PRIORS)[COLUMN],
            SurfaceChannel.from_protocol(study.config()))


def make_stopper(method, variant, prior, channel):
    return ColumnStopper(method,study.maps(prior,variant),prior["area"],channel)


def ingest(stopper, event, panel):
    row = panel[event["action"]]
    if row["column"] != COLUMN:
        return stopper.last
    if (row["patch"] != event["patch"] or row["pose"] != event["pose"] or
            event["success"] != (event["report"] is not None)):
        raise ValueError("raw acquisition does not match the public contract")
    return stopper.observe(event["capture"],event["patch"],row["pose"],row["recipe"],event["report"])


def predict(tape, panel, prior, channel, variant, method):
    start = perf_counter()
    stopper = make_stopper(method,variant,prior,channel)
    elapsed = perf_counter()-start
    init = elapsed
    records=[]
    for event in tape["events"]:
        start=perf_counter()
        proposal=ingest(stopper,event,panel)
        elapsed += perf_counter()-start
        records.append(dict(proposal=proposal,judge_s=elapsed))
    return dict(init_s=init,prefixes=records)


def finish(reason, steps, clock, model_s, proposal=None):
    return dict(terminal=reason,steps=steps,time_s=min(BUDGET,clock),model_s=model_s,
                proposal=proposal if reason in ("positive","transferred") else None)


def stop_prefix(tape, trace, cutoff):
    previous=trace["init_s"]
    for i,(event,row) in enumerate(zip(tape["events"],trace["prefixes"],strict=True)):
        ready=event["start_ready_s"]+previous
        if ready+event["quote_s"]>BUDGET:
            return finish("budget",i,ready,previous)
        previous=row["judge_s"]
        end=event["common_s"]+previous
        if end>BUDGET:
            return finish("budget",i+1,end,previous)
        reason=decision(row["proposal"],cutoff)
        if reason!="continue":
            return finish(reason,i+1,end,previous,row["proposal"])
    end=tape["terminal_clock_s"]+previous
    return finish("budget" if end>BUDGET else tape["end_reason"],len(tape["events"]),end,previous)


def historic(index,panel):
    folder=PRE/"results/holdout"/f"world_{index+1:03}"
    data=load(folder/"declared_coverage.json.gz")
    rows=[]
    removed=0.
    for old in data["events"][:data["checkpoints"]["240"]["steps"]]:
        meta=panel[old["action"]]
        removed+=old["update_s"] if meta["column"]==COLUMN else 0.
        end=old["effective_s"]-removed
        fees=old["fees"]
        post=old["update_s"] if meta["column"]!=COLUMN else 0.
        rows.append(dict(capture=old["capture"], action=old["action"], patch=old["patch"],pose=meta["pose"],
              success=old["success"],report=old["report"],src=old["src"],dst=old["dst"],fees=fees,
              physical_s=old["physical_s"],common_s=end,start_ready_s=end-sum(fees.values())-post,
              quote_s=fees["movement"]+meta["fixed_s"], reason="archived_coverage"))
    check(data["stop"] in ("no_affordable_or_legal_action","decision_used_remaining_budget"),"old end reason")
    # The 552-action archived panel still has reachable, unattempted sites; no affordable action remains.
    return (dict(events=rows,end_reason="budget",terminal_clock_s=max(rows[-1]["common_s"],data["effective_s"]-removed),
                 original_tape_sha=sha(folder/"declared_coverage.json.gz")),
            folder/"private.json.gz")


def world_folder(split,index):
    return OUT/split/f"world_{index+1:03}"


def public_forecasts(tape,panel,prior,channel,variants):
    return {v:{m:predict(tape,panel,prior,channel,v,m) for m in METHODS} for v in variants}
