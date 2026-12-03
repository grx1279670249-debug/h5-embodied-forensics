"""Actual stopped executions on the eight registered worlds; verify no post-terminal collection."""
from time import perf_counter
from acquire import Collector
from stop_common import (BUDGET,COLUMN,METHODS,OUT,PRO,check,decision,ingest,load,make_experiment,
                         make_stopper,new_world,public_inputs,stop_prefix,world_folder,write)
from forensics.policies.h5_stopped_inspection import StoppedInspection


def main():
    exp,_,_=make_experiment();panel,prior,ch=public_inputs();locked=load(OUT/"cutoffs.lock.json")
    rows=[]
    for index in range(8):
        folder=world_folder("holdout",index)
        original=load(folder/"public.json.gz");forecasts=load(folder/"prefixes.json.gz")["declared"]
        seed=PRO["holdout"]["first_seed"]+index
        for method in METHODS:
            w,_=new_world(exp,seed)
            stream=Collector(exp,w)
            start=perf_counter();s=make_stopper(method,"declared",prior,ch);init=perf_counter()-start
            session=StoppedInspection(stream,lambda e:ingest(s,e,panel),locked["cutoffs"][method],BUDGET,init)
            while session.terminal is None:session.step()
            count=len(stream.events);after=stream.run.now
            try:session.step()
            except RuntimeError:pass
            else:raise AssertionError("post-terminal acquisition accepted")
            check(len(stream.events)==count and stream.run.now==after,"post-stop action or cost")
            replay=stop_prefix(original,forecasts[method],locked["cutoffs"][method])
            common=min(count,len(original["events"]))
            prefix_match=all(all(e[k]==r[k] for k in ("action","patch","capture","success","report","fees"))
                             for e,r in zip(stream.events[:common],original["events"][:common],strict=True))
            claim=(session.proposal or {}).get("patch")
            same=(prefix_match and session.terminal==replay["terminal"] and count==replay["steps"] and
                  claim==(replay.get("proposal") or {}).get("patch"))
            rows.append(dict(world=index+1,method=method,mode="frozen_holdout",actual=session.terminal,
                expected=replay["terminal"],steps=count,replay_steps=replay["steps"],claim=claim,
                prefix_match=prefix_match,match=same,no_actions_after_stop=True,
                real_time_s=session.time_s,replay_time_s=replay["time_s"]))
    write(OUT/"live_check.json",dict(worlds=8,runs=len(rows),identical_first_stops=sum(r["match"] for r in rows),
          post_stop_attempts_rejected=sum(r["no_actions_after_stop"] for r in rows),rows=rows))
    check(all(r["match"] for r in rows),"actual and offline first stops differ; inspect clocks and sources")


if __name__=="__main__":main()
