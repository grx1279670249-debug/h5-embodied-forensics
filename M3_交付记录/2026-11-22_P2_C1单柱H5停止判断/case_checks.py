"""Re-execute all natural H5 declarations and explain the availability of direct evidence."""
from collections import Counter
from time import perf_counter
from online import StoppedInspection
from acquire import Collector
from stop_common import BUDGET,OUT,PRO,check,ingest,load,make_experiment,make_stopper,new_world,public_inputs,world_folder,write


def main():
    exp,_,_=make_experiment();panel,prior,ch=public_inputs()
    dec=load(OUT/"holdout/decisions.json.gz")
    cuts=load(OUT/"cutoffs.lock.json")["cutoffs"]
    examples=[]
    mapped=Counter()
    for i,(row,shifted) in enumerate(zip(dec["declared"]["h5"],dec["within_area_reversed"]["h5"],strict=True)):
        mapped["changed_terminal_patch_step"]+=int((row["terminal"],row["patch"],row["steps"])!=(shifted["terminal"],shifted["patch"],shifted["steps"]))
        if row["terminal"]!="positive":continue
        wd=world_folder("holdout",i);seed=PRO["holdout"]["first_seed"]+i
        orig=load(wd/"public.json.gz");forecasts=load(wd/"prefixes.json.gz")["declared"]
        world,private=new_world(exp,seed)
        collector=Collector(exp,world)
        t=perf_counter();model=make_stopper("h5","declared",prior,ch);init=perf_counter()-t
        live=StoppedInspection(collector,lambda e:ingest(model,e,panel),cuts["h5"],BUDGET,init)
        while live.terminal is None:live.step()
        check(live.terminal=="positive" and live.proposal["patch"]==row["patch"] and live.proposal["support"]==row["support"]
              and len(collector.events)==row["steps"],"actual H5 declaration differs")
        for actual,recorded in zip(collector.events,orig["events"][:row["steps"]],strict=True):
            check(all(actual[k]==recorded[k] for k in ("action","capture","patch","report","fees")),"actual prefix differs")
        before=(len(collector.events),collector.run.now)
        try:live.step()
        except RuntimeError:pass
        else:raise ValueError("post-stop execution accepted")
        assert before==(len(collector.events),collector.run.now)
        cell=private["cells"][row["patch"]];quotes=[]
        for j,e in enumerate(collector.events):
            if e["capture"] in row["support"]:
                scores={m:forecasts[m]["prefixes"][j]["proposal"] for m in ("independent","h5","fixed")}
                quotes.append(dict(capture=e["capture"],view=panel[e["action"]]["view"],report=e["report"],reason=e["reason"],
                            top_scores={m:dict(patch=v["patch"],score=v["score"]) if v else None for m,v in scores.items()}))
        examples.append(dict(world=i+1,patch=row["patch"],step=row["steps"],correct=row["correct"],reason=row["error_kind"],
            buckled=bool(cell[0]),exposed=bool(cell[1]),shielding=cell[2],appearance_mimic_class=cell[3],
            time_s=row["time_s"],quotes=quotes,actual_execution_matched=True,post_stop_blocked=True))
    write(OUT/"declaration_cases.json",dict(posthoc_all_declared=True,additional_independent_worlds=0,
          map_difference=dict(mapped),examples=examples))


if __name__=="__main__":main()
