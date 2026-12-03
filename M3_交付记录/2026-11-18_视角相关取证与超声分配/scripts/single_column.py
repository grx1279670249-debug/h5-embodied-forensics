"""Controlled paired acquisitions at one preselected, reachable P2_C1 test location."""
import itertools
import math
import random
from collections import Counter,defaultdict
import numpy as np
from io_study import CONF,PREP,OUT,load,save,csvout,check
from forensics.inference.h5_view_evidence import Channel,Evidence,generate_reading,US_RECIPE,STATES,B_MASK
from forensics.policies.h5_view_allocation import as_recipe
from forensics.sim.bridge_damage import rng_for

def exact_conditional(channel,base,other,b):
    labs,probs=channel.law(base)
    a=probs[[i for i,k in enumerate(labs) if k.endswith(":cue")]].sum(axis=0)
    labs2,probs2=channel.law(other)
    y=probs2[[i for i,k in enumerate(labs2) if k.endswith(":cue")]].sum(axis=0)
    mass=channel.initial(.5)*(B_MASK==bool(b));den=(mass*a).sum()
    return float((mass*a*y).sum()/den)

def main():
    conf=load(CONF);channel=Channel.from_protocol(conf)
    pid=load(PREP/"geometry_receipt.json")["fixture"]; ops=load(PREP/"view_catalogue.json.gz")
    v={k:ops[pid+"@"+k] for k in ("near","far","left","right","us")}
    recipes={k:as_recipe(v[k]["recipe"]) for k in v}
    check(recipes["near"][2]==recipes["far"][2],"distance-only case changed features")
    check(recipes["left"][2][1]==7 and recipes["near"][2][1]!=7,"oblique sightline revealed no detail")
    def obs(cell,k,seed):return generate_reading(cell,recipes[k],channel,random.Random(seed))[0]
    # Deliberately selected counterexamples test interpretation, not natural frequencies.
    hidden=(1,0,1,0,0,1);internal_only=(0,0,0,0,1,1);bad_contact=(1,1,1,0,1,0)
    fixed=dict(hidden_visual=obs(hidden,"near",4),hidden_us_without_anomaly=obs(hidden,"us",0),
               internal_abnormality_without_buckling=obs(internal_only,"us",1),
               failed_contact=obs(bad_contact,"us",0))
    check(fixed==dict(hidden_visual="v:0:unknown",hidden_us_without_anomaly="us:clear",internal_abnormality_without_buckling="us:abnormal",failed_contact="us:unknown"),"fixed modality interpretations")
    ev=Evidence({pid:.5},channel)
    ev.update(pid,"u",US_RECIPE,"us:abnormal")
    check(not ev.direct_candidates and pid in ev.internal_flags,"US alone made visual confirmation")
    first=ev.probability(pid);check(ev.update(pid,"u",US_RECIPE,"us:abnormal") is False and ev.probability(pid)==first,"duplicate was counted again")
    try:ev.update(pid,"u",US_RECIPE,"us:clear")
    except ValueError:pass
    else:raise ValueError("changed-source duplicate not caught")
    results=[]; rows=[]
    for b in (0,1):
        subset=[(tuple(map(int,x)),float(m)) for x,m in zip(STATES,channel.initial(.5)) if x[0]==b]
        cells,mass=zip(*subset)
        for rep in range(conf["trial_repetitions"]):
            cell=rng_for(2026111801,"controlled-local",b,rep).choices(cells,weights=mass,k=1)[0]
            first=generate_reading(cell,recipes["near"],channel,rng_for(2026111801,"first",b,rep))[0]
            for choice in ("near","far","left","right"):
                second=generate_reading(cell,recipes[choice],channel,rng_for(2026111801,"second",b,rep,choice))[0]
                ev=Evidence({pid:.5},channel)
                ev.update(pid,"a",recipes["near"],first);ev.update(pid,"b",recipes[choice],second)
                rows.append(dict(specimen=f"{b}-{rep}",truth=b,exposed=cell[1],lip=cell[2],mimic=cell[3],
                                 second_view=choice,first=first,second=second,posterior=ev.probability(pid),naive=ev.independent[pid]))
        for k in ("near","far","left","right"):
            group=[x for x in rows if x["truth"]==b and x["second_view"]==k]
            selected=[x for x in group if x["first"].endswith(":cue")]
            again=sum(x["second"].endswith(":cue") for x in selected)
            results.append(dict(truth=b,view=k,independent_synthetic_specimens=len(group),first_cues=len(selected),
                                second_cues_given_first=again,observed_rate=again/len(selected) if selected else None,
                                expected_rate=exact_conditional(channel,recipes["near"],recipes[k],b),
                                mean_brier_joint=np.mean([(x["posterior"]-b)**2 for x in group]).item(),
                                mean_brier_naive=np.mean([(x["naive"]-b)**2 for x in group]).item()))
    csvout(OUT/"single_column_pairs.csv",rows);csvout(OUT/"single_column_summary.csv",results)
    save(OUT/"single_column.json",dict(status="PASS",fixture=pid,public_candidates=v,controls=fixed,
         distinct_synthetic_specimens=2*conf["trial_repetitions"],paired_records=len(rows),estimates=results,
         duplicate_and_source_conflict_checked=True,real_specimens=0))
    print("PASS",pid,len(rows))
if __name__=="__main__":main()
