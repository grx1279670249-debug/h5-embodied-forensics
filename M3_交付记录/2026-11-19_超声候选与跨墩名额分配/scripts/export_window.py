"""Export every candidate, including the permanent contact gaps, at one decision window."""
import argparse
import csv
import sys
from io19 import OUT,load,paths,eid
from forensics.policies.h5_ultrasound_quotas import Exclusion


def records(world,prior,budget,arm,window):
    identity=eid(world,prior,budget,arm)
    _,log=paths(world,identity)
    data=load(log)["windows"]
    if not 1<=window<=len(data):raise ValueError("window index out of range")
    w=data[window-1];column=w["column"]
    info=load(OUT/"catalogue_legend.json")["columns"][column]
    book=load(OUT/"worlds"/world/"quote_books.json.gz")[w["quotes"]]
    for action,stats,cost in zip(info["option_ids"],w["rows"],book["prices"]):
        flags,gain,score,rank,shadow=stats
        yield dict(episode=identity,window=window,column=column,remaining_s=w["remaining_s"],
                   action=action,chosen=int(w["selected"]==action),
                   exclusions="|".join(bit.name for bit in Exclusion if flags&bit),
                   outbound_s=cost[0],onward_s=cost[1],increment_s=cost[2],gain=gain,score=score,
                   actual_rank=rank or None,within_modality_rank=shadow or None)
    for point in info["without_nominal_contact"]:
        yield dict(episode=identity,window=window,column=column,remaining_s=w["remaining_s"],
                   action=point+"@us",chosen=0,exclusions="NO_NOMINAL_CONTACT",outbound_s=None,
                   onward_s=None,increment_s=None,gain=None,score=None,actual_rank=None,within_modality_rank=None)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("world");a.add_argument("prior");a.add_argument("budget",type=int)
    a.add_argument("arm");a.add_argument("window",type=int)
    x=a.parse_args()
    out=list(records(x.world,x.prior,x.budget,x.arm,x.window))
    w=csv.DictWriter(sys.stdout,fieldnames=out[0]);w.writeheader();w.writerows(out)
