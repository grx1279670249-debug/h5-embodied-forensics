"""Check truth-blind predictions and independently scored counterfactual labels on identical public evidence."""
from unittest.mock import patch
from stop_common import (OUT,COLUMN,check,digest,load,make_stopper,public_inputs,public_forecasts,world_folder,write)
from score_stop import evaluate


def main():
    panel,priors,ch=public_inputs();rows=[]
    cases=(0,1,129,398,436)
    for i in cases:
        d=world_folder("holdout",i);t=load(d/"public.json.gz");orig=load(d/"prefixes.json.gz")["declared"]
        # All input files are loaded. The predictor must now work even with every subsequent file read forbidden.
        with patch("builtins.open",side_effect=AssertionError("file read during prediction")),patch("pathlib.Path.open",side_effect=AssertionError("path read during prediction")):
            pred=public_forecasts(t,panel,priors,ch,("declared",))["declared"]
        for m in pred:
            a=[r["proposal"] for r in orig[m]["prefixes"]];b=[r["proposal"] for r in pred[m]["prefixes"]]
            check(a==b,"public-only prefix differs on source host")
        rows.append(dict(world=i+1,steps=len(t["events"]),methods=5))
    # Use a real two-cue declaration, score unchanged evidence under two compatible private worlds.
    w=world_folder("holdout",436);t=load(w/"public.json.gz");real=load(w/"private.json.gz")
    declarations=load(OUT/"holdout/decisions.json.gz")["declared"]["h5"]
    example=declarations[436];site=example["patch"];check(example["correct"]==1,"wrong registered regression case")
    out=dict(terminal="positive",steps=example["steps"],time_s=example["time_s"],model_s=example["model_s"],
             proposal={"patch":site,"support":example["support"]})
    other={"cells":{p:list(v) for p,v in real["cells"].items()}}
    other["cells"][site][0]=0;other["cells"][site][3]=2
    a=evaluate(t,real,panel,out);b=evaluate(t,other,panel,out)
    check(a["correct"]==1 and b["error"]==1,"different private explanations should change only correctness")
    write(OUT/"source_isolation.json",dict(public_only_checks=rows,counterfactual_site=site,
          unchanged_public_trace=digest(t),real_score="qualified",alternate_score=b["error_kind"],
          posthoc_regression_only=True))


if __name__=="__main__":main()
