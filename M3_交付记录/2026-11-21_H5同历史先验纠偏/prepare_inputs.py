"""Extract public model inputs and evaluator-only labels from the signed development archives."""
from collections import Counter
from dataclasses import fields
import random
import shutil
from common import *
from forensics.inference.h5_view_evidence import Channel


def main():
    q=BASE/"2026-11-15_质量与预算可辨识性诊断/结果验收_2026-11-17/recovered/workflow_v1/main/episodes"
    single=BASE/"2026-11-20_P2_C1表面与露筋报告修复/results"
    track={}
    def bound(path):
        track[str(path.relative_to(ROOT))]=sha(path)
        return path
    conf=load(bound(OLD/"protocol.json"))
    write(INPUT/"public/channel.json",{f.name:conf[f.name] for f in fields(Channel)})
    cat=load(bound(CAT));bound(ROUTE);bound(OLD/"prepared/view_catalogue.json.gz")
    new=load(bound(RECENT/"public/work_order.json"))
    write(INPUT/"public/actions.json",{c:[a for a in new["tasks"]["severe:"+c] if not a.endswith("@us")] for c in COLS})
    priors=load(bound(OLD/"prepared/public_prior.json"))
    prior=None;labels={};key={}
    regs=load(bound(OLD/"prepared/receipt.json"))["receipts"]
    require([r["world"] for r in regs]==PROTOCOL["worlds"],"existing world registration")
    ordinals=list(range(1,len(regs)+1));random.Random(2026112118).shuffle(ordinals)
    for meta,n in zip(regs,ordinals):
        label=f"history-{n:02d}";wid=meta["world"];key[label]=wid
        episode=q/meta["source"];pub=load(bound(episode/"start.json.gz"))["task"]["severe_priors"]
        private=load(bound(episode/"initial_private.json.gz"))["worlds"]
        physical=load(bound(OLD/f"prepared/private/{wid}.json.gz"))
        bound(OLD/f"prepared/observations/{wid}.json.gz")
        require(physical["source_episode"]==meta["source"] and digest(physical["cells"])==meta["truth_sha"],"private identity")
        local={};labels[label]={}
        for c in COLS:
            payload=pub[c]["prior"];areas={k:v["area_m2"] for k,v in cat["tasks"]["severe:"+c]["patches"].items()}
            struct={k:float(v) for k,v in payload["structural_probabilities"].items()}
            local[c]=dict(area=areas,structural=struct,weight=float(payload["mixture_weight"]),
                          gamma_shape=float(payload["gamma_shape"]),gamma_rate=float(payload["gamma_rate"]))
            require(local[c]["weight"]==.5 and local[c]["gamma_shape"]==local[c]["gamma_rate"]==1,"original Gamma mixture")
            total=sum(areas.values())
            for k in areas:
                a=areas[k]/total
                require(abs((struct[k]+a/(1+a))/2-priors[k])<1e-12,"identical archived starting risk")
            truth={k:int(private[c]["cells"][k]["b"]) for k in areas}
            require(all(y==physical["cells"][k][0] for k,y in truth.items()),"paired native damage map")
            labels[label][c]=dict(branch=private[c]["branch"],damage=truth)
        if prior is None:prior=local
        require(prior==local,"public priors depend on private generator condition")
    write(INPUT/"public/column_priors.json",prior)
    write(INPUT/"private/column_truth.json.gz",labels)
    write(INPUT/"private/world_binding.json",key)
    for side,src,dest in (("public",RECENT/"public/paired_histories.jsonl.gz","paired_histories.jsonl.gz"),
                          ("private",RECENT/"private/pair_index.jsonl.gz","pair_index.jsonl.gz")):
        shutil.copyfile(bound(src),INPUT/side/dest)
    geo=load(bound(single/"geometry.json"))
    write(INPUT/"public/fixture.json",dict(patch=geo["fixture"],views={v:r["recipe"] for v,r in geo["views"].items()},
                                         opaque=geo["views"]["near"]["screen_recipe"]))
    with opened(bound(single/"private_samples.csv.gz")) as fd:
        samples={}
        for r in csv.DictReader(fd):
            y=int(r["buckled"])
            require(samples.setdefault(r["sample"],y)==y,"unpaired damage label")
    require(Counter(samples.values())=={0:1024,1:1024},"balanced archived specimen set")
    write(INPUT/"private/specimens.json.gz",samples)
    write(HERE/"archive_bindings.json",track)
    relevant={str(p.relative_to(ROOT)):track[str(p.relative_to(ROOT))] for p in
              [CAT,ROUTE,OLD/"protocol.json",OLD/"prepared/view_catalogue.json.gz",OLD/"prepared/public_prior.json",
               *(OLD/f"prepared/{area}/{w}.json.gz" for area in ("private","observations") for w in PROTOCOL["worlds"])]}
    write(INPUT/"private/runtime_bindings.json",relevant)


if __name__=="__main__":main()
