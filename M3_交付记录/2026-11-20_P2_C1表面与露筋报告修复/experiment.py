"""Approved single-column paired experiment and one fixed-route integration on a seen bridge."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = HERE / "source" / "code"
sys.path.insert(0, str(CODE if CODE.is_dir() else ROOT / "code"))
import numpy as np
from forensics.inference.h5_surface_evidence import VERSION, SurfaceReport, SurfaceChannel, SurfaceEvidence, sample_surface, with_exposure
from forensics.inference.h5_view_evidence import B_MASK, EXPOSED
from forensics.policies.h5_view_allocation import as_recipe, Allocation
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_surface_geometry import Screen
from forensics.sim.h5_view_inspection import Inspection, ObservationService, make_surface_world
from forensics.sim.h5_view_opportunities import Access

SET = json.loads((HERE / "settings.json").read_text())
OLD = HERE.parent / "2026-11-18_视角相关取证与超声分配"
CAT = HERE.parent / "2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json"
ROUTE = HERE.parent / "2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json"
OUT = Path(os.environ.get("SURFACE_STUDY_OUTPUT", HERE / "results"))
PID = SET["fixture"]
REL = SET["relations"]
VIEWS = SET["views"]
Y = SET["prior"]
TOL = SET["numerical_tolerance"]


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as fd:
        return json.load(fd)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fd:
        json.dump(value, fd, ensure_ascii=False, indent=2, allow_nan=False)
        fd.write("\n")


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",",":"), allow_nan=False)


@contextmanager
def output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as raw:
        if path.suffix == ".gz":
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=4) as gz:
                with io.TextIOWrapper(gz, encoding="utf-8", newline="") as fd:
                    yield fd
        else:
            with io.TextIOWrapper(raw, encoding="utf-8", newline="") as fd:
                yield fd
    tmp.replace(path)


def table(path):
    with (gzip.open(path,"rt",encoding="utf-8-sig",newline="") if path.suffix==".gz" else
          path.open(encoding="utf-8-sig",newline="")) as fd:
        yield from csv.DictReader(fd)


def config(relation):
    old = load(OLD/"protocol.json")
    p1,p0 = REL[relation]
    return dict(old, surface_observation=dict(schema=VERSION, components=[SET["column"]],
                exposure_if_buckled=p1, exposure_if_not_buckled=p0,
                exposure_sensitivity=SET["sensitivity"], exposure_specificity=SET["specificity"]))


def access(conf, archived_options=False):
    options = load(OLD/"prepared/view_catalogue.json.gz") if archived_options else None
    return Access(load(CAT),load(ROUTE)["steps"],conf,options)


def bind():
    manifest = OLD/"delivery_manifest.json"
    require(sha(manifest)==SET["old_manifest_sha256"],"previous manifest digest")
    require(sha(HERE/"获批方案.md")==SET["approved_protocol_sha256"],"approved protocol")
    old = load(manifest)["files"]
    world = SET["bridge_world"]
    episode = f"{world}_declared_12663_B_0.json.gz"
    sources = ["protocol.json","results/single_column_pairs.csv","results/single_column.json",
               "prepared/public_prior.json","prepared/view_catalogue.json.gz","prepared/geometry_receipt.json",
               f"prepared/private/{world}.json.gz",f"prepared/observations/{world}.json.gz",
               f"results/runs/{world}/{episode}"]
    hashes = {}
    for name in sources:
        f=OLD/name
        require([f.stat().st_size,sha(f)]==old[name],name)
        hashes[name]=old[name][1]
    geo = load(OLD/"prepared/geometry_receipt.json")
    require(sha(CAT)==geo["source_catalogue"] and sha(ROUTE)==geo["source_route"],"bridge catalogue/route")
    dump(OUT/"inputs.json", dict(archive_manifest_sha=sha(manifest), files=hashes, catalogue_sha=sha(CAT),
                                route_sha=sha(ROUTE), scope=PID))


def prepare():
    bind()
    conf = config("independent")
    g = access(conf)
    fixture = load(OLD/"results/single_column.json")
    require(fixture["fixture"]==PID,"fixture")
    geometry=g.surface_geometry
    surface,target,axes,grid,bar=geometry.witnesses(PID)
    info=dict(fixture=PID,grid_uv=grid,bar_uv=bar,origin=target.tolist(),axes=axes.tolist(),
              surface_xyz=[surface.point(*uv) for uv in grid],bar_xyz=[surface.point(*uv) for uv in bar],
              lip_depth=conf["lip_depth_m"],lip_edge=conf["lip_edge_m"],quality_gate=conf["visual_q"],views={})
    screen=Screen(.39,.047,.047)
    info["screen"]=vars(screen)
    recipes={}
    for view in VIEWS:
        op=fixture["public_candidates"][view]
        cam,forward=tuple(op["camera"]),tuple(op["forward"])
        require(op["node"] in g.ni and np.linalg.norm(g.xyz[g.ni[op["node"]]]-cam)<1e-9,"registered reachable pose")
        rec=geometry.recipe(PID,cam,forward)
        screened=geometry.recipe(PID,cam,forward,screen)
        quality=[g.camera.point_quality(cam,forward,surface,*uv,g.agent) for uv in (*grid,*bar)]
        info["views"][view]=dict(node=op["node"],camera=cam,forward=forward,quality=quality,recipe=rec,screen_recipe=screened)
        recipes[view]=rec
    dump(OUT/"geometry.json",info)
    old_rows={}
    for r in table(OLD/"results/single_column_pairs.csv"):
        key=r["specimen"]
        tup=tuple(int(r[k]) for k in ("truth","lip","mimic"))
        require(old_rows.setdefault(key,tup)==tup,"archive sample mismatch")
    order=sorted(old_rows); random.Random(SET["opaque_seed"]).shuffle(order)
    require(Counter(t[0] for t in old_rows.values())=={0:1024,1:1024},"original balanced labels")
    def draws(sid,key):
        rng=rng_for(SET["seed"],sid,key)
        return tuple(rng.random() for _ in range(4))
    sensor=SurfaceChannel.from_protocol(conf)
    with output(OUT/"private_samples.csv.gz") as private, output(OUT/"public_pairs.csv.gz") as public:
        w=csv.writer(private); w.writerow(["sample","stream","archive_id","buckled","exposed","lip","mimic","exposure_u"])
        p=csv.writer(public); p.writerow(["sample","stream","view","first_root","second_root","first","second"])
        for n,old_id in enumerate(order,1):
            sid=f"S{n:04d}"
            b,lip,mimic=old_rows[old_id]
            uniform=rng_for(SET["seed"],sid,"exposure").random()
            for stream,relation in REL.items():
                cell=with_exposure((b,0,lip,mimic,0,1),uniform,relation)
                w.writerow([sid,stream,old_id,*cell[:4],uniform])
                first=sample_surface(cell,recipes["near"],sensor,draws(sid,"first")).to_wire()
                for v in VIEWS:
                    second=sample_surface(cell,recipes[v],sensor,draws(sid,"second-"+v)).to_wire()
                    p.writerow([sid,stream,v,sid+"-A",sid+"-B-"+v,packed(first),packed(second)])


def trace_function(conf, recipes):
    channel=SurfaceChannel.from_protocol(conf)
    @lru_cache(maxsize=None)
    def trace(view, first, second):
        rr=(recipes["near"],recipes[view])
        full=SurfaceEvidence({PID:Y},conf)
        weights=channel.initial(Y)
        values=[]
        for root,rec,reading in zip(("first","second"),rr,(first,second)):
            full.update(PID,root,rec,reading)
            pw=full.weights(PID)
            labels,law=channel.coarsened_law(rec)
            weights=weights*law[labels.index(reading.coarsen())]
            weights=weights/weights.sum()
            values.append((full.probability(PID),float(pw[EXPOSED.astype(bool)].sum()),
                           float(weights[B_MASK].sum()),float(weights[EXPOSED.astype(bool)].sum())))
        return values
    return trace


def predict():
    geometry=load(OUT/"geometry.json")
    recipes={v:as_recipe(d["recipe"]) for v,d in geometry["views"].items()}
    public=list(table(OUT/"public_pairs.csv.gz"))
    require(len(public)==16384 and all(set(r)=={"sample","stream","view","first_root","second_root","first","second"} for r in public),
            "public pairing inputs")
    with output(OUT/"predictions.csv.gz") as file:
        out=csv.writer(file)
        out.writerow(["sample","stream","view","assumed_relation","format","pB0","pB1","pB2","pE0","pE1","pE2"])
        for assumed, relation in REL.items():
            trace=trace_function(config(assumed),recipes)
            for r in public:
                # The estimator never sees the generating stream, case ID, or private sample.
                a,b=trace(r["view"],SurfaceReport.from_wire(json.loads(r["first"])),SurfaceReport.from_wire(json.loads(r["second"])))
                for label,offset in (("full",0),("coarsened",2)):
                    out.writerow([r["sample"],r["stream"],r["view"],assumed,label,Y,a[offset],b[offset],
                                  Y*relation[0]+(1-Y)*relation[1],a[offset+1],b[offset+1]])


def score():
    private={(r["sample"],r["stream"]):(int(r["buckled"]),int(r["exposed"]),int(r["mimic"])) for r in table(OUT/"private_samples.csv.gz")}
    pools=defaultdict(list)
    with output(OUT/"sample_scores.csv.gz") as file:
        out=csv.writer(file)
        out.writerow(["sample","stream","view","assumed_relation","format","B","E","BrierB0","BrierB1","BrierB2",
                      "BrierE0","BrierE1","BrierE2","B_gain1","B_gain2"])
        for r in table(OUT/"predictions.csv.gz"):
            sid,stream=r["sample"],r["stream"]
            b,e,_=private[sid,stream]
            losses=[(float(r[f"p{var}{t}"])-truth)**2 for var,truth in (("B",b),("E",e)) for t in range(3)]
            vals=losses+[losses[0]-losses[1],losses[1]-losses[2]]
            key=(stream,r["view"],r["assumed_relation"],r["format"])
            out.writerow([sid,*key,b,e,*vals])
            for subgroup in ("all",f"B{b}",f"B{b}_E{e}"):
                pools[(*key,subgroup)].append(vals)
    with output(OUT/"scores_by_condition.csv") as file:
        out=csv.writer(file);out.writerow(["stream","view","assumed_relation","format","group","n",
            "BrierB0","BrierB1","BrierB2","BrierE0","BrierE1","BrierE2","B_gain1","B_gain2"])
        for key,vals in sorted(pools.items()):
            out.writerow([*key,len(vals),*np.mean(vals,axis=0)])
    counts=defaultdict(Counter)
    for r in table(OUT/"public_pairs.csv.gz"):
        b,e,mimic=private[r["sample"],r["stream"]]
        observations=[(r["view"],r["second"])]
        if r["view"]=="near":
            observations.append(("first",r["first"]))
        for view,entry in observations:
            z=SurfaceReport.from_wire(json.loads(entry));c=counts[r["stream"],view]
            c["n"]+=1;c["surface_"+z.extent]+=1
            c["exposure_unknown"]+=z.exposure=="unknown";c["exposure_seen"]+=z.exposure=="seen"
            c["full_not_seen"]+=z.local_negative;c["partial_not_seen"]+=z.extent=="partial" and z.exposure=="not_seen"
            c["E0_assessed"]+=not e and z.exposure!="unknown";c["E0_seen"]+=not e and z.exposure=="seen"
            c["E1_full_assessed"]+=bool(e and z.extent=="full" and z.exposure!="unknown")
            c["E1_full_not_seen"]+=bool(e and z.local_negative)
            c["shape_unassessed"]+=z.shape=="unassessed";c["shape_assessed"]+=z.shape!="unassessed"
            c["B0_shape_assessed"]+=not b and z.shape!="unassessed";c["B0_cue"]+=not b and z.shape=="cue"
            c["B1_shape_assessed"]+=bool(b and z.shape!="unassessed")
            c["B1_assessed_without_cue"]+=bool(b and z.shape not in ("unassessed","cue"))
            c["E0_apparent_shape_assessed"]+=not e and z.shape!="unassessed"
            c["B1_cue_with_direct_support"]+=bool(b and e and mimic!=2 and z.shape=="cue")
            c["B1_cue_without_direct_support"]+=bool(b and (not e or mimic==2) and z.shape=="cue")
    with output(OUT/"report_counts.csv") as file:
        out=csv.writer(file);keys=sorted(set().union(*counts.values()))
        out.writerow(["stream","view",*keys])
        for k,c in sorted(counts.items()):
            out.writerow([*k,*[c[n] for n in keys]])


def fixtures():
    conf=config("positive"); channel=SurfaceChannel.from_protocol(conf)
    g=load(OUT/"geometry.json")["views"]
    def rec(v,screen=False): return as_recipe(g[v]["screen_recipe" if screen else "recipe"])
    def photo(cell,recipe,draws=(.5,.5,.1,.5)):return sample_surface(cell,recipe,channel,draws)
    hidden=(1,0,0,0,1,1); straight=(0,1,0,0,0,1); exposed=(1,1,0,0,1,1)
    test=[
        ("clear_surface_hidden_true_buckling",hidden,rec("near"),(.5,.5,.1,.5),("full","not_seen","unassessed")),
        ("clear_surface_no_exposure", (0,0,0,0,0,1),rec("near"),(.5,.5,.1,.5),("full","not_seen","unassessed")),
        ("partial_surface_without_exposure",hidden,rec("far"),(.5,.5,.1,.5),("partial","not_seen","unassessed")),
        ("seen_bar_middle_hidden",(1,1,1,0,0,1),rec("near"),(.5,.5,.1,.5),("partial","seen","unassessed")),
        ("straight_visible_bar",straight,rec("near"),(.5,.5,.8,.8),("full","seen","clear")),
        ("clear_surface_reject",exposed,rec("near"),(.01,.5,.1,.5),("full","unknown","unassessed")),
        ("missed_exposure",exposed,rec("near"),(.5,.99,.1,.5),("full","not_seen","unassessed")),
        ("spurious_exposure",hidden,rec("near"),(.5,.01,.1,.5),("full","seen","clear")),
        ("screen_front",exposed,rec("near",True),(.5,.5,.1,.5),("none","unknown","unassessed")),
        ("same_screen_side",exposed,rec("left",True),(.5,.5,.1,.5),("partial","seen","cue"))]
    evidence=[]
    for name,cell,recipe,draws,want in test:
        z=photo(cell,recipe,draws)
        require((z.extent,z.exposure,z.shape)==want,name)
        state=SurfaceEvidence({PID:Y},conf);state.update(PID,"A",recipe,z)
        before=state.probability(PID);require(not state.update(PID,"A",recipe,z) and state.probability(PID)==before,"retransmission")
        require((PID in state.qualified)==(z.shape!="unassessed") and (PID in state.exposure_negative)==z.local_negative,
                "incorrect ledger field")
        evidence.append(dict(case=name,B=cell[0],E=cell[1],recipe=recipe,report=z.to_wire(),posterior=before))
    same=photo(hidden,rec("near"),(.5,.01,.1,.5))
    require(same==photo(straight,rec("near"),(.5,.01,.1,.5)),"truth-marker in apparent contour")
    check_post={}
    for model in REL:
        state=SurfaceEvidence({PID:Y},config(model))
        q=rec("near");state.update(PID,"N",q,SurfaceReport(511,"not_seen"))
        value=state.probability(PID);want=.5 if model=="independent" else .355/.965
        require(abs(value-want)<TOL,"hand-computed posterior")
        check_post[model]=value
    dump(OUT/"fixtures.json",dict(cases=evidence,hand_posterior=check_post,screen=g["near"]["screen_recipe"],
                                  side_screen=g["left"]["screen_recipe"]))


def integration():
    conf=config(SET["bridge_relation"]);g=access(conf,archived_options=True)
    wid=SET["bridge_world"]; budget=SET["bridge_budget_s"]
    legacy=load(OLD/f"results/runs/{wid}/{wid}_declared_12663_B_0.json.gz")
    prior=load(OLD/"prepared/public_prior.json");tape=load(OLD/f"prepared/observations/{wid}.json.gz")
    old_world=load(OLD/f"prepared/private/{wid}.json.gz")
    world=make_surface_world(old_world,[SET["column"]],REL[SET["bridge_relation"]])
    sensor=ObservationService(world,tape,conf)
    adaptive=Allocation("adaptive_both",g,prior,conf)
    options=[(k,op) for k,op in g.options.items() if op["cid"]==SET["column"] and op["mode"]=="visual"]
    shadow={}
    class LoggedRoute(Inspection):
        column_steps = 0

        def execute(self, aid, why):
            ok=super().execute(aid,why)
            if ok is None or g.actions[aid]["task_id"]!="severe:"+SET["column"]:
                return ok
            self.column_steps+=1
            if self.column_steps not in (1,8):
                return ok
            next_id=self.base_order[len(self.events)]
            def available(candidate):
                node=g.details(candidate)["node"]
                return self.admissible(candidate) and self.now+self.bound(candidate)+self.bound(next_id,node)<=self.budget+1e-8
            def quote(candidate):
                node=g.details(candidate)["node"]
                return max(self.fixed(candidate),self.bound(candidate)+self.bound(next_id,node)-self.bound(next_id))
            chosen=adaptive.choose(SET["column"],self.evidence,available,quote,self.cue_actions)
            require(chosen is not None and available(chosen["action"]), "public action value")
            values=[]
            for key,op in options:
                recipe=as_recipe(op["recipe"])
                val=self.evidence.gain(op["pid"],recipe,conf["miss_to_false_referral_loss"],conf["loss_tie_weight"])
                require(np.isfinite(val) and val>=0 and recipe[0]==VERSION,"invalid v2 candidate gain")
                values.append([key,val,available(key),quote(key)])
            shadow[str(self.column_steps)]=dict(after_action_index=len(self.events),node=self.node,clock=self.now,
                                                chosen=chosen,visual_gains=values)
            return ok
    run=LoggedRoute(g,sensor,prior,conf,SET["bridge_arm"],budget)
    summary=run.run()
    require(len(run.events)==len(legacy["actions"])==1729,"registered bridge route")
    require(not summary["full_task_complete"] and not summary["engineering_confirmation"],"unauthorized engineering conclusion")
    counts=Counter();expected_negative=set();seen=set();unknown=set();readable=set();by_true=Counter()
    for a,old in zip(run.events,legacy["actions"]):
        for k in ("i","mode","task","action","root","src","dst","success","start","time","fees"):
            if k in ("start","time"):
                require(abs(a[k]-old[k])<1e-7,"clock")
            elif k=="fees":
                require(set(a[k])==set(old[k]) and all(abs(v-old[k][key])<1e-8 for key,v in a[k].items()),"cost")
            else: require(a[k]==old[k],k)
        if a["task"]!="severe:"+SET["column"]:
            require(len(a["readings"])==len(old["readings"]),"legacy count")
            for newrow,original in zip(a["readings"],old["readings"]):
                require(packed(newrow[:3])==packed(original[:3]) and max(abs(newrow[j]-original[j]) for j in (3,4))<TOL,"legacy reading")
            continue
        counts["attempts"]+=1
        if not a["success"]:
            require(not a["readings"],"failed acquisition has reports");counts["failed"]+=1
        for pid,recipe,wire,_,_ in a["readings"]:
            z=SurfaceReport.from_wire(wire)
            require(recipe[0]==VERSION and (a["root"],pid) not in seen,"binding or duplicate root")
            seen.add((a["root"],pid));counts[z.extent]+=1;counts["reports"]+=1
            counts["shape_assessed"]+=z.shape!="unassessed";counts["exposure_seen"]+=z.exposure=="seen"
            counts["full_negative"]+=z.local_negative;counts["partial_not_seen"]+=z.extent=="partial" and z.exposure=="not_seen"
            if z.local_negative: expected_negative.add(pid)
            if z.shape!="unassessed":readable.add(pid)
            if z.exposure=="unknown":unknown.add(pid)
            if z.extent=="full" and z.exposure!="unknown":
                truth=world["cells"][pid][1];by_true[f"E{truth}_full_assessed"]+=1
                by_true[f"E{truth}_not_seen"]+=z.local_negative
    ledger=summary["surface_observation"]
    require(expected_negative==set(ledger["full_local_negative"]) and readable==set(ledger["shape_assessed"]),"bridge ledger counts")
    require(counts["failed"]>0 and counts["reports"]>0, "missing real failure or visual record")
    require(set(shadow)=={"1","8"}, "missing public decision windows")
    dump(OUT/"bridge_summary.json",dict(world=wid, summary=summary, P2_C1_counts=counts, confusion=by_true,
         compared_actions=len(run.events), public_state_shadow_decisions=shadow, paired_legacy_time=legacy["summary"]["time_s"],
         unassessed_exposure_sites=len(unknown),column_truth_count=sum(c[0] for k,c in world["cells"].items() if k.startswith(SET["column"]+":"))))
    with output(OUT/"bridge_events.jsonl.gz") as fd:
        for event in run.events:fd.write(packed(event)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("prepare","predict","score","fixtures","integration"))
    stages={"prepare":prepare,"predict":predict,"score":score,"fixtures":fixtures,"integration":integration}
    stages[parser.parse_args().stage]()
