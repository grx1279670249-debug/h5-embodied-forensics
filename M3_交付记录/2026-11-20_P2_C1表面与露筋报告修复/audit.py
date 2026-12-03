"""Independent scalar optical law, geometry and Bayesian checks against the retrieved outputs."""
import csv
import gzip
import hashlib
import itertools
import json
import math
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"source/code"))
from forensics.inference.h5_surface_evidence import SurfaceChannel, SurfaceEvidence
from forensics.inference.h5_view_evidence import STATES, Channel, Evidence
from forensics.sim.bridge_agents import platforms
from forensics.sim.bridge_geometry import build_bridge
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_observation import ObservationConfig

CFG=json.loads((HERE/"settings.json").read_text())
OUT=HERE/"results"; OLD=HERE.parent/"2026-11-18_视角相关取证与超声分配"
BASE=json.loads((OLD/"protocol.json").read_text())
GEO=json.loads((OUT/"geometry.json").read_text())
V=CFG["views"]; PID=CFG["fixture"]; REL=CFG["relations"]; TOL=CFG["numerical_tolerance"]
CAT=HERE.parent/"2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json"
ST=list(itertools.product(range(2),range(2),range(3),range(3),range(2),range(2)))
B,E,L,M,D,C=np.array(ST).T
BM=B.astype(bool); EM=E.astype(bool); DM=D.astype(bool)
VM="surface_visual.v2"


def check(ok, msg):
    if not ok:raise ValueError(msg)


def read_json(p):
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:return json.load(f)


def table(p):
    with (gzip.open(p,"rt",encoding="utf-8-sig",newline="") if p.suffix==".gz" else p.open(encoding="utf-8-sig",newline="")) as f:
        yield from csv.DictReader(f)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(rec):
    if rec[0]=="us":return ("us",float(rec[1]),tuple(rec[2]))
    return (rec[0],float(rec[1]),tuple(rec[2]),tuple(rec[3]))


def key(wire):
    s,x,m,y=wire["surface_mask"],wire["exposure"],wire["contour_mask"],wire["shape"]
    extent="full" if s==511 else ("partial" if s else "none")
    check(wire["schema"]==VM and wire["surface_extent"]==extent and 0<=s<=511 and 0<=m<=7,"bad wire domain")
    check((s or x=="unknown") and (x=="seen" or m==0) and ((m==7)==(y!="unassessed")),"bad public semantics")
    return (s,x,m,y)


def reduced(z):return "unresolved" if z[3]=="unassessed" else z[3]


@lru_cache(maxsize=None)
def emissions(rec, state):
    b,e,lip,m,internal,contact=state
    if rec[0]=="us":
        if not contact:return {"us:unknown":1.}
        p=BASE["us_sensitivity"]*BASE["us_quality"] if internal else BASE["us_fp"]
        return {"us:abnormal":p,"us:clear":1-p}
    _,q,bar,surf=rec
    s=surf[lip]; mask=bar[lip]
    unread=(s,"unknown",0,"unassessed")
    if s==0:return {unread:1.}
    reject=BASE["visual_reject"]
    pos=CFG["sensitivity"] if mask and e else 1-CFG["specificity"]
    d={unread:reject,(s,"not_seen",0,"unassessed"):(1-reject)*(1-pos)}
    if mask==7:
        rate=BASE["visual_sensitivity"]*q if (b and e) or m==2 else BASE["visual_fp"]
        for y,v in (("cue",rate),("suspected",(1-rate)/10),("clear",(1-rate)*.9)):
            d[s,"seen",7,y]=(1-reject)*pos*v
    else:d[s,"seen",mask,"unassessed"]=(1-reject)*pos
    return d


@lru_cache(maxsize=4096)
def matrices(rec,coarse=False):
    by_state=[emissions(rec,st) for st in ST]
    ds={}
    for j,dist in enumerate(by_state):
        check(all(p>=0 for p in dist.values()) and abs(math.fsum(dist.values())-1)<1e-12,"unnormalized independent law")
        for z,p in dist.items():
            lab=reduced(z) if coarse else z
            if lab not in ds:ds[lab]=np.zeros(len(ST))
            ds[lab][j]+=p
    return ds


@lru_cache(maxsize=None)
def prior(p,relation):
    p1,p0=REL[relation];lp=BASE["lip_probability"];fake=BASE["mimic"];glob=BASE["mimic_global_fraction"]
    def bern(bit,prob):return prob if bit else 1-prob
    w=np.array([bern(b,p)*bern(e,p1 if b else p0)*((1-lp,lp/2,lp/2)[l])*
                ((1-fake,fake*(1-glob),fake*glob)[m])*
                bern(d,BASE["internal_if_buckled"] if b else BASE["internal_if_not_buckled"])*
                bern(c,1-BASE["contact_failure"]) for b,e,l,m,d,c in ST])
    check(abs(sum(w)-1)<1e-12,"prior normalization")
    return w/w.sum()


def updated(w,like):
    raw=w*like; total=float(raw.sum());check(total>0,"impossible history")
    return raw/total


def check_geometry(catalog):
    task=catalog["tasks"]["severe:P2_C1"];patch=task["patches"][PID]
    region=[r for r in task["patches"].values() if r["region_id"]==patch["region_id"]]
    u,v=patch["uv_m"]
    us,vs=(sorted(set(r["uv_m"][axis] for r in region)) for axis in (0,1))
    du,dv=us[1]-us[0],vs[1]-vs[0]
    points=[(u+i*du/3,v+j*dv/3) for j in (-1,0,1) for i in (-1,0,1)]
    bar=[(u+offset,v) for offset in BASE["witness_offsets_m"]]
    check(np.max(abs(np.array(points)-GEO["grid_uv"]))<1e-12 and np.max(abs(np.array(bar)-GEO["bar_uv"]))<1e-12,"grid registration")
    g=build_bridge(DrawingBridgeConfig());surface=g.surface(task["surface_id"])
    agent=platforms(("spatial",))[0]; optical=ObservationConfig()
    target=np.array(surface.point(u,v)); normal=np.array(surface.normal(u,v)); tangent=np.cross([0.,0.,1.],normal);tangent/=np.linalg.norm(tangent)
    up=np.cross(normal,tangent)
    nodes={n["id"]:n["position_m"] for n in catalog["nominal_graph"]["nodes"]}
    screen=GEO["screen"]
    def project(cam,point,depth):
        pa,pb=float(np.dot(point-target,normal)),float(np.dot(cam-target,normal))
        if min(pa,pb)<depth<max(pa,pb):
            # Intersect by signed-distance interpolation directly in world coordinates.
            cross=((pb-depth)*point+(depth-pa)*cam)/(pb-pa)-target
            return float(np.dot(cross,tangent)),float(np.dot(cross,up))
        return None
    n=0
    for vname,details in GEO["views"].items():
        cam=np.array(details["camera"]);forward=np.array(details["forward"])
        check(np.allclose(cam,nodes[details["node"]],rtol=0,atol=1e-12),"unregistered real pose")
        for ob in (False,True):
            rec=freeze(details["screen_recipe" if ob else "recipe"])
            for field,uvs,expected in (("surface",points,rec[3]),("bar",bar,rec[2])):
                actual=[0,0,0]
                centre_q=0.
                for j,(pu,pv) in enumerate(uvs):
                    pt=np.array(surface.point(pu,pv));ray=pt-cam;d=float(np.linalg.norm(ray));direction=ray/d
                    inc=float(np.dot(-direction,surface.normal(pu,pv)))
                    q=min(1.,max(0.,optical.quality_scale*agent.quality_multiplier*inc/(1+(d/5.)**2)))
                    if (d>agent.max_range_m or np.dot(direction,forward)<math.cos(math.radians(agent.fov_deg/2))
                            or inc<=0 or g.blocked(tuple(cam),tuple(pt)) or q+1e-12<BASE["visual_q"]):continue
                    xy=project(cam,pt,screen["depth"])
                    if ob and xy and abs(xy[0])<=screen["half_width"] and abs(xy[1])<=screen["half_height"]:continue
                    if field=="bar" and j==1:
                        centre_q=q
                    xy=project(cam,pt,BASE["lip_depth_m"])
                    for lip,side in enumerate((0,-1,1)):
                        if not side or xy is None or side*xy[0]>BASE["lip_edge_m"]:actual[lip]|=1<<j
                check(tuple(actual)==expected,f"{vname} / {ob} ray masks")
                if field=="bar":
                    check(abs(rec[1]-round(centre_q,8))<TOL,"independent centre quality")
                n+=len(uvs)*3
    return n


def frequency(public,private,recipes):
    cases=defaultdict(Counter); strata=defaultdict(Counter)
    for (sid,g,v),(a,b) in public.items():
        state=private[sid,g]
        for condition,lab in ((("second",v),b),(("joint",v),(a,b))):
            cases[(g,*condition)][lab]+=1;strata[(g,*condition)][state]+=1
        if v=="near":
            cases[g,"first",v][a]+=1;strata[g,"first",v][state]+=1
    bins=[]
    for (g,kind,v),observed in cases.items():
        expected=Counter(); variances=Counter()
        for st,n in strata[g,kind,v].items():
            da=emissions(recipes["near"],st);db=emissions(recipes[v],st)
            if kind=="joint":dist={(a,b):p*q for a,p in da.items() for b,q in db.items()}
            else:dist=da if kind=="first" else db
            for lab,prob in dist.items():
                expected[lab]+=n*prob;variances[lab]+=n*prob*(1-prob)
        for label in set(observed)|set(expected):
            bins.append((g,kind,v,str(label),observed[label],expected[label],variances[label]))
    # Check exposure prevalence separately in all four G and B strata.
    for g,relation in REL.items():
        for b in (0,1):
            parts=[st[1] for (sid,stream),st in private.items() if stream==g and st[0]==b]
            p=relation[0 if b else 1];bins.append((g,"latent_E","B"+str(b),"E=1",sum(parts),len(parts)*p,len(parts)*p*(1-p)))
    level=math.log(2*len(bins)/CFG["frequency_alpha_familywise"])
    out=[]
    for g,kind,v,lab,obs,exp,var in sorted(bins):
        bound=(math.sqrt(2*var*level)+2*level/3) if var>1e-12 else 1e-10
        check(abs(obs-exp)<=bound,(g,kind,v,lab,obs,exp,bound))
        out.append([g,kind,v,lab,obs,exp,var,bound])
    with (HERE/"频率核对.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["stream","check","view","report","observed","expected","variance","bound"]);w.writerows(out)
    return len(bins),max(abs(r[4]-r[5])/r[7] for r in out)


def outcome_counts(public,private):
    expected=defaultdict(Counter)
    for (sid,g,v),(first,second) in public.items():
        b,e,_,m,_,_=private[sid,g]
        for name,z in [(v,second)]+([("first",first)] if v=="near" else []):
            mask,x,_,shape=z; extent="full" if mask==511 else ("partial" if mask else "none")
            c=expected[g,name]
            for k,yes in dict(n=True,exposure_unknown=x=="unknown",exposure_seen=x=="seen",
                    full_not_seen=mask==511 and x=="not_seen",partial_not_seen=0<mask<511 and x=="not_seen",
                    E0_assessed=e==0 and x!="unknown",E0_seen=e==0 and x=="seen",
                    E1_full_assessed=e==1 and mask==511 and x!="unknown",E1_full_not_seen=e==1 and mask==511 and x=="not_seen",
                    shape_assessed=shape!="unassessed",shape_unassessed=shape=="unassessed",
                    B0_shape_assessed=b==0 and shape!="unassessed",B0_cue=b==0 and shape=="cue",
                    B1_shape_assessed=b==1 and shape!="unassessed",B1_assessed_without_cue=b==1 and shape not in ("unassessed","cue"),
                    E0_apparent_shape_assessed=e==0 and shape!="unassessed",
                    B1_cue_with_direct_support=b==1 and e==1 and m!=2 and shape=="cue",
                    B1_cue_without_direct_support=b==1 and (e==0 or m==2) and shape=="cue").items():
                c[k]+=int(yes)
            c["surface_"+extent]+=1
    for row in table(OUT/"report_counts.csv"):
        c=expected.pop((row.pop("stream"),row.pop("view")))
        check(all(int(n)==c[k] for k,n in row.items()),"exposure/shape count")
    check(not expected,"missing report subgroup")


def audit_pairs(private,public,recipes):
    @lru_cache(maxsize=None)
    def expected(assume,v,a,b,coarse):
        w=prior(.5,assume)
        result=[(float(w[BM].sum()),float(w[EM].sum()))]
        for recipe,label in ((recipes["near"],a),(recipes[v],b)):
            vals=matrices(recipe,coarse)
            w=updated(w,vals[reduced(label) if coarse else label])
            result.append((float(w[BM].sum()),float(w[EM].sum())))
        return tuple(x[0] for x in result)+tuple(x[1] for x in result)
    predictions=iter(table(OUT/"predictions.csv.gz")); scored=iter(table(OUT/"sample_scores.csv.gz"))
    seen=set(); sums=defaultdict(list); error=0.
    for p,s in zip(predictions,scored,strict=True):
        pk=tuple(p[k] for k in ("sample","stream","view","assumed_relation","format"))
        check(pk==tuple(s[k] for k in ("sample","stream","view","assumed_relation","format")) and pk not in seen,"score binding")
        seen.add(pk);sid,g,v,a,f=pk;b,e=private[sid,g][:2]; report=public[sid,g,v]
        check((int(s["B"]),int(s["E"]))==(b,e),"wrong held-out labels")
        probs=expected(a,v,*report,f=="coarsened")
        l=[(x-y)**2 for x,y in zip(probs,(b,b,b,e,e,e))];l.extend([l[0]-l[1],l[1]-l[2]])
        fields=[f"p{y}{i}" for y in ("B","E") for i in range(3)]
        scorefields=[f"Brier{y}{i}" for y in ("B","E") for i in range(3)]+["B_gain1","B_gain2"]
        error=max(error,*(abs(float(p[k])-x) for k,x in zip(fields,probs)),*(abs(float(s[k])-x) for k,x in zip(scorefields,l)))
        for group in ("all",f"B{b}",f"B{b}_E{e}"):
            sums[g,v,a,f,group].append(l)
    check(len(seen)==65536 and error<TOL,"complete score and probability reproduction")
    groups=0
    for r in table(OUT/"scores_by_condition.csv"):
        k=tuple(r[n] for n in ("stream","view","assumed_relation","format","group"))
        vals=sums.pop(k);check(len(vals)==int(r["n"]),"stratum denominator")
        for j,name in enumerate(scorefields):
            error=max(error,abs(math.fsum(x[j] for x in vals)/len(vals)-float(r[name])))
        groups+=1
    check(not sums and error<TOL,"stratified scores")
    return dict(score_rows=len(seen),probabilities=len(seen)*6,stage_losses=len(seen)*6,strata=groups,max_error=error)


def expected_gain(weights,recipe):
    outcomes=matrices(recipe)
    event=BM|DM
    e=weights[event].sum(); pB=weights[BM].sum();pD=weights[DM].sum()
    risk=lambda p:min(BASE["miss_to_false_referral_loss"]*p,1-p)
    avg_risk=avg_var=0.
    for likelihood in outcomes.values():
        mass=weights*likelihood;prob=float(mass.sum())
        if not prob:continue
        post=mass/prob
        pb,pd=post[BM].sum(),post[DM].sum()
        avg_risk+=prob*risk(post[event].sum())
        avg_var+=prob*(pb*(1-pb)+pd*(1-pd))
    return max(0.,risk(e)-avg_risk+BASE["loss_tie_weight"]*(pB*(1-pB)+pD*(1-pD)-avg_var))


def bridge_check(public_catalog):
    from forensics.sim.h5_view_opportunities import Access
    from forensics.policies.h5_view_allocation import as_recipe
    old=read_json(OLD/f"results/runs/W01/W01_declared_12663_B_0.json.gz")
    logfile=OUT/"bridge_events.jsonl.gz"
    with gzip.open(logfile,"rt") as f:acts=[json.loads(s) for s in f]
    summary=read_json(OUT/"bridge_summary.json")
    original_world=read_json(OLD/"prepared/private/W01.json.gz")
    physical={}
    for site,cell in original_world["cells"].items():
        if site.startswith("P2_C1:"):
            seed=(original_world["environment_seed"],VM,"fixed_exposure",site)
            uniform=random.Random(int.from_bytes(hashlib.sha256(repr(seed).encode()).digest()[:16],"big")).random()
            physical[site]=(cell[0], int(uniform < REL[CFG["bridge_relation"]][0 if cell[0] else 1]))
    original=read_json(OLD/"prepared/public_prior.json")
    options=read_json(OLD/"prepared/view_catalogue.json.gz")
    route=read_json(HERE.parent/"2026-11-08_全桥预算档位与参考策略/public_route_budget_v1/route_C-pier.json")["steps"]
    cfg=dict(BASE,surface_observation=dict(schema=VM,components=["P2_C1"],exposure_if_buckled=.70,
             exposure_if_not_buckled=.40,exposure_sensitivity=.9,exposure_specificity=.95))
    access=Access(public_catalog,route,cfg,options)
    weights={};probs={};full=set();seen=set();assessed=set();partial=set();union=defaultdict(int)
    fullviews=set();cues=set();clears=set();roots=set();merr=0.;windows=0;gain_checks=0
    observed_counts=Counter();exposure_truth=Counter()
    shadow={v["after_action_index"]:v for v in summary["public_state_shadow_decisions"].values()}
    for new,leg in zip(acts,old["actions"],strict=True):
        check(all(new[k]==leg[k] for k in ("i","success","src","dst","root","task","action","mode")),"fixed route")
        check(abs(new["time"]-leg["time"])<1e-7 and abs(new["start"]-leg["start"])<1e-7 and
              all(abs(val-leg["fees"][k])<1e-8 for k,val in new["fees"].items()),"accounting")
        check(new["success"] or not new["readings"],"failed capture released evidence")
        if new["task"]=="severe:P2_C1":
            observed_counts["attempts"]+=1
            observed_counts["failed"]+=int(not new["success"])
            for pid,raw,z,p,q in new["readings"]:
                rec=freeze(raw);label=key(z);lik=matrices(rec)[label]
                check((new["root"],pid) not in roots,"duplicate fact");roots.add((new["root"],pid))
                initial=prior(original[pid],"positive")
                w=updated(weights.get(pid,initial),lik);weights[pid]=w
                joint=initial*lik
                l1=joint[BM].sum()/original[pid];l0=joint[~BM].sum()/(1-original[pid])
                prev=probs.get(pid,original[pid]);qn=prev*l1/(prev*l1+(1-prev)*l0);probs[pid]=qn
                merr=max(merr,abs(p-w[BM].sum()),abs(q-qn))
                mask,x,bar,y=label;union[pid]|=mask
                observed_counts["reports"]+=1
                observed_counts[z["surface_extent"]]+=1
                observed_counts["shape_assessed"]+=y!="unassessed"
                observed_counts["exposure_seen"]+=x=="seen"
                observed_counts["full_negative"]+=mask==511 and x=="not_seen"
                observed_counts["partial_not_seen"]+=0<mask<511 and x=="not_seen"
                if mask==511 and x!="unknown":
                    e=physical[pid][1];exposure_truth[f"E{e}_full_assessed"]+=1
                    exposure_truth[f"E{e}_not_seen"]+=x=="not_seen"
                if mask==511:fullviews.add(pid)
                if x=="seen":seen.add(pid)
                if x=="not_seen" and mask==511:full.add(pid)
                if x=="not_seen" and mask<511:partial.add(pid)
                if y!="unassessed":assessed.add(pid)
                if y=="cue":cues.add(pid)
                if y=="clear":clears.add(pid)
        if new["i"] in shadow:
            result=shadow[new["i"]];windows+=1
            for aid,gain,available,cost in result["visual_gains"]:
                op=access.options[aid];pid=op["pid"];w=weights.get(pid,prior(original[pid],"positive"))
                ref=expected_gain(w,freeze(op["recipe"]))
                merr=max(merr,abs(ref-gain));gain_checks+=1
            chosen=result["chosen"];op=access.options[chosen["action"]];pid=op["pid"]
            wanted=expected_gain(weights.get(pid,prior(original[pid],"positive")),as_recipe(op["recipe"]))
            merr=max(merr,abs(wanted-chosen["expected_gain"]),
                     abs((1-BASE["failure"])*wanted/chosen["incremental_cost_s"]-chosen["score"]))
    ledger=summary["summary"]["surface_observation"]
    for field,exp in [("full_single_capture",fullviews),("exposure_seen",seen),("full_local_negative",full),
                      ("partial_not_seen",partial),("shape_assessed",assessed),("shape_cues",cues),("shape_no_cue",clears),
                      ("exposure_conflicts",seen&full),("local_exposure_checked",(seen|full)-(seen&full))]:
        check(set(ledger[field])==exp,"ledger "+field)
    check(ledger["surface_union_masks"]==union and not summary["summary"]["full_task_complete"] and
          not summary["summary"]["engineering_confirmation"],"geometric scope or declaration")
    check(observed_counts==Counter(summary["P2_C1_counts"]) and exposure_truth==Counter(summary["confusion"]) and
          sum(b for b,e in physical.values())==summary["column_truth_count"],"bridge exposure counts or truth binding")
    check(merr<TOL and len(acts)==1729 and windows==2 and gain_checks>0,"fixed route or decision gain")
    return dict(actions=len(acts),unique_P2_C1_capture_sites=len(roots),candidate_visual_values=gain_checks,
                choice_windows=windows,max_error=merr,forbidden_partial_negative=0,unassessed_in_shape_qualification=0,
                false_column_conclusions=0,duplicate_weighted_facts=0)


def main():
    manifest=read_json(HERE/"server_manifest.json")["files"]
    for n,(size,want) in manifest.items():check((HERE/n).stat().st_size==size and sha(HERE/n)==want,n)
    for n,want in read_json(OUT/"inputs.json")["files"].items():check(sha(OLD/n)==want,n)
    catalog=read_json(CAT);geom_checked=check_geometry(catalog)
    recipes={v:freeze(GEO["views"][v]["recipe"]) for v in V}
    private={};u_by_id={};archives={}
    old={r["specimen"]:(int(r["truth"]),int(r["lip"]),int(r["mimic"])) for r in table(OLD/"results/single_column_pairs.csv")}
    for r in table(OUT/"private_samples.csv.gz"):
        sid,g=r["sample"],r["stream"]; b,e,lip,m=(int(r[k]) for k in ("buckled","exposed","lip","mimic"))
        u=float(r["exposure_u"]);check(u_by_id.setdefault(sid,u)==u and
              archives.setdefault(sid,r["archive_id"])==r["archive_id"] and old[r["archive_id"]]==(b,lip,m),"paired generators")
        check(e==int(u<REL[g][0 if b else 1]),"paired exposure draw")
        check((sid,g) not in private,"duplicate private label");private[sid,g]=(b,e,lip,m,0,1)
    check(len(private)==4096 and len(set(archives.values()))==2048,"private sample count")
    public={};firsts={};root_pairs=set()
    for r in table(OUT/"public_pairs.csv.gz"):
        check(set(r)=={"sample","stream","view","first_root","second_root","first","second"},"public input schema")
        sid,g,v=r["sample"],r["stream"],r["view"]
        a,b=key(json.loads(r["first"])),key(json.loads(r["second"]))
        check(firsts.setdefault((sid,g),(r["first_root"],a))==(r["first_root"],a),"nonshared first look")
        check((g,r["second_root"]) not in root_pairs and r["first_root"]!=r["second_root"],"bad capture root")
        root_pairs.add((g,r["second_root"]))
        st=private[sid,g]
        check(emissions(recipes["near"],st).get(a,0)>0 and emissions(recipes[v],st).get(b,0)>0,"impossible sampled report")
        check((sid,g,v) not in public,"duplicate public row");public[sid,g,v]=(a,b)
    check(len(public)==16384,"public paired count")
    for sid in archives:
        if private[sid,"independent"]==private[sid,"positive"]:
            check(all(public[sid,"independent",v]==public[sid,"positive",v] for v in V),"readout noise coupling")
    outcome_counts(public,private);frequency_checks,worst=frequency(public,private,recipes)
    lawmax=0.;law_values=0;semantic_checks=0
    for name,relation in REL.items():
        cfg=dict(BASE,surface_observation=dict(schema=VM,components=["P2_C1"],exposure_if_buckled=relation[0],
                 exposure_if_not_buckled=relation[1],exposure_sensitivity=.9,exposure_specificity=.95))
        ch=SurfaceChannel.from_protocol(cfg)
        for g in GEO["views"].values():
            for rk in ("recipe","screen_recipe"):
                rec=freeze(g[rk]); labs,law=ch.law(rec); ref=matrices(rec)
                for lab,row in zip(labs,law):
                    lawmax=max(lawmax,float(np.max(np.abs(row-ref[key(lab.to_wire())]))));law_values+=len(row)
                    state=SurfaceEvidence({PID:.5},cfg)
                    state.update(PID,"once",rec,lab)
                    ledger=state.surface_summary()
                    check((PID in ledger["full_local_negative"])==(lab.surface_mask==511 and lab.exposure=="not_seen"),
                          "partial/unknown miscounted as full negative")
                    check((PID in ledger["shape_assessed"])==(lab.exposure=="seen" and lab.shape!="unassessed"),
                          "exposure-only event entered shape assessment")
                    b0=state.probability(PID)
                    check(not state.update(PID,"once",rec,lab) and state.probability(PID)==b0 and
                          len(state.sources)==1 and state.surface_summary()==ledger,"retransmission counted")
                    semantic_checks+=1
                check({key(l.to_wire()) for l in labs}=={k for k,v in ref.items() if np.any(v)},"full report support")
        lawmax=max(lawmax,float(np.max(np.abs(ch.initial(.5)-prior(.5,name)))))
    check(lawmax<TOL,"joint emission model")
    shared_false_true=0
    for rec in recipes.values():
        for lip,m in itertools.product(range(3),range(3)):
            fake=emissions(rec,(0,0,lip,m,0,1))
            true_bar=emissions(rec,(0,1,lip,m,0,1))
            check(fake==emissions(rec,(1,0,lip,m,0,1)),"hidden true B changes the direct shape readout")
            false_positive_keys={lab for lab,val in fake.items() if val>0 and lab[1]=="seen"}
            check(all(true_bar.get(label,0)>0 for label in false_positive_keys),"truth-revealing contour tag")
            shared_false_true+=len(false_positive_keys)
    paired=audit_pairs(private,public,recipes);bridge=bridge_check(catalog)
    # Read old string-only records through the version-1 decoder and reproduce the original per-branch probabilities.
    channel=Channel.from_protocol(BASE); old_fixture=read_json(OLD/"results/single_column.json")["public_candidates"]
    @lru_cache(None)
    def legacy_prediction(v,a,b):
        state=Evidence({PID:.5},channel)
        for root,name,z in (("first","near",a),("second",v,b)):
            r=old_fixture[name]["recipe"];state.update(PID,root,(r[0],r[1],tuple(r[2])),z)
        return state.probability(PID),state.independent[PID]
    err=0.;num=0
    for r in table(OLD/"results/single_column_pairs.csv"):
        p,q=legacy_prediction(r["second_view"],r["first"],r["second"])
        err=max(err,abs(p-float(r["posterior"])),abs(q-float(r["naive"])));num+=2
    check(err<TOL and num==16384,"legacy archive regression")
    out=dict(status="PASS",server_files=len(manifest),paired_references=paired,bridge=bridge,geometry_ray_tests=geom_checked,
             law_values=law_values,largest_law_error=lawmax,frequency_checks=frequency_checks,largest_deviation_fraction_of_bound=worst,
             familywise_alpha=CFG["frequency_alpha_familywise"],legacy_archived_values=num,max_legacy_error=err,
             tested_report_ledger_retransmissions=semantic_checks, shared_genuine_and_mistaken_positive_labels=shared_false_true,
             tolerance=TOL,implementation_sha=sha(Path(__file__)))
    (HERE/"独立核验.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(out,ensure_ascii=False))


if __name__=="__main__":
    main()
