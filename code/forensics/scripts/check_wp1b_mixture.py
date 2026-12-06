"""Independent T13 check with continuous structural worlds and continuous Gamma intensities."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import log_ndtr, ndtr
from scipy.stats import beta as beta_dist

from forensics.inference.h5_hypothesis_set import HypothesisSetBelief, make_hypotheses
from forensics.inference.h5_progression_physics import derive_parameters, p2_geometry
from forensics.sim.h5_progression_world import _Column, _calibrate
from forensics.sim.h5_wp1b_survey import ImageSurvey


SEED = 202612061311
HYPOTHESES = ("h00","h01","h10","h11","F")


def fallback_spall(cfg, params, column, area, mu):
    """Area-weighted S-prime prior using continuous integration independent of the node table."""
    sigma = math.hypot(params["beta_cap"],params["beta_demand"])
    kappa = params["kappa"]
    def integrand(t):
        z = mu+sigma*t
        h = {axis:np.zeros(len(area)) for axis in ("T","L")}
        for axis,end in column.hinges:
            v = z + params["log_offset"][axis]
            if axis=="L" and params["theta_cap"] is not None:
                v=min(v,math.log(params["theta_cap"]/params["theta_bb"]["L"]))
            length = params["lp"][axis]*np.clip(1+(kappa*math.exp(min(v,0))-1)/(kappa-1),1,2)
            w = column.weights(axis,end,np.array([min(length,params["spall_max_length"])]))[0]
            h[axis] += -log_ndtr(-(v+math.log(kappa))/params["beta_sp"])*w
        total = 0.
        for direction,risk in (("T",h["T"]),("L",h["L"]),("B",h["T"]+h["L"])):
            total += cfg["direction_prior"][direction]*float(area @ -np.expm1(-risk))
        return total*math.exp(-.5*t*t)/math.sqrt(2*math.pi)
    cuts = None
    if params["theta_cap"] is not None:
        cut=(math.log(params["theta_cap"]/params["theta_bb"]["L"])-params["log_offset"]["L"]-mu)/sigma
        cuts=[cut] if -12<cut<12 else None
    val,_ = quad_vec(integrand,-12.,12.,epsabs=1e-11,epsrel=1e-10,points=cuts)
    return float(val)


def physical_draws(rng,count,cfg,params,col,mu):
    d = rng.choice(("T","B","L"),count,p=[cfg["direction_prior"][v] for v in ("T","B","L")])
    z = rng.normal(mu,params["beta_demand"],count)-rng.normal(0.,params["beta_cap"],count)
    bb = np.zeros((count,len(col.zones)),bool)
    sp = np.zeros_like(bb)
    for axis,end in col.hinges:
        b,_ = col.sample_hinge(rng,d,z,axis,end,"B",False)
        s,_ = col.sample_hinge(rng,d,z,axis,end,"Sprime",False)
        bb |= b
        sp |= s
    slip = np.zeros(count,bool)
    if params["theta_cap"] is not None:
        bound=math.log(params["theta_cap"]/params["theta_bb"]["L"])-params["log_offset"]["L"]
        slip=(d!="T") & (z>=bound)
    return bb,bb|sp,slip


def evidence_registration(zones, hypotheses):
    """Freeze a legal, surprising survey source and the corresponding off-axis reacquisition."""
    survey=ImageSurvey(zones,hypotheses[0][1].cfg)
    prior=HypothesisSetBelief(hypotheses,.2)
    eligible=[]
    for pose in survey.initial_poses:
        for pid in survey.catalog.coverage[pose["id"]]:
            q=survey.catalog.qualities[pose["id"],pid]
            if q<.3:
                continue
            risk = prior.spall_probability(pid)
            if risk>=survey.params["surprise_threshold"]:
                continue
            selection=survey.select_relooks([dict(patch_id=pid,image_id=pose["id"],prior_spall=risk)])
            if selection:
                next_id=selection[0]["new_image"]
                eligible.append((-round(q,12),pid,pose["id"],next_id,risk))
    _,pid,first,second,pre=min(eligible)
    def wire(image):
        return dict(schema="far_spall.v2",capture_id=image+"|"+pid,image_id=image,
                    patch_id=pid,pose=survey.catalog.poses[image],
                    quality=survey.catalog.qualities[image,pid],report="seen")
    return wire(first),wire(second),pre


def rates(q):
    return .5+.35*min(1., (q-.3)/.3)


def run(worlds):
    if worlds<1_000_000:
        raise ValueError("the independent validation requires at least one million worlds")
    zones=p2_geometry()
    hyps=make_hypotheses(zones)
    first,second,prior_spall=evidence_registration(zones,hyps)
    ids=[z.patch_id for z in zones]
    area=np.array([z.area for z in zones])
    area/=area.sum()
    pos=ids.index(first["patch_id"])
    mu=_calibrate(hyps[0][1].cfg,derive_parameters(hyps[0][1].cfg))
    phys=[]
    fallback_s, fallback_slip=0.,0.
    for name,table,weight in hyps:
        cfg=table.cfg
        params=derive_parameters(cfg)
        col=_Column(zones,params,cfg["junction_hazard_share"])
        phys.append((cfg,params,col))
        fallback_s+=weight*fallback_spall(cfg,params,col,area,mu)
        if params["theta_cap"] is not None:
            threshold=math.log(params["theta_cap"]/params["theta_bb"]["L"])-params["log_offset"]["L"]
            active=1-cfg["direction_prior"]["T"]
            fallback_slip+=weight*active*ndtr((mu-threshold)/math.hypot(params["beta_cap"],params["beta_demand"]))
    wprior=[w*.8 for _,_,w in hyps]+[.2]
    labels=[*HYPOTHESES,"any",*["B/"+p for p in ids],*["S/"+p for p in ids]]
    # Both observed relook outcomes are scored, each with an actual bearing report of "not seen".
    cases=("relook_seen","relook_not_seen")
    hits=dict.fromkeys(cases,0)
    counts={c:np.zeros(len(labels),np.int64) for c in cases}
    rng=np.random.default_rng(SEED)
    for start in range(0,worlds,2048):
        n=min(2048,worlds-start)
        branch=rng.choice(5,n,p=wprior)
        for i in range(5):
            k=int((branch==i).sum())
            if not k:
                continue
            if i==4:
                bb=rng.random((k,len(area))) < -np.expm1(-rng.exponential(size=(k,1))*area)
                ss=bb | (rng.random(bb.shape)<fallback_s)
                slip=rng.random(k)<fallback_slip
            else:
                bb,ss,slip=physical_draws(rng,k,*phys[i],mu)
            seen=rng.random(k)<np.where(ss[:,pos],rates(first["quality"]),.05)
            side=rng.random(k)<np.where(ss[:,pos],rates(second["quality"]),.05)
            bearing=rng.random(k)<np.where(slip,.8,.05)
            for c, side_hit in zip(cases,(True,False)):
                keep=seen & ~bearing & (side==side_hit)
                matches=int(keep.sum())
                hits[c]+=matches
                counts[c][i]+=matches
                subset=bb[keep]
                counts[c][5:]+=np.r_[np.any(subset,axis=1).sum(),subset.sum(axis=0),ss[keep].sum(axis=0)]
    tail=.01/(2*len(cases)*len(labels))
    checks={}
    for c in cases:
        a=HypothesisSetBelief(hyps,.2)
        a.apply_far_record(first)
        a.apply_far_record(dict(second,report="seen" if c=="relook_seen" else "not_seen"))
        a.apply_bearing("slip","P2_C1",.75,"not_seen")
        snap=a.snapshot()["adaptive"]
        targets=np.r_[[snap["hypothesis_weights"][h] for h in HYPOTHESES],snap["any"],snap["patch"],snap["spall"]]
        n=hits[c]
        if not n:
            raise AssertionError("empty registered evidence condition")
        rows={}
        for key,k,prob in zip(labels,counts[c],targets):
            k=int(k)
            lo=0. if not k else float(beta_dist.ppf(tail,k,n-k+1))
            hi=1. if k==n else float(beta_dist.isf(tail,k+1,n-k))
            rows[key]=dict(k=k,n=n,empirical=k/n,posterior=float(prob),family_ci99=[lo,hi],
                           passed=bool(lo-2e-15<=prob<=hi+2e-15))
        checks[c]=dict(accepted=n,metrics=rows,failed=[key for key,val in rows.items() if not val["passed"]])
    return dict(schema="h5.wp1b.t13.v1",seed=SEED,worlds=worlds,passed=all(not c["failed"] for c in checks.values()),
                branch_order=HYPOTHESES,prior=wprior,continual_mu_z=mu,fallback_sprime=fallback_s,
                fallback_slip_probability=float(fallback_slip),first=first,relook_candidate=second,
                before_survey_spall=prior_spall,bearing=dict(column_id="P2_C1",quality=.75,report="not_seen"),
                mc_method="independent continuous demand, identical-location hinge-first thinning, continuous Gamma; 99% exact binomial family intervals across both conditions and all registered endpoints",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),checks=checks)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--worlds",type=int,default=1_000_000)
    args=cli.parse_args()
    result=run(args.worlds)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"passed":result["passed"],"matched":{k:v["accepted"] for k,v in result["checks"].items()}}))
    if not result["passed"]:
        raise SystemExit(1)
