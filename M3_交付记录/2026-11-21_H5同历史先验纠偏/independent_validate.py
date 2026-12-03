"""Independent scalar readout enumeration and analytic Laplace integration; never imports the inference module."""
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from functools import lru_cache
import json
import math
import random
import shutil
import subprocess
import tempfile
import time
from common import *


@lru_cache(None)
def scalar_likelihood(reports, relation, settings):
    cfg=dict(settings)
    def single(b,e,lip,mimic,recipe,obs):
        quality,bars,surfaces=recipe[1:]
        surface=surfaces[lip];bar=bars[lip];mask,exposure,contour,shape=obs
        if mask!=surface:return 0.
        if not surface:return float(exposure=="unknown" and contour==0 and shape=="unassessed")
        if exposure=="unknown":return cfg["visual_reject"] if contour==0 and shape=="unassessed" else 0.
        visible=e and bar!=0; detect=PROTOCOL["exposure_sensitivity"] if visible else 1-PROTOCOL["exposure_specificity"]
        ready=1-cfg["visual_reject"]
        if exposure=="not_seen":return ready*(1-detect) if contour==0 and shape=="unassessed" else 0.
        if contour!=bar:return 0.
        if bar!=7:return ready*detect if shape=="unassessed" else 0.
        cue=cfg["visual_sensitivity"]*quality if (visible and b) or mimic==2 else cfg["visual_fp"]
        return ready*detect*{"cue":cue,"suspected":.1*(1-cue),"clear":.9*(1-cue)}[shape]
    result=[]
    for b in (0,1):
        pe=relation[0 if b else 1];p_lip=cfg["lip_probability"];p_m=cfg["mimic"];g=cfg["mimic_global_fraction"]
        terms=[]
        for e,we in enumerate((1-pe,pe)):
            for lip,wl in enumerate((1-p_lip,p_lip/2,p_lip/2)):
                for m,wm in enumerate((1-p_m,p_m*(1-g),p_m*g)):
                    terms.append(we*wl*wm*math.prod(single(b,e,lip,m,r,o) for r,o in reports))
        result.append(math.fsum(terms))
    return result


def parse(recipe,wire):
    return ((recipe[0],recipe[1],tuple(recipe[2]),tuple(recipe[3])),
            (wire["surface_mask"],wire["exposure"],wire["contour_mask"],wire["shape"]))


def exact_spatial(data,structural,evidence,settings):
    """For Gamma(1,1), each exponential term integrates exactly as 1/(1+area)."""
    D=lambda x:Decimal(str(x))
    with localcontext() as ctx:
        ctx.prec=50
        ids=sorted(structural);areas={k:D(data["area"][k]) for k in ids};total=sum(areas.values())
        shares={k:a/total for k,a in areas.items()}
        l={p:tuple(D(x) for x in scalar_likelihood(tuple(seq),tuple(PROTOCOL["world_exposure_relation"]),settings))
           for p,seq in evidence.items()}
        one=Decimal(1);zero=Decimal(0)
        s={k:D(structural[k]) for k in ids};zs=one;none_s=one;none_f=one/2
        for k in ids:
            a,b=l.get(k,(one,one));zs*=a*(one-s[k])+b*s[k];none_s*=(one-s[k])*a;none_f*=a
        @lru_cache(None)
        def expand(omit):
            terms={zero:one}
            for k,(a,b) in l.items():
                if k==omit:continue
                out=defaultdict(Decimal)
                for exponent,coef in terms.items():
                    out[exponent]+=coef*b;out[exponent+shares[k]]+=coef*(a-b)
                terms=out
            return terms
        @lru_cache(None)
        def integral(omit,shift):
            return sum(v/(1+k+shift) for k,v in expand(omit).items())
        zf=integral(None,zero);w=zs/(zs+zf);sf=1-none_s/zs;ff=1-none_f/zf
        got={"fixed":{"patch":[],"trust":.5,"any":float((sf+ff)/2)},
             "adaptive":{"patch":[],"trust":float(w),"any":float(w*sf+(1-w)*ff)},"local":{"patch":[]}}
        for k in ids:
            a,b=l.get(k,(one,one));ps=s[k]*b/((1-s[k])*a+s[k]*b)
            pf=1-a*integral(k if k in l else None,shares[k])/zf
            p0=(s[k]+shares[k]/(1+shares[k]))/2
            got["fixed"]["patch"].append(float((ps+pf)/2))
            got["adaptive"]["patch"].append(float(w*ps+(1-w)*pf))
            got["local"]["patch"].append(float(p0*b/((1-p0)*a+p0*b)))
        return got


def check_public_only(result):
    """Second real predictor process with decoy labels, remapped IDs and a shuffled public row order."""
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/"root";p=root/"studies"/"blind";p.mkdir(parents=True)
        for k in ("common.py","protocol.json","predict.py"):shutil.copyfile(HERE/k,p/k)
        (p/"source").symlink_to(HERE/"source",target_is_directory=True)
        shutil.copytree(INPUT/"public",p/"inputs/public");(p/"inputs/private").mkdir()
        def run_predict(out):
            rr=subprocess.run([sys.executable,"-B",str(p/"predict.py")],cwd=p,env={**os.environ,"H5_TRUST_OUTPUT":str(out)},
                              capture_output=True,text=True)
            require(rr.returncode==0,rr.stderr)
        # Compare permutations under one numerical environment; cross-machine accuracy is checked separately.
        base=p/"baseline";(base/"public").mkdir(parents=True)
        for name in ("column_histories.jsonl.gz","target_registration.json"):
            shutil.copyfile(result/"public"/name,base/"public"/name)
        for name in ("column_truth.json.gz","specimens.json.gz","pair_index.jsonl.gz"):
            shutil.copyfile(INPUT/"private"/name,p/"inputs/private"/name)
        run_predict(base)
        # These deliberately contradictory sidecars do not participate in blind replay.
        for k in ("column_truth.json.gz","specimens.json.gz"):write(p/"inputs/private"/k,{"invalid_decoy":True})
        write(p/"inputs/private/pair_index.jsonl.gz",[{"stream":"decoy"}],stream=True)
        out=p/"recomputed";(out/"public").mkdir(parents=True)
        shutil.copyfile(result/"public/target_registration.json",out/"public/target_registration.json")
        episodes=list(lines(result/"public/column_histories.jsonl.gz"));rng=random.Random(2026112191);rng.shuffle(episodes)
        rename={h["history"]:f"changed-{i:02d}" for i,h in enumerate(episodes)}
        write(out/"public/column_histories.jsonl.gz",[dict(h,history=rename[h["history"]]) for h in episodes],stream=True)
        pairs=list(lines(INPUT/"public/paired_histories.jsonl.gz"));perm=list(range(len(pairs)));rng.shuffle(perm)
        write(p/"inputs/public/paired_histories.jsonl.gz",(pairs[i] for i in perm),stream=True)
        run_predict(out)
        expected={(rename[r["history"]],r["column"],r["profile"]):r["prefix"] for r in lines(base/"predictions/columns.jsonl.gz")}
        for r in lines(out/"predictions/columns.jsonl.gz"):
            require(expected.pop((r["history"],r["column"],r["profile"]))==r["prefix"],"private identity influenced column prediction")
        require(not expected,"missing compare rows")
        original=list(lines(base/"predictions/pairs.jsonl.gz"))
        for i,r in enumerate(lines(out/"predictions/pairs.jsonl.gz")):
            require(dict(r,row=perm[i])==original[perm[i]],"reordering changed local predictions")
        require(i+1==len(original),"pair count")


def numeric_difference(a,b):
    if isinstance(a,dict):
        require(set(a)==set(b),"different output fields")
        return max((numeric_difference(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,list):
        return max((numeric_difference(v,w) for v,w in zip(a,b,strict=True)),default=0.)
    if isinstance(a,float) or isinstance(b,float):return abs(a-b)
    require(a==b,"different discrete output")
    return 0.


def main():
    def completed(site):
        paths=[p.parent for p in (HERE/site).glob("*/receipt.json") if load(p)["status"]=="PASS"]
        require(len(paths)==1,"expected one completed frozen run per site")
        return paths[0]
    t=time.process_time();server=completed("run_autodl");local=completed("run_local")
    for run in (server,local):
        manifest=load(run/"manifest.json")
        require(all(sha(run/k)==h for k,h in manifest.items()) and load(run/"receipt.json")["status"]=="PASS","run integrity")
    remote=load(server/"manifest.json");loc=load(local/"manifest.json")
    names=set(remote)-{"receipt.json"}
    require(names==set(loc)-{"receipt.json"},"scientific output names")
    byte_match=sorted(k for k in names if remote[k]==loc[k])
    numerical={}
    for k in sorted(names-set(byte_match)):
        if k.endswith(".jsonl.gz"):
            numerical[k]=max(numeric_difference(a,b) for a,b in zip(lines(server/k),lines(local/k),strict=True))
        else:numerical[k]=numeric_difference(load(server/k),load(local/k))
    require(max(numerical.values(),default=0.)<=PROTOCOL["tolerance"],"cross-host output drift above tolerance")
    cfg=tuple(sorted(load(INPUT/"public/channel.json").items()))
    priors=load(INPUT/"public/column_priors.json");reg=load(server/"public/target_registration.json")["actions"]
    source={r["history"]:r["observations"] for r in lines(server/"public/column_histories.jsonl.gz")}
    raw={(r["history"],r["capture"]):r for r in lines(server/"public/execution_records.jsonl.gz")}
    for key,seq in source.items():
        for row in seq:
            old=raw[key,row["capture"]];chosen=[r for r in old["actual_readings"] if r[0]==row["patch"]]
            require((row["report"] is None and not old["success"] and not chosen) or
                    (old["success"] and len(chosen)==1 and chosen[0][2]==row["report"]),"physical capture/target")
    maxerr={"spatial":0.,"relation":0.,"cross_host":0.};nsp=0;npair=0
    for row,lr in zip(lines(server/"predictions/columns.jsonl.gz"),lines(local/"predictions/columns.jsonl.gz"),strict=True):
        c=row["column"];h=row["history"];variant=row["profile"];data=priors[c]
        require((lr["history"],lr["profile"],lr["column"])==(h,variant,c),"different replay identity")
        orig=data["structural"];ss=orig.copy()
        if variant!="declared":
            for area in {round(x,10) for x in data["area"].values()}:
                keys=sorted((k for k,a in data["area"].items() if round(a,10)==area),key=lambda k:(orig[k],k))
                for i,k in enumerate(keys):ss[k]=orig[keys[-i-1]]
        seq=[r for r in source[h] if r["column"]==c]; ev=defaultdict(list)
        for i,(step,ls) in enumerate(zip(row["prefix"],lr["prefix"],strict=True)):
            if i and seq[i-1]["report"] is not None:
                r=seq[i-1];ev[r["patch"]].append(parse(reg[r["action"]]["recipe"],r["report"]))
            want=exact_spatial(data,ss,ev,cfg)
            for method in ("fixed","adaptive","local"):
                for k,ref in want[method].items():
                    a=step[method][k];b=ls[method][k]
                    for estimate,other,reference in (zip(a,b,ref,strict=True) if k=="patch" else [(a,b,ref)]):
                        maxerr["spatial"]=max(maxerr["spatial"],abs(estimate-reference));nsp+=1
                        maxerr["cross_host"]=max(maxerr["cross_host"],abs(estimate-other))
    g=load(INPUT/"public/fixture.json");flat_stats=defaultdict(Counter)
    for public,row,side in zip(lines(INPUT/"public/paired_histories.jsonl.gz"),lines(server/"predictions/pairs.jsonl.gz"),
                               lines(INPUT/"private/pair_index.jsonl.gz"),strict=True):
        obs=[];rel=PROTOCOL["local_relation_probe"]["assumptions"]
        for i,got in enumerate(row["prefix"]):
            if i:
                r=public["observations"][i-1];obs.append(parse(g["views"][r["view"]],r["report"]))
            (a,b),(d,e)=[scalar_likelihood(tuple(obs),tuple(rel[k]),cfg) for k in ("structure","fallback")]
            s=a+b;f=d+e;w=s/(s+f)
            expected=dict(trust=w,structural=b/s,fallback=e/f,fixed=.5*(b/s+e/f),adaptive=(b+e)/(s+f))
            for k,v in expected.items():
                maxerr["relation"]=max(maxerr["relation"],abs(got[k]-v));npair+=1
        if not row["direct_shape"]:
            flat_stats[side["stream"]]["no_shape"]+=1
            flat_stats[side["stream"]]["no_shape_and_unchanged_trust"]+=int(abs(row["prefix"][-1]["trust"]-.5)<1e-10)
    require(max(maxerr.values())<=PROTOCOL["tolerance"],"independent probability mismatch")
    check_public_only(server)
    labels=load(INPUT/"private/column_truth.json.gz");exposure={}
    for c,data in priors.items():
        targeted={v["patch"] for v in reg.values() if v["column"]==c}
        assessed={(k,r["patch"]) for k,seq in source.items() for r in seq if r["column"]==c and r["success"]
                  and r["report"]["shape"]!="unassessed"}
        measured={(k,r["patch"]) for k,seq in source.items() for r in seq if r["column"]==c and r["success"]}
        exposure[c]=dict(registered_targets=len(targeted),world_patch_observed=len(measured),world_patch_shape_assessed=len(assessed),
            total_true_patches=sum(sum(l[c]["damage"].values()) for l in labels.values()),
            true_patches_targeted=sum(l[c]["damage"][k] for l in labels.values() for k in targeted),
            true_patches_with_shape=sum(labels[h][c]["damage"][p] for h,p in assessed))
    gains=defaultdict(float)
    for row in lines(server/"evaluation/spatial_prefixes.jsonl.gz"):
        if row["profile"]=="within_area_reversed" and row["step"]==9:
            gains[row["history"]]+=(row["fixed"]["any_brier"]-row["adaptive"]["any_brier"])/2
    largest=max(gains,key=lambda k:abs(gains[k]))
    omission=dict(largest_absolute_contribution_world=largest,world_gain=gains[largest],
                  mean_without_this_world=(sum(gains.values())-gains[largest])/(len(gains)-1),post_hoc_descriptive=True)
    result=dict(status="PASS",matched_scientific_files=byte_match,nonidentical_scientific_files=numerical,
                independent_spatial_values=nsp,independent_relation_values=npair,errors=maxerr,
                exact_fallback="50-decimal finite exponential expansion, analytic Laplace transform, no quadrature",
                recomputed_with_decoy_labels=True,opaque_history_ids_changed=len(source),public_pairs_permuted=16384,
                geometric_coverage=exposure,local_no_shape=dict(flat_stats),leave_one_world_out=omission,
                formula_cpu_s=time.process_time()-t)
    write(HERE/"独立复核.json",result);print(encode(result))


if __name__=="__main__":main()
