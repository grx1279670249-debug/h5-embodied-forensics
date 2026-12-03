"""Reconstruct stopping calls, scoring, calibration and optical posteriors independently of the trial scorer."""
from bisect import bisect_right
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.special import roots_laguerre
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from stop_common import HERE,OUT,COLUMN,PRO,study,load,sha,write,public_inputs
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.inference.h5_view_evidence import B_MASK
from forensics.policies.h5_view_allocation import as_recipe

METHODS=("first","vote","independent","h5","fixed")
GRID=tuple(k/100 for k in range(101))


def motion_reference():
    catalog=load(study.CAT)
    graph=catalog["nominal_graph"];nodes={n["id"]:i for i,n in enumerate(graph["nodes"])}
    a,b,l=zip(*[(nodes[e["start"]],nodes[e["end"]],e["length_m"]) for e in graph["edges"]])
    matrix=csr_matrix((l,(a,b)),shape=(len(nodes),len(nodes)))
    params=catalog["execution_parameters"]
    rate=params["time_multiplier"]/params["speed_m_s"]
    @lru_cache(maxsize=384)
    def row(src):return dijkstra(matrix,indices=nodes[src],directed=True)
    return graph["start"],lambda s,t:float(row(s)[nodes[t]])*rate


class Numerics:
    def __init__(self,panel,prior,ch):
        self.panel=panel;self.ch=ch
        self.ids=sorted(prior["area"]);self.at={p:i for i,p in enumerate(self.ids)}
        areas=np.array([prior["area"][p] for p in self.ids]);s=np.array([prior["structural"][p] for p in self.ids])
        by_area=defaultdict(list)
        for k in self.ids:by_area[round(prior["area"][k],10)].append(k)
        reverse=s.copy()
        for keys in by_area.values():
            order=sorted(keys,key=lambda k:(prior["structural"][k],k))
            for a,b in zip(order,reversed(order)):reverse[self.at[a]]=s[self.at[b]]
        self.structure={"declared":s,"within_area_reversed":reverse}
        nodes,self.weights=roots_laguerre(64)
        self.fallback=-np.expm1(-nodes[:,None]*(areas/areas.sum()))
        self.base=ch.initial(.5)*2

    @lru_cache(maxsize=32000)
    def likelihood(self,recipe,reading):
        labels,law=self.ch.law(recipe)
        arr=law[labels.index(reading)]
        return arr,np.array([(arr*self.base)[~B_MASK].sum(),(arr*self.base)[B_MASK].sum()])

    def posterior(self,factors,targets,mapping):
        keys=sorted(factors);ints=np.array([self.at[p] for p in keys]);want=[keys.index(p) for p in targets]
        l0,l1=np.array([factors[p] for p in keys]).T
        # Scale at each site; the common factor cancels in the branch odds.
        norm=np.maximum(l0,l1);l0,l1=l0/norm,l1/norm
        s=self.structure[mapping][ints];f=self.fallback[:,ints]
        ds=(1-s)*l0+s*l1;df=(1-f)*l0+f*l1
        zs=float(np.prod(ds));zfw=self.weights*np.prod(df,axis=1)
        ps=(s*l1/ds)[want];pf=(zfw@(f*l1/df)[:,want])/zfw.sum()
        adaptive=(zs*ps+zfw.sum()*pf)/(zs+zfw.sum())
        return dict(adaptive=adaptive,fixed=(ps+pf)/2)

    def check_world(self,tape,pred):
        shared={};ind={};shared_like={};cues=defaultdict(list);poses=defaultdict(list);seen=set()
        checks=0;max_diff=0.
        for j,e in enumerate(tape["events"]):
            p=e["patch"];root=e["capture"];assert root not in seen;seen.add(root)
            if p.startswith(COLUMN+":") and e["report"] is not None:
                rep=SurfaceReport.from_wire(e["report"])
                L,lb=self.likelihood(as_recipe(self.panel[e["action"]]["recipe"]),rep)
                value=shared.get(p,1)*L;shared[p]=value/value.max()
                product=ind.get(p,1)*lb;ind[p]=product/product.max()
                x=shared[p]*self.base
                shared_like[p]=[x[~B_MASK].sum(),x[B_MASK].sum()]
                if rep.shape=="cue":
                    cues[p].append(root);poses[p].append(e["pose"])
            candidates=sorted(cues)
            for var,methods in pred.items():
                if not candidates:
                    assert all(methods[m]["prefixes"][j]["proposal"] is None for m in METHODS)
                    continue
                joint=self.posterior(shared_like,candidates,var)
                separate=self.posterior(ind,candidates,var)
                for m,probs in (("h5",joint["adaptive"]),("fixed",joint["fixed"]),("independent",separate["adaptive"])):
                    row=methods[m]["prefixes"][j]["proposal"];k=row["patch"]
                    err=max(abs(row["score"]-max(probs)),abs(row["score"]-probs[candidates.index(k)]))
                    assert err<2e-10 and row["support"]==cues[k]
                    checks+=1;max_diff=max(max_diff,err)
                assert methods["first"]["prefixes"][j]["proposal"]["support"]==[cues[candidates[0]][0]]
                vote=methods["vote"]["prefixes"][j]["proposal"]
                eligible=[k for k in candidates if len(set(poses[k]))>=2]
                if eligible:
                    k=eligible[0];second=next(i for i,s in enumerate(poses[k]) if s!=poses[k][0])
                    assert vote["patch"]==k and vote["support"]==[cues[k][0],cues[k][second]]
                else:assert vote is None
        return checks,max_diff


def frontier(tape,method,trace,labels,panel):
    """First crossings for every cutoff in one forward pass, with a separate source and truth join."""
    first=[];cost=trace["init_s"];live={};steps=0;positive=any(v[0] for v in labels.values())
    for j,(e,row) in enumerate(zip(tape["events"],trace["prefixes"],strict=True),1):
        start=e["start_ready_s"]+cost
        if start+e["quote_s"]>240:
            end=(steps,min(240.,start),"budget")
            break
        steps=j;cost=row["judge_s"];when=e["common_s"]+cost
        if when>240:
            end=(steps,240.,"budget")
            break
        live[e["capture"]]=e
        prop=row["proposal"]
        if prop is None:continue
        if "transfer" in prop:
            end=(steps,when,"transferred");break
        n=bisect_right(GRID,prop["score"])
        if n<=len(first):continue
        site=prop["patch"];refs=prop["support"]
        assert refs and len(refs)==len(set(refs))
        eligible=[]
        for root in refs:
            record=live[root];meta=panel[record["action"]];b,ex,lip,*_=labels[site]
            assert record["patch"]==site and meta["pose"]==record["pose"]
            public=record["report"]
            assert record["success"] and public["exposure"]=="seen" and public["contour_mask"]==7 and public["shape"]=="cue"
            eligible.append(bool(b and ex and meta["recipe"][2][lip]==7))
        good=all(eligible);kind=None if good else ("empty_column" if not positive else
                       "wrong_site" if not labels[site][0] else "unsupported_site")
        first.extend([(int(good),int(not good),steps,when,site,tuple(refs),"positive",kind)]*(n-len(first)))
    else:
        when=tape["terminal_clock_s"]+cost
        end=(steps,min(240.,when),"budget" if when>240 else tape["end_reason"])
    k,t,term=end
    first.extend([(0,0,k,t,None,(),term,None)]*(102-len(first)))
    return first


def run(output=None):
    panel,prior,ch=public_inputs();numeric=Numerics(panel,prior,ch);origin,move=motion_reference()
    oldseed=set(load(OUT/"seeds.json")["prior_checked"]);ids=set();newseed=set();results={}
    lock=load(OUT/"cutoffs.lock.json")
    assert lock["calibrated_summary_sha"]==sha(OUT/"calibration/summary.json")
    assert lock["decisions_sha"]==sha(OUT/"calibration/decisions.json.gz")
    assert lock["utc"]<=load(OUT/"holdout_status.json")["started"]
    for split in ("historical","calibration","holdout"):
        summary=load(OUT/split/"summary.json");dec=load(OUT/split/"decisions.json.gz")
        counts=Counter();quality=Counter();example={};max_err=0.;max_motion=0.
        grid_rows=defaultdict(lambda:np.zeros((102,3)))
        deltas=Counter()
        for i in range(summary["worlds"]):
            fd=OUT/split/f"world_{i+1:03}"
            manifest=load(fd/"complete.json")
            assert all(sha(fd/f)==h for f,h in manifest["files"].items())
            base=load(fd/"private.json.gz")
            assert base["identity"] not in ids;ids.add(base["identity"])
            if split!="historical":
                seed=base["seed"];assert seed==PRO[split]["first_seed"]+i and seed not in oldseed|newseed;newseed.add(seed)
            labels={p:v for p,v in base["cells"].items() if p.startswith(COLUMN+":")}
            assert len(labels)==144
            tape=load(fd/"public.json.gz");pred=load(fd/"prefixes.json.gz")
            assert set(tape).isdisjoint({"cells","seed","identity","truth","generating_branch"})
            checks,err=numeric.check_world(tape,pred);counts["alternate_probabilities"]+=checks;max_err=max(max_err,err)
            clock=0.;src=origin;seen={};visits=defaultdict(set);reviewed=set();qualified=[];direct=[];c1=Counter()
            for e in tape["events"]:
                counts["actual_actions"]+=1
                a=e["action"];p=e["patch"];meta=panel[a]
                assert src==e["src"] and meta["node"]==e["dst"] and e["capture"] not in seen
                max_motion=max(max_motion,abs(move(src,meta["node"])-e["fees"]["movement"]))
                clock+=sum(e["fees"].values());assert abs(clock-e["physical_s"])<1e-7
                assert abs(e["quote_s"]-(e["fees"]["movement"]+meta["fixed_s"]))<1e-7
                if e["reason"].startswith("side_after_"):
                    root=e["reason"][len("side_after_"):];prev=seen[root]
                    assert prev["patch"]==p and prev["report"]["exposure"]=="seen" and prev["report"]["shape"] in ("cue","unassessed")
                    assert e["pose"] not in visits[p] and p not in reviewed and meta["view"] in ("left","right")
                    reviewed.add(p);counts["actual_side_reviews"]+=1
                visits[p].add(e["pose"]);seen[e["capture"]]=e;src=e["dst"]
                if not p.startswith(COLUMN+":"):continue
                c1[p]+=1
                r=e["report"]
                if r and r["shape"]=="cue":
                    assert r["contour_mask"]==7 and r["exposure"]=="seen"
                    qualified.append(e["capture"])
                    if labels[p][0] and labels[p][1] and meta["recipe"][2][labels[p][2]]==7:
                        direct.append(e["capture"])
            quality.update(worlds_with_candidate=int(bool(qualified)),worlds_with_genuine_acquired_support=int(bool(direct)),
                           worlds_with_side_review=int(bool(reviewed)),worlds_with_repeat=int(any(k>1 for k in c1.values())),
                           cue_readings=len(qualified),genuine_cue_readings=len(direct))
            for v,methods in pred.items():
                for m,tr in methods.items():
                    frontier_rows=frontier(tape,m,tr,labels,panel)
                    cut=summary["cutoffs"][m];selected=frontier_rows[101 if cut is None else cut]
                    good,bad,nsteps,t,site,refs,reason,kind=selected
                    saved=dec[v][m][i]
                    assert (good,bad,nsteps,site,refs,reason,kind)==(saved["correct"],saved["error"],saved["steps"],
                        saved["patch"],tuple(saved["support"]),saved["terminal"],saved["error_kind"])
                    assert abs(t-saved["time_s"])<1e-8
                    counts["frozen_decisions_checked"]+=1
                    if split!="holdout":
                        grid_rows[v,m]+=np.array([[r[0],r[1],r[3]] for r in frontier_rows])
                    if v=="declared" and m=="h5":
                        key="correct" if good else ("wrong" if bad else "undetermined")
                        if key not in example:
                            example[key]=dict(world=i+1,steps=nsteps,site=site,refs=refs,reason=reason,
                                actual_positive=bool(any(c[0] for c in labels.values())),reported_score=(tr["prefixes"][nsteps-1]["proposal"] or {}).get("score") if nsteps else None)
                if v=="declared":
                    h=dec[v]["h5"][i];o=dec[v]["independent"][i]
                    deltas["changed_declaration_or_site"]+=int((h["terminal"],h["patch"])!=(o["terminal"],o["patch"]))
                    deltas["same_decision_different_step"]+=int(h["steps"]!=o["steps"])
        assert max_motion<1e-7
        if split!="holdout":
            curves=load(OUT/split/"curves.json.gz")
            for (v,m),sums in grid_rows.items():
                for key,g in curves[v][m].items():
                    k=101 if key=="never" else int(key)
                    assert (sums[k,0],sums[k,1])==(g["correct"],g["errors"])
                    assert abs(sums[k,2]/summary["worlds"]-g["mean_time_s"])<1e-9
                if v=="declared" and m in METHODS[2:]:
                    candidates=[k for k in range(102) if sums[k,1]*100<=5*summary["worlds"]]
                    chosen=min(candidates,key=lambda k:(-sums[k,0],sums[k,1],sums[k,2],-k))
                    assert (None if chosen==101 else chosen)==summary["cutoffs"][m]
        else:
            assert summary["cutoffs"]==lock["cutoffs"]
        results[split]=dict(worlds=summary["worlds"],checks=dict(counts),actual_opportunities=dict(quality),
            h5_vs_independent=dict(deltas),earliest_examples=example,max_abs_posterior_diff=max_err,
            max_abs_movement_seconds_diff=max_motion)
    write(output or OUT/"independent_audit.json",dict(results=results,unique_worlds=len(ids),new_distinct_seeds=len(newseed),
         frozen_cutoffs_before_holdout=True,alternative_gamma_nodes=64,source="raw acquisitions, private cells, all public prefixes"))


if __name__=="__main__":run()
