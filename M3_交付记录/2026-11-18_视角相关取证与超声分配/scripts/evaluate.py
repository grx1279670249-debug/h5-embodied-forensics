"""Score frozen public trajectories and recheck probabilities using scalar-constructed likelihoods."""
import argparse
import math
import itertools
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from io_study import CAT,ROUTE,CONF,PREP,OUT,load,save,csvout,check,digest
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_view_opportunities import Access
from forensics.sim.h5_view_inspection import public_prior
from matrix import cases

class IndependentPosterior:
    def __init__(self,c):
        self.c=c
        self.s=list(itertools.product((0,1),(0,1),range(3),range(3),(0,1),(0,1)))
        self.y=np.array([s[0]==1 for s in self.s])

    @lru_cache(maxsize=1024)
    def prior(self,p):
        c=self.c
        masses=[]
        for b,e,l,m,d,contact in self.s:
            dv=c["internal_if_buckled"] if b else c["internal_if_not_buckled"]
            a=(p if b else 1-p)*(c["exposure"] if e else 1-c["exposure"])
            a*=((1-c["lip_probability"]) if l==0 else c["lip_probability"]/2)
            a*=((1-c["mimic"]) if m==0 else c["mimic"]*(c["mimic_global_fraction"] if m==2 else 1-c["mimic_global_fraction"]))
            masses.append(a*(dv if d else 1-dv)*((1-c["contact_failure"]) if contact else c["contact_failure"]))
        return np.array(masses)/sum(masses)

    @lru_cache(maxsize=9000)
    def likelihood(self,recipe,reading):
        mode,q,patterns=recipe;c=self.c;values=[]
        for b,e,lip,artifact,internal,contact in self.s:
            if mode=="us":
                if contact:
                    pos=c["us_sensitivity"]*c["us_quality"] if internal else c["us_fp"]
                    prob={"us:abnormal":pos,"us:clear":1-pos}.get(reading,0.)
                else:prob=float(reading=="us:unknown")
            else:
                mask=patterns[lip] if e else 0
                _,m,result=reading.split(":");m=int(m)
                if result=="unknown":prob=1 if not mask else c["visual_reject"]
                elif mask!=m or mask==0:prob=0.
                else:
                    positive=(b or artifact==2 or (artifact==1 and mask&2==0))
                    pos=(c["visual_sensitivity"]*q if positive else c["visual_fp"])
                    prob=(1-c["visual_reject"])*{"cue":pos,"suspected":(1-pos)*.1,"clear":(1-pos)*.9}[result]
            values.append(prob)
        return np.array(values)

def natural_groups(g):
    # A severe witness is fulfilled by any real successful view of it, independent of the selected action.
    severe={v["witness"]:k for k,v in g.mandatory.items() if v["witness"] is not None}
    return severe

def exercise(run,g,private,tape,prior,ind,route_costs,conf):
    actions=run["actions"];stats=Counter();kinds=Counter()
    initial=g.start;clock=0.;spent=Counter();acquired=set();qual=set();unknown=set()
    stocks={};naives={}; maxerr=0.;checks=0
    cues=defaultdict(list);valid_cues=defaultdict(set);any_cue=set();pred={}
    prompted_whole={};us_sites=set();abnormals=set()
    surf_covered=defaultdict(set);bearing=set();goals=set();severe_goals=natural_groups(g)
    read_roots=set();asked=Counter();pose_counts=Counter();image_counts=Counter();new_visits=Counter()
    eids=set();src_seed=private["environment_seed"];truth=private["cells"]
    # Reconstruct the masks implied by the actual option or frozen base camera for each outcome.
    def verify_rows(rows,expected_recipes,root,pose,occ,when):
        nonlocal checks,maxerr
        check([r[0] for r in rows]==[p for p,_ in expected_recipes],"actual target footprint")
        for raw,(p,geometry_recipe) in zip(rows,expected_recipes):
            _,rec,reading,qjoint,qind=raw; recipe=rec[0],float(rec[1]),tuple(rec[2])
            check(recipe==(geometry_recipe[0],float(geometry_recipe[1]),tuple(geometry_recipe[2])),"public feature geometry")
            check((root,p) not in read_roots,"reused physical reading");read_roots.add((root,p))
            b,e,l,m,d,contact=truth[p]
            rng=rng_for(src_seed,"view-modalities:reading",p,pose,occ)
            mask=recipe[2][l] if e else 0
            if recipe[0]=="us":
                if not contact:expected="us:unknown"
                else:
                    pos=conf["us_sensitivity"]*conf["us_quality"] if d else conf["us_fp"]
                    expected="us:abnormal" if rng.random()<pos else "us:clear"
            elif not mask or rng.random()<conf["visual_reject"]:expected="v:0:unknown"
            else:
                apparent=b or m==2 or (m==1 and mask&2==0)
                pos=conf["visual_sensitivity"]*recipe[1] if apparent else conf["visual_fp"]
                what="cue" if rng.random()<pos else ("suspected" if rng.random()<.1 else "clear")
                expected=f"v:{mask}:{what}"
            check(expected==reading,"independent sensor reconstruction")
            p0=prior[p];w0=ind.prior(p0);lik=ind.likelihood(recipe,reading)
            w=stocks.get(p,w0)*lik;w/=w.sum();stocks[p]=w;p1=float(w[ind.y].sum())
            n=naives.get(p,p0);weighted=w0*lik
            l1=weighted[ind.y].sum()/p0;l0=weighted[~ind.y].sum()/(1-p0)
            n=n*l1/(n*l1+(1-n)*l0);naives[p]=n
            maxerr=max(maxerr,abs(qjoint-p1),abs(qind-n));checks+=2
            if recipe[0]=="us":
                us_sites.add(p)
                if reading=="us:abnormal":abnormals.add(p)
                if reading=="us:unknown":stats["us_unreadable"]+=1
            else:
                acquired.add(p)
                if p in severe_goals:goals.add(severe_goals[p])
                if reading.endswith("unknown"):unknown.add(p)
                else:qual.add(p)
                if reading.endswith(":cue"):
                    any_cue.add(p)
                    if int(reading.split(":")[1])&2:
                        cues[p].append(root)
                        if b and e and m!=2:valid_cues[p].add(root)
            if cues[p]:
                for level in conf["review_display_thresholds"]:
                    if qjoint>=level and (p,level) not in pred:
                        pred[p,level]=(when,root,cues[p][0],bool(valid_cues[p]))
                        first=prompted_whole.get((p.split(":")[0],level))
                        if first is None or (when,p)<first[:2]:prompted_whole[p.split(":")[0],level]=(when,p,bool(valid_cues[p]))

    for ix,a in enumerate(actions,1):
        aid=a["action"];base=aid in g.actions;op=g.details(aid);src=a["src"];dst=a["dst"]
        check(ix==a["i"] and initial==src and op["node"]==dst and abs(a["start"]-clock)<1e-7,"motion continuity")
        check(a["root"] not in eids,"duplicate acquisition");eids.add(a["root"])
        distance=route_costs[src,dst]
        check(abs(a["fees"]["movement"]-distance*g.goal_cost_rate)<1e-7,"independent route length")
        task=g.actions[aid]["task_id"] if base else "severe:"+op["cid"]
        mode=("visual" if task.startswith("severe:") else "nonsevere") if base else op["mode"]
        check((task,mode,op["pose"])==(a["task"],a["mode"],a["pose"]),"action identity")
        asked[aid]+=1;pose_counts[task,op["pose"]]+=1;image_counts[mode,op["pose"]]+=1
        check(a["occ"]==asked[aid] and a["pose_occ"]==image_counts[mode,op["pose"]] and pose_counts[task,op["pose"]]<=3,"attempt and pose cap")
        why=a["reason"]
        if isinstance(why,dict):
            p=why["target"];check(why["had_cue"]==(p in any_cue) and why["prior"]==prior[p],"public decision at moment")
            if why["reason"]=="cue_photo_same_acquired_pose":
                check(base and p in any_cue,"no existing cue for repeat")
                check(last_cue_pose[p]==(aid,a["pose"]),"actual cue pose not revisited")
            if why["reason"]=="cue_us":check(p in any_cue,"US cue rule")
            if a["mode"]=="us":
                stats["us_requests"]+=1;stats["us_triggered_without_cue"]+=p not in any_cue
                stats["us_true_b_requested"]+=truth[p][0];stats["us_hidden_b_requested"]+=bool(truth[p][0] and not truth[p][1])
            stats["discretionary"]+=1
        if ix==1:last_cue_pose={}
        frc=g.frames(src,dst) if run["frames"] else ()
        check(len(a["frames"])==len(frc),"paid frame count")
        for j,(raw,actual) in enumerate(zip(a["frames"],frc),1):
            root,at,pose,ok,when,rs=raw;where,expected_pose,entries=actual
            check(root==a["root"]+f"-frame-{j}" and pose==expected_pose and abs(at-where)<1e-7,"passive camera registered path")
            check(abs(when-(clock+a["fees"]["request"]+at*g.goal_cost_rate+j*conf["passive_processing_s"]))<1e-7,"passive acquisition time")
            image_counts["passive",pose]+=1;occ=image_counts["passive",pose]
            success=rng_for(src_seed,"view-modalities:acquisition","passive",pose,occ).random()>=conf["failure"]
            check(ok==success,"frame failure")
            verify_rows(rs,entries if ok else (),root,"passive:"+pose,occ,when)
            stats["frames"]+=1;stats["frames_with_readings"]+=bool(rs)
        if base and asked[aid]==1:ok=tape[aid]["success"]
        elif mode=="nonsevere":ok=tape[aid]["retry"]["success"]
        else:ok=rng_for(src_seed,"view-modalities:acquisition",mode,op["pose"],asked[aid]).random()>=conf["failure"]
        check(ok==a["success"],"capture execution mismatch")
        phase=g.actions[aid]["phase_costs"] if base else (
            dict(request_checks=.5,preparation=conf["us_prep_s"],acquisition=conf["us_scan_s"],processing=conf["us_processing_s"])
            if mode=="us" else dict(request_checks=.5,preparation=.3,acquisition=2.,processing=.4))
        expected=dict(request=phase["request_checks"],movement=distance*g.goal_cost_rate,preparation=phase["preparation"],
                      acquisition=phase["acquisition"],processing=phase["processing"] if ok else 0.,
                      passive_processing=len(frc)*conf["passive_processing_s"])
        check(all(math.isclose(v,a["fees"][k],abs_tol=1e-7) for k,v in expected.items()),"phase cost")
        clock+=sum(expected.values()); check(abs(clock-a["time"])<1e-5 and clock<=run["budget"]+1e-5,"clock/budget")
        initial=dst;spent.update(expected);kinds[task]+=1
        if mode=="nonsevere":
            binding=tape[aid] if asked[aid]==1 else tape[aid]["retry"];body=binding.get("observation")
            check(a["old_observation"][:2]==[binding["source_capture"],binding["source_sha"]],"observation replay release")
            if body:
                if task.startswith("bearing:"):
                    bearing.update((task,p) for p in body["measures"])
                    if set(g.tasks[task]["required_properties"])<=set(body["measures"]):goals.add(task)
                else:
                    surf_covered[task].update(body["coverage"])
                    if body["coverage"]:
                        if "RAIL" not in task:goals.add(task)
                        else:
                            sf=g.structure.surface(g.tasks[task]["surface_id"])
                            for pid in body["coverage"]:
                                u,v=g.tasks[task]["patches"][pid]["uv_m"];span=max(0,min(3,int(sf.point(u,v)[0]//20)))
                                goals.add(task+"#span"+str(span))
            check(not a["readings"],"nonsevere action produced unrequested buckling evidence")
        else:
            entries=(g.base_recipes(aid) if base else [(op["pid"],op["recipe"])]) if ok else []
            verify_rows(a["readings"],entries,a["root"],a["pose"],a["pose_occ"],a["time"])
            for item in a["readings"]:
                if item[2].endswith(":cue"):last_cue_pose[item[0]]=(aid,a["pose"])
    s=run["summary"]
    check(clock<=run["budget"]+1e-5 and abs(clock-s["time_s"])<1e-5 and not s["engineering_confirmation"],"closed-loop endpoint")
    check(maxerr<1e-9,"independent Bayesian posterior discrepancy")
    check(s["geometric"]==sorted(acquired) and s["readable"]==sorted(qual) and s["public_internal_referrals"]==sorted(abnormals),"coverage or referral leakage")
    check(s["bearing_attributes"]==len(bearing) and s["surface_points"]=={k:len(v) for k,v in surf_covered.items()},"other obligations")
    check(s["frames_paid"]==stats["frames"] and s["frames_with_readings"]==stats["frames_with_readings"],"frame summary")
    check(stats["us_requests"]==s["ultrasounds"]<=conf["us_limit_per_bridge"] and stats["discretionary"]==s["extra"]<=conf["extra_limit_per_bridge"],"modality caps")
    frozen={(p,t):(now,root,sup) for p,t,now,root,sup in s["prompts"]}
    check(frozen=={k:(t,r,support) for k,(t,r,support,_) in pred.items()},"first support audit")
    bset={p for p,v in truth.items() if v[0]};dset={p for p,v in truth.items() if v[4]}
    hidden={p for p in bset if not truth[p][1]}; columns={p.split(":")[0] for p in bset}
    base=dict(episode=run["episode_id"],world=run["world"],prior=run["prior"],budget=run["budget"],arm=run["arm"],frames=run["frames"],
        true_locations=len(bset),positive_columns=len(columns),hidden_locations=len(hidden),elapsed_s=s["time_s"],movement_s=spent["movement"],
        surface_points=sum(len(v) for v in surf_covered.values()),bearing_obligations=len(bearing),tasks_touched=len(kinds),
        mandatory_actual=len(set(g.mandatory)&goals),mandatory_total=len(g.mandatory),anchor_receipts=s["mandatory_met"],
        true_seen_geo=len(bset&acquired),true_readable=len(bset&qual),true_locations_with_cue=len(bset&any_cue),
        us_requests=s["ultrasounds"],us_without_visual_cue=stats["us_triggered_without_cue"],us_unreadable=stats["us_unreadable"],
        us_unique_sites=len(us_sites),us_true_D_referrals=len(abnormals&dset),us_false_D_referrals=len(abnormals-dset),
        us_referred_hidden_B=len(abnormals&hidden),us_examined_hidden_B=len(us_sites&hidden),
        true_D_unreferred=len(dset-abnormals),internal_anomalies=len(dset),paid_frames=s["frames_paid"],frames_with_readings=s["frames_with_readings"],
        visual_positions=len(acquired),visual_readable=len(qual),technical_probability_values=checks,max_abs_error=maxerr)
    out=[]
    for level in conf["review_display_thresholds"]:
        alerts={p:v for (p,l),v in pred.items() if level==l}
        good={p for p,v in alerts.items() if v[3]};missed=bset-good
        first=[v for (cid,l),v in prompted_whole.items() if l==level]
        out.append(dict(**base,threshold=level,supported_correct=len(good),false_location=len(set(alerts)-bset),
                        true_but_support_unresolved=len(set(alerts)&bset-good),unresolved_true=len(missed),
                        correct_first_column=sum(1 for _,pid,ok in first if ok),wrong_first_column=sum(1 for _,pid,ok in first if not ok),
                        columns_without_prompt=6-len(first),indeterminate_hidden_to_review=len(abnormals&hidden&missed)))
    return out

def collect_distances(paths,g):
    from scipy.sparse.csgraph import dijkstra
    pairs=defaultdict(set)
    for f in paths:
        run=load(f)
        for a in run["actions"]:pairs[a["src"]].add(a["dst"])
    result={}
    # Batch independent departure nodes; do not trust the nominal route cost shortcut.
    names=sorted(pairs)
    for i in range(0,len(names),40):
        chunk=names[i:i+40];maps=dijkstra(g.graph,indices=[g.ni[x] for x in chunk],directed=True)
        for src,ds in zip(chunk,maps):
            for dst in pairs[src]:result[src,dst]=float(ds[g.ni[dst]])
    return result

def main(world_ids):
    c=load(CONF);g=Access(load(CAT),load(ROUTE)["steps"],c,load(PREP/"view_catalogue.json.gz"));ind=IndependentPosterior(c)
    pri={s:public_prior(load(PREP/"public_prior.json"),g,s) for s in c["priors"]}
    for wid in world_ids:
        paths=sorted((OUT/"runs"/wid).glob("*.json.gz")); check(len(paths)==len(cases(c)),"incomplete world")
        table=[];private=load(PREP/"private"/(wid+".json.gz"));tape=load(PREP/"observations"/(wid+".json.gz"))
        rc=collect_distances(paths,g)
        for f in paths:
            r=load(f);check(r["world_binding"]==digest(private["cells"]),"world identity")
            table+=exercise(r,g,private,tape,pri[r["prior"]],ind,rc,c)
        csvout(OUT/"evaluated"/(wid+".csv"),table)
        save(OUT/"audits"/(wid+".json"),dict(status="PASS",world=wid,trajectories=len(paths),threshold_rows=len(table),
            distinct_route_costs=len(rc),maximum_probability_difference=max(x["max_abs_error"] for x in table)))
        print("verified",wid,len(paths),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("worlds",nargs="+");main(ap.parse_args().worlds)
