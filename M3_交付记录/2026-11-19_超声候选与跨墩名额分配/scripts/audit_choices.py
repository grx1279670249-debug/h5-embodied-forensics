"""Independent prefix, permission, cost and value reconstruction for public decision traces."""
import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from scipy.sparse.csgraph import dijkstra

from io19 import check, digest, score_module
from forensics.policies.h5_ultrasound_quotas import Exclusion as X

PIERS = ("P1", "P2", "P3")
OLD_SCORE = score_module()


def close(a, b, atol=1e-8):
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=atol)


class IndependentDistances:
    def __init__(self, access, runs, books, options):
        self.g=access
        pairs=defaultdict(set)
        for run in runs:
            for action in run["actions"]:
                pairs[action["src"]].add(action["dst"])
        for table in books.values():
            src=table["node"];nxt=table["next_action"]
            end=None if nxt is None else access.actions[nxt]["node_id"]
            nodes={access.options[k]["node"] for k in options[table["column"]]}
            pairs[src].update(nodes)
            if end is not None:
                pairs[end].update(nodes);pairs[src].add(end)
        self.values={}
        names=sorted(pairs)
        for start in range(0,len(names),32):
            chunk=names[start:start+32]
            distances=dijkstra(access.graph,directed=True,indices=[access.ni[n] for n in chunk])
            for src,ds in zip(chunk,distances):
                for dst in pairs[src]:
                    self.values[src,dst]=float(ds[access.ni[dst]])

    @lru_cache(maxsize=12)
    def _other(self,node):
        return dijkstra(self.g.graph,directed=True,indices=self.g.ni[node])

    def __getitem__(self, pair):
        if pair in self.values:return self.values[pair]
        a,b=pair
        if a==b:return 0.
        if (b,a) in self.values:return self.values[b,a]  # Access verified symmetric edge lengths.
        return float(self._other(a)[self.g.ni[b]])


class IndependentGains:
    def __init__(self, settings):
        self.solver=OLD_SCORE.IndependentPosterior(settings)
        self.config=settings
        self.b=self.solver.y
        self.d=np.array([s[4]==1 for s in self.solver.s])
        self.refer=np.logical_or(self.b,self.d)

    @lru_cache(maxsize=1500)
    def laws(self, recipe):
        if recipe[0]=="us":
            names=("us:abnormal","us:clear","us:unknown")
        else:
            names=["v:0:unknown"]
            for m in sorted(set(recipe[2])-{0}):
                names.extend(f"v:{m}:{x}" for x in ("cue","suspected","clear"))
        matrix=np.array([self.solver.likelihood(recipe,name) for name in names])
        check(np.max(np.abs(matrix.sum(axis=0)-1.))<1e-12,"invalid reference measurement law")
        return matrix

    @lru_cache(maxsize=25000)
    def weights(self,prior,history):
        if not history:return self.solver.prior(prior)
        recipe,reading=history[-1]
        raw=self.weights(prior,history[:-1])*self.solver.likelihood(recipe,reading)
        return raw/raw.sum()

    @lru_cache(maxsize=90000)
    def value(self,prior,history,recipe):
        weights=self.weights(prior,history); matrix=self.laws(recipe)
        mass=matrix@weights
        valid=mass>0
        distribution=mass[valid]
        ref0=weights[self.refer].sum()
        ref1=(matrix[valid]@(weights*self.refer))/distribution
        loss=self.config["miss_to_false_referral_loss"]
        before=min(loss*ref0,1.-ref0)
        after=float(np.dot(distribution,np.minimum(loss*ref1,1.-ref1)))
        variance=0.
        for outcome in (self.b,self.d):
            post=(matrix[valid]@(weights*outcome))/distribution
            variance+=float(np.dot(distribution,(post-weights[outcome].sum())**2))
        return max(0.,float(before-after+self.config["loss_tie_weight"]*variance))


def validate_books(g,distances,books,options,config):
    max_error=0.
    for key,table in books.items():
        cid,src,nxt=table["column"],table["node"],table["next_action"]
        ids=options[cid];vals=table["prices"]
        check(len(ids)==len(vals),"quote coverage")
        if nxt is not None:
            n=g.actions[nxt];next_node=n["node_id"]
            phases=math.fsum(n["phase_costs"].values())
            direct=distances[src,next_node]*g.goal_cost_rate+phases
        else:
            phases=0.;direct=0.;next_node=None
        check(close(direct,table["direct_s"]),"direct continuation quote")
        for aid,(out,onward,increment) in zip(ids,vals):
            op=g.options[aid]
            fixed=(sum(config[k] for k in ("us_request_s","us_prep_s","us_scan_s","us_processing_s"))
                   if op["mode"]=="us" else 3.2)
            dest=op["node"]
            outward=distances[src,dest]*g.goal_cost_rate+fixed
            continuation=distances[dest,next_node]*g.goal_cost_rate+phases if nxt is not None else 0.
            added=max(fixed,outward+continuation-direct) if nxt is not None else outward
            for x,y in ((out,outward),(onward,continuation),(increment,added)):
                check(x is not None and close(x,y),"shortest-path price mismatch "+aid)
                max_error=max(max_error,abs(x-y))
    return max_error


class PrefixAudit:
    def __init__(self,run,windows,books,access,distances,gains,options,priors,conf):
        self.run=run;self.actions=run["actions"];self.windows=windows;self.books=books;self.g=access
        self.distances=distances;self.gains=gains;self.options=options;self.prior=priors;self.conf=conf
        self.pos=0;self.wi=0;self.clock=0.;self.node=access.start;self.budget=run["budget"]
        self.poses=Counter();self.column=Counter();self.target=Counter();self.us=Counter()
        self.readable=set();self.unknown=set();self.cues=set();self.prob=dict(priors);self.history=defaultdict(tuple)
        self.cells={c:sorted(p for p in priors if p.split(":")[0]==c) for c in options}
        self.contacts={c:sorted((p for p in self.cells[c] if p+"@us" in access.options),key=lambda p:(-priors[p],p)) for c in options}
        self.rows_checked=0;self.maxgain=0.;self.maxrate=0.;self.no_choice=0
        self.preceding_quotas=set()

    def quota(self):
        used=[self.us[p] for p in PIERS]
        reserved=self.run["factors"]["reserve"]
        dedicated=[int(x==0) if reserved else 0 for x in used]
        shared=6-sum(used)-sum(dedicated)
        check(shared>=0,"overspent shared quota")
        return dict(used_by_pier=used,dedicated_remaining=dedicated,shared_remaining=shared,
                    total_used=sum(used),extra_used=sum(self.column.values()))

    def feasible_base(self,aid):
        a=self.g.actions[aid];op=self.g.details(aid)
        distance=self.distances[self.node,op["node"]]
        cost=distance*self.g.goal_cost_rate+sum(a["phase_costs"].values())
        return self.poses[a["task_id"],op["pose"]]<3 and self.clock+cost<=self.budget+1e-8

    def consume(self,aid,reason):
        check(self.pos<len(self.actions),"absent expected execution")
        a=self.actions[self.pos]
        check(a["i"]==self.pos+1 and a["action"]==aid and a["reason"]==reason and
              a["src"]==self.node and close(a["start"],self.clock),"unexpected action at public prefix")
        self.clock=a["time"];self.node=a["dst"];self.poses[a["task"],a["pose"]]+=1;self.pos+=1
        for p,rec,result,post,naive in a["readings"]:
            recipe=(rec[0],float(rec[1]),tuple(rec[2]))
            self.history[p]=self.history[p]+((recipe,result),);self.prob[p]=post
            if result.startswith("v:"):
                if result.endswith("unknown"):self.unknown.add(p)
                else:self.readable.add(p)
                if result.endswith(":cue"):self.cues.add(p)
        return a

    def window(self,cid,nxt):
        w=self.windows[self.wi];self.wi+=1
        check((w["index"],w["after_step"],w["column"],w["node"],w["next_action"])==
              (self.wi,self.pos,cid,self.node,nxt),"window missing or attached to a different public step")
        check(close(w["clock_s"],self.clock) and close(w["remaining_s"],self.budget-self.clock),"remaining time")
        quota=self.quota();pi=PIERS.index(cid.split("_")[0])
        tok=(PIERS[pi] if quota["dedicated_remaining"][pi] else "shared" if quota["shared_remaining"]>0 else None)
        check(w["quota_before"]==quota and w["offered_token"]==tok and w["extra_on_column"]==self.column[cid],"quota before selection")
        pts=self.cells[cid];p=self.prior
        no_read=sorted(set(pts)-self.readable,key=lambda x:(-p[x],x))
        groups=dict(cue=sorted(set(pts)&self.cues,key=lambda x:(-self.prob[x],x))[:4],
                    unreadable=[x for x in no_read if x in self.unknown][:3],
                    high_unqualified=no_read[:3],
                    low_unqualified=sorted(no_read,key=lambda x:(p[x],x))[:2],
                    fixed_priority_contact=self.contacts[cid][:2])
        check(groups==w["legacy_groups"],"original visual or ultrasound candidate seeding changed")
        truncated=set().union(*groups.values())
        table=self.books[w["quotes"]]
        check((table["column"],table["node"],table["next_action"])==(cid,self.node,nxt),"wrong price book")
        ids=self.options[cid];rows=w["rows"]
        check(len(rows)==len(ids)==len(table["prices"]),"incomplete candidate table")
        actual=[];by_mode=defaultdict(list)
        for i,aid in enumerate(ids):
            op=self.g.options[aid];pid=op["pid"];mode=op["mode"]
            flags,stored_gain,rate,rank,shadow=rows[i];out,onward,inc=table["prices"][i]
            recipe=(op["recipe"][0],op["recipe"][1],tuple(op["recipe"][2]))
            gain=self.gains.value(p[pid],self.history[pid],recipe)
            expected_rate=(1-self.conf["failure"])*gain/inc
            check(abs(stored_gain-gain)<1e-9 and abs(rate-expected_rate)<1e-9,"independent value or rate differs "+aid)
            self.maxgain=max(self.maxgain,abs(stored_gain-gain));self.maxrate=max(self.maxrate,abs(rate-expected_rate))
            listed=pid in truncated or (self.run["factors"]["expand"] and mode=="us")
            constraints=[(not listed,X.OUTSIDE_LIST),(quota["extra_used"]>=12,X.EXTRA_LIMIT),(self.column[cid]>=2,X.COLUMN_LIMIT),
                         (mode=="us" and quota["total_used"]>=6,X.US_LIMIT),
                         (mode=="us" and quota["total_used"]<6 and tok is None,X.RESERVED_FOR_OTHER_PIERS),
                         (self.target[pid,mode]>=2,X.TARGET_REPEAT_LIMIT), (self.poses["severe:"+cid,op["pose"]]>=3,X.POSE_LIMIT),
                         (self.clock+out>self.budget+1e-8,X.ACTION_UNAFFORDABLE),
                         (nxt is not None and self.clock+out+onward>self.budget+1e-8,X.NEXT_ACTION_UNAFFORDABLE),
                         (rate<=1e-12,X.NONPOSITIVE_VALUE)]
            expected=sum(int(bit) for denied,bit in constraints if denied)
            check(flags==expected,"independent exclusion mismatch "+aid)
            if flags==0:actual.append((-rate,aid,i))
            else:check(rank==0,"excluded option has active rank")
            shadow_allowed=(not any(bl for bl,_ in constraints[5:]))
            if shadow_allowed:by_mode[mode].append((-rate,aid,i))
            else:check(shadow==0,"impossible shadow ranking")
        actual.sort()
        for rank,(_,_,i) in enumerate(actual,1):check(rows[i][3]==rank,"actual competition rank")
        for group in by_mode.values():
            for rank,(_,_,i) in enumerate(sorted(group),1):check(rows[i][4]==rank,"within-modality diagnostic rank")
        self.rows_checked+=len(rows)
        if not actual:
            check(w["selected"] is None and w["execution"] is None,"spurious assignment")
            self.no_choice+=1
        else:
            _,aid,i=actual[0];op=self.g.options[aid];pid=op["pid"]
            check(w["selected"]==aid,"winner is not best eligible option")
            choice=dict(action=aid,reason="expected_referral_loss_per_incremental_second",target=pid,prior=p[pid],
                        had_cue=pid in self.cues,expected_gain=rows[i][1],incremental_cost_s=table["prices"][i][2],score=rows[i][2])
            action=self.consume(aid,choice)
            check(w["execution"]=={k:action[k] for k in ("i","root","task","mode","success","time","fees","readings")},"action result binding")
            self.column[cid]+=1;self.target[pid,op["mode"]]+=1
            if op["mode"]=="us":
                check(tok is not None,"consumed protected token")
                self.us[PIERS[pi]]+=1
        check(w["quota_after"]==self.quota(),"quota after execution")

    def audit(self):
        cadence=Counter();missing=[]
        anchors={row["action"] for row in self.g.mandatory.values()}
        for idx,aid in enumerate(self.g.scaffold):
            if self.clock+.5>self.budget or self.pos>=self.conf["slot_limit"]:break
            base=None
            if self.feasible_base(aid):
                base=self.consume(aid,"protected_survey" if aid in anchors else "route_scan")
                if aid in anchors and not base["success"]:missing.append(aid)
            if idx+1==len(anchors):
                for old in missing:
                    if self.feasible_base(old):self.consume(old,"protected_survey_failed_retry")
            if base is None or idx<len(anchors) or self.g.actions[aid]["task_kind"]!="severe":continue
            cid=self.g.actions[aid]["component_id"];cadence[cid]+=1
            if cadence[cid]%self.conf["checkpoint_severe_actions"]==0:
                self.window(cid,self.g.scaffold[idx+1] if idx+1<len(self.g.scaffold) else None)
        check(self.pos==len(self.actions) and self.wi==len(self.windows) and self.run["quota_final"]==self.quota(),
              "unconsumed actions, windows or tokens")
        check(self.run["actions_digest"]==digest(self.actions) and self.run["summary_digest"]==digest(self.run["summary"]),"bound physical output")
        return dict(candidate_rows=self.rows_checked,windows=self.wi,empty_windows=self.no_choice,max_gain_error=self.maxgain,
                    max_score_error=self.maxrate)
