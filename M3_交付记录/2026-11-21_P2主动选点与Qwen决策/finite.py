"""Exact observation-tree enumeration on two public, three-candidate local decision problems."""
from copy import copy,deepcopy
import numpy as np
from study import *
from environment import geometry,world_for,PairedSensor
from episode import Episode,Experiment
from run_a import guarded
from forensics.inference.h5_view_evidence import B_MASK
from forensics.policies.h5_active_inspection import rule_choice
from forensics.policies.h5_view_allocation import as_recipe


def risk(ep):
    return sum(float(b.shares@(ep.snap[c]["adaptive"]["patch"]*(1-ep.snap[c]["adaptive"]["patch"])))
               for c,b in ep.beliefs.items())/len(ep.beliefs)


def outcomes(ep,aid):
    z=ep.exp.panel[aid];p=z["patch"];c=z["column"];b=ep.beliefs[c]
    recipe=as_recipe(z["recipe"]);labs,law=ep.exp.ch.law(recipe)
    joint=ep.exp.ch.initial(.5)
    if p in b.sites:joint=joint*b.sites[p].values
    pb=ep.snap[c]["adaptive"]["patch"][b.positions[p]]
    mass=joint*np.where(B_MASK,pb/joint[B_MASK].sum(),(1-pb)/joint[~B_MASK].sum())
    failure=ep.exp.conf["failure"];prob=law@mass
    check(abs(float(prob.sum())-1)<1e-10,"outcome law not normalized")
    return [(failure,None)]+[((1-failure)*w,o) for o,w in zip(labs,prob) if w>0]


def hypothetical(ep,aid,report):
    z=ep.exp.panel[aid];p=z["patch"];c=z["column"];child=copy(ep)
    child.run=copy(ep.run);child.run.attempts=ep.run.attempts.copy();child.run.pose_counts=ep.run.pose_counts.copy()
    child.run.attempts[aid]+=1;child.run.pose_counts["severe:"+c,z["pose"]]+=1
    total=ep.exp.distance[ep.run.node,z["node"]]+z["fixed_s"]-(.4 if report is None else 0.)
    child.run.node=z["node"];child.run.now+=total
    child.beliefs=dict(ep.beliefs);child.beliefs[c]=deepcopy(ep.beliefs[c]);child.snap=dict(ep.snap)
    root=f"hypothesis-{len(child.beliefs[c].captures)}-{aid}"
    rec=as_recipe(z["recipe"]);child.beliefs[c].apply(root,p,rec,report)
    child.snap[c]=child.beliefs[c].snapshot(include_branches=True)
    child.attempted=ep.attempted|{p};child.observed=ep.observed.copy();child.visits=ep.visits.copy()
    if report:child.observed[p]=[*ep.observed.get(p,()),(rec,report)]
    child.visits[p]=[*ep.visits.get(p,()),dict(pose=z["pose"],view=z["view"],capture=root,success=report is not None,
                    exposure=report.exposure if report else None,shape=report.shape if report else "unassessed")]
    child.latest=dict(capture=root,patch=p,action=aid,success=report is not None,report=report.to_wire() if report else None)
    return child,total


def evaluate(ep,allowed,depth):
    state=ep.public_state(restrict=allowed)
    leaf=(risk(ep),0.)
    if depth==0 or not state["offers"]:return leaf,leaf,{},None,None
    choice=rule_choice(state,"active_adaptive");rows={}
    for offer in state["offers"]:
        a=offer["action_id"];best_loss=best_time=rule_loss=rule_time=0.
        for pr,out in outcomes(ep,a):
            nxt,dt=hypothetical(ep,a,out)
            opt,policy=evaluate(nxt,allowed,depth-1)[:2] if depth>1 else ((risk(nxt),0.),)*2
            best_loss+=pr*opt[0];best_time+=pr*(dt+opt[1]);rule_loss+=pr*policy[0];rule_time+=pr*(dt+policy[1])
        rows[a]=dict(optimal=(best_loss,best_time),rule=(rule_loss,rule_time))
    choices={"stop":leaf,**{a:v["optimal"] for a,v in rows.items()}}
    lowest=min(x[0] for x in choices.values())
    best=min((k for k,v in choices.items() if v[0]<=lowest+1e-14),key=lambda k:(choices[k][1],k))
    return choices[best],rows[choice]["rule"],rows,best,choice


def main():
    exp=Experiment(geometry());w,tape,_=world_for("W01",exp.priors,exp.conf);result=[]
    ep=Episode(exp,PairedSensor(w,tape,exp.conf),"declared","active_adaptive")
    for i,c in enumerate(COLS):
        if i:
            for col in COLS:
                a=load(PREV/"inputs/public/actions.json")[col][0]
                check(ep.step(restrict=[a]),"development anchor")
        start_physical=ep.run.now;ep.budget=min(240,ep.elapsed()+90)
        near=next(a for a in load(PREV/"inputs/public/actions.json")[c] if a.endswith("@near"))
        side=near.rsplit("@",1)[0]+"@left"
        other=min((a for a,v in exp.panel.items() if v["column"]==c and v["patch"]!=exp.panel[near]["patch"]),
                  key=lambda a:(exp.distance[ep.run.node,exp.panel[a]["node"]],a))
        allowed=[near,side,other];before=digest(ep.run.public_history())
        opt,rule,rows,best,selected=evaluate(ep,allowed,2)
        check(before==digest(ep.run.public_history()) and opt[0]<=rule[0]+1e-12,"hypothesis changed evidence or optimum exceeded rule")
        result.append(dict(column=c,start_node=ep.run.node,start_physical_s=start_physical,initial_bayes_risk=risk(ep),
            candidates=allowed,optimal_action=best,policy_action=selected,optimal_loss=opt[0],policy_loss=rule[0],
            excess_expected_loss=rule[0]-opt[0],optimal_expected_physical_s=opt[1],rule_expected_physical_s=rule[1],root_actions=rows))
        ep.budget=240.
    write(OUT/"finite_reference.json",result)


if __name__=="__main__":guarded("finite",main)
