"""Public scheduling rules for paired real-cost inspection opportunities."""
from collections import Counter
import math

def as_recipe(raw):
    if raw[0] == "surface_visual.v2":
        return raw[0],float(raw[1]),tuple(raw[2]),tuple(raw[3])
    return raw[0],float(raw[1]),tuple(raw[2])

class Allocation:
    def __init__(self,arm,access,prior,protocol):
        self.arm=arm;self.access=access;self.prior=prior;self.conf=protocol
        self.extra=0;self.by_column=Counter();self.by_target=Counter();self.us=0
        self.nominal_us={cid:sorted((p for p,k in access.templates.items() if p.split(":")[0]==cid and "us" in k),
                           key=lambda p:(-prior[p],p)) for cid in access.catalog["column_component_ids"]}

    def accept(self,choice):
        key=choice["action"]
        op=self.access.options.get(key)
        if op is None:
            op=dict(cid=self.access.actions[key]["component_id"],pid=choice["target"],mode="visual")
        self.extra+=1;self.by_column[op["cid"]]+=1
        self.by_target[op["pid"],op["mode"]]+=1;self.us+=int(op["mode"]=="us")

    def choose(self,cid,state,available,quote,cue_actions):
        if self.extra>=self.conf["extra_limit_per_bridge"] or self.by_column[cid]>=self.conf["extra_limit_per_column"]:
            return None
        if self.arm not in ("cue_photo","cue_us","fixed_us","adaptive_visual","adaptive_both"):
            return None
        keys=self.access.templates
        candidates=[p for p in self.access.ids if self.access.patches[p]["component_id"]==cid]
        cues=[p for p in state.cues if p in keys and self.access.patches[p]["component_id"]==cid]
        cues.sort(key=lambda p:(-state.probability(p),p))
        if self.arm=="fixed_us":
            if self.by_column[cid] or self.us>=self.conf["us_limit_per_bridge"]:return None
            options=[(p,"us") for p in self.nominal_us[cid]]
        elif self.arm=="cue_us":
            if self.us>=self.conf["us_limit_per_bridge"]:return None
            options=[(p,"us") for p in cues]
        elif self.arm=="cue_photo":
            for p in cues:
                aid=cue_actions.get(p)
                if aid and self.by_target[p,"visual"]==0 and available(aid):
                    return dict(action=aid,reason="cue_photo_same_acquired_pose",target=p,prior=self.prior[p],had_cue=True)
            return None
        else:
            # Include blind/non-alerted patches as well as candidates from live observations.
            hidden=sorted((p for p in candidates if p in state.unknown and p not in state.qualified),key=lambda p:(-self.prior[p],p))
            untouched=sorted((p for p in candidates if p not in state.qualified),key=lambda p:(-self.prior[p],p))
            low=sorted((p for p in candidates if p not in state.qualified),key=lambda p:(self.prior[p],p))
            pool=list(dict.fromkeys(cues[:4]+hidden[:3]+untouched[:3]+low[:2]+self.nominal_us[cid][:2]))
            options=[(p,kind) for p in pool for kind in keys[p] if kind!="us" or
                     (self.arm=="adaptive_both" and self.us<self.conf["us_limit_per_bridge"])]
        best=None
        for p,kind in options:
            if kind not in keys[p]:continue
            aid=keys[p][kind];op=self.access.options[aid]
            if not available(aid) or self.by_target[p,op["mode"]]>=2:continue
            if self.arm in ("fixed_us","cue_us","cue_photo"):
                if self.by_target[p,op["mode"]]:continue
                return dict(action=aid,reason=self.arm,target=p,prior=self.prior[p],had_cue=p in state.cues)
            recipe=as_recipe(op["recipe"])
            value=state.gain(p,recipe,self.conf["miss_to_false_referral_loss"],self.conf["loss_tie_weight"])
            cost=quote(aid)
            if not math.isfinite(cost) or cost<=0:continue
            rate=(1-self.conf["failure"])*value/cost
            if rate<=1e-12:continue
            sortkey=(-rate,aid)
            if best is None or sortkey<best[0]:
                best=(sortkey,dict(action=aid,reason="expected_referral_loss_per_incremental_second",
                                   target=p,prior=self.prior[p],had_cue=p in state.cues,
                                   expected_gain=value,incremental_cost_s=cost,score=rate))
        return best[1] if best else None
