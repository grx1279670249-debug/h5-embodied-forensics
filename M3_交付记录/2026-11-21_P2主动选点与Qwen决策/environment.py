"""Public panel selection, paired physical worlds, and an action-indexed sensor sampling stream."""
from collections import Counter
import math
from study import *
from forensics.policies.h5_view_allocation import as_recipe
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_component_world import derive_component_seed, B_RNG_NAMESPACE
from forensics.sim.h5_view_inspection import ObservationService, make_surface_world
from forensics.sim.h5_view_opportunities import Access


class PairedSensor(ObservationService):
    def reading(self,pid,pose,occurrence,recipe,*,capture_root=None):
        # The environment samples by physical view and occurrence; the public ledger retains its actual capture ID.
        return super().reading(pid,pose,occurrence,recipe,capture_root=f"paired-view:{pose}:{occurrence}")


def register(access,priors):
    base=load(PREV/"run_autodl/r02/public/target_registration.json")["actions"]
    table={};scope={}
    for c in COLS:
        own={a:v["patch"] for a,v in base.items() if v["column"]==c}
        selected=set(own.values())
        check(len(own)==9 and len(selected)==6,"old target binding")
        available=sorted(k for k,v in access.templates.items() if k.startswith(c+":") and "near" in v)
        def coord(k):return access.patches[k]["uv_m"]
        def strata(k):
            u,h=coord(k);return (min(2,int(h/7*3)),min(3,int(u/(2*math.pi*.6)*4)),int(access.patches[k]["priority_overlap"]>=.5))
        def spread(k):
            u,h=coord(k);circ=2*math.pi*.6
            return min(math.hypot(min(abs(u-coord(s)[0]),circ-abs(u-coord(s)[0]))/(circ/2),(h-coord(s)[1])/7) for s in selected)
        while len(selected)<24:
            bins=Counter(strata(k) for k in selected)
            pick=min((k for k in available if k not in selected),key=lambda k:(bins[strata(k)],-spread(k),
                          -int(bool({"left","right"}&set(access.templates[k]))),k))
            selected.add(pick);d=access.templates[pick];own[d["near"]]=pick
            sides=[v for n,v in d.items() if n in ("left","right")]
            if sides:
                best=min(sides,key=lambda a:(-sum(x==7 for x in access.options[a]["recipe"][2]),a));own[best]=pick
        scope["severe:"+c]=sorted(own)
        for a,pid in own.items():
            op=access.details(a)
            if a in access.actions:
                recipe=next(r for p,r in access.base_recipes(a) if p==pid);view="base"
                fixed=sum(access.actions[a]["phase_costs"].values())
            else:
                recipe=as_recipe(op["recipe"]);view=op["type"];fixed=3.2
            table[a]=dict(patch=pid,column=c,pose=op["pose"],node=op["node"],view=view,recipe=recipe,fixed_s=fixed)
    # Plan the reference route from nominal geometry only. Incorporate visits to new targets first.
    remaining=set(table);visited=set();node=access.start;route=[]
    while remaining:
        new=[a for a in remaining if table[a]["patch"] not in visited]
        a=min(new or remaining,key=lambda k:(access.distance_to(node,table[k]["node"]),k))
        route.append(a);visited.add(table[a]["patch"]);node=table[a]["node"];remaining.remove(a)
    for rank,a in enumerate(route):table[a]["route_rank"]=rank
    return table,scope


def geometry():
    conf=config();g=Access(load(CAT),load(ROUTE)["steps"],conf,load(OLD/"prepared/view_catalogue.json.gz"))
    priors=load(PREV/"inputs/public/column_priors.json")
    tab,scope=register(g,priors);conf["work_order"]=scope
    nodes={g.start}|{x["node"] for x in tab.values()}
    distance={(s,d):g.distance_to(s,d)*g.goal_cost_rate for d in sorted(nodes) for s in sorted(nodes)}
    check(all(math.isfinite(v) for v in distance.values()),"unreachable registered opportunity")
    return g,conf,priors,tab,distance


def generated(seed,priors,conf):
    """Same S/F, Gamma(1,1), B and nuisance draws as the registered 11/18 generator, restricted to P2."""
    cells={};branches={}
    for c,model in priors.items():
        s=derive_component_seed(seed,c);struct=rng_for(s,B_RNG_NAMESPACE,"world","branch").random()<model["weight"]
        branches[c]="S" if struct else "F"
        lam=0. if struct else -math.log1p(-rng_for(s,B_RNG_NAMESPACE,"world","lambda").random())
        area=model["area"];tot=math.fsum(area.values())
        for k in sorted(area):
            p=model["structural"][k] if struct else -math.expm1(-lam*area[k]/tot)
            canonical="P2_C1"+k[len(c):];b=int(rng_for(s,B_RNG_NAMESPACE,"world","b",canonical).random()<p)
            def coin(tag):return rng_for(seed,"view-modalities.v1",k,tag).random()
            u=coin("lip");lp=conf["lip_probability"];m=coin("mimic");mp=conf["mimic"]
            cells[k]=(b,int(coin("exposure")<conf["exposure"]),0 if u>=lp else (1 if u<lp/2 else 2),
                      0 if m>=mp else (2 if m<mp*conf["mimic_global_fraction"] else 1),
                      int(coin("internal")<conf["internal_if_buckled" if b else "internal_if_not_buckled"]),
                      int(coin("contact")>=conf["contact_failure"]))
    return dict(cells=cells,environment_seed=seed,source_episode=f"p2-generated-{seed}"),branches


def world_for(label,priors,conf):
    if label.startswith("W"):
        orig=load(OLD/f"prepared/private/{label}.json.gz");base,branches=generated(orig["environment_seed"],priors,conf)
        check(all(tuple(orig["cells"][k])==v for k,v in base["cells"].items()),"development generator does not reproduce old state")
        base=orig;tape=load(OLD/f"prepared/observations/{label}.json.gz")
    else:
        seed=PRO["new_world_seeds"][int(label[1:])-1];base,branches=generated(seed,priors,conf);tape={}
    w=make_surface_world(base,COLS,(.7,.4))
    return w,tape,branches
