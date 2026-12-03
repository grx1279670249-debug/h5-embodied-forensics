"""Execute the registered fixed visual routes and export only measurements available at each step."""
from collections import Counter
from common import *
from forensics.inference.h5_surface_evidence import VERSION
from forensics.sim.h5_view_inspection import Inspection, ObservationService, make_surface_world
from forensics.sim.h5_view_opportunities import Access


def main():
    bindings=load(INPUT/"private/runtime_bindings.json")
    require(all(sha(ROOT/k)==v for k,v in bindings.items()),"archive content does not match preregistration")
    order=load(INPUT/"public/actions.json");prior=load(OLD/"prepared/public_prior.json")
    registry={"severe:"+c:order[c] for c in COLS}
    a,b=PROTOCOL["world_exposure_relation"]
    config=dict(load(OLD/"protocol.json"),work_order=registry,max_action_occurrences=2,
                surface_observation=dict(schema=VERSION,components=COLS,exposure_if_buckled=a,exposure_if_not_buckled=b,
                exposure_sensitivity=PROTOCOL["exposure_sensitivity"],exposure_specificity=PROTOCOL["exposure_specificity"]))
    g=Access(load(CAT),load(ROUTE)["steps"],config,load(OLD/"prepared/view_catalogue.json.gz"))
    targets={};node=g.start;quote=0.
    for c in COLS:
        for aid in order[c]:
            if aid in g.actions:
                selected=min(g.actions[aid]["support"],key=lambda r:(-r["quality"],r["patch_id"]))["patch_id"]
                recipe=next(rec for p,rec in g.base_recipes(aid) if p==selected)
            else:
                selected=g.options[aid]["pid"];recipe=g.options[aid]["recipe"]
            destination=g.details(aid)["node"]
            fixed=sum(g.actions[aid]["phase_costs"].values()) if aid in g.actions else 3.2
            quote+=g.distance(node,destination)*g.goal_cost_rate+fixed;node=destination
            targets[aid]=dict(column=c,patch=selected,recipe=recipe)
    require(len(targets)==18 and quote<=PROTOCOL["budget_simulation_s"],"preregistered itinerary exceeds budget")
    write(OUT/"public/target_registration.json",dict(actions=targets,worst_case_s=quote))
    histories=[];costs=[];raw=[];counter=Counter()
    for opaque,wid in sorted(load(INPUT/"private/world_binding.json").items()):
        world=make_surface_world(load(OLD/f"prepared/private/{wid}.json.gz"),COLS,(a,b))
        service=ObservationService(world,load(OLD/f"prepared/observations/{wid}.json.gz"),config)
        run=Inspection(g,service,prior,config,"B",PROTOCOL["budget_simulation_s"])
        for c in COLS:
            for aid in order[c]:
                require(run.admissible(aid),"registered capture not admissible")
                run.execute(aid,"fixed_geometry_order")
        events=run.public_history();require(len(events)==len(targets),"incomplete history")
        clean=[]
        for e in events:
            address=targets[e["action"]]
            chosen=[r for r in e["readings"] if r[0]==address["patch"]]
            if e["success"]:
                require(len(chosen)==1 and digest(chosen[0][1])==digest(address["recipe"]),"target mismatch")
            else:
                require(not e["readings"],"failed image contains observations")
            clean.append(dict(capture=e["root"],action=e["action"],column=address["column"],patch=address["patch"],
                              success=e["success"],report=chosen[0][2] if chosen else None))
            raw.append(dict(history=opaque,capture=e["root"],action=e["action"],time=e["time"],fees=e["fees"],
                            actual_readings=[r[:3] for r in e["readings"]],success=e["success"]))
            counter["actions"]+=1;counter["successful_acquisitions"]+=int(e["success"])
            counter["raw_patch_rows"]+=len(e["readings"]);counter["released_reports"]+=len(chosen)
        histories.append(dict(history=opaque,observations=clean));costs.append(dict(history=opaque,actions=len(events),time_s=run.now))
    write(OUT/"public/column_histories.jsonl.gz",histories,stream=True)
    write(OUT/"public/execution_records.jsonl.gz",raw,stream=True)
    write(OUT/"collection.json",dict(counters=dict(counter),paired_costs=costs,worst_case_s=quote,worlds=len(histories)))


if __name__=="__main__":main()
