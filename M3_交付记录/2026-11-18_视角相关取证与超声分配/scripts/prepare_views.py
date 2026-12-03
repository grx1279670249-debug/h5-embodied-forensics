"""Freeze candidate opportunities without instantiating any damage scene."""
from collections import Counter
from io_study import CAT,ROUTE,CONF,PREP,load,save,fhash,digest,check
from forensics.sim.h5_view_opportunities import Access

def main():
    conf=load(CONF);graph=Access(load(CAT),load(ROUTE)["steps"],conf)
    ops=graph.build_options()
    sets={pid:{kind for kind in ("near","far","left","right","us") if pid+"@"+kind in ops} for pid in graph.ids}
    cases=[pid for pid,kinds in sets.items() if pid.startswith("P2_C1:") and {"near","far","left","right","us"}<=kinds and
           ops[pid+"@near"]["recipe"][2]==ops[pid+"@far"]["recipe"][2] and
           ops[pid+"@near"]["recipe"][2][1]!=7 and ops[pid+"@left"]["recipe"][2][1]==7]
    check(bool(cases),"no public same/range/oblique/contact fixture")
    save(PREP/"view_catalogue.json.gz",ops)
    save(PREP/"geometry_receipt.json",dict(status="PASS",source_catalogue=fhash(CAT),source_route=fhash(ROUTE),
        opportunity_count=len(ops),by_type=dict(Counter(x["type"] for x in ops.values())),
        eligible_control_locations=len(cases),fixture=sorted(cases)[0],mandatory_targets=len(graph.mandatory),
        route_base_actions=len(graph.route),catalogue_digest=digest(ops),no_private_truth_used=True))
    print("registered",len(ops),"opportunities",len(cases),"control cells",flush=True)
if __name__=="__main__":main()
