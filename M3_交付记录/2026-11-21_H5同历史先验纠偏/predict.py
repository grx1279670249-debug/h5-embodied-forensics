"""Blind inference. Input paths for this stage contain only public priors, geometry and observed histories."""
from functools import lru_cache
from common import *
from forensics.evidence.h5_public_history import validate_paired_history
from forensics.inference.h5_prior_trust import ColumnPriorTrust, SiteFactors, local_relation_estimates
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.policies.h5_view_allocation import as_recipe


def signed_snapshot(state):
    snap=state.snapshot()
    for method in ("fixed","adaptive","local"):
        snap[method]["patch"]=snap[method]["patch"].tolist()
    snap["acquired_sites"]=sorted(state.sites)
    return snap


def columns():
    priors=load(INPUT/"public/column_priors.json");targets=load(OUT/"public/target_registration.json")["actions"]
    ch=channel(PROTOCOL["world_exposure_relation"]);result=[]
    for h in lines(OUT/"public/column_histories.jsonl.gz"):
        for profile in PROTOCOL["spatial_profiles"]:
            for c in COLS:
                data=priors[c];state=ColumnPriorTrust(maps(data,profile),data["area"],ch,initial_trust=data["weight"],
                    gamma_shape=data["gamma_shape"],gamma_rate=data["gamma_rate"],nodes=PROTOCOL["quadrature_nodes"])
                history=[signed_snapshot(state)]
                for row in h["observations"]:
                    require(set(row)=={"capture","action","column","patch","success","report"},"invalid public history fields")
                    if row["column"]!=c:continue
                    reg=targets[row["action"]]
                    require(reg["column"]==c and reg["patch"]==row["patch"] and row["success"]==(row["report"] is not None),
                            "incorrect public target binding")
                    reading=SurfaceReport.from_wire(row["report"]) if row["success"] else None
                    state.apply(row["capture"],row["patch"],reg["recipe"],reading)
                    history.append(signed_snapshot(state))
                require(len(history)==10,"registered nine opportunities per column")
                result.append(dict(history=h["history"],profile=profile,column=c,prefix=history))
    write(OUT/"predictions/columns.jsonl.gz",result,stream=True)


def pairs():
    g=load(INPUT/"public/fixture.json")
    rel=PROTOCOL["local_relation_probe"];channels=[channel(rel["assumptions"][k]) for k in ("structure","fallback")]
    @lru_cache(None)
    def trace(v,first,second):
        factors=SiteFactors();result=[local_relation_estimates(factors,channels,rel["p_b"],rel["weight_start"])]
        for view,report in (("near",first),(v,second)):
            factors.include(channels[0],g["views"][view],report)
            result.append(local_relation_estimates(factors,channels,rel["p_b"],rel["weight_start"]))
        return result
    def predictions():
        for i,row in enumerate(lines(INPUT/"public/paired_histories.jsonl.gz")):
            row=validate_paired_history(row);first,second=row["observations"]
            require(row["prior"]==rel["p_b"] and row["patch"]==g["patch"] and row["component"]=="P2_C1","paired scope")
            estimates=trace(second["view"],SurfaceReport.from_wire(first["report"]),SurfaceReport.from_wire(second["report"]))
            yield dict(row=i,prefix=estimates,direct_shape=any(x["report"]["shape"]!="unassessed" for x in (first,second)))
    write(OUT/"predictions/pairs.jsonl.gz",predictions(),stream=True)


def controls():
    ch=channel(PROTOCOL["world_exposure_relation"]);g=load(INPUT/"public/fixture.json")
    near=as_recipe(g["views"]["near"]);blocked=as_recipe(g["opaque"])
    def new():return ColumnPriorTrust({"a":.8,"b":.8},{"a":1,"b":1},ch)
    def maximum(s,t):
        return max(abs(s[m][k]-t[m][k]) if k!="patch" else max(abs(x-y) for x,y in zip(s[m][k],t[m][k]))
                   for m in ("fixed","adaptive","local") for k in s[m])
    example={};base=new();start=signed_snapshot(base)
    for name,recipe,report in (("failed",near,None),("blocked",blocked,SurfaceReport(0,"unknown")),
                              ("positive_shape",near,SurfaceReport(511,"seen",7,"cue")),
                              ("local_surface_negative",near,SurfaceReport(511,"not_seen"))):
        x=new();x.apply("capture-1","a",recipe,report);after=signed_snapshot(x)
        difference=maximum(start,after)
        if name in ("failed","blocked"):
            require(difference<1e-12 and not x.assessed and after["engineering_declaration"] is None,"null evidence moved trust")
        if name=="positive_shape":require(after["adaptive"]["trust"]>.5,"cue not supporting high-risk map")
        if name=="local_surface_negative":require(after["adaptive"]["trust"]<.5 and not x.assessed,"absence lost its scope")
        require(x.apply("capture-1","a",recipe,report) is False and maximum(after,signed_snapshot(x))==0,"double counting")
        try:x.apply("capture-1","b",recipe,report)
        except ValueError:pass
        else:raise ValueError("one photo counted twice towards shared trust")
        require(maximum(after,signed_snapshot(x))==0,"conflicting capture mutated belief")
        example[name]=dict(trust=after["adaptive"]["trust"],local_probability=after["adaptive"]["patch"][0],
                           unseen_probability=after["adaptive"]["patch"][1],shape_assessed=after["shape_assessed"],
                           initial_local=start["adaptive"]["patch"][0],largest_change=difference,engineering_declaration=None)
    require(maximum(start,signed_snapshot(base))==0,"cross-column state aliasing")
    write(OUT/"controls.json",example)


if __name__=="__main__":
    allowed_roots=(INPUT/"public", OUT/"public", OUT/"predictions", HERE/"source", ROOT/"code")
    public_reads=set()
    def public_reads_only(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(ROOT) and not (p in {HERE/"protocol.json",OUT/"controls.json"} or
                any(p.is_relative_to(d) for d in allowed_roots)):
            raise PermissionError("file outside the blind predictor's public contract: "+p.name)
        if p.is_relative_to(INPUT/"public"):
            public_reads.add("inputs/public/"+p.name)
        if p.is_relative_to(OUT/"public"):
            public_reads.add("run/public/"+p.name)
    sys.addaudithook(public_reads_only)
    columns();pairs();controls()
    write(OUT/"predictions/public_reads.json",sorted(public_reads))
