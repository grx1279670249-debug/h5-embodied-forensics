"""Regression checks for the public coverage counts and archived route."""
import collections
import math
from common import ARCHIVE, OUTPUT, PACKAGE, file_hash, read, require, save
from public_diagnosis_v2 import covered_area

def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a, float):
        return math.isclose(a,b,rel_tol=1e-13,abs_tol=1e-10)
    return a == b

def main():
    patches = {k:{"area_m2":v} for k,v in zip("abc",(1,2,7))}
    points = set(patches)
    for expected, look in [(0,{}),(10,{"a":{1},"b":{2},"c":{2}}),(3,{"a":{1},"b":{1,2},"c":set()}),(2,{"b":{1}})]:
        table=collections.defaultdict(set,look)
        before=dict(table)
        area,counts=covered_area(patches,points,table)
        require(area==expected and dict(table)==before and counts[0]==sum(not look.get(p) for p in points),"coverage regression fixture")
    old_path=ARCHIVE/"diagnosis/public_quality.json"
    ref=read(PACKAGE/"inputs/quality_reference.json")
    new=read(OUTPUT/"public_quality_v2.json")
    old=read(old_path)
    require(file_hash(old_path)==ref["original_sha256"] and new["route_sha256"]==ref["route_sha256"],"quality source mismatch")
    require(same(new["per_action_footprints"],old["per_action_footprints"]) and same(new["route_curve"],old["route_curve"]),"footprint/route regression")
    nfoot=sum(len(v) for v in new["per_action_footprints"].values())*3
    require(nfoot==9732 and len(new["route_curve"])==1729,"quality dimensions changed")
    for tid,task in new["task_summaries"].items():
        expected=ref["task_summaries"][tid]
        for q,cell in task["thresholds"].items():
            for k in ("union_area_m2","union_fraction","distinct_pose_redundancy_point_counts"):
                require(same(cell[k],expected["thresholds"][q][k]),str((tid,q,k)))
            old_cell=old["task_summaries"][tid]["thresholds"][q]
            require(same(cell["footprint_area_m2"],old_cell["footprint_area_m2"]),"footprint distribution")
            if q!="0.8":
                require(same(cell,old_cell),"unchanged lower quality thresholds")
    pooled={}
    for group,key in [("column","column_inventory_qualified_area_m2"),("rail","rail_inventory_qualified_area_m2")]:
        tasks=[t for t in new["task_summaries"].values() if t["component_id"].startswith("RAIL_")== (group=="rail")]
        area=math.fsum(t["external_area_m2"] for t in tasks)
        pooled[group]={}
        for q in map(str,new["q_values"]):
            union=math.fsum(t["thresholds"][q]["union_area_m2"] for t in tasks)/area
            route=new["route_curve"][-1]["thresholds"][q][key]/area
            zeros=sum(t["thresholds"][q]["distinct_pose_redundancy_point_counts"].get("0",0) for t in tasks)
            expected=ref["pooled"][group][q]
            require(same(union,expected["catalogue_union_fraction"]) and same(route,expected["nominal_route_fraction"]) and zeros==expected["zero_opportunity_points"],"pooled "+group+q)
            pooled[group][q]={"catalogue":union,"route":route,"zero_points":zeros}
    save(OUTPUT/"quality_verification.json",dict(status="PASS",fixtures=4,footprints=nfoot,route_steps=1729,pooled=pooled,original_sha256=file_hash(old_path),corrected_sha256=file_hash(OUTPUT/"public_quality_v2.json")))

if __name__=="__main__":
    main()
