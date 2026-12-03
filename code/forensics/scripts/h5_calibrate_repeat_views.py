"""Summarize paired, independently labelled physical measurements from a local JSON manifest."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

def sha(path):
    with path.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()

def check(ok,msg):
    if not ok:raise ValueError(msg)

def point(x):
    check(isinstance(x,list) and len(x)==3 and all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) for v in x),"three finite metric coordinates required")
    return x

def distance(a,b):return math.dist(a,b)

def angle(a,b):
    denom=math.hypot(*a)*math.hypot(*b)
    check(denom>0,"undefined direction")
    return math.degrees(math.acos(max(-1.,min(1.,sum(i*j for i,j in zip(a,b))/denom))))

def reduce_manifest(file):
    source=Path(file).resolve();root=source.parent;data=json.loads(source.read_text())
    check(data["schema"]=="physical_repeat_views.v1","measurement manifest version")
    groups=collections.defaultdict(collections.Counter);specimens=collections.defaultdict(set)
    ids={};files={};pairs=set();facts={};pair_rows=[]
    def material(row):
        f=(root/row["path"]).resolve()
        check(f.is_relative_to(root) and f.is_file(),"missing source record")
        if f not in files:files[f]=sha(f)
        check(files[f]==row["sha256"],"source hash mismatch "+row["path"])
    for row in data["pairs"]:
        specimen,target,state=row["specimen"],row["target"],row["load_state"]
        key=specimen,target,state;xyz=point(row["target_xyz_m"]);ref=row["independent_reference"]
        check(ref["kind"] in ("direct_ground_truth","independent_instrument","independent_adjudicated_label"),"independent reference kind missing")
        material(ref);b=row["buckled"];check(type(b) is bool,"buckling truth must be independently known")
        check(facts.setdefault(key,(b,ref["sha256"],tuple(xyz)))==(b,ref["sha256"],tuple(xyz)),"inconsistent label for target and load state")
        views=[row["first"],row["second"]]
        for v in views:
            material(v)
            check(v["kind"]=="measured" and v["sha256"]!=ref["sha256"] and v["outcome"] in ("cue","suspected","clear","indeterminate"),"visual acquisition provenance or outcome")
            check(bool(v["capture_id"]),"capture identity")
            entry=(specimen,state,v["sha256"],tuple(point(v["camera_xyz_m"])),tuple(point(v["forward"])),v["t_s"])
            check(ids.setdefault(v["capture_id"],entry)==entry,"same capture ID with different content")
            check(math.isfinite(v["t_s"]),"finite timestamp")
        a,z=views;idkey=(key,a["capture_id"],z["capture_id"])
        check(idkey not in pairs and a["capture_id"]!=z["capture_id"] and a["t_s"]<z["t_s"],"duplicate or nonchronological physical pair")
        pairs.add(idkey)
        rays=[[v["camera_xyz_m"][i]-xyz[i] for i in range(3)] for v in views]
        delta=angle(*rays);shift=distance(a["camera_xyz_m"],z["camera_xyz_m"]);turn=angle(a["forward"],z["forward"])
        if shift<=.01 and turn<=1:arm="same_pose"
        elif delta<=1 and abs(math.hypot(*rays[0])-math.hypot(*rays[1]))>=.2:arm="distance_only"
        elif delta>=12:arm="changed_sightline"
        else:arm="intermediate"
        new_detail=bool(set(z["visible_features"])-set(a["visible_features"]))
        group=(arm,b);c=groups[group];c["pairs"]+=1;c["new_visible_detail"]+=new_detail;specimens[group].add(specimen)
        if a["outcome"]=="cue":
            c["first_cues"]+=1;c["second_cues_after_first"]+=z["outcome"]=="cue"
        pair_rows.append(dict(specimen=specimen,target=target,load_state=state,view_type=arm,ray_angle_deg=delta,distance_change_m=math.hypot(*rays[1])-math.hypot(*rays[0]),new_visible_detail=new_detail))
    return dict(source_sha256=sha(source),specimens=len({k[0] for k in facts}),pairs=len(pairs),raw_source_files=len(files),
        groups=[dict(geometry=k[0],true_buckling=k[1],independent_specimens=len(specimens[k]),**dict(c),
                     repeat_given_first_cue=c["second_cues_after_first"]/c["first_cues"] if c["first_cues"] else None)
                for k,c in sorted(groups.items())],records=pair_rows,
        interpretation="descriptive observed rates conditional on the first cue; calibration/test splits must be disjoint by specimen; no field safety or cross-modality accuracy claim")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("manifest",type=Path);ap.add_argument("output",type=Path);a=ap.parse_args()
    result=reduce_manifest(a.manifest)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
