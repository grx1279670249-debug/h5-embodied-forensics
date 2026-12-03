"""Reconcile received artifacts without importing the executor, selector, pairing adapter, or update rule."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import heapq
import json
import math
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
LOCAL=HERE/"run_local/r02"
REMOTE=HERE/"run_autodl/r01"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def open_text(p):
    return (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf-8-sig")


def read(p):
    with open_text(p) as f:return json.load(f)


def lines(p):
    with open_text(p) as f:yield from (json.loads(line) for line in f)


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def walk(src,dst,adj):
    best={src:0.};q=[(0.,src)]
    while q:
        d,n=heapq.heappop(q)
        if n==dst:return d
        if d>best[n]:continue
        for nn,w in adj[n]:
            v=d+w
            if v<best.get(nn,math.inf):best[nn]=v;heapq.heappush(q,(v,nn))
    raise ValueError("unreachable")


def check():
    started=time.process_time()
    frozen=read(HERE/"冻结输入.json")
    assert all(sha(HERE/n)==h for n,h in frozen.items())
    inputs=read(LOCAL/"input_hashes.json");remote_inputs=read(REMOTE/"input_hashes.json")
    assert all(sha(HERE.parents[1]/p)==h for p,h in inputs.items())
    assert Counter(inputs.values())==Counter(remote_inputs.values())
    assert read(LOCAL/"source_hashes.json")==read(REMOTE/"source_hashes.json")
    assert read(LOCAL/"receipt.json")["status"]==read(REMOTE/"receipt.json")["status"]=="PASS"
    paths={p.relative_to(LOCAL) for p in LOCAL.rglob("*") if p.is_file()}
    assert paths=={p.relative_to(REMOTE) for p in REMOTE.rglob("*") if p.is_file()}
    science=sorted(p for p in paths if p.name not in {"input_hashes.json","source_hashes.json","receipt.json"})
    assert all(sha(LOCAL/p)==sha(REMOTE/p) for p in science)
    single=BASE/"2026-11-20_P2_C1表面与露筋报告修复/results"
    with open_text(single/"public_pairs.csv.gz") as f:
        old={(r["sample"],r["stream"],r["view"]):r for r in csv.DictReader(f)}
    seen=set()
    for i,(h,side) in enumerate(zip(lines(REMOTE/"public/paired_histories.jsonl.gz"),lines(REMOTE/"private/pair_index.jsonl.gz"),strict=True)):
        k=tuple(side[x] for x in ("sample","stream","view"));source=old[k];assert k not in seen;seen.add(k)
        assert side["public_row"]==i and side["public_sha256"]==canonical(h)
        assert set(h)=={"schema","component","patch","prior","observations"} and h["prior"]==.5 and h["schema"]=="inspection_history.v1"
        for j,row in enumerate(h["observations"]):
            assert set(row)=={"capture","view","report"} and row["capture"]=="capture-"+str(j+1)
            assert row["view"]==("near" if j==0 else source["view"])
            assert row["report"]==json.loads(source["first" if j==0 else "second"])
    assert seen==set(old) and len(seen)==16384
    cat=read(BASE/"2026-11-07_全桥基础环境与范围合同/public_preflight_v2/catalog.json")
    ep=BASE/"2026-11-15_质量与预算可辨识性诊断/结果验收_2026-11-17/recovered/workflow_v1/main/episodes/ep_0b03b2489a3ce6f85f63124c"
    truth=read(ep/"initial_private.json.gz")["mixed_world"]
    graph=cat["nominal_graph"];adj=defaultdict(list)
    for e in graph["edges"]:adj[e["start"]].append((e["end"],e["length_m"]))
    rate=cat["execution_parameters"]["time_multiplier"]/cat["execution_parameters"]["speed_m_s"]
    order=read(REMOTE/"public/work_order.json")["tasks"]
    checks=read(REMOTE/"private/open_action_checks.json")
    assert {(c["action"],c["occurrence"]) for c in checks}=={(a,n) for ids in order.values() for a in ids for n in (1,2)}
    routes={}
    for cid in ("P2_C1","P2_C2"):
        name=cid+"_first";events=list(lines(REMOTE/("public/"+name+".jsonl.gz")))
        states=read(REMOTE/("public/"+name+"_evidence.json.gz"))
        metrology=read(REMOTE/("private/"+name+"_metrology.json"))
        residuals={(r["component"],r["property"],r["root"]):r["signed_error_m"] for r in metrology}
        visited=set();rootset=set();items=set();cues=Counter();distances=0.;total=0.;node=graph["start"];checked=0
        for i,e in enumerate(events,1):
            assert {"old_observation","stream","reason","source_episode","private_state_id"}.isdisjoint(e)
            a=cat["actions"][e["action"]];task=a["task_id"];cid_a=a["component_id"]
            assert e["task"]==task and e["action"] in order[task] and e["src"]==node and e["dst"]==a["node_id"]
            assert e["root"]=="capture-"+str(i) and e["root"] not in rootset;rootset.add(e["root"]);visited.add(task)
            distance=walk(node,e["dst"],adj);distances+=distance;node=e["dst"]
            fees=a["phase_costs"];expected=fees["request_checks"]+fees["preparation"]+fees["acquisition"]+(fees["processing"] if e["success"] else 0)+distance*rate
            assert abs(e["start"]-total)<1e-8 and abs(distance*rate-e["fees"]["movement"])<1e-8
            total+=expected;assert abs(e["time"]-total)<1e-8
            if a["task_kind"]=="severe":
                for pid,recipe,report,_,_ in e["readings"]:
                    assert pid.startswith(cid_a+":") and recipe[0]==report["schema"]=="surface_visual.v2"
            elif e["success"]:
                o=e["task_observation"];assert o["capture_root"]==e["root"] and o["task_id"]==task
                if a["task_kind"]=="inventory":cues[cid_a]+=len(o["detections"])
                for prop,r in o["measurements"].items():
                    contract=cat["tasks"][task]["property_contracts"][prop]
                    assert (r["unit"],r["axis"],r["reference_id"])==("m",contract["axis"],contract["reference_id"])
                    if r["status"]=="estimated":
                        assert r["reference_observed"] and abs(r["value"]-truth["bearings"][cid_a][prop]-residuals[cid_a,prop,e["root"]])<1e-12
                        items.add((cid_a,prop));checked+=1
        assert visited==set(order) and len(items)==8 and checked==len(residuals) and abs(total-states["time_s"])<1e-8
        assert events[0]["task"]==events[-1]["task"]=="severe:"+cid and len(rootset)==13
        routes[name]=dict(actions=len(events),movement_m=distances,time_s=total,unique_bearing_items=len(items),
                          quantitative_readings=checked,detected_candidates=dict(cues))
    # Evaluate why the one real surface instance was absent from both short routes.
    from forensics.sim.bridge_geometry import build_bridge
    from forensics.sim.bridge_reference import DrawingBridgeConfig
    from forensics.sim.bridge_agents import platforms
    from forensics.sim.h5_sequential_env import _PublicGeometryQuality
    structure=build_bridge(DrawingBridgeConfig());camera=_PublicGeometryQuality(structure);agent=platforms(("spatial",))[0]
    inv={}
    for cid in ("P2_C1","P2_C2"):
        task=cat["tasks"]["inventory:"+cid];a=cat["actions"][order["inventory:"+cid][0]];target=structure.surface(task["surface_id"])
        checks_target=[]
        for inst in truth["inventory"][cid]["instances"]:
            status,q=camera.point_quality(a["camera_position_m"],a["forward"],target,*inst["uv_m"],agent)
            checks_target.append(dict(category=inst["category"],geometric_status=status,quality=None if q is None else float(q),
                                      geometrically_eligible=bool(status=="observed" and q is not None and q>=task["quality_min_inclusive"])))
        inv[cid]=dict(independent_truth=len(checks_target),selected_action=a["action_id"],truth_geometry=checks_target)
    result=dict(status="PASS",frozen_files=len(frozen),input_files_checked=len(inputs),matching_source_modules=len(read(LOCAL/"source_hashes.json")),
                byte_identical_scientific_files=len(science),received_filenames=len(paths),public_rows_checked=len(seen),
                individual_action_receipts=len(checks),routes=routes,inventory=inv,cpu_s=time.process_time()-started)
    (HERE/"独立复核.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    check()
