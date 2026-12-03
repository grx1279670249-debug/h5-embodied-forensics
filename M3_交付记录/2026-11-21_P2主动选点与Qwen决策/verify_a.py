"""Independent physical timing, pairing, label and score reconciliation of every deposited A episode."""
from collections import Counter,defaultdict
import heapq
import time
from study import *


def path_times(graph,origin,rate):
    best={origin:0.};q=[(0.,origin)]
    while q:
        d,n=heapq.heappop(q)
        if best[n]!=d:continue
        for nxt,length in graph[n]:
            dist=d+length
            if dist<best.get(nxt,math.inf):
                best[nxt]=dist;heapq.heappush(q,(dist,nxt))
    return {n:d*rate for n,d in best.items()}


def main():
    t=time.process_time();d=load(OUT/"public/panel.json.gz");cat=load(CAT);table=d["actions"];adj=defaultdict(list)
    for edge in cat["nominal_graph"]["edges"]:adj[edge["start"]].append((edge["end"],edge["length_m"]))
    par=cat["execution_parameters"];rate=par["time_multiplier"]/par["speed_m_s"]
    max_distance_error=0.
    for src,moves in d["move_seconds"].items():
        ds=path_times(adj,src,rate);max_distance_error=max(max_distance_error,max(abs(ds[n]-v) for n,v in moves.items()))
    check(max_distance_error<1e-8,"graph distance")
    priors=load(PREV/"inputs/public/column_priors.json");results=load(OUT/"results.json");count=Counter();max_time=0.;paired=0
    for split,expected in (("development",12),("new",24)):
        rows=load(OUT/f"evaluation/{split}_rows.json.gz");index={(r["world"],r["variant"],r["arm"],r["time"]):r for r in rows}
        seen=sorted((OUT/split).glob("*/complete.json"));check(len(seen)==expected,"world count")
        group_hits=Counter();group_true=Counter()
        for marker in seen:
            verified=load(marker);check(all(sha(marker.parent/k)==h for k,h in verified["files"].items()),"world manifest")
            w=load(marker.parent/"private/world.json.gz");positive={k for k,v in w["cells"].items() if v[0]}
            sensor_evidence={};sensor_success={}
            for profile in PRO["map_variants"]:
                for arm in PRO["arms"]:
                    r=load(marker.parent/profile/(arm+".json.gz"));node=d["start"];physical=0.;acq=Counter();poses=Counter();prev_end=0.
                    check(r["arm"]==arm and r["map_variant"]==profile,"misnamed condition")
                    for seq,e in enumerate(r["events"],1):
                        a=e["action"];op=table[a];acq[a]+=1;poses[op["pose"]]+=1;count["actions"]+=1
                        check(e["capture"]==f"capture-{seq}" and e["src"]==node and e["dst"]==op["node"] and a in e["offered_ids"],"invalid receipt")
                        check(acq[a]<=2 and e["patch"]==op["patch"] and e["success"]==(e["report"] is not None),"invalid acquisition")
                        check(sensor_success.setdefault((a,acq[a]),e["success"])==e["success"],"unpaired execution success")
                        if e["success"]:
                            key=(op["pose"],poses[op["pose"]],e["patch"])
                            if key in sensor_evidence:paired+=1
                            check(sensor_evidence.setdefault(key,e["report"])==e["report"],"unpaired sensor readout")
                        move=d["move_seconds"][node][op["node"]]
                        physical+=move+op["fixed_s"]-(0 if e["success"] else .4)
                        adjusted=physical+sum(e["timing"][k] for k in ("prepare_s","inference_s","update_s","validation_s"))
                        max_time=max(max_time,abs(move-e["fees"]["movement"]),abs(adjusted-e["effective_s"]),abs(physical-e["physical_s"]))
                        check(e["effective_s"]>=prev_end and e["decision_s"]>=0,"clock direction");prev_end=e["effective_s"];node=op["node"]
                    for horizon in PRO["checkpoints_s"]:
                        prefix=[e for e in r["events"] if e["effective_s"]<=horizon]
                        cp=r["checkpoints"][str(horizon)]
                        check(cp["steps"]==len(prefix),"checkpoint includes future result")
                        row=index.pop((marker.parent.name,profile,arm,horizon))
                        cues={e["patch"] for e in prefix if e["report"] and e["report"]["shape"]=="cue" and e["report"]["contour_mask"]==7}
                        valid=cues&positive;false=cues-positive
                        check((row["hit"],row["pos"],row["healthy_cues"],row["inspected"])==
                              (len(valid),len(positive),len(false),len({e["patch"] for e in prefix})),"independent counts")
                        first=next((e["effective_s"] for e in prefix if e["patch"] in valid and e["report"] and e["report"]["shape"]=="cue"),None)
                        check(row["first_cue_s"]==first and row["first_cue_restricted_s"]==(first if first is not None else horizon if positive else None),"censoring")
                        group_hits[profile,arm,horizon]+=len(valid);group_true[profile,arm,horizon]+=len(positive)
                        for c in COLS:
                            area=priors[c]["area"];z=float(any(k.startswith(c+":") for k in positive))
                            for m in ("fixed","adaptive"):
                                v=cp["belief"][c][m];pp=v["patch"]
                                mse=math.fsum(area[k]*(y-(k in positive))**2 for k,y in zip(sorted(area),pp,strict=True))/math.fsum(area.values())
                                s=row["columns"][c][m]
                                check(abs(mse-s["patch_brier"])<1e-12 and abs((v["any"]-z)**2-s["any_brier"])<1e-12,"Brier readback")
                        count["checkpoints"]+=1
                    count["episodes"]+=1
        check(not index,"extra scored trajectories")
        for (profile,arm,h),v in group_hits.items():
            result=results[split][profile][str(h)][arm]
            check(result["hit"]==v and result["all_true"]==group_true[profile,arm,h],"aggregate mismatch")
    check(count["episodes"]==360 and max_time<1e-7,"execution accounting")
    closed=load(OUT/"finite_reference.json")
    check(len(closed)==2 and all(-1e-12<=r["excess_expected_loss"] and len(r["candidates"])==3 for r in closed),"finite action tree")
    receipt=dict(status="PASS",counts=dict(count),repeated_paired_readouts=paired,max_clock_error_s=max_time,
                 independent_shortest_path_error_s=max_distance_error,cpu_s=time.process_time()-t)
    write(HERE/"A独立核对.json",receipt);print(encode(receipt))


if __name__=="__main__":main()
