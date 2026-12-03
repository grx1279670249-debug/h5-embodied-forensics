"""Exercise actual selection, transactions, two routes, typed metrology and an archived full-length route."""
from collections import Counter, defaultdict
from copy import copy, deepcopy
from functools import lru_cache
import heapq
import math

from forensics.inference.h5_surface_evidence import sample_surface
from forensics.sim.h5_surface_geometry import Screen
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_world import MixedWorldConfig
from forensics.sim.h5_column_prior_world import ColumnPriorWorld
from forensics.sim.h5_surface_world import content_digest, make_surface_world
from forensics.sim.h5_view_inspection import Inspection, ObservationService
from forensics.sim.h5_view_work_order import MixedObservationSource, register_p2_actions
from study import COLS, PREV, QUAL, REL, SINGLE, access, configuration, jsonlines, load, require, write


def physical_state(run):
    return (run.node,run.now,dict(run.paid),dict(run.attempts),dict(run.pose_counts),dict(run.pose_reads),
            len(run.events),len(run.evidence.sources),run.frames_paid,run.qual_frames,tuple(sorted(run.touched)),
            content_digest(run.typed.snapshot()) if run.typed else None,
            content_digest(run.evidence.surface_summary()))


def legacy():
    conf=configuration("positive",COLS[:1]); g=access(conf)
    old=load(PREV/"prepared/private/W01.json.gz"); tape=load(PREV/"prepared/observations/W01.json.gz")
    world=make_surface_world(old,COLS[:1],REL["positive"]); priors=load(PREV/"prepared/public_prior.json")
    def fresh(budget=12663, frames=False):
        return Inspection(g,ObservationService(world,tape,conf),priors,conf,"B",budget,frames)
    r=fresh(); summary=r.run()
    n=0
    for event,old_event in zip(r.events,jsonlines(SINGLE/"results/bridge_events.jsonl.gz"),strict=True):
        n+=1
        require(content_digest({k:event[k] for k in old_event})==content_digest(old_event),f"archive event {n}")
    want=load(SINGLE/"results/bridge_summary.json")["summary"]
    require(n==1729 and content_digest(want)==content_digest({k:summary[k] for k in want}),"archived summary")
    reject=[]
    invalid=["A0_B_G1::joint_reference_000","inventory:P1_C1::column_view_0003_00"]
    for aid in invalid+["unregistered-action"]:
        rr=fresh(frames=True); reason=rr.rejection_reason(aid);before=physical_state(rr)
        require(reason and rr.execute(aid,"review_reproduction") is None and physical_state(rr)==before,"partial reject")
        reject.append(dict(action=aid,reason=reason))
    aid=next(a for a,v in tape.items() if g.actions[a]["task_kind"]=="bearing" and v["success"] and "retry" not in v)
    rr=fresh();require(rr.execute(aid,"first") is True,"bound first"); before=physical_state(rr)
    why=rr.rejection_reason(aid)
    require(why=="unsupported_observation_or_retry" and rr.execute(aid,"retry") is None and physical_state(rr)==before,"retry reject")
    reject.append(dict(action=aid,occurrence=2,reason=why))
    rr=fresh(.1);before=physical_state(rr)
    require(rr.rejection_reason(aid)=="budget_or_access" and rr.execute(aid,"budget") is None and physical_state(rr)==before,"budget changed state")
    reject.append(dict(action=aid,reason="budget_or_access"))
    # A malformed service reply is rejected even after movement-frame observations have been staged.
    rr=fresh(frames=True); before=physical_state(rr)
    def corrupt(*args): raise ValueError("injected sensor record error")
    rr.sensor.mixed_readout=corrupt
    try:rr.execute(aid,"malformed")
    except ValueError as exc:require(str(exc)=="injected sensor record error","unexpected fault")
    else:raise ValueError("malformed acquisition accepted")
    require(physical_state(rr)==before,"malformed action partially committed")
    counts={}
    for kind in ("inventory","bearing"):
        ids=[a for a,v in g.actions.items() if v["task_kind"]==kind]
        counts[kind]=dict(catalogue=len(ids),bound_first=sum(a in tape for a in ids),
                          bound_second=sum("retry" in tape.get(a,{}) for a in ids))
    return dict(actions=n,time_s=r.now,original_event_values_exact=True,original_summary_exact=True,
                rejections=reject,malformed_rollback_with_passive_frames=True,whole_bridge=counts)


def independently_quote(g):
    graph=defaultdict(list)
    for e in g.catalog["nominal_graph"]["edges"]:
        graph[e["start"]].append((e["end"],e["length_m"]))
    @lru_cache(None)
    def shortest(src,dst):
        heap=[(0.,src)];best={src:0.}
        while heap:
            d,n=heapq.heappop(heap)
            if n==dst:return d
            if d!=best[n]:continue
            for nxt,w in graph[n]:
                v=d+w
                if v<best.get(nxt,math.inf):
                    best[nxt]=v;heapq.heappush(heap,(v,nxt))
        raise ValueError("no public path")
    return shortest


def mixed_source(g, registered, base, tape):
    full=WholeBridgeGeometry(WholeBridgeGeometryConfig(**load(QUAL/"proposal.json")["base_geometry_config"]))
    require(full.public_catalog()["catalog_sha256"]==g.catalog["catalog_sha256"],"original numeric geometry")
    entry=next(r for r in load(QUAL/"workflow_v1/registered_matrix.json")["runs"] if r["episode_id"]==base["source_episode"])
    original=QUAL/"workflow_v1/main/episodes"/entry["episode_id"]
    truth=load(original/"initial_private.json.gz")["mixed_world"]
    world=ColumnPriorWorld(full,base["environment_seed"],condition=entry["private_condition"],
                           config=MixedWorldConfig(**load(QUAL/"proposal.json")["base_world_config"]))
    snap=world.private_snapshot()
    require(all(snap[k]==truth[k] for k in ("inventory","bearings","fixed_bias")),"paired mixed-world truth and biases")
    facts=load(original/"facts.json.gz")
    ids={a for tid,ls in registered.items() if not tid.startswith("severe:") for a in ls}
    roots={tape[a]["source_capture"] for a in ids if a in tape}
    originals=[o for o in facts["observations"] if o["capture_root"] in roots]
    profile=facts["observations"][0]["processing_profile"]
    return MixedObservationSource(world,ids,originals,g.route,profile),truth


def branch(run, registered, order, shortest, truth):
    first,second=order
    sequence=[registered["severe:"+first][0],registered["inventory:"+first][0],
              registered["severe:"+second][0],registered["inventory:"+second][0]]
    sequence.extend(registered[f"bearing:P2_B_G{i}"][j] for i in range(1,5) for j in range(2))
    sequence.append(registered["severe:"+first][0])
    remaining=[]; last=run.node; total=0.;metrology=[];summed=Counter()
    for aid in sequence:
        require(aid in run.available_actions(),"predeclared branch unavailable: "+aid)
        ok=run.execute(aid,"registered_short_route");e=run.events[-1]
        require(ok is not None and e["src"]==last and abs(e["start"]-total)<1e-9,"execution continuity")
        fee=e["fees"]; a=run.g.actions[aid];fixed=a["phase_costs"]
        move=shortest(last,e["dst"])*run.g.goal_cost_rate
        wanted=move+fixed["request_checks"]+fixed["acquisition"]+fixed["preparation"]+(fixed["processing"] if ok else 0.)
        require(abs(move-fee["movement"])<1e-8 and abs(wanted-(e["time"]-total))<1e-8,"independent path/fee mismatch")
        total+=wanted;last=e["dst"];summed.update(fee)
        state=run.typed.snapshot()["tasks"]
        remaining.append(dict(action=aid,time_s=e["time"],unvisited=sorted(set(registered)-run.touched),
            bearing_gaps={k:v["missing_required_properties"] for k,v in state.items() if k.startswith("bearing:")},
            inventory_candidates={k:len(v["tracks"]) for k,v in state.items() if k.startswith("inventory:")},
            inventory_unsearched={k:len(v["unsearched_patch_ids"]) for k,v in state.items() if k.startswith("inventory:")},
            severe_shape_unassessed={c:len(run.g.tasks["severe:"+c]["patches"].keys()-run.evidence.qualified) for c in COLS},
            severe_reports={c:sum(p.startswith(c+":") for p,_ in run.evidence.sources) for c in COLS}))
        if ok and a["task_kind"]=="bearing":
            for prop,r in e["task_observation"]["measurements"].items():
                if r["status"]=="estimated":
                    metrology.append(dict(component=a["component_id"],property=prop,root=e["root"],estimate_m=r["value"],
                        signed_error_m=r["value"]-truth["bearings"][a["component_id"]][prop]))
    require(abs(total-run.now)<1e-8 and dict(summed)==dict(run.paid) and
            len({e["root"] for e in run.events})==len(sequence) and run.touched==set(registered),"branch ledger")
    body=run.summary();name=first+"_first"
    write("public/"+name+".jsonl.gz",run.public_history(),lines=True)
    write("public/"+name+"_outstanding.json",remaining)
    write("public/"+name+"_evidence.json.gz",body)
    write("private/"+name+"_metrology.json",metrology)
    typed=body["mixed_evidence"]["tasks"]
    return dict(actions=len(sequence),clock_s=run.now,movement_s=summed["movement"],successful=sum(e["success"] for e in run.events),
                touched=len(run.touched),end=run.node,unique_bearing_items=len(run.measured),measurement_reports=len(metrology),
                inventory_candidates={k:len(v["tracks"]) for k,v in typed.items() if k.startswith("inventory:")},
                direct_column_records=remaining[-1]["severe_reports"],first=sequence[0],last=sequence[-1])


def typed_probes(new, registered, truth):
    # Four controlled front-end variants go through the same normal executor, accounting, and typed consumer.
    task="bearing:P2_B_G1";aid=registered[task][0]
    variants={}
    for name in ("reference","plus_20mm","measured_zero","unavailable"):
        r=new(); src=copy(r.sensor.mixed_source);original=src.observe;r.sensor.mixed_source=src
        def replace(*args):
            obj=original(*args)
            row=obj["measurements"]["offset_m"]
            require(row["status"]=="estimated","reference measurement required")
            if name=="plus_20mm":row["value"]+=.020
            elif name=="measured_zero":row["value"]=0.
            elif name=="unavailable":row.update(status="not_observable",reference_observed=False,value=None,std=None,reason="reference_occluded")
            return obj
        src.observe=replace
        require(r.execute(aid,"directed_measurement_fixture"),"bearing fixture failed")
        prop=r.summary()["mixed_evidence"]["tasks"][task]["properties"]["offset_m"]
        val=prop["best_single"]["value"] if prop["current"] else None
        variants[name]=dict(status=prop["status"],value=val,unit="m",
                            signed_error_m=None if val is None else val-truth["bearings"]["P2_B_G1"]["offset_m"])
    require(abs(variants["plus_20mm"]["signed_error_m"]-variants["reference"]["signed_error_m"]-.02)<1e-12 and
            variants["measured_zero"]["value"]==0 and variants["unavailable"]["value"] is None,"engineering measures lost")
    task="inventory:P2_C2";aid=registered[task][0];tracks={}
    for count in (1,0):
        r=new();src=copy(r.sensor.mixed_source);original=src.observe;r.sensor.mixed_source=src
        def detection(*args):
            obj=original(*args)
            patch=next(c["patch_id"] for c in obj["coverage"] if c["status"]=="observed")
            obj["detections"]=[dict(id=obj["capture_root"]+":d000",surface_id="P2_C2:shell",category="crack",
                                   uv_m=r.g.tasks[task]["patches"][patch]["uv_m"],position_std_m=[.01,.01],attributes={})][:count]
            return obj
        src.observe=detection
        require(r.execute(aid,"directed_detection_fixture"),"inventory fixture failed")
        before=physical_state(r)
        require(r.redeliver(r.events[0]["root"]) is False and physical_state(r)==before,"redelivery created evidence or cost")
        tracks[str(count)]=len(r.summary()["mixed_evidence"]["tasks"][task]["tracks"])
    require(tracks=={"1":1,"0":0},"inventory dropped instances")
    return dict(bearing=variants,counts=tracks,duplicate_same_capture_uncharged=True)


def twin():
    conf=configuration("positive",COLS);g=access(conf);registered=register_p2_actions(g)
    require(len(registered)==8,"eight scoped tasks")
    conf.update(work_order=registered,max_action_occurrences=2)
    write("public/work_order.json",dict(tasks=registered,attempts_per_action=2,pose_limit=conf["coverage_camera_poses_limit"],
                                         budgets_s=[600,600],selection="declared public geometry only"))
    base=load(PREV/"prepared/private/W01.json.gz");tape=load(PREV/"prepared/observations/W01.json.gz")
    prior=load(PREV/"prepared/public_prior.json");world=make_surface_world(base,COLS,REL["positive"])
    source,truth=mixed_source(g,registered,base,tape)
    def new():
        return Inspection(g,ObservationService(world,tape,conf,mixed_source=source),prior,conf,"B",600)
    shortest=independently_quote(g)
    first,second=new(),new()
    require(first.available_actions()==second.available_actions() and first.node==second.node,"different initial opportunity")
    choices=first.available_actions()
    results=[branch(first,registered,COLS,shortest,truth),branch(second,registered,COLS[::-1],shortest,truth)]
    coverage=[];counters=Counter()
    for aid in choices:
        r=new(); is_mixed=aid in source.actions
        for occurrence in (1,2):
            require(r.admissible(aid),f"open action unavailable {aid}/{occurrence}")
            ok=r.execute(aid,"entire_registered_set")
            require(ok is not None and len(r.events)==occurrence,"open action missing receipt")
            binding=r.sensor.binding(aid,occurrence)
            channel="bound" if binding else "on_demand"
            counters[channel]+=1
            coverage.append(dict(action=aid,occurrence=occurrence,mixed=is_mixed,channel=channel,success=ok,
                                 root=r.events[-1]["root"],fees=r.events[-1]["fees"]))
        before=physical_state(r)
        require(r.rejection_reason(aid)=="action_attempt_limit" and r.execute(aid,"third") is None and physical_state(r)==before,"attempt cap changed state")
    write("private/open_action_checks.json",coverage)
    guard=typed_probes(new,registered,truth)
    # Force a valid physical acquisition to fail using the registered failure channel on an unbound action.
    rr=new(); aid=next(a for a in choices if a in source.actions and a not in tape)
    rr.sensor.config=dict(rr.sensor.config,failure=1.)
    require(rr.execute(aid,"directed_acquisition_failure") is False and rr.now>0 and len(rr.events)==1 and
            rr.events[0]["fees"]["processing"]==0 and "task_observation" not in rr.events[0] and
            not rr.typed.snapshot()["received_observation_ids"], "real failure ledger")
    guard["physical_failure"]=rr.public_history()[0]
    rr=new();aid=registered["severe:P2_C1"][-4]
    require(g.options[aid]["type"]=="near","registered near")
    untouched=lambda: sum(pid.startswith("P2_C2:") for pid,root in rr.evidence.sources)
    rr.sensor.capture=lambda *args: True
    rr.sensor.reading=lambda pid,pose,occ,recipe,**kwargs: sample_surface(
        (1,0,0,0,1,1), recipe, rr.sensor.surface_channel, (.5,.5,.1,.5))
    require(untouched()==0,"other column already observed")
    require(rr.execute(aid,"directed_hidden_buckling"),"directed visual acquisition failed")
    pid=g.options[aid]["pid"]
    require(pid in rr.evidence.exposure_negative and pid not in rr.evidence.qualified and untouched()==0,"scope of negative")
    require(rr.redeliver(rr.events[0]["root"]) is False,"severe redelivery")
    rr.g=copy(g);rr.g.options=g.options.copy()
    op=g.options[aid];screen=Screen(.39,.047,.047)
    recipe=g.surface_geometry.recipe(pid,tuple(op["camera"]),tuple(op["forward"]),screen)
    rr.g.options[aid]=dict(op,recipe=recipe)
    before_p=rr.evidence.probability(pid)
    require(rr.execute(aid,"directed_opaque_screen") and not any(recipe[3]) and
            rr.events[-1]["readings"][0][2]["exposure"]=="unknown" and
            abs(rr.evidence.probability(pid)-before_p)<1e-12,"blocked camera updated the diagnosis")
    guard["surface"]=dict(local_negative=pid in rr.evidence.exposure_negative,shape_assessed=pid in rr.evidence.qualified,
                          other_column_direct=untouched(),blocked_mask=list(recipe[3]),before_block=before_p,
                          after_block=rr.evidence.probability(pid))
    write("private/directed_cases.json",guard)
    whole={}
    for kind in ("inventory","bearing"):
        all_ids={a for a,v in g.actions.items() if v["task_kind"]==kind}
        whole[kind]=dict(catalogue=len(all_ids),legacy_first=len(all_ids&tape.keys()),p2_open=len(all_ids&set(choices)),
            supported_first_with_registered_provider=len(all_ids&(tape.keys()|source.actions)),
            supported_second_with_registered_provider=sum("retry" in tape.get(a,{}) or a in source.actions for a in all_ids))
    truth_counts={cid:len(truth["inventory"][cid]["instances"]) for cid in COLS}
    return dict(routes=results,actions=len(choices),actual_open_executions=len(coverage),all_open_successes=sum(c["success"] for c in coverage),
                source_counts=dict(counters),whole_bridge=whole,typed_fixtures=guard,physical_state=world["private_state_id"],
                paired_episode_id=first.sensor._evaluation_id,mixed_state_id=source.private_state_id,inventory_truth_counts=truth_counts,
                mixed_truth_signature=content_digest({k:truth[k] for k in ("inventory","bearings","fixed_bias")}))
