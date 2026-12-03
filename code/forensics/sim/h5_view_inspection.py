"""Single-start bridge inspection with costed camera sampling and requested contact scans.

The allocation object only receives public evidence, public opportunities and
current cost quotations. Hidden cells and the action-indexed tape remain with
the observation service and the post-execution evaluator.
"""
from collections import Counter,defaultdict
from copy import copy, deepcopy
import math
from forensics.inference.h5_view_evidence import Evidence,Channel,generate_reading
from forensics.evidence.h5_public_history import published_action
from forensics.inference.h5_surface_evidence import VERSION, SurfaceChannel, SurfaceEvidence, SurfaceReport, sample_surface
from forensics.policies.h5_view_allocation import Allocation,as_recipe
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_surface_world import content_digest, make_surface_world, state_identity
from forensics.sim.h5_view_work_order import compact_body
from forensics.state.h5_inventory_state_v2 import MixedEvidenceState

def public_prior(reference,access,condition):
    if condition=="declared":return dict(reference)
    if condition!="misplaced":raise ValueError("unknown prior")
    out={}
    for cid in access.catalog["column_component_ids"]:
        ids=sorted((p for p in reference if access.patches[p]["component_id"]==cid),key=lambda p:(reference[p],p))
        out.update({p:reference[q] for p,q in zip(ids,reversed(ids))})
    return out


class ObservationService:
    def __init__(self,world,tape,config,*,mixed_source=None):
        self._cells=world["cells"];self._seed=world["environment_seed"];self._tape=tape
        self.mixed_source = mixed_source
        self._state_id = state_identity(world)
        if world.get("private_state_id", self._state_id) != self._state_id:
            raise ValueError("private state identity mismatch")
        if mixed_source is not None and mixed_source.environment_seed != self._seed:
            raise ValueError("mixed sensor belongs to another base world")
        self._evaluation_id = content_digest([self._state_id, mixed_source.private_state_id if mixed_source else None])
        self.config=config;self.channel=Channel.from_protocol(config)
        self.surface_channel = None
        if "surface_observation" in config:
            if (world.get("surface_world_version") != VERSION or
                    set(world["surface_components"]) != set(config["surface_observation"]["components"])):
                raise ValueError("expected version-bound physical surface states")
            self.surface_channel = SurfaceChannel.from_protocol(config)

    def binding(self, aid, occurrence):
        base=self._tape.get(aid)
        if base is None:
            return None
        return base if occurrence == 1 else base.get("retry") if occurrence == 2 else None

    def supports_mixed(self, aid, occurrence):
        return ((self.mixed_source is not None and aid in self.mixed_source.actions)
                or self.binding(aid, occurrence) is not None)

    def capture(self,aid,occurrence,mode,pose):
        binding = self.binding(aid, occurrence)
        if binding is not None and (occurrence == 1 or mode == "nonsevere"):
            return binding["success"]
        if mode == "nonsevere":
            if not self.supports_mixed(aid, occurrence):
                raise ValueError("unsupported mixed acquisition")
            return rng_for(self._seed, "view-mixed-acquisition.v1", aid, occurrence).random() >= self.config["failure"]
        return rng_for(self._seed,"view-modalities:acquisition",mode,pose,occurrence).random()>=self.config["failure"]

    def mixed_readout(self, aid, occurrence, root, success):
        binding = self.binding(aid, occurrence)
        origin = None
        if binding is not None:
            origin = [binding["source_capture"], binding["source_sha"],
                      "prior_executed_replay" if occurrence == 1 else "new_seeded_retry"]
            if type(binding["success"]) is not bool or bool(binding.get("observation")) != success:
                raise ValueError("acquisition binding disagrees")
        if not success:
            return None, None, origin
        if self.mixed_source is not None and aid in self.mixed_source.actions:
            observation = self.mixed_source.observe(aid, occurrence, root, binding)
            return compact_body(observation), observation, origin
        return binding["observation"], None, origin

    def reading(self,pid,pose,occurrence,recipe,*,capture_root=None):
        if recipe[0] == VERSION:
            if self.surface_channel is None:
                raise ValueError("surface v2 acquisition requires a versioned world")
            if capture_root is None:
                raise ValueError("surface v2 acquisition requires a physical capture root")
            reject = rng_for(self._seed, VERSION, "capture_quality", capture_root, pose, occurrence).random()
            local = rng_for(self._seed, VERSION, "local_readout", capture_root, pose, occurrence, pid)
            return sample_surface(self._cells[pid], recipe, self.surface_channel,
                                  (reject, local.random(), local.random(), local.random()))
        r=rng_for(self._seed,"view-modalities:reading",pid,pose,occurrence)
        return generate_reading(self._cells[pid],recipe,self.channel,r)[0]

class Inspection:
    def __init__(self,access,service,prior,conf,arm,budget,frames=False):
        self.g=access;self.sensor=service;self.conf=conf;self.arm=arm
        self.evidence=(SurfaceEvidence(prior,conf) if "surface_observation" in conf
                       else Evidence(prior,Channel.from_protocol(conf)))
        self.rule=Allocation(arm,access,prior,conf)
        self.budget=budget;self.now=0.;self.node=access.start;self.frames=frames
        self.events=[];self.pose_counts=Counter();self.attempts=Counter();self.pose_reads=Counter()
        self.severe_windows=Counter();self.geom_seen=set();self.inv_seen=defaultdict(set);self.measured=set()
        self.touched=set();self.primary_requested=set();self.prompts={};self.cue_actions={}
        self.paid=Counter();self.reasons=Counter();self.failed_anchors=[];self.mandatory_hits=set()
        self.qual_frames=0;self.frames_paid=0
        self.work_order = None
        self.typed = None
        if "work_order" in conf:
            registered = conf["work_order"]
            self.work_order = frozenset(a for actions in registered.values() for a in actions)
            for tid, actions in registered.items():
                for aid in actions:
                    owner = (access.actions[aid]["task_id"] if aid in access.actions
                             else "severe:" + access.options[aid]["cid"])
                    if owner != tid:
                        raise ValueError("action belongs to another work-order task")
                if access.tasks[tid]["task_kind"] != "severe" and (
                        service.mixed_source is None or not set(actions) <= service.mixed_source.actions):
                    raise ValueError("open mixed actions require an on-demand provider")
            tasks = {tid: access.tasks[tid] for tid in registered}
            if any(task["task_kind"] != "severe" for task in tasks.values()):
                self.typed = MixedEvidenceState(tasks)
        self.obligations = {k: v for k, v in self.g.mandatory.items() if self.work_order is None
                            or self.g.actions[v["action"]]["task_id"] in conf["work_order"]}
        self.anchor_map=defaultdict(list)
        for key,v in self.obligations.items():self.anchor_map[v["action"]].append((key,v["witness"]))
        self.anchors={v["action"] for v in self.obligations.values()}
        self.base_order=[s["action_id"] for s in access.route] if arm=="B" else access.scaffold
        if self.work_order is not None:
            order = [a for a in self.base_order if a in self.work_order]
            self.base_order = order + sorted((self.work_order & access.actions.keys()) - set(order))
        self.anchor_end=len(self.anchors & set(self.base_order))

    def bound(self,aid,src=None):
        op=self.g.details(aid)
        dist=self.g.distance(self.node,op["node"]) if src is None else self.g.distance_to(src,op["node"])
        if not math.isfinite(dist):return math.inf
        camera_frames=math.floor((dist+1e-9)/self.conf["passive_pitch_m"]) if self.frames else 0
        return dist*self.g.goal_cost_rate+self.fixed(aid)+camera_frames*self.conf["passive_processing_s"]

    def fixed(self,aid):
        if aid in self.g.actions:return sum(self.g.actions[aid]["phase_costs"].values())
        if self.g.options[aid]["mode"]=="us":
            return sum(self.conf[k] for k in ("us_request_s","us_prep_s","us_scan_s","us_processing_s"))
        return 3.2

    def rejection_reason(self, aid):
        if aid not in self.g.actions and aid not in self.g.options:
            return "unknown_action"
        if self.work_order is not None:
            if aid not in self.work_order:
                return "outside_work_order"
            if self.attempts[aid] >= self.conf["max_action_occurrences"]:
                return "action_attempt_limit"
        if len(self.events) >= self.conf["slot_limit"]:
            return "action_slot_limit"
        op=self.g.details(aid)
        task=self.g.actions[aid]["task_id"] if aid in self.g.actions else "severe:"+op["cid"]
        if not task.startswith("severe:") and not self.sensor.supports_mixed(aid, self.attempts[aid] + 1):
            return "unsupported_observation_or_retry"
        if self.pose_counts[task,op["pose"]] >= self.conf["coverage_camera_poses_limit"]:
            return "pose_limit"
        if self.now + self.bound(aid) > self.budget + 1e-8:
            return "budget_or_access"
        return None

    def admissible(self, aid):
        return self.rejection_reason(aid) is None

    def available_actions(self):
        candidates = self.work_order if self.work_order is not None else self.g.actions.keys() | self.g.options.keys()
        return sorted(aid for aid in candidates if self.admissible(aid))

    def public_history(self):
        return [published_action(event) for event in self.events]

    def redeliver(self, root):
        """Redeliver the exact active capture already present in this episode's execution ledger."""
        event = next((e for e in self.events if e["root"] == root), None)
        if event is None or not event["success"]:
            raise ValueError("redelivery requires a successful recorded capture")
        if event["mode"] == "nonsevere":
            if self.typed is not None:
                return self.typed.apply(event["task_observation"])["new_evidence"]
            return False  # The compact historical ledger already contains this receipt.
        new = False
        for pid, recipe, wire, _, _ in event["readings"]:
            report = SurfaceReport.from_wire(wire) if isinstance(wire, dict) else wire
            new |= self.evidence.update(pid, root, as_recipe(recipe), report)
        return new

    def _read(self,root,pose,count,entries,clock,action=None):
        rows=[]
        for pid,recipe in entries:
            is_surface = recipe[0] == VERSION
            outcome = (self.sensor.reading(pid,pose,count,recipe,capture_root=root) if is_surface
                       else self.sensor.reading(pid,pose,count,recipe))
            self.evidence.update(pid,root,recipe,outcome)
            cue = outcome.shape == "cue" if is_surface else outcome.endswith(":cue")
            if action is not None and cue:
                self.cue_actions[pid]=action
            if recipe[0]=="visual" or (is_surface and outcome.surface_mask):
                self.geom_seen.add(pid)
            p=self.evidence.probability(pid)
            rows.append([pid,list(recipe),outcome.to_wire() if is_surface else outcome,p,self.evidence.independent[pid]])
            if pid in self.evidence.direct_candidates:
                for level in self.conf["review_display_thresholds"]:
                    if p>=level:
                        self.prompts.setdefault((pid,level),(clock,root,self.evidence.direct_sources[pid][0]))
        return rows

    def execute(self,aid,why):
        reason = self.rejection_reason(aid)
        if reason is not None:
            self.reasons[reason] += 1
            return None
        # Stage all observable effects, including passive frames, before publishing a single receipt.
        stage = copy(self)
        for name in ("attempts", "pose_counts", "pose_reads", "paid", "touched", "primary_requested",
                     "mandatory_hits", "measured", "inv_seen", "geom_seen", "cue_actions", "prompts"):
            setattr(stage, name, getattr(self, name).copy())
        severe = aid not in self.g.actions or self.g.actions[aid]["task_kind"] == "severe"
        if severe or self.frames:
            stage.evidence = self.evidence.fork()
        ok, event = stage._execute_supported(aid, why)
        self.__dict__.update(stage.__dict__)
        self.events.append(event)
        return ok

    def _execute_supported(self,aid,why):
        g=self.g;op=g.details(aid);node=op["node"];src=self.node
        base=aid in g.actions
        task=g.actions[aid]["task_id"] if base else "severe:"+op["cid"]
        mode=("visual" if task.startswith("severe:") else "nonsevere") if base else op["mode"]
        fixed=g.actions[aid]["phase_costs"] if base else (
            dict(request_checks=self.conf["us_request_s"],preparation=self.conf["us_prep_s"],acquisition=self.conf["us_scan_s"],processing=self.conf["us_processing_s"])
            if mode=="us" else dict(request_checks=.5,preparation=.3,acquisition=2.,processing=.4))
        self.attempts[aid]+=1;occ=self.attempts[aid]
        self.pose_counts[task,op["pose"]]+=1
        sense_key=(mode,op["pose"]);self.pose_reads[sense_key]+=1;pose_occ=self.pose_reads[sense_key]
        dist=g.distance(src,node);move=dist*g.goal_cost_rate;seq=len(self.events)+1;root=f"capture-{seq}"
        started=self.now;frame_rows=[]
        if self.frames:
            for j,(distance,pose,entries) in enumerate(g.frames(src,node),1):
                fr=root+f"-frame-{j}";self.pose_reads["passive",pose]+=1
                index=self.pose_reads["passive",pose]
                ok=self.sensor.capture(fr,index,"passive",pose)
                when=started+fixed["request_checks"]+distance*g.goal_cost_rate+j*self.conf["passive_processing_s"]
                readings=self._read(fr,"passive:"+pose,index,entries,when) if ok else []
                frame_rows.append([fr,distance,pose,ok,when,readings])
                self.frames_paid+=1;self.qual_frames+=bool(readings)
        ok=self.sensor.capture(aid,occ,mode,op["pose"])
        processing=fixed["processing"] if ok else 0.
        fees=dict(request=fixed["request_checks"],movement=move,preparation=fixed["preparation"],acquisition=fixed["acquisition"],
                  processing=processing,passive_processing=len(frame_rows)*self.conf["passive_processing_s"])
        self.now+=sum(fees.values());self.paid.update(fees);self.node=node
        if self.now>self.budget+1e-6:raise ArithmeticError("over budget")
        self.touched.add(task)
        records=[];origin=None;n_observed=0;typed_observation=None;compact=None
        if mode=="nonsevere":
            body,typed_observation,origin=self.sensor.mixed_readout(aid,occ,root,ok)
            if ok:
                compact = dict(coverage=list(body["coverage"]), measures=dict(body["measures"]),
                               detections=[dict(deepcopy(d), id=f"{root}:d{i:03d}")
                                           for i,d in enumerate(body["detections"])])
                if task.startswith("inventory:"):
                    self.inv_seen[task] = self.inv_seen.get(task, set()).union(body["coverage"]);n_observed=len(body["coverage"])
                else:
                    self.measured.update((task,prop) for prop in body["measures"]);n_observed=len(body["measures"])
                if self.typed is not None:
                    if typed_observation is None:
                        raise ValueError("full observation required for work-order evidence")
                    self.typed = deepcopy(self.typed)
                    self.typed.apply(typed_observation)
        elif ok:
            entries=g.base_recipes(aid) if base else [(op["pid"],as_recipe(op["recipe"]))]
            records=self._read(root,op["pose"],pose_occ,entries,self.now,aid)
        if base:
            self.primary_requested.add(aid)
            for key,witness in self.anchor_map.get(aid,()):
                witnessed = witness is not None and witness in self.geom_seen
                if witness is not None and witness in getattr(self.g,"surface_ids",()):
                    witnessed = any(pid == witness and payload["surface_mask"] & (1 << 4)
                                    for pid,_,payload,_,_ in records)
                if ok and (witnessed or (witness is None and n_observed)):
                    self.mandatory_hits.add(key)
        event = dict(i=seq,action=aid,task=task,mode=mode,reason=why,src=src,dst=node,root=root,occ=occ,
            pose=op["pose"],pose_occ=pose_occ,success=ok,start=started,time=self.now,fees=fees,old_observation=origin,
            observed_items=n_observed,readings=records,frames=frame_rows)
        if compact is not None:
            event["task_observation"] = typed_observation if typed_observation is not None else compact
        return ok, event

    def _discretionary(self,cid,next_id):
        def available(aid):
            if not self.admissible(aid):return False
            if next_id is None:return True
            return self.now+self.bound(aid)+self.bound(next_id,self.g.details(aid)["node"])<=self.budget+1e-8
        def incremental(aid):
            now_cost=self.bound(aid)
            if next_id is None:return now_cost
            return max(self.fixed(aid),now_cost+self.bound(next_id,self.g.details(aid)["node"])-self.bound(next_id))
        choice=self.rule.choose(cid,self.evidence,available,incremental,self.cue_actions)
        if choice:
            aid=choice["action"];out=self.execute(aid,choice)
            if out is not None:self.rule.accept(choice)

    def run(self):
        for i,aid in enumerate(self.base_order):
            if self.now+.5>self.budget or len(self.events)>=self.conf["slot_limit"]:break
            a=self.g.actions[aid];is_anchor=aid in self.anchors
            ok=self.execute(aid,"fixed_route" if self.arm=="B" else ("protected_survey" if is_anchor else "route_scan"))
            if ok is False:
                if self.arm=="retry":
                    self.execute(aid,"failed_base_retry")
                elif self.arm!="B" and is_anchor:
                    self.failed_anchors.append(aid)
            if self.arm!="B" and i+1==self.anchor_end:
                for failed in self.failed_anchors:self.execute(failed,"protected_survey_failed_retry")
            if ok is not None and a["task_kind"]=="severe" and i>=self.anchor_end and self.arm not in ("B","survey","retry"):
                cid=a["component_id"];self.severe_windows[cid]+=1
                if self.severe_windows[cid]%self.conf["checkpoint_severe_actions"]==0:
                    other=self.base_order[i+1] if i+1<len(self.base_order) else None
                    self._discretionary(cid,other)
        return self.summary()

    def summary(self):
        state=self.evidence
        columns={c:dict(geometric=sum(p.startswith(c+":") for p in self.geom_seen),
                        readable=sum(p.startswith(c+":") for p in state.qualified)) for c in self.g.catalog["column_component_ids"]}
        summary = dict(time_s=self.now,costs=dict(self.paid),end_node=self.node,actions=len(self.events),
            severe_columns=columns,geometric=sorted(self.geom_seen),readable=sorted(state.qualified),indeterminate=sorted(state.unknown),
            surface_points={t:len(x) for t,x in self.inv_seen.items()},bearing_attributes=len(self.measured),
            touched_tasks=len(self.touched),missing_tasks=sorted(set(self.g.tasks)-self.touched),
            primary_actions=len(self.primary_requested),mandatory_met=len(self.mandatory_hits),mandatory_total=len(self.obligations),
            missing_mandatory=sorted(set(self.obligations)-self.mandatory_hits),
            extra=self.rule.extra,ultrasounds=self.rule.us,frames_paid=self.frames_paid,frames_with_readings=self.qual_frames,
            public_internal_referrals=sorted(state.internal_flags),
            prompts=[[p,level,t,root,support] for (p,level),(t,root,support) in sorted(self.prompts.items())],
            terminal={k:[state.probability(k),state.independent.get(k,state.prior[k])] for k in self.g.ids},
            full_task_complete=False,engineering_confirmation=False,reasons=dict(self.reasons))
        if isinstance(state, SurfaceEvidence):
            summary["surface_observation"] = state.surface_summary()
        if self.work_order is not None:
            if self.typed is not None:
                summary["mixed_evidence"] = self.typed.snapshot()
            summary["missing_tasks"] = sorted(set(self.conf["work_order"]) - self.touched)
            selected = {self.g.tasks[tid]["component_id"] for tid in self.conf["work_order"]
                        if self.g.tasks[tid]["task_kind"] == "severe"}
            summary["severe_columns"] = {c: v for c, v in columns.items() if c in selected}
            summary["terminal"] = {p: v for p, v in summary["terminal"].items() if p.split(":",1)[0] in selected}
        else:
            summary["mixed_observations"] = [[e["task"], e["root"], e["task_observation"]]
                                             for e in self.events if "task_observation" in e]
        return summary
