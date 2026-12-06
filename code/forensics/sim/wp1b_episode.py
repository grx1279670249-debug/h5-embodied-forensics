"""Common sequential P2_C1 episode for learning and frozen WP1b evaluation."""
import gzip
import json
import math
from pathlib import Path

import numpy as np

from forensics.inference.h5_hypothesis_set import HypothesisSetBelief, make_hypotheses
from forensics.inference.h5_progression_physics import load_config, p2_geometry
from forensics.inference.h5_progression_prior import ProgressionPriorTrust, create_progression_belief
from forensics.policies.h5_column_stop import ColumnStopper
from forensics.policies.h5_view_allocation import as_recipe
from forensics.scripts.run_progression_study import PANEL, channel
from forensics.sim.h5_wp1b_survey import ImageSurvey

BRANCHES = ("h00","h01","h10","h11","F")
SETTINGS = ("W1","W2","W3","W4","W5","W6")
ARMS = ("R0","R0-img","R1","R1-fixed","R1-nofar","R1+B","R1+B+K","G-pb","RL","RL-gen","R2","L")
LIMIT = 12


class EpisodeFactory:
    """Initialized with agent inputs only. Formal world configurations are opened on demand."""
    def __init__(self, source="evaluation"):
        if source not in ("evaluation","agent","generator"):
            raise ValueError("unknown sampling source")
        self.source = source
        self.zones = p2_geometry()
        self.cfg = load_config("agent")
        self.channel = channel()
        self.hypotheses = make_hypotheses(self.zones,self.cfg)
        self.tables = {"set":self.hypotheses}
        self.survey = ImageSurvey(self.zones,self.cfg)
        self.sensors = {}
        self.prior_sampler = None
        with gzip.open(PANEL,"rt") as fin:
            panel = json.load(fin)["actions"]
        best = {}
        for aid,row in panel.items():
            if row["column"] == "P2_C1":
                best.setdefault(row["patch"],[]).append(dict(row,id=aid,recipe=as_recipe(row["recipe"])))
        self.ids = tuple(sorted(best))
        self.actions = tuple(min(best[p],key=lambda a:(-a["recipe"][1],a["id"])) for p in self.ids)
        zone_by_id = {z.patch_id:z for z in self.zones}
        self.geometry = np.array([((z.v0+z.v1)/2,math.sin((z.angle0+z.angle1)/2),
                                   math.cos((z.angle0+z.angle1)/2)) for z in (zone_by_id[p] for p in self.ids)])
        self.areas = {z.patch_id:z.area for z in self.zones}
        rings = {}
        for z in self.zones:
            rings.setdefault(round(z.v0,9),[]).append(z)
        self.legacy_far = [min(ring,key=lambda z:(round(abs(math.remainder(
            (z.angle0+z.angle1)/2-axis,2*math.pi)),12),z.patch_id)).patch_id
                           for _,ring in sorted(rings.items()) for axis in (0,math.pi/2,math.pi,3*math.pi/2)]
        if len(self.ids)!=120 or len(set(self.legacy_far))!=48:
            raise ValueError("WP1 public action catalog changed")

    def world(self, setting, seed):
        if self.source == "agent":
            if setting != "agent":
                raise ValueError("main training may draw only the agent prior")
            from forensics.sim.h5_agent_prior_world import AgentPriorSampler
            from forensics.sim.h5_wp1b_world import WP1bWorld
            if self.prior_sampler is None:
                self.prior_sampler = AgentPriorSampler(self.hypotheses,.2,self.channel)
            return WP1bWorld.from_agent(self.prior_sampler.draw(seed),self.zones,self.cfg)
        if setting not in SETTINGS:
            raise ValueError("unknown scientific setting")
        from forensics.sim.h5_wp1b_world import WP1bWorldFactory
        if setting not in self.sensors:
            self.sensors[setting] = WP1bWorldFactory(self.zones,setting,self.channel)
        return self.sensors[setting].draw(seed)

    def training_episode(self, seed):
        if self.source not in ("agent","generator"):
            raise ValueError("only training factories may filter reachable-positive worlds")
        setting = "agent" if self.source=="agent" else SETTINGS[seed%len(SETTINGS)]
        world = self.world(setting,seed)
        if not any(world._cells[p]["b"] for p in self.ids):
            return None
        return Episode(self,world,"R1+B+K",training=True)

    def belief(self, arm, fallback):
        if arm == "L":
            return create_progression_belief(self.zones,dict(self.cfg,propagation=False),self.channel)
        model = "single" if arm in ("R0","R0-img") else "conservative" if arm=="R2" else "set"
        if model not in self.tables:
            self.tables[model] = make_hypotheses(self.zones,self.cfg,mode=model)
        if arm == "R0":
            return ProgressionPriorTrust(self.tables[model][0][1],self.channel)
        return HypothesisSetBelief(self.tables[model],.5 if model!="set" else fallback,self.channel,
                                   mode="fixed" if arm=="R1-fixed" else "adaptive")


class Episode:
    def __init__(self, factory, world, arm, *, fallback=.2, training=False):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.factory,self.world,self.arm,self.training = factory,world,arm,training
        self.ids = factory.ids
        self.belief = factory.belief(arm,fallback)
        self.mode = "fixed" if arm=="R1-fixed" else "adaptive"
        self.stop = ColumnStopper("fixed" if self.mode=="fixed" else "h5",None,
                                  factory.areas,factory.channel,belief=self.belief)
        self.index = np.array([self.belief.positions[p] for p in self.ids])
        self.valid = np.ones(len(self.ids),dtype=bool)
        self.claim = None
        self.events = []
        self.first_hit = self.first_hit_seconds = None
        self.finished = False
        if arm=="R0":
            reports = [world.observe_far(f"far-{i}",p,.75) for i,p in enumerate(factory.legacy_far)]
            for record in reports:
                self.belief.apply_far_record(record)
            self.far = dict(records=reports,seconds=48.,bearing_records=[],image_ids=[],relooks=[])
        elif arm=="R1-nofar":
            self.far = dict(records=[],seconds=0.,bearing_records=[],image_ids=[],relooks=[])
        else:
            relook = arm in ("R1+B+K","G-pb","RL","RL-gen")
            self.far = factory.survey.execute(world,None if arm=="L" else self.belief,relook=relook,
                            bearing=relook or arm=="R1+B",mode=self.mode)
        self.elapsed = float(self.far["seconds"])
        self._cached = None
        self.far_weights = dict(self._summary()["hypothesis_weights"])
        scores = self._summary()["patch" if arm=="G-pb" else "joint_exposed"][self.index]
        self.frozen_order = None if training else np.argsort(-scores,kind="stable").tolist()

    def _summary(self):
        if self._cached is None:
            if hasattr(self.belief,"features"):
                self._cached = self.belief.features(self.mode)
            else:
                complete = self.belief.snapshot()
                snap = complete[self.mode]
                self._cached = dict(snap,
                    joint_exposed=snap.get("joint_exposed",.55*snap["patch"]),
                    spall=snap.get("spall",np.zeros(len(self.belief.ids))),
                    hypothesis_weights=({"legacy":1.} if self.arm=="L" else {"h00":snap["trust"],"F":1.-snap["trust"]}),
                    direction=complete.get("direction",{}))
        return self._cached

    def features(self):
        s = self._summary()
        local = np.column_stack((s["joint_exposed"][self.index],s["patch"][self.index],s["spall"][self.index],
                                 ~self.valid,self.factory.geometry))
        weights,direction = s["hypothesis_weights"],s["direction"] or {}
        glob = [weights.get(k,0.) for k in BRANCHES]+[direction.get(k,0.) for k in ("T","B","L")]
        glob.extend((LIMIT-len(self.events),self.elapsed))
        return local,np.asarray(glob),self.valid.copy()

    def greedy(self, field="joint_exposed"):
        scores = self._summary()[field][self.index]
        return int(np.argmax(np.where(self.valid,scores,-np.inf)))

    def step(self, index):
        if self.finished or not 0 <= index < len(self.ids) or not self.valid[index]:
            raise ValueError("action is masked or episode ended")
        row = self.factory.actions[index]
        p = self.ids[index]
        near = self.world.observe_near(row["id"],p,row["recipe"])
        proposal = self.stop.observe(row["id"],p,row["pose"],row["recipe"],near.to_wire())
        self._cached = None
        if proposal and "transfer" in proposal:
            raise ArithmeticError(proposal)
        self.elapsed += row["fixed_s"]
        self.valid[index] = False
        self.events.append((index,near.to_wire()))
        if self.claim is None and proposal and proposal["score"] >= .40:
            self.claim=proposal["patch"]
        # Only the training termination/reward and the independent evaluator use this bit.
        hit = self.world._cells[p]["b"]
        if self.first_hit is None and hit:
            self.first_hit,self.first_hit_seconds=len(self.events),self.elapsed
        self.finished = len(self.events)==LIMIT or (self.training and hit)
        return hit

    def step_train(self,index):
        if not self.training:
            raise ValueError("reward is available only in training mode")
        hit = self.step(index)
        return (-2. if self.finished and not hit else -1.),self.finished

    def evaluate(self,policy=None):
        if self.training:
            raise ValueError("evaluation always runs the full near budget")
        if policy is not None and hasattr(policy,"scores"):
            self.frozen_order=np.argsort(-policy.scores(*self.features()),kind="stable").tolist()
        agreement=0
        while not self.finished:
            greedy = self.greedy()
            action = (self.greedy("patch") if self.arm=="G-pb" else greedy) if policy is None else int(policy(*self.features()))
            agreement += int(action == greedy)
            self.step(action)
        cells=self.world._cells
        positive={p for p,c in cells.items() if c["b"]}
        first=next((i for i,j in enumerate(self.frozen_order,1) if self.ids[j] in positive),None)
        c=cells.get(self.claim)
        correct=bool(c and c["b"] and c["e"] and c["m"]!=2)
        return dict(S1=self.first_hit or LIMIT+1,S2=int(self.first_hit==1),
                    S3=self.first_hit_seconds if self.first_hit is not None else self.elapsed,
                    correct=int(correct),wrong=int(c is not None and not correct),
                    wrong_location=int(c is not None and not c["b"]),claim=self.claim,
                    frozen_first=first,frozen_hit1=int(first==1),greedy_agreement=agreement/LIMIT,
                    survey_seconds=self.far["seconds"],total_seconds=self.elapsed,
                    far_weights=self.far_weights,end_weights=self._summary()["hypothesis_weights"],
                    near=self.events,far=self.far)
