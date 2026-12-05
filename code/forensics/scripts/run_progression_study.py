"""Run a paired WP1 development study on public P2 camera opportunities."""
import argparse
import gzip
import hashlib
import json
import math
import multiprocessing
from collections import defaultdict
from pathlib import Path

import numpy as np

from forensics.inference.h5_progression_physics import build_node_table, load_config, mismatch_config, p2_geometry
from forensics.inference.h5_surface_evidence import SurfaceChannel
from forensics.policies.h5_column_stop import ColumnStopper
from forensics.policies.h5_view_allocation import as_recipe
from forensics.sim.h5_progression_world import WorldSampler

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "M3_交付记录/2026-12-05_WP1损伤演化先验"
OLD = ROOT / "M3_交付记录/2026-11-21_H5同历史先验纠偏"
PANEL = ROOT / "M3_交付记录/2026-11-22_P2实验辨别能力与Qwen双项修复/results/public/panel.json.gz"
CONTEXT = None


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


def channel():
    values = json.loads((OLD / "inputs/public/channel.json").read_text())
    source = json.loads((OLD / "protocol.json").read_text())
    exposure = load_config("agent")["stage_a_exposure"]
    return SurfaceChannel(**values, exposure_sensitivity=source["exposure_sensitivity"],
                          exposure_specificity=source["exposure_specificity"],
                          exposure_if_buckled=exposure, exposure_if_not_buckled=exposure)


class Study:
    def __init__(self, setting, protocol, out):
        self.setting, self.protocol, self.out = setting, protocol, out
        self.zones = p2_geometry()
        world, agent = load_config("world"), load_config("agent")
        if setting == "junction":
            world["junction_hazard_share"] = agent["junction_hazard_share"] = .20
        if setting == "uncapped":
            world["bearing_mu_d"] = agent["bearing_mu_d"] = .25
        self.sampler = WorldSampler(self.zones, world)
        self.channel = channel()
        with gzip.open(PANEL, "rt") as stream:
            camera = json.load(stream)["actions"]
        self.by_patch = defaultdict(list)
        for aid, pose in camera.items():
            if pose["column"] == "P2_C1":
                self.by_patch[pose["patch"]].append(dict(pose, id=aid, recipe=as_recipe(pose["recipe"])))
        for poses in self.by_patch.values():
            poses.sort(key=lambda r:(-r["recipe"][1], r["id"]))
        rings = defaultdict(list)
        for zone in self.zones:
            rings[round(zone.v0, 9)].append(zone)
        self.survey = []
        for _, ring in sorted(rings.items()):
            for axis in (0., math.pi/2, math.pi, 3*math.pi/2):
                def distance(zone):
                    center = (zone.angle0+zone.angle1)/2
                    return round(abs(math.remainder(center-axis, 2*math.pi)), 12), zone.patch_id
                self.survey.append(min(ring, key=distance).patch_id)
        if len(self.survey) != len(set(self.survey)):
            raise ValueError("survey assigned an exposure to two physical sectors")
        self.arms = {}
        tab = build_node_table(self.zones, agent)
        def add(key, cfg, method="h5", table=None):
            if cfg["propagation"] and table is None:
                table = build_node_table(self.zones, cfg)
            self.arms[key] = (method, cfg, table)
        add("matched", agent, table=tab)
        add("mechanics_only", agent, table=tab)
        add("legacy", dict(agent, propagation=False))
        add("fixed", agent, "fixed", tab)
        add("ordinary", agent, "independent", tab)
        if setting == "capped":
            grid = {"M1":[.70,.85,1.15,1.30], "M2":[.7,1.4], "M3":[.7,1.3],
                    "M4":[2.9,4.5], "M6":[.25], "M7":["transverse"]}
        elif setting == "junction":
            grid = {"M5":[0.]}
        else:
            grid = {"M6":[.20]}
        for case, levels in grid.items():
            for value in levels:
                add(f"{case}_{value}", mismatch_config(dict(agent, mu_z=tab.mu_z),case,value))
        # Frozen diagnostic trajectory spans ends and tie interfaces regardless of agent or world.
        anchors = ((0.,0.), (0.,90.), (7.,90.), (7.,270.), (2.8,90.), (4.2,270.))
        self.fixed_route = []
        used = set()
        for height, azimuth in anchors:
            candidates = [z for z in self.zones if len(self.by_patch.get(z.patch_id, ())) >= 2
                          and z.patch_id not in used]
            def offset(z):
                dh = (z.v0+z.v1)/2-height
                da = math.remainder((z.angle0+z.angle1)/2-math.radians(azimuth),2*math.pi)
                return round(dh*dh + (.6*da)**2, 12), z.patch_id
            patch = min(candidates, key=offset).patch_id
            used.add(patch)
            self.fixed_route.extend(self.by_patch[patch][:2])

    def stopper(self, key):
        method, cfg, tab = self.arms[key]
        return ColumnStopper.from_progression(method,self.zones,cfg,self.channel,table=tab)

    def order(self, stopper, snap):
        scores = snap.get("joint_exposed", snap["patch"])
        return sorted(self.by_patch, key=lambda p:(-scores[stopper.belief.positions[p]],p))

    def manifest(self):
        return dict(world_config_sha256=self.sampler.config_hash, world_mu=self.sampler.mu,
                    world_derived=self.sampler.params, far_targets=self.survey,
                    accessible=len(self.by_patch), fixed_route=[r["id"] for r in self.fixed_route],
                    arms={k:dict(config=cfg, config_sha256=digest(cfg), nodes=t.node_hash if t else None,
                                 mu=t.mu_z if t else None)
                          for k, (_,cfg,t) in self.arms.items()})

    def replay(self, key, far, tape):
        stopper = self.stopper(key)
        if key != "mechanics_only":
            for event in far:
                stopper.observe_far(event)
        branch = "fixed" if key == "fixed" else "adaptive"
        snap = stopper.belief.snapshot()[branch]
        ranking = self.order(stopper,snap)
        elapsed = len(far)*self.protocol["far_seconds_per_zone"]
        decision = None
        for row, report in tape:
            proposal = stopper.observe(row["id"],row["patch"],row["pose"],row["recipe"],report.to_wire())
            elapsed += row["fixed_s"]
            if proposal and "transfer" in proposal:
                raise ValueError(proposal)
            if proposal and decision is None and proposal["score"] >= self.protocol["diagnostic_cutoff"]:
                decision = (proposal["patch"], elapsed)
        terminal = stopper.belief.snapshot()[branch]
        return ranking, dict(trust_far=snap["trust"], trust_end=terminal["trust"],
                             seconds=decision[1] if decision else elapsed, claim=decision[0] if decision else None)


def worker(seed):
    s = CONTEXT
    world = s.sampler.draw(seed, s.channel)
    far = [world.observe_far(f"far-{i}",p,s.protocol["far_quality"]) for i,p in enumerate(s.survey)]
    def execute(route):
        return [(r, world.observe_near(r["id"],r["patch"],r["recipe"])) for r in route]
    common = execute(s.fixed_route)
    forecasts = {}
    for name in s.arms:
        ranking, same = s.replay(name,far,common)
        active = None
        active_tape = []
        if name in ("matched","legacy","mechanics_only"):
            route = [s.by_patch[p][0] for p in ranking[:s.protocol["near_budget_sites"]]]
            active_tape = execute(route)
            _, active = s.replay(name,far,active_tape)
        forecasts[name] = (ranking,same,active,active_tape)
    # Ground truth enters only after all policy decisions and observation requests.
    truth = world.private_snapshot()
    cells = truth["columns"][0]["cells"]
    pos = {p for p,cell in cells.items() if cell["b"]}
    def score(pred):
        if pred is None:
            return None
        claim = pred["claim"]
        supported = bool(claim and claim in pos and cells[claim]["e"] and cells[claim]["m"] != 2)
        return dict(pred, correct=int(supported), wrong=int(claim is not None and not supported),
                    wrong_location=int(claim is not None and claim not in pos),
                    unsupported_true_location=int(claim in pos and not supported),
                    claims=int(claim is not None))
    rows = {}
    traces = {}
    for key,(rank,same,active,tape) in forecasts.items():
        traces[key] = dict(order=rank, active=[dict(action=r["id"], report=obs.to_wire())
                                               for r,obs in tape])
        first = next((i for i,p in enumerate(rank,1) if p in pos), None)
        rows[key] = dict(first=first, hit1=int(first==1), hit2=int(first in (1,2)),
                         hit_budget=int(first is not None and first<=s.protocol["near_budget_sites"]),
                         common=score(same), ranked=score(active))
    private = s.out / "private" / s.setting
    private.mkdir(parents=True,exist_ok=True)
    # Per-episode provenance and evaluation inputs stay with the simulator.
    truth["node_hashes"] = {k:t.node_hash if t else None for k,(_,_,t) in s.arms.items()}
    truth["agent_configs_sha256"] = {k:digest(cfg) for k,(_,cfg,_) in s.arms.items()}
    truth["public_survey"] = far
    truth["public_common"] = [dict(action=r["id"],report=obs.to_wire()) for r,obs in common]
    truth["witnesses"] = rows
    truth["traces"] = traces
    with gzip.open(private / f"{seed}.json.gz","wt",encoding="utf-8") as f:
        json.dump(truth, f, allow_nan=False)
    return dict(seed=seed, positive=bool(pos), reachable=bool(pos & s.by_patch.keys()), arms=rows)


def summarize(rows, protocol):
    arms = {}
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    positive = np.array([r["positive"] for r in rows])
    reachable = np.array([r["reachable"] for r in rows])
    for k in rows[0]["arms"]:
        a = [r["arms"][k] for r in rows]
        rank = [x["first"] for x in a if x["first"] is not None]
        result = dict(first_mean=float(np.mean(rank)) if rank else None, first_sum=sum(rank),
                      hit1=sum(x["hit1"] for x in a), hit2=sum(x["hit2"] for x in a),
                      hit_budget=sum(x["hit_budget"] for x in a))
        for history in ("common","ranked"):
            if a[0][history] is not None:
                vals=[x[history] for x in a]
                result[history] = dict(
                    **{q:sum(x[q] for x in vals) for q in ("wrong","wrong_location","unsupported_true_location","correct","claims")},
                    **{q:float(np.mean([x[q] for x in vals])) for q in ("seconds","trust_far","trust_end")})
        arms[k]=result
    pairs = {}
    for alt in arms:
        if alt == "matched":
            continue
        def paired(stat, subset):
            values=np.array([stat(r["arms"]["matched"]) - stat(r["arms"][alt])
                             for i,r in enumerate(rows) if subset[i]],float)
            if len(values)==0:
                return None
            draws=rng.integers(len(values),size=(protocol["bootstrap_draws"],len(values)))
            return dict(n=len(values), mean=float(values.mean()),
                        ci95=np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist())
        pairs[alt]=dict(
            first=paired(lambda x:x["first"],reachable), hit_budget=paired(lambda x:x["hit_budget"],positive),
            common_correct=paired(lambda x:x["common"]["correct"],np.ones(len(rows),bool)),
            common_wrong=paired(lambda x:x["common"]["wrong"],np.ones(len(rows),bool)))
        for history in ("common","ranked"):
            if rows[0]["arms"][alt][history] is None:
                continue
            for measure in ("correct","wrong_location","unsupported_true_location","seconds"):
                metric = f"{history}_{measure}"
                if metric not in pairs[alt]:
                    pairs[alt][metric] = paired(lambda x:x[history][measure],np.ones(len(rows),bool))
    return dict(worlds=len(rows),positive=int(positive.sum()),reachable_positive=int(reachable.sum()),
                arms=arms, matched_minus_comparator=pairs)


def main():
    global CONTEXT
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--smoke",action="store_true",help="two worlds per setting, for integration only")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((PACK/"protocol.json").read_text())
    n=2 if args.smoke else protocol["worlds_per_setting"]
    report=dict(schema=protocol["schema"],smoke=args.smoke,protocol_sha256=digest(protocol),
                panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),settings={})
    for index,setting in enumerate(protocol["world_settings"]):
        CONTEXT=Study(setting,protocol,args.output)
        first=protocol["first_seed"]+10000*index
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            results=pool.map(worker,range(first,first+n))
        report["settings"][setting] = dict(manifest=CONTEXT.manifest(), metrics=summarize(results, protocol))
        print(setting, len(results), flush=True)
    (args.output/"study.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
