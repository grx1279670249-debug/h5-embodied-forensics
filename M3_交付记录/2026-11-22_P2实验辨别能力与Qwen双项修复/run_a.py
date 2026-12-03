"""Execute a pre-registered discriminator repair; only the separate evaluation functions see labels."""
import argparse
from collections import defaultdict
import hashlib
from time import perf_counter, process_time

import numpy as np

from context import (COLS, PACKAGE, RESULT, Episode, Experiment, PairedSensor, check, digest,
                     load, make_experiment, new_world, sha, write)
from score import measures, paired, summarize

SPEC = load(PACKAGE / "protocol.json")


def optical_opportunities(exp, cells):
    positives = {p for p, cell in cells.items() if cell[0]}
    costs = {}
    exposed_choices = []
    for aid, row in exp.panel.items():
        pid = row["patch"]
        if pid not in positives:
            continue
        b, exposed, lip, *_ = cells[pid]
        cost = exp.distance[exp.g.start, row["node"]] + row["fixed_s"]
        if row["recipe"][2][lip] != 7 or cost > 240:
            continue
        costs[pid] = min(cost, costs.get(pid, float("inf")))
        if exposed:
            exposed_choices.append((cost, -row["recipe"][1], aid))
    eligible_exposed = {p for p in costs if cells[p][1]}
    return dict(pos=len(positives), targetable=len(positives & set.union(*exp.targets.values())),
                geometric=len(costs), exposed_geometric=len(eligible_exposed),
                ideal_first=min(costs.values(), default=240.) if positives else None,
                diagnostic_action=min(exposed_choices)[2] if exposed_choices else None)


def execute(exp, world, variant, arm, only=None):
    start = perf_counter()
    ep = Episode(exp, PairedSensor(world, {}, exp.conf), variant, arm)
    ep.timing["prepare_s"] += perf_counter() - start
    if only is None:
        result = ep.finish()
    else:
        if only:
            check(ep.step(restrict=only), "diagnostic action could not execute")
        result = dict(events=ep.events, checkpoints=ep.limit_steps, timing=dict(ep.timing),
                      sim_s=ep.run.now, effective_s=ep.elapsed(), stop="single_evaluation_capture")
    for event in result["events"]:
        offers = event.pop("offered_ids")
        event["offered_ids_sha256"] = hashlib.sha256("\n".join(offers).encode()).hexdigest()
    return dict(result, host_episode_wall_s=perf_counter() - start)


def summarise_rows(rows, opportunities):
    n = len(opportunities)
    draws = np.random.default_rng(SPEC["bootstrap_seed"]).integers(n, size=(SPEC["bootstrap_draws"], n))
    out = {"opportunities": {}, "groups": {}, "contrasts": {}}
    for design in ("original", "expanded"):
        op = [r[design] for r in opportunities]
        pos = sum(r["pos"] for r in op)
        ideal_times = [r["ideal_first"] for r in op if r["pos"]]
        out["opportunities"][design] = dict(worlds=n, positive_worlds=len(ideal_times), true_sites=pos,
            targetable=sum(r["targetable"] for r in op), geometric=sum(r["geometric"] for r in op),
            exposed_geometric=sum(r["exposed_geometric"] for r in op),
            worlds_with_geometry=sum(r["geometric"] > 0 for r in op),
            ideal_first=float(np.mean(ideal_times)) if ideal_times else None)
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"], r["time"]].append(r)
    for (g, t), group in groups.items():
        check(len(group) == n, "incomplete group")
        out["groups"][f"{g}/{t}"] = summarize(group)
    pairs = [("diagnostic", "declared/coverage"), ("declared/coverage", "original_coverage")]
    for variant in SPEC["maps"]:
        pairs.extend((variant + "/" + a, variant + "/" + b) for a, b in
                     (("active_adaptive", "coverage"), ("active_fixed", "coverage"), ("active_adaptive", "active_fixed")))
    for a, b in pairs:
        for t in SPEC["budgets_s"]:
            if (a,t) not in groups or (b,t) not in groups:
                continue
            ga, gb = groups[a,t], groups[b,t]
            check([r["world"] for r in ga] == [r["world"] for r in gb], "wrong world pairing")
            v = paired(ga, gb, draws)
            v["changed_routes"] = sum(x["route_digest"] != y["route_digest"] for x,y in zip(ga,gb))
            v["discordant_site_counts_worlds"] = sum(x["hit"] != y["hit"] for x,y in zip(ga,gb))
            v["discordant_hit_sets_worlds"] = sum(x["true_cue_sites"] != y["true_cue_sites"] for x,y in zip(ga,gb))
            delta = v["recall_gain"]["ci95"]
            v["recall_ci_half_width"] = (delta[1] - delta[0]) / 2 if delta else None
            out["contrasts"][f"{a}--{b}/{t}"] = v
    for key in ("original", "expanded"):
        baseline = "original_coverage" if key == "original" else "declared/coverage"
        group = out["groups"][baseline + "/240"]
        op = out["opportunities"][key]
        op["recall_headroom"] = (op["geometric"] - group["hit"]) / op["true_sites"] if op["true_sites"] else None
        op["time_headroom"] = 1 - op["ideal_first"] / group["restricted_first_true_s"] if op["positive_worlds"] else None
    return out


def run(split, lane=0, lanes=1):
    cpu = process_time()
    exp, counts, original = make_experiment()
    original_conf = dict(exp.conf, work_order={"severe:" + c: sorted(a for a,r in original.items() if r["column"]==c) for c in COLS})
    narrow = Experiment((exp.g, original_conf, exp.priors, original, exp.distance))
    spec = SPEC[split]
    registration = digest(dict(spec=SPEC, panel=exp.panel, original=original, source=load(PACKAGE / "A_freeze.json")))
    if split == "holdout":
        gate = load(RESULT / "development/summary.json")
        check(gate["registration"] == registration and gate["allow_holdout"], "development gate closed")
    else:
        write(RESULT / "public/panel.json.gz", dict(counts=counts, actions=exp.panel, registration=registration))
    for idx in range(lane, spec["count"], lanes):
        wd = RESULT / split / f"world_{idx+1:03}"
        if (wd / "record.json.gz").exists():
            check(load(wd / "record.json.gz")["registration"] == registration, "world registration changed")
            continue
        world, truth = new_world(exp, spec["start"] + idx)
        op = {key: optical_opportunities(e, truth["cells"]) for key,e in (("expanded", exp), ("original", narrow))}
        write(wd / "private.json.gz", truth)
        jobs = [("original_coverage", narrow, "declared", "coverage", None),
                ("diagnostic", exp, "declared", "coverage", [op["expanded"]["diagnostic_action"]] if op["expanded"]["diagnostic_action"] else [])]
        arms = SPEC["arms"] if split == "holdout" else ["coverage"]
        maps = SPEC["maps"] if split == "holdout" else ["declared"]
        jobs.extend((variant+"/"+arm,exp,variant,arm,None) for variant in maps for arm in arms)
        rows = []
        for group, ex, variant, arm, forced in jobs:
            run = execute(ex, world, variant, arm, forced)
            write(wd / (group.replace("/", "_") + ".json.gz"), run)
            for t in SPEC["budgets_s"]:
                row = measures(run, truth, ex.panel, ex.priors, t)
                events = run["events"][:run["checkpoints"][str(t)]["steps"]]
                true_cues = sorted({e["patch"] for e in events if truth["cells"][e["patch"]][0] and e["report"] and e["report"]["shape"] == "cue"})
                rows.append(dict(row, time=t, group=group, world=idx+1, true_cue_sites=true_cues,
                                 route_digest=digest([e["action"] for e in events])))
        write(wd / "record.json.gz", dict(registration=registration, world=idx+1, seed=truth["seed"], identity=truth["identity"],
                                           opportunity=op, rows=rows))
    write(RESULT / split / f"lane_{lane}.json", dict(cpu_s=process_time()-cpu, lane=lane, registration=registration))


def aggregate(split):
    paths = sorted((RESULT / split).glob("world_*/record.json.gz"))
    records = [load(p) for p in paths]
    check(len(records) == SPEC[split]["count"] and len({r["identity"] for r in records}) == len(records), "incomplete worlds")
    check(len({r["registration"] for r in records}) == 1, "mismatched registration")
    summary = summarise_rows([row for r in records for row in r["rows"]], [r["opportunity"] for r in records])
    head = summary["opportunities"]["expanded"]
    summary.update(registration=records[0]["registration"],
                   allow_holdout=head["recall_headroom"] >= .05 or head["time_headroom"] >= .10)
    write(RESULT / split / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=tuple(("development","holdout")))
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    for p, h in load(PACKAGE / "A_freeze.json").items():
        check(sha(PACKAGE / p) == h, "changed frozen input: " + p)
    if args.aggregate:
        aggregate(args.split)
    else:
        run(args.split, args.lane, args.lanes)
