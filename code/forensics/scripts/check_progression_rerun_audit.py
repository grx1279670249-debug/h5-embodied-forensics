"""Independent public-input replay of the preregistered WP1 audit sample.

The design-only smoke mode checks identities, tapes and bookkeeping without
scoring outcomes. Formal replay uses the previous low-level reference audit;
it does not import the rerun driver or its rank/stop/score implementation.
"""
import argparse
import gzip
import json
import math
import multiprocessing as mp
import random
from pathlib import Path

from forensics.inference.h5_progression_physics import load_config
from forensics.scripts import check_progression_search as reference
from forensics.scripts.check_progression_search import digest, require, same, sha


AUDIT = None


def check_models(setting, manifest, protocol):
    agent, world = load_config("agent"), load_config("world")
    if setting == "junction":
        agent["junction_hazard_share"] = world["junction_hazard_share"] = .2
    if setting == "uncapped":
        agent["bearing_mu_d"] = world["bearing_mu_d"] = .25
    specs = manifest["arms"]
    same(list(specs), protocol["arms"][setting], "registered arm order")
    require(manifest["world_config_sha256"] == digest(world), "wrong world registration")
    fields = {"M1":"capacity_median_scale", "M2":"capacity_dispersion_scale",
              "M3":"hinge_length_scale", "M4":"transverse_span_m", "M5":"junction_hazard_share",
              "M6":"bearing_mu_d"}
    for arm, spec in specs.items():
        owner = "matched" if arm == "mechanics_only" else arm.removesuffix("_nofar")
        cfg = dict(agent)
        require(spec["ranked_route_owner"] == owner and spec["reads_far"] is (owner == arm),
                "far source or paired near route registration differs")
        method = {"fixed":"fixed", "ordinary":"independent"}.get(owner, "h5")
        same(spec["method"], method, "method")
        if owner == "legacy":
            cfg["propagation"] = False
        if owner.startswith("M"):
            cfg["mu_z"] = specs["matched"]["mu"]
            group, value = owner.split("_")
            if group == "M7":
                cfg["direction_prior"] = {"T":.60, "B":.25, "L":.15}
            else:
                cfg[fields[group]] = float(value)
        same(cfg, spec["config"], "independent agent registration")
        same(spec["config_sha256"], digest(cfg), "config SHA-256")
        if owner != arm:
            same(spec["nodes"], specs[owner]["nodes"], "paired node hashes")


def pairs_for(setting, specs, protocol):
    pairs = [(left,right) for _,s,left,right,_ in protocol["primary"] if s == setting]
    pairs.extend((("fixed","matched"), ("fixed","fixed_nofar")))
    for arm, spec in specs.items():
        if arm.endswith("_nofar"):
            pairs.append((spec["ranked_route_owner"],arm))
        if arm.startswith("M"):
            pairs.append((arm,"matched"))
    return list(dict.fromkeys(pairs))


def check_tapes(w, seed):
    st, modes, prot_sha, design_only = AUDIT
    manifest, pro, actions, by_patch, _, _, _ = reference.STATE
    require(w["seed"] == seed and w["protocol_sha256"] == prot_sha, "world ID or protocol mismatch")
    require(manifest["world_config_sha256"] == w["config_sha256"], "wrong generator")
    require(w["traces"].keys() == w["witnesses"].keys() == modes.keys(), "incomplete arms")
    same({k:v["config_sha256"] for k,v in modes.items()}, w["agent_configs_sha256"], "config provenance")
    same({k:v["nodes"] for k,v in modes.items()}, w["node_hashes"], "node provenance")
    far, common = w["public_survey"], w["public_common"]
    far_ids = [r["capture_id"] for r in far]
    require(len(far_ids) == len(set(far_ids)) == 48, "invalid physical survey IDs")
    same([r["patch_id"] for r in far],manifest["far_targets"], "far target order")
    require(all(r["schema"] == "far_spall.v1" and r["quality"] == pro["far_quality"]
                and r["report"] in ("seen","not_seen") for r in far), "invalid far survey")
    ids = [r["action"] for r in common]
    same(ids,manifest["fixed_route"],"common near action sequence")
    source = {}

    def bind(tape):
        for r in tape:
            aid = r["action"]
            require(aid in actions and set(r) == {"action","report"}, "unbound near report")
            if aid in source:
                same(source[aid],r["report"],"same physical near action must share readout")
            source[aid] = r["report"]

    bind(common)
    for arm, mode in modes.items():
        trace = w["traces"][arm]
        read = mode["reads_far"]
        owner = mode["ranked_route_owner"]
        require(trace["reads_far"] is read and trace["ranked_route_owner"] == owner,
                "episode far delivery disagrees with registration")
        same(trace["far_capture_ids"],far_ids if read else [],"far records actually offered")
        same(trace["common_action_ids"],ids,"common tape delivery")
        require(len(trace["order"]) == len(by_patch) and set(trace["order"]) == set(by_patch),
                "independent pre-near ranking does not cover all accessible sites")
        tape = trace["active"]
        owner_trace = w["traces"][owner]
        same(tape, owner_trace["active"], "paired ranked near actions and readouts")
        expected = [by_patch[p][0] for p in owner_trace["order"][:pro["near_budget_sites"]]]
        same([r["action"] for r in tape],expected,"ranked route vs owner order")
        bind(tape)
        for h in ("common","ranked"):
            timing = w["witnesses"][arm][h]
            same(timing["survey_seconds"],len(trace["far_capture_ids"])*pro["far_seconds_per_zone"],
                 "48/0 survey seconds")
            same(float(timing["seconds"]),timing["survey_seconds"]+timing["near_seconds"],
                 "total acquisition clock")
    if design_only:
        return None
    cells = w["columns"][0]["cells"]
    require(w["columns"][0]["column_id"] == "P2_C1" and len(cells) == 144, "private column scope")
    true = {p for p,c in cells.items() if c["b"]}
    rebuilt = {}
    for arm, spec in modes.items():
        owner = spec["ranked_route_owner"]
        reports = far if spec["reads_far"] else []
        trace = w["traces"][arm]
        paths = {}
        for h, tape in (("common",common), ("ranked",trace["active"])):
            rank, decision = reference.replay(owner,reports,tape,cells)
            same(rank,trace["order"],"independent pre-near rank")
            charge = len(reports)*pro["far_seconds_per_zone"]
            paths[h] = dict(decision,survey_seconds=charge,near_seconds=decision["seconds"]-charge)
        first = next((i for i,p in enumerate(rank,1) if p in true),None)
        rebuilt[arm] = dict(first=first, hit1=int(first==1), hit2=int(first in (1,2)),
                            hit_budget=int(first is not None and first<=pro["near_budget_sites"]), **paths)
        same(rebuilt[arm],w["witnesses"][arm],arm+" independently scored")
    return bool(true),bool(true & by_patch.keys()),rebuilt,w["witnesses"]


def inspect(path):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        w = json.load(stream)
    return check_tapes(w,int(path.name.split(".")[0]))


def check_differences(dataset, setting, modes, protocol):
    """Calculate paired values twice, independently of stored ranks and claims on the first pass."""
    checks = 0
    for left, right in pairs_for(setting,modes,protocol):
        for metric in ("first","hit1","hit2","hit_budget","correct","wrong","seconds"):
            eligible = [r for r in dataset if
                        (r[1] if metric in ("first","hit1") else r[0] if metric in ("hit2","hit_budget") else True)]
            if not eligible:
                continue
            def differences(index):
                values = []
                for item in eligible:
                    a,b = item[index][left],item[index][right]
                    if metric in ("correct","wrong","seconds"):
                        a,b = a["common"],b["common"]
                    values.append(a[metric]-b[metric])
                return values
            independent, declared = differences(2), differences(3)
            same(independent,declared,"per-world paired contrast")
            same(math.fsum(independent)/len(eligible),math.fsum(declared)/len(eligible),
                 f"{left} minus {right}, {metric}")
            checks += 1
    return checks


def main():
    global AUDIT
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,required=True)
    cli.add_argument("--protocol",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--design-only",action="store_true")
    args = cli.parse_args()
    protocol = json.loads(args.protocol.read_text())
    proto_sha = sha(args.protocol)
    receipt = json.loads((args.results/"execution.json").read_text())
    require(receipt["smoke"] == args.design_only, "smoke permits design checks only; formal requires replay")
    require(receipt["schema"] == protocol["schema"] and receipt["protocol_sha256"] == proto_sha,
            "wrong version or protocol")
    require(receipt["panel_sha256"] == sha(reference.PANEL), "public panel SHA mismatch")
    with gzip.open(reference.PANEL,"rt") as f:
        actions = {k:v for k,v in json.load(f)["actions"].items() if v["column"] == "P2_C1"}
    results = {}
    common_designs = []
    for i,setting in enumerate(protocol["world_settings"]):
        record = receipt["settings"][setting]
        n = protocol["smoke_worlds_per_setting"] if args.design_only else protocol["worlds_per_setting"]
        origin = protocol["smoke_first_seed"] if args.design_only else protocol["first_seed"]
        first = origin + i*protocol["setting_seed_stride"]
        require(record["count"] == n and record["first_seed"] == first, "wrong seed range")
        manifest = record["manifest"]
        check_models(setting,manifest,protocol)
        common_designs.append((manifest["fixed_route"],manifest["far_targets"]))
        reference.STATE = reference.state_for(manifest,protocol,actions)
        AUDIT = setting,manifest["arms"],proto_sha,args.design_only
        directory = args.results/"private"/setting
        seeds = range(first,first+n)
        require({p.name for p in directory.glob("*.json.gz")} == {f"{s}.json.gz" for s in seeds},
                "missing, duplicate or unexpected seed file")
        if args.design_only:
            sample = list(seeds)
        else:
            sample = sorted(random.Random(protocol["audit_seed"]+i).sample(
                seeds,math.ceil(n*protocol["audit_fraction"])))
            require(len(sample) >= math.ceil(.05*n), "audit sample below five percent")
        files = [directory/f"{s}.json.gz" for s in sample]
        with mp.get_context("fork").Pool(args.workers) as pool:
            checked = pool.map(inspect,files)
        result = dict(worlds=n, checked=len(sample), arms=len(manifest["arms"]),
                      checked_seed_list_sha256=digest(sample))
        if not args.design_only:
            result["ranks_recomputed"] = len(sample)*len(manifest["arms"])
            result["paired_contrasts_recomputed"] = check_differences(checked,setting,manifest["arms"],protocol)
        results[setting] = result
        print(f"{setting}: {len(sample)} registered worlds checked",flush=True)
    require(all(v == common_designs[0] for v in common_designs), "common survey or near route differs by setting")
    output = dict(schema="h5.progression.rerun.sample-replay.v1", passed=True, design_only=args.design_only,
                  protocol_sha256=proto_sha, execution_sha256=sha(args.results/"execution.json"),
                  auditor_sha256=sha(Path(__file__)), reference_auditor_sha256=sha(Path(reference.__file__)),
                  settings=results)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
