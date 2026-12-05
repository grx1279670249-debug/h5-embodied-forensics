"""Execute the preregistered WP1 rerun using the frozen development world and camera laws.

Each arm supplies its own ranking before near data. The actual near observations
are paired: on the ranked replay both sides of each far/no-far pair receive the
far arm's selected route. Decision times on that replay are conditional on the
registered route. Numeric endpoints are produced separately from private traces.
"""
import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

from forensics.scripts.run_progression_study import PANEL, Study


CONTEXT = None
BASELINE_SEEDS = (202612050100, 202612060100, 202612070100)
SETTINGS = ("capped", "junction", "uncapped")


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_seed_ranges(protocol):
    """Check every interval across development, dry run and preregistered sets."""
    if (tuple(protocol["world_settings"]) != SETTINGS
            or tuple(protocol["development_first_seeds"]) != BASELINE_SEEDS
            or protocol["development_worlds_per_setting"] != 192
            or protocol["first_seed"] != 202612100000 or protocol["worlds_per_setting"] != 1000
            or protocol["setting_seed_stride"] != 10000 or protocol["smoke_worlds_per_setting"] != 2):
        raise ValueError("seed registration differs from the WP1 rerun requirements")
    intervals = []
    for i, setting in enumerate(SETTINGS):
        offset = i * protocol["setting_seed_stride"]
        for label, start, count in (
                ("development", BASELINE_SEEDS[i], 192),
                ("formal", protocol["first_seed"] + offset, protocol["worlds_per_setting"]),
                ("smoke", protocol["smoke_first_seed"] + offset, protocol["smoke_worlds_per_setting"])):
            if type(start) is not int or start < 0:
                raise ValueError("invalid first seed")
            intervals.append((start, start + count, label, setting))
    ordered = sorted(intervals)
    for left, right in zip(ordered, ordered[1:]):
        if left[1] > right[0]:
            raise ValueError(f"overlapping seed intervals: {left} and {right}")
    return [dict(start=a, stop_exclusive=b, purpose=k, setting=s) for a,b,k,s in ordered]


def ranked_route_owner(arm):
    if arm == "mechanics_only":
        return "matched"
    return arm.removesuffix("_nofar")


class RerunStudy:
    def __init__(self, setting, protocol, protocol_hash, out):
        self.study = Study(setting, protocol, out)
        self.protocol = protocol
        self.protocol_hash = protocol_hash
        self.directory = out / "private" / setting
        self.directory.mkdir()
        self.arms = tuple(protocol["arms"][setting])
        expected = set(self.study.arms)
        if setting == "uncapped":
            expected.remove("ordinary")
            expected.remove("M6_0.2")
            expected.update(("M6_0.20", "M6_0.20_nofar"))
        elif setting == "junction":
            expected.add("M5_0.0_nofar")
        else:
            expected.update(("M1_0.7_nofar", "M1_1.3_nofar", "M7_transverse_nofar"))
        expected.add("fixed_nofar")
        if len(self.arms) != len(set(self.arms)) or set(self.arms) != expected:
            raise ValueError(f"{setting}: registered arms differ from the required matrix")

        self.manifest = self.study.manifest()
        historical = self.manifest["arms"]
        models, self.source_arms = {}, {}
        for arm in self.arms:
            owner = ranked_route_owner(arm)
            source = "M6_0.2" if owner == "M6_0.20" else owner
            self.source_arms[arm] = source
            models[arm] = dict(historical[source], reads_far=owner == arm, ranked_route_owner=owner,
                               method=self.study.arms[source][0])
        self.manifest["arms"] = models
        if (len(self.study.survey) != 48 or len(self.study.fixed_route) != 12
                or protocol["near_budget_sites"] != 12):
            raise ValueError("survey or common near tape differs from the frozen geometry")

    def replay(self, arm, survey, tape):
        source = self.source_arms[arm]
        records = survey if self.manifest["arms"][arm]["reads_far"] else []
        # The historical API charges exactly the far records supplied to it.
        # In particular the frozen legacy branch receives them and ignores their likelihood.
        ranking, outcome = self.study.replay(source, records, tape)
        survey_seconds = len(records) * self.protocol["far_seconds_per_zone"]
        outcome.update(survey_seconds=survey_seconds, near_seconds=outcome["seconds"] - survey_seconds)
        return ranking, outcome


def wire_tape(tape):
    return [dict(action=row["id"], report=obs.to_wire()) for row, obs in tape]


def classification(prediction, positive, cells):
    claim = prediction["claim"]
    called = claim is not None
    supported = bool(called and claim in positive and cells[claim]["e"] and cells[claim]["m"] != 2)
    return dict(prediction, correct=int(supported), wrong=int(called and not supported),
                wrong_location=int(called and claim not in positive),
                unsupported_true_location=int(claim in positive and not supported), claims=int(called))


def write_episode(path, record):
    temporary = path.with_suffix(".partial")
    with temporary.open("xb") as stream:
        # Exclude the wall clock, path and process order from the recorded bytes.
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=3) as compressed:
            compressed.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"),
                                        allow_nan=False).encode("utf-8"))
    os.replace(temporary, path)


def run_world(seed):
    run = CONTEXT
    study = run.study
    world = study.sampler.draw(seed, study.channel)
    survey = [world.observe_far(f"far-{i}", pid, run.protocol["far_quality"])
              for i,pid in enumerate(study.survey)]
    far_ids = [row["capture_id"] for row in survey]

    def execute(route):
        return [(r, world.observe_near(r["id"], r["patch"], r["recipe"])) for r in route]

    common = execute(study.fixed_route)
    common_ids = [row["id"] for row, _ in common]
    rankings, common_predictions = {}, {}
    for arm in run.arms:
        rankings[arm], common_predictions[arm] = run.replay(arm, survey, common)
    ranked_tapes = {}
    for owner in dict.fromkeys(ranked_route_owner(k) for k in run.arms):
        route = [study.by_patch[p][0] for p in rankings[owner][:run.protocol["near_budget_sites"]]]
        ranked_tapes[owner] = execute(route)
    traces, ranked_predictions = {}, {}
    for arm in run.arms:
        spec = run.manifest["arms"][arm]
        owner = spec["ranked_route_owner"]
        tape = ranked_tapes[owner]
        order, ranked_predictions[arm] = run.replay(arm, survey, tape)
        if order != rankings[arm]:
            raise AssertionError("pre-near ranking depends on subsequently acquired near reports")
        traces[arm] = dict(order=order, active=wire_tape(tape), ranked_route_owner=owner,
                           reads_far=spec["reads_far"], far_capture_ids=far_ids if spec["reads_far"] else [],
                           common_action_ids=common_ids)

    # The evaluator may open the world only after every public policy path has finished.
    truth = world.private_snapshot()
    cells = truth["columns"][0]["cells"]
    positive = {pid for pid, cell in cells.items() if cell["b"]}
    rows = {}
    for arm, order in rankings.items():
        first = next((i for i,pid in enumerate(order, 1) if pid in positive), None)
        rows[arm] = dict(first=first, hit1=int(first == 1), hit2=int(first in (1,2)),
                         hit_budget=int(first is not None and first <= run.protocol["near_budget_sites"]),
                         common=classification(common_predictions[arm], positive, cells),
                         ranked=classification(ranked_predictions[arm], positive, cells))
    specs = run.manifest["arms"]
    truth.update(protocol_sha256=run.protocol_hash, public_survey=survey, public_common=wire_tape(common),
                 node_hashes={k:v["nodes"] for k,v in specs.items()},
                 agent_configs_sha256={k:v["config_sha256"] for k,v in specs.items()},
                 witnesses=rows, traces=traces)
    write_episode(run.directory / f"{seed}.json.gz", truth)
    return seed


def main():
    global CONTEXT
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    purpose = cli.add_mutually_exclusive_group(required=True)
    purpose.add_argument("--smoke", action="store_true", help="two distinct dry-run seeds per setting")
    purpose.add_argument("--formal", action="store_true", help="use the committed protocol and fresh seeds")
    cli.add_argument("--protocol-sha256", help="raw SHA-256 from the preregistration commit; required in formal mode")
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("choose at least one worker")
    proto_bytes = args.protocol.read_bytes()
    protocol = json.loads(proto_bytes)
    raw_hash = hashlib.sha256(proto_bytes).hexdigest()
    if ((args.formal and not args.protocol_sha256)
            or (args.protocol_sha256 is not None and args.protocol_sha256 != raw_hash)):
        cli.error("protocol does not match the supplied preregistration digest")
    intervals = check_seed_ranges(protocol)
    n = protocol["smoke_worlds_per_setting"] if args.smoke else protocol["worlds_per_setting"]
    origin = protocol["smoke_first_seed"] if args.smoke else protocol["first_seed"]
    args.output.mkdir(exist_ok=True, parents=True)
    if (args.output / "execution.json").exists() or (args.output / "study.json").exists():
        cli.error("select a fresh output directory for each repetition")
    # Atomically claim a fresh output; partial or concurrent runs keep their evidence.
    (args.output / "private").mkdir()
    receipt = dict(schema=protocol["schema"], smoke=args.smoke, protocol_sha256=raw_hash,
                   panel_sha256=file_sha(PANEL), seed_ranges=intervals, settings={})
    for i, setting in enumerate(protocol["world_settings"]):
        CONTEXT = RerunStudy(setting, protocol, raw_hash, args.output)
        first = origin + i * protocol["setting_seed_stride"]
        seeds = range(first, first + n)
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            complete = pool.map(run_world, seeds)
        if complete != list(seeds):
            raise AssertionError(f"{setting}: incomplete seed range")
        receipt["settings"][setting] = dict(first_seed=first, count=n, manifest=CONTEXT.manifest)
        print(f"{setting}: {n} paired world records completed", flush=True)
    temporary = args.output / "execution.partial"
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, args.output / "execution.json")


if __name__ == "__main__":
    main()
