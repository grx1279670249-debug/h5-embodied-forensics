"""Read the archived 18 November runs and print a JSON audit. No simulator is used."""
import csv
import gzip
import hashlib
import io
import json
import math
import runpy
import statistics
from collections import Counter
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1] / "2026-11-18_视角相关取证与超声分配"
COLUMN = "P2_C1"
BUDGET = 12663


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Archive:
    def __init__(self):
        manifest = (PACKAGE / "delivery_manifest.json").read_bytes()
        self.files = json.loads(manifest)["files"]
        self.manifest_sha = hashlib.sha256(manifest).hexdigest()

    def checked_bytes(self, name):
        data = (PACKAGE / name).read_bytes()
        require([len(data), hashlib.sha256(data).hexdigest()] == self.files[name], name)
        return data

    def read(self, name):
        data = self.checked_bytes(name)
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        if name.endswith(".csv"):
            return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        return json.loads(data)


def prior_maps(reference):
    # Independently reconstruct the public within-column permutation, then verify each run's digest.
    misplaced = {}
    columns = {key.split(":")[0] for key in reference}
    for column in columns:
        sites = sorted((k for k in reference if k.startswith(column + ":")), key=lambda k: (reference[k], k))
        for site, other in zip(sites, reversed(sites)):
            misplaced[site] = reference[other]
    return {"declared": reference, "misplaced": misplaced}


def raw_history(run):
    history = []
    for action in run["actions"]:
        require(not action["frames"], "unexpected along-route frames")
        # Each reading ends with the two archived posterior probabilities.
        reads = [(site, recipe, raw) for site, recipe, raw, _, _ in action["readings"]]
        history.append({**action, "readings": reads})
    return history


def visual_counts(actions, truth):
    reports, readable = Counter(), Counter()
    deliveries = set()
    attempts = failures = 0
    for action in actions:
        if action["task"] != "severe:" + COLUMN or action["mode"] != "visual":
            continue
        attempts += 1
        failures += int(not action["success"])
        for site, recipe, reading, _, _ in action["readings"]:
            delivery = (action["root"], site)
            require(site in truth and recipe[0] == "visual" and delivery not in deliveries, "unexpected reading")
            require(action["success"], "reading following failed capture")
            deliveries.add(delivery)
            reports[site] += 1
            readable[site] += int(reading != "v:0:unknown")
    return dict(sites=len(truth), true_sites=sum(truth.values()), attempts=attempts, failed=failures,
                reports=sum(reports.values()), readable_reports=sum(readable.values()),
                seen_once_or_more=len(reports), seen_twice_or_more=sum(n >= 2 for n in reports.values()),
                readable_once_or_more=sum(n >= 1 for n in readable.values()),
                readable_twice_or_more=sum(n >= 2 for n in readable.values()),
                true_readable_once_or_more=sum(truth[s] for s in readable if readable[s] >= 1),
                true_readable_twice_or_more=sum(truth[s] for s in readable if readable[s] >= 2))


def fixed_scores(run, prior, truth):
    terminal = run["summary"]["terminal"]
    groups = {"all": list(truth), "positive": [s for s in truth if truth[s]],
              "negative": [s for s in truth if not truth[s]]}
    scores = {}
    for name, sites in groups.items():
        methods = {"prior_only": [prior[s] for s in sites],
                   "independent": [terminal[s][1] for s in sites],
                   "shared": [terminal[s][0] for s in sites]}
        scores[name] = {method: statistics.fmean((p - truth[s])**2 for p, s in zip(values, sites))
                        if sites else None for method, values in methods.items()}
    return scores


def paired_fixture(archive, conf):
    rows = archive.read("results/single_column_pairs.csv")
    fixture = archive.read("results/single_column.json")
    source = "frozen_source/code/forensics/inference/h5_view_evidence.py"
    archive.checked_bytes(source)
    model = runpy.run_path(str(PACKAGE / source))
    channel = model["Channel"].from_protocol(conf)
    mass = channel.initial(0.5)
    mode, quality, masks = fixture["public_candidates"]["near"]["recipe"]
    labels, law = channel.law((mode, quality, tuple(masks)))
    # Only the first public reading is needed for this posterior lookup.
    first_p = {}
    for label, likelihood in zip(labels, law):
        weighted = mass * likelihood
        if weighted.sum() > 0:
            first_p[label] = float(weighted[model["B_MASK"]].sum() / weighted.sum())
    samples = {}
    squared_errors = {}
    for row in rows:
        sample = samples.setdefault(row["specimen"], (row["truth"], row["first"], set()))
        require(sample[:2] == (row["truth"], row["first"]), "first reading or truth differs within pair")
        require(row["second_view"] not in sample[2], "duplicate second view")
        sample[2].add(row["second_view"])
        scores = squared_errors.setdefault((row["truth"], row["second_view"]), [])
        probabilities = [first_p[row["first"]], float(row["posterior"]), float(row["naive"])]
        scores.append([(p - int(row["truth"]))**2 for p in probabilities])
    require(all(s[2] == {"near", "far", "left", "right"} for s in samples.values()), "incomplete fixture")
    by_class, by_view = {}, {}
    for ref in archive.read("results/single_column_summary.csv"):
        truth, view = ref["truth"], ref["view"]
        scores = squared_errors[truth, view]
        one, shared, independent = map(statistics.fmean, zip(*scores))
        require(abs(shared - float(ref["mean_brier_joint"])) < 1e-12 and
                abs(independent - float(ref["mean_brier_naive"])) < 1e-12, "archived second-look scores")
        by_class.setdefault(view, {})[truth] = dict(n=len(scores), after_first=one,
                                                    after_second_shared=shared, after_second_independent=independent)
    for view, groups in by_class.items():
        scores = squared_errors["0", view] + squared_errors["1", view]
        one, shared, independent = map(statistics.fmean, zip(*scores))
        by_view[view] = dict(n=len(scores), before=0.25, after_first=one, after_second_shared=shared,
                             after_second_independent=independent, first_gain=0.25-one, second_gain_shared=one-shared,
                             second_gain_independent=one-independent, by_truth=groups)
    return dict(paired_rows=len(rows), synthetic_samples=len(samples),
                by_truth=dict(Counter(s[0] for s in samples.values())),
                first_cues_by_truth=dict(Counter(s[0] for s in samples.values() if s[1].endswith(":cue"))),
                nominal_prior=0.5, nominal_brier=by_view)


def main():
    archive = Archive()
    conf = archive.read("protocol.json")
    maps = prior_maps(archive.read("prepared/public_prior.json"))
    worlds = archive.read("prepared/receipt.json")["worlds"]
    require(len(set(worlds)) == len(worlds) == 12 and BUDGET in conf["budgets_s"], "world/budget registry")
    by_arm = {arm: Counter() for arm in conf["main_arms"]}
    per_world = {}
    for world in worlds:
        cells = archive.read(f"prepared/private/{world}.json.gz")["cells"]
        truth_sha = digest(cells)
        truth = {s: state[0] for s, state in cells.items() if s.startswith(COLUMN + ":")}
        require(len(truth) == 144 and set(truth.values()) <= {0, 1}, "unexpected target scope")
        per_world[world] = {"positive_sites": sum(truth.values())}
        for arm in conf["main_arms"]:
            base_history = None
            conditions = conf["priors"] if arm == "B" else ["declared"]
            for condition in conditions:
                name = f"{world}_{condition}_{BUDGET}_{arm}_0"
                run = archive.read(f"results/runs/{world}/{name}.json.gz")
                require((run["world"], run["prior"], run["budget"], run["arm"], run["frames"]) ==
                        (world, condition, BUDGET, arm, False), name)
                require(run["world_binding"] == truth_sha and run["public_prior_digest"] == digest(maps[condition]),
                        "binding " + name)
                if condition == "declared":
                    counts = visual_counts(run["actions"], truth)
                    by_arm[arm].update(counts)
                if arm == "B":
                    raw = raw_history(run)
                    require(base_history is None or raw == base_history, "prior-dependent fixed history " + world)
                    base_history = raw
                    per_world[world][condition] = fixed_scores(run, maps[condition], truth)
    means = {}
    for condition in maps:
        means[condition] = {}
        for group in ("all", "positive", "negative"):
            included = [w[condition][group] for w in per_world.values() if w[condition][group]["shared"] is not None]
            means[condition][group] = {"worlds": len(included)}
            for method in ("prior_only", "independent", "shared"):
                means[condition][group][method] = statistics.fmean(s[method] for s in included) if included else None
        diffs = [w[condition]["all"]["prior_only"] - w[condition]["all"]["shared"] for w in per_world.values()]
        means[condition]["all"]["worlds_improved_tied_worsened"] = [
            sum(d > 1e-12 for d in diffs), sum(math.isclose(d, 0, abs_tol=1e-12) for d in diffs),
            sum(d < -1e-12 for d in diffs)]
    output = dict(source_package=PACKAGE.name, input_manifest_sha256=archive.manifest_sha, column=COLUMN,
                  budget_s=BUDGET, fixed_B_paired_worlds=len(worlds), positive_worlds=sum(
                      w["positive_sites"] > 0 for w in per_world.values()),
                  declared_prior_visual_counts=by_arm, fixed_B_mean_world_brier=means,
                  fixed_B_by_world=per_world,
                  controlled_fixture=paired_fixture(archive, conf))
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
