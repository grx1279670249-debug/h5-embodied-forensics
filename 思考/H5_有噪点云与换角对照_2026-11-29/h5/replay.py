"""Apply the registered November H5 checkpoint to public single-capture Blender reports."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

PATCH = "P2_C1:shell:r01:s2_1"
QUALITY = 0.8
MODALITIES = ("rgb", "low", "high")
BRANCHES = {"first": ("front",), "repeat": ("front", "repeat"), "side": ("front", "side")}
POSE = {"front": "blender_front_0deg", "repeat": "blender_front_0deg", "side": "blender_side_30deg"}
WIRE_FIELDS = {"schema", "surface_extent", "surface_mask", "contour_mask", "exposure", "shape"}
HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Replay:
    def __init__(self, root):
        self.package = root / "M3_交付记录/2026-11-22_P2_C1单柱H5停止判断"
        sys.path.insert(0, str(root / "code"))
        sys.path.insert(0, str(self.package))
        import stop_common
        from forensics.inference.h5_surface_evidence import SurfaceReport
        from forensics.policies.h5_column_stop import decision

        self.common = stop_common
        self.report_type = SurfaceReport
        self.decide = decision
        _, self.prior, self.channel = stop_common.public_inputs()
        self.cutoff_file = self.package / "results/cutoffs.lock.json"
        self.cutoff = json.loads(self.cutoff_file.read_text())["cutoffs"]["h5"]
        if self.cutoff != 40 or PATCH not in self.prior["area"]:
            raise ValueError("Pinned checkpoint or registered patch does not match")

    def read(self, case, modality, branch, reports):
        stopper = self.common.make_stopper("h5", "declared", self.prior, self.channel)
        index = stopper.belief.positions[PATCH]
        start_p = float(stopper.belief.local_prior[index])
        steps = []
        for n, shot in enumerate(BRANCHES[branch], 1):
            report = reports[shot]
            reading = self.report_type.from_wire(report)
            # The frontend has already established the returned spatial support.
            # Condition the shape/exposure likelihood on that support in every
            # hidden lip state. No synthetic anatomy masks or damage labels enter.
            recipe = (report["schema"], QUALITY, (reading.contour_mask,) * 3, (reading.surface_mask,) * 3)
            capture = f"{case}/{shot}"
            proposal = stopper.observe(capture, PATCH, POSE[shot], recipe, report)
            if stopper.integrity_error:
                raise ValueError(f"Unexpected H5 integrity transfer at {case}/{modality}/{shot}")
            state = stopper.belief.snapshot()["adaptive"]
            p = float(state["patch"][index])
            if not math.isfinite(p) or (proposal and (proposal["patch"] != PATCH or
                    proposal["score"] != p or any(k not in stopper.captures for k in proposal["support"]))):
                raise ValueError("Invalid H5 probability or supporting capture")
            if len(stopper.captures) != n:
                raise ValueError("Capture repeated or dropped")
            steps.append(dict(shot=shot, capture=capture, pose=POSE[shot], report=report, shape=reading.shape,
                              patch_p=p, column_p=float(state["any"]), structural_trust=float(state["trust"]),
                              proposal=proposal, decision=self.decide(proposal,self.cutoff)))
        stop = next((n for n,s in enumerate(steps,1) if s["decision"] == "positive"), None)
        actual = steps[stop-1] if stop is not None else steps[-1]
        return dict(case=case, modality=modality, branch=branch, patch=PATCH, initial_patch_p=start_p,
                    first=steps[0], forced_second=steps[1] if len(steps)==2 else None,
                    second_is_counterfactual=(len(steps)==2 and stop==1), actual_first_stop=stop,
                    actual_decision="positive" if stop else "undetermined", actual_patch_p=actual["patch_p"],
                    actual_support=actual["proposal"]["support"] if stop else [],
                    actual_captures=[s["capture"] for s in (steps[:stop] if stop else steps)])

    def controls(self):
        cue = self.report_type(16, "seen", 7, "cue").to_wire()
        clear = self.report_type(16, "seen", 7, "clear").to_wire()
        missing = self.report_type(0, "unknown", 0, "unassessed").to_wire()
        cases = {"two_full_contours_cue": (cue,cue), "cue_to_clear": (cue,clear),
                 "clear_to_cue": (clear,cue), "two_unread": (missing,missing)}
        findings = {}
        for label,(first,second) in cases.items():
            reports = {"front": first, "repeat": second, "side": second}
            findings[label] = {b: self.read("explicit_control", "control", b, reports)
                               for b in ("repeat","side")}
        duplicate = self.common.make_stopper("h5", "declared", self.prior, self.channel)
        recipe = ("surface_visual.v2", QUALITY, (7,)*3, (16,)*3)
        once = duplicate.observe("same", PATCH, POSE["front"], recipe, cue)
        twice = duplicate.observe("same", PATCH, POSE["front"], recipe, cue)
        if once != twice or len(duplicate.belief.captures) != 1:
            raise ValueError("The frozen reader counted the same capture twice")
        return dict(q=QUALITY, cutoff_percent=self.cutoff, exact_duplicate_ignored=True, controls=findings)

    def reachable(self):
        r = self.report_type
        alphabet = [r(0, "unknown"), r(16, "unknown"), r(16, "not_seen")]
        alphabet += [r(16, "seen", mask) for mask in range(7)]
        alphabet += [r(16, "seen", 7, shape) for shape in ("cue","suspected","clear")]
        details = {}
        for branch in ("repeat","side"):
            entries = []
            for first in alphabet:
                for second in alphabet:
                    row = self.read("exhaustive_control", "control", branch,
                                    {"front":first.to_wire(), BRANCHES[branch][1]:second.to_wire()})
                    s = row["forced_second"]
                    entries.append((s["patch_p"], first.to_wire(), second.to_wire(),
                                    row["actual_decision"] == "positive"))
            best = max(entries, key=lambda item:item[0])
            details[branch] = dict(two_step_paths=len(entries), positive_paths=sum(e[3] for e in entries),
                                   max_patch_p=best[0], max_achieved_by=[best[1],best[2]])
        return dict(single_capture_alphabet=len(alphabet), q=QUALITY, patch=PATCH,
                    cutoff_percent=self.cutoff, per_branch=details)


def load_reports(path, expected):
    groups = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        case, modality, shot = row["case"],row["modality"],row["shot"]
        key = case,modality
        if (not isinstance(case,str) or not case or modality not in MODALITIES or shot not in POSE or
                set(row["report"]) != WIRE_FIELDS or row["report"]["surface_mask"] not in (0,16) or
                shot in groups.get(key,{})):
            raise ValueError(f"Malformed or duplicate public record: {key} {shot}")
        groups.setdefault(key,{})[shot] = row["report"]
    case_counts = Counter(c for c,m in groups)
    if (len(case_counts)!=expected or set(case_counts.values())!={3} or
            any(set(items)!=set(POSE) for items in groups.values())):
        raise ValueError("Missing case, modality, or acquisition")
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--reports", type=Path)
    ap.add_argument("--expected-cases", type=int, default=36)
    ap.add_argument("--output", type=Path, default=HERE/"out")
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    replay = Replay(args.root)
    write(args.output/"controls.json", replay.controls())
    write(args.output/"two_eye_envelope.json", replay.reachable())
    sources = [replay.cutoff_file, replay.package/"stop_common.py", replay.common.PUBLIC_PRIORS,
               Path(replay.common.study.__file__), replay.common.study.OLD/"protocol.json",
               args.root/"code/forensics/inference/h5_surface_evidence.py",
               args.root/"code/forensics/inference/h5_view_evidence.py",
               args.root/"code/forensics/inference/h5_prior_trust.py",
               args.root/"code/forensics/policies/h5_column_stop.py",
               args.root/"code/forensics/policies/h5_view_allocation.py"]
    provenance = {str(p.relative_to(args.root)):sha256(p) for p in sources}
    write(args.output/"checkpoint.json", dict(source_hashes=provenance, channel=vars(replay.channel),
          structural_prior_variant="declared", patch=PATCH, q=QUALITY, cutoff_percent=replay.cutoff))
    if args.reports is None:
        return
    groups = load_reports(args.reports,args.expected_cases)
    output_path = args.output/"prefixes.jsonl"
    tmp = output_path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for (case,modality),reports in sorted(groups.items()):
            for branch in BRANCHES:
                row = replay.read(case,modality,branch,reports)
                print(json.dumps(row, ensure_ascii=False, allow_nan=False),file=f)
    tmp.replace(output_path)
    write(args.output/"manifest.json", dict(cases=args.expected_cases, rows=len(groups)*len(BRANCHES),
          input_sha256=sha256(args.reports), result_sha256=sha256(output_path),
          replay_sha256=sha256(Path(__file__)), checkpoint_sha256=sha256(args.output/"checkpoint.json")))


if __name__ == "__main__":
    main()
