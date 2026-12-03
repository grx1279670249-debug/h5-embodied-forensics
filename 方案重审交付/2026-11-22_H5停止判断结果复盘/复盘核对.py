"""Post-hoc explanatory counts on frozen orders and exact equivalence of two local visual states."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRIAL = ROOT / "M3_交付记录/2026-11-22_P2_C1单柱H5停止判断"
sys.path.insert(0, str(TRIAL))
from stop_common import BUDGET, COLUMN, OUT, load, public_inputs, sha
from independent_audit import motion_reference
from forensics.inference.h5_view_evidence import STATES
from forensics.policies.h5_view_allocation import as_recipe


def available_sites(panel):
    origin, travel = motion_reference()
    feasible = defaultdict(set)
    for action in panel.values():
        if travel(origin, action["node"]) + action["fixed_s"] <= BUDGET:
            _, _, bars, surfaces = action["recipe"]
            for shielding, (bar, surface) in enumerate(zip(bars, surfaces)):
                if bar == 7 and surface:
                    feasible[action["patch"]].add(shielding)
    return feasible


def observation_equivalence(panel, channel):
    state_id = {tuple(row): index for index, row in enumerate(STATES)}
    # B, exposure, shielding, mimic, internal anomaly, contact. Only B and persistent mimic differ.
    pairs = [(state_id[1, 1, lip, 0, internal, contact], state_id[0, 1, lip, 2, internal, contact])
             for lip in range(3) for internal in range(2) for contact in range(2)]
    largest = 0.
    readings = 0
    for action in panel.values():
        outcomes, law = channel.law(as_recipe(action["recipe"]))
        for truth, mimic in pairs:
            largest = max(largest, float(np.abs(law[:, truth] - law[:, mimic]).max()))
            readings += len(outcomes)
    return dict(actions=len(panel), paired_state_actions=len(panel)*len(pairs),
                report_probabilities_compared=readings, maximum_absolute_probability_difference=largest)


def summarize(split, panel, feasible):
    groups = load(OUT / split / "decisions.json.gz")["declared"]
    counts, support_outcomes, error_model = Counter(), Counter(), defaultdict(Counter)
    for i, folder in enumerate(sorted((OUT / split).glob("world_*"))):
        cells = load(folder / "private.json.gz")["cells"]
        events = load(folder / "public.json.gz")["events"]
        true = {p for p, v in cells.items() if v[0]}
        exposed = {p for p in true if cells[p][1]}
        possible = {p for p in exposed if cells[p][2] in feasible.get(p, ())}
        visited = {e["patch"] for e in events}
        used = [e for e in events if e["patch"] in possible
                and panel[e["action"]]["recipe"][2][cells[e["patch"]][2]] == 7]
        success = [e for e in used if e["success"]]
        assessed = [e for e in success if e["report"]["shape"] != "unassessed"]
        cues = [e for e in assessed if e["report"]["shape"] == "cue"]
        cue_poses = defaultdict(set)
        for cue in cues:
            cue_poses[cue["patch"]].add(cue["pose"])
        counts.update(orders=1, true=bool(true), exposed=bool(exposed), feasible=bool(possible),
                      visited_feasible=bool(possible & visited), used_feasible=bool(used),
                      capture_succeeded=bool(success), reported_shape=bool(assessed), direct_cue=bool(cues),
                      two_distinct_poses_direct=any(len(v) >= 2 for v in cue_poses.values()))
        if cues:
            row = groups["h5"][i]
            category = "correct" if row["correct"] else ("wrong" if row["error"] else "undetermined")
            support_outcomes[category] += 1
        for method in ("first", "vote", "h5"):
            decision = groups[method][i]
            if decision["error"]:
                mimic_type = cells[decision["patch"]][3]
                error_model[method][str(mimic_type)] += 1
    audit = load(OUT / "independent_audit.json")["results"][split]
    assert counts["orders"] == audit["worlds"]
    assert counts["direct_cue"] == audit["actual_opportunities"]["worlds_with_genuine_acquired_support"]
    return dict(world_counts=dict(counts), H5_on_direct_support_worlds=dict(support_outcomes),
                erroneous_declarations_by_mimic_class={k:dict(v) for k,v in error_model.items()})


if __name__ == "__main__":
    panel, _, channel = public_inputs()
    actions = {a:v for a,v in panel.items() if v["column"] == COLUMN}
    feasible = available_sites(actions)
    result = dict(purpose="已揭盲数据的解释性复盘。未生成新世界、调整阈值或改变停止器。",
                  unit="每一层按独立单柱工单去重。可行表示从起点可单独抵达，且真实外露、实际挡边下三点轮廓可见。",
                  sealed_trial_manifest_sha256=sha(TRIAL / "服务器交付哈希.json"),
                  original_cutoff_lock_sha256=sha(OUT / "cutoffs.lock.json"),
                  equivalence=observation_equivalence(actions, channel),
                  calibration=summarize("calibration", actions, feasible),
                  holdout=summarize("holdout", actions, feasible))
    (HERE / "复盘核对.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
