"""Use the preceding version's environment, public policies and independent scoring formulas."""
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[1]
PREVIOUS = PACKAGE.parent / "2026-11-21_P2主动选点与Qwen决策"
sys.path.insert(0, str(PREVIOUS))
import study
sys.path.insert(0, str(PROJECT / "code"))

from study import COLS, check, digest, load, sha, write
from environment import Access, PairedSensor, generated
from episode import Episode, Experiment
from forensics.policies.h5_inspection_panel import expanded_panel
from forensics.sim.h5_view_inspection import make_surface_world

RESULT = PACKAGE / "results"


def make_experiment():
    conf = study.config()
    access = Access(load(study.CAT), load(study.ROUTE)["steps"], conf, load(study.OLD / "prepared/view_catalogue.json.gz"))
    priors = load(study.PREV / "inputs/public/column_priors.json")
    small = load(PREVIOUS / "artifacts/public/panel.json.gz")["actions"]
    panel, counts = expanded_panel(access, COLS, small)
    conf["work_order"] = {"severe:" + c: sorted(a for a, r in panel.items() if r["column"] == c) for c in COLS}
    nodes = {access.start} | {row["node"] for row in panel.values()}
    distance = {(s, t): access.distance_to(s, t) * access.goal_cost_rate for t in sorted(nodes) for s in sorted(nodes)}
    return Experiment((access, conf, priors, panel, distance)), counts, small


def new_world(exp, seed):
    base, branch = generated(seed, exp.priors, exp.conf)
    world = make_surface_world(base, COLS, (.70, .40))
    return world, dict(branch=branch, cells=world["cells"], identity=world["private_state_id"], seed=seed)
