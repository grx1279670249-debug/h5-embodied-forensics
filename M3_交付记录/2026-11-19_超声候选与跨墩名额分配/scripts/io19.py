"""Read the signed parent study and keep all factorial outputs in this package."""
import importlib.util
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parents[1]
PARENT = PKG.parent / "2026-11-18_视角相关取证与超声分配"
sys.path.append(str(PARENT / "scripts"))
from io_study import CAT, ROUTE, PREP, OLD, check, csvout, digest, fhash, load, save

SPEC = PKG / "protocol.json"
APPROVAL = ROOT / "任务协议/下一包_超声候选与跨墩名额分配_待审批_v0.1.md"
OUT = PKG / "results"
OLD_CONF = PARENT / "protocol.json"
NEW_POLICY = ROOT / "code/forensics/policies/h5_ultrasound_quotas.py"
MODELS = ("code/forensics/sim/h5_view_inspection.py", "code/forensics/sim/h5_view_opportunities.py",
          "code/forensics/inference/h5_view_evidence.py", "code/forensics/policies/h5_view_allocation.py")


def reference_path(world, prior, budget):
    return PARENT / "results/runs" / world / f"{world}_{prior}_{budget}_adaptive_both_0.json.gz"


def eid(world, prior, budget, arm):
    return f"{world}_{prior}_{budget}_{arm}"


def paths(world, identity):
    folder=OUT/"worlds"/world
    return (folder/"runs"/(identity+".json.gz"), folder/"windows"/(identity+".json.gz"))


def load_effective(path):
    run = load(path)
    if run["execution_kind"] == "archived_observation_replay":
        f = reference_path(run["world"], run["prior"], run["budget"])
        check(fhash(f) == run["reference_sha256"], "reference file changed")
        old = load(f)
        run["actions"],run["summary"] = old["actions"],old["summary"]
    return run


def score_module():
    spec = importlib.util.spec_from_file_location("nov18_verified_scoring", PARENT/"scripts/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
