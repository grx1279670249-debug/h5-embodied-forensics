"""Public decision contract for one budgeted P2 visual inspection step."""
from collections import Counter
from time import perf_counter


ARMS = ("reference", "coverage", "active_fixed", "active_adaptive", "active_masked")


def coverage_gate(offers, attempted):
    """Share coverage obligations across all backends, including language models."""
    if not offers:
        return []
    columns = {row["column"] for row in offers}
    if len(columns) < 2:
        return offers
    counts = Counter(pid.split(":", 1)[0] for pid in attempted)
    low = min(counts[c] for c in columns)
    high = max(counts[c] for c in columns)
    if high > low and (low == 0 or high-low >= 4):
        due = [r for r in offers if counts[r["column"]] == low and r["patch"] not in attempted]
        if due:
            return due
    return offers


def action_score(row, strategy):
    if strategy == "reference":
        return -row["route_rank"] - row["attempts_on_action"]*10000
    gap = .06 if row["shape_assessed"] else .32 if row["inspected"] else 1.
    readable = row["nominal_readable"] if strategy == "coverage" else row["readable"]
    value = (.25 + .75*readable)*gap
    if strategy.startswith("active"):
        value += gap*(.8*min(row["risk"]/.02, 2.)*row["cue_if_buckled"] + .5*min(row["predictive_tv"]/.002, 1.))
        memory = row.get("memory")
        if memory:
            if memory["exposed_without_shape"] and not row["shape_assessed"] and row["view"] in ("left","right") and not memory["same_pose_visits"]:
                value += .7*row["readable"]
            if memory["same_pose_without_shape"]:
                value *= .30
    return value / row["cost_s"]


def rule_choice(state, strategy):
    if strategy not in ARMS:
        raise ValueError("unknown action policy")
    if not state["offers"]:
        return None
    return min(state["offers"], key=lambda offer:(-action_score(offer,strategy),offer["action_id"]))["action_id"]


def invoke_decider(state, backend):
    """Backend accepts only public state and returns an action ID; return separately measured latency."""
    if not state["offers"]:
        return None, 0., 0.
    start = perf_counter()
    answer = backend(state)
    end = perf_counter()
    if type(answer) is not dict or not isinstance(answer.get("action_id"),str):
        raise ValueError("backend must return a structured action ID")
    aid = answer["action_id"]
    if aid not in {o["action_id"] for o in state["offers"]}:
        raise ValueError("backend selected an unoffered action")
    return aid, end-start, perf_counter()-end
