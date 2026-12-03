"""Public P2 action registration and private, action-indexed mixed observation service."""
from copy import deepcopy
from math import dist

from forensics.evidence.h5_mixed_ledger import sha as observation_sha
from forensics.sim.h5_surface_world import content_digest


def register_p2_actions(access):
    """Use only nominal camera positions and support, before attaching a world or tape."""
    tasks = {}
    for tid, task in sorted(access.tasks.items()):
        cid = task["component_id"]
        if cid not in {"P2_C1", "P2_C2", "P2_B_G1", "P2_B_G2", "P2_B_G3", "P2_B_G4"}:
            continue
        pool = sorted(task["action_ids"])
        selected = []
        count = 3 if task["task_kind"] == "bearing" else 6
        while pool and len(selected) < count:
            def rank(aid):
                a = access.actions[aid]
                separation = min((dist(a["camera_position_m"], access.actions[b]["camera_position_m"])
                                  for b in selected), default=0.)
                return -separation, -len(a["qualified_patch_ids"]), aid
            choice = min(pool, key=rank)
            selected.append(choice)
            pool.remove(choice)
        if task["task_kind"] == "severe":
            templates = [access.templates[p] for p in sorted(task["patches"])]
            views = next(t for t in templates if {"near", "left", "right"} <= t.keys())
            selected.extend(views[name] for name in ("near", "left", "right"))
            selected.append(next(t["us"] for t in templates if "us" in t))
        tasks[tid] = selected
    return tasks


def compact_body(body):
    return dict(coverage=[r["patch_id"] for r in body["coverage"] if r["status"] == "observed"],
                detections=[{k: d[k] for k in ("id", "surface_id", "uv_m", "category", "attributes")}
                            for d in body["detections"]],
                measures={p: r["value"] for p, r in body["measurements"].items() if r["status"] == "estimated"})


def public_observation(task, body, root, profile):
    """Rebind physical capture identifiers within this episode, including local detection IDs."""
    processing = root + ":processing"
    return dict(schema_version="h5.mixed_observation.v1", id=processing + ":observation",
                task_id=task["task_id"], task_kind=task["task_kind"], component_id=task["component_id"],
                scope_ref=task["scope_ref"], source_id="visual_0", execution_id=root + ":execution",
                capture_root=root, processing_id=processing, processing_profile=profile, status=body["status"],
                coverage=deepcopy(body["coverage"]), measurements=deepcopy(body["measurements"]), reports=[],
                detections=[dict(deepcopy(d), id=f"{root}:d{i:03d}") for i, d in enumerate(body["detections"])])


class MixedObservationSource:
    """Restore complete bound reports or acquire a new one from the same private mixed world."""
    def __init__(self, world, action_ids, old_observations, route, profile):
        self.world = world
        physical = world.private_snapshot()
        self.environment_seed = physical["global_world_seed"]
        self.private_state_id = content_digest({k: physical[k] for k in
            ("schema_version", "global_world_seed", "config_sha256", "inventory", "bearings", "fixed_bias")})
        self.actions = frozenset(action_ids)
        self.old = {o["capture_root"]: o for o in old_observations if o["task_kind"] != "severe"}
        self.slots = {row["action_id"]: i for i, row in enumerate(route, 1)}
        self.ranks = {aid: i for i, aid in enumerate(sorted(world.geometry.actions))}
        self.profile = profile
        if not self.actions <= self.ranks.keys():
            raise ValueError("unregistered mixed sensor action")

    def observe(self, aid, occurrence, root, binding):
        task = self.world.geometry.tasks[self.world.geometry.actions[aid]["task_id"]]
        if binding is not None:
            old_root = binding["source_capture"]
            if occurrence == 1:
                body = self.old[old_root]
                if (observation_sha(body) != binding["source_sha"] or body["task_id"] != task["task_id"] or
                        body["processing_profile"] != self.profile):
                    raise ValueError("mixed source envelope does not match the archived processing record")
            else:
                body = self.world.observe(aid, old_root, slot_index=20000 + self.slots[aid])
                if content_digest(body) != binding["source_sha"]:
                    raise ValueError("mixed retry does not match its archived processing record")
            if compact_body(body) != binding["observation"]:
                raise ValueError("compact replay and full mixed observation differ")
        else:
            slot = 100000 + (occurrence - 1) * len(self.ranks) + self.ranks[aid]
            # The private world caches a physical sample per action/occurrence across paired routes.
            old_root = f"mixed-{self.private_state_id}-slot-{slot}"
            body = self.world.observe(aid, old_root, slot_index=slot)
        return public_observation(task, body, root, self.profile)
