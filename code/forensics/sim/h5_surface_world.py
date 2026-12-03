"""Private pairing and state identities for derived surface-observation worlds."""
import hashlib
import json

from forensics.inference.h5_surface_evidence import VERSION, with_exposure
from forensics.sim.bridge_damage import rng_for


IDENTITY_VERSION = "surface_world_identity.v1"


def content_digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def state_identity(world):
    """The legacy truth_digest denotes the cell map; the cache key also binds provenance."""
    actual = content_digest(world["cells"])
    provenance = world.get("surface_provenance")
    if provenance is None:
        # Historical derived files sometimes retained the parent's digest. Read the realized cells.
        return content_digest([IDENTITY_VERSION, world.get("source_episode"), world["environment_seed"],
                               world.get("surface_world_version", "legacy"), world.get("surface_components"), actual])
    if (provenance["identity_version"] != IDENTITY_VERSION or actual != world["truth_digest"] or
            provenance["buckling_sha256"] != buckling_digest(world["cells"])):
        raise ValueError("private world contents disagree with their recorded identity")
    return content_digest([provenance, world["source_episode"], world["environment_seed"],
                           world["surface_world_version"], world["surface_components"], actual])


def buckling_digest(cells):
    return content_digest({pid: int(cell[0]) for pid, cell in cells.items()})


def make_surface_world(world, components, relation):
    if "surface_world_version" in world:
        raise ValueError("surface-state overlay already present")
    components = sorted(set(components))
    base = content_digest(world["cells"])
    if "truth_digest" in world and world["truth_digest"] != base:
        raise ValueError("corrupt base cell identity")
    if not components or set(components) - {pid.split(":", 1)[0] for pid in world["cells"]}:
        raise ValueError("unknown surface components")
    cells = {}
    for pid, original in world["cells"].items():
        cell = tuple(original)
        if pid.split(":", 1)[0] in components:
            uniform = rng_for(world["environment_seed"], VERSION, "fixed_exposure", pid).random()
            cell = with_exposure(cell, uniform, relation)
        cells[pid] = cell
    source_episode = world.get("source_episode")
    provenance = dict(identity_version=IDENTITY_VERSION, base_cells_sha256=base,
                      pair_id=content_digest([source_episode, world["environment_seed"], base]),
                      buckling_sha256=buckling_digest(cells), exposure_relation=list(relation),
                      random_namespace=[VERSION, "fixed_exposure", "patch_id"])
    result = dict(world, cells=cells, source_episode=source_episode, truth_digest=content_digest(cells),
                  surface_world_version=VERSION, surface_components=components, surface_provenance=provenance)
    result["private_state_id"] = state_identity(result)
    return result
