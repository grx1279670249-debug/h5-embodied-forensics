"""Register camera actions using public geometry, before a damage world is drawn."""
from collections import defaultdict

from forensics.policies.h5_view_allocation import as_recipe


def expanded_panel(access, columns, previous):
    """Keep archived actions and retain a witness view for every possible shielding state."""
    catalogue = dict(previous)
    for aid, action in sorted(access.actions.items()):
        if aid in catalogue or action["component_id"] not in columns or action["task_kind"] != "severe":
            continue
        if not action["support"]:
            continue
        pid = min(action["support"], key=lambda row: (-row["quality"], row["patch_id"]))["patch_id"]
        recipe = access.surface_geometry.recipe(pid, tuple(action["camera_position_m"]), tuple(action["forward"]))
        detail = access.details(aid)
        catalogue[aid] = dict(patch=pid, column=action["component_id"], pose=detail["pose"],
                              node=detail["node"], view="base", recipe=recipe,
                              fixed_s=sum(action["phase_costs"].values()))
    for aid, option in sorted(access.options.items()):
        if option["cid"] not in columns or option["type"] not in {"near", "far", "left", "right"}:
            continue
        catalogue[aid] = dict(patch=option["pid"], column=option["cid"], pose=option["pose"],
                              node=option["node"], view=option["type"], recipe=as_recipe(option["recipe"]),
                              fixed_s=3.2)

    by_site = defaultdict(list)
    for aid, row in catalogue.items():
        by_site[row["patch"]].append(aid)
    chosen = set(previous)
    start_cost = {aid: access.distance_to(access.start, row["node"]) * access.goal_cost_rate + row["fixed_s"]
                  for aid, row in catalogue.items()}

    def best_view(aids, shielding):
        def order(aid):
            row = catalogue[aid]
            _, quality, contour, surface = row["recipe"]
            return (-int(contour[shielding]).bit_count(), -int(surface[shielding]).bit_count(),
                    -quality, start_cost[aid], aid)
        return min(aids, key=order)

    for aids in by_site.values():
        chosen.add(min(aids, key=lambda a: (start_cost[a], a)))
        sides = [aid for aid in aids if catalogue[aid]["view"] in {"left", "right"}]
        for shielding in range(3):
            chosen.add(best_view(aids, shielding))
            if sides:
                chosen.add(best_view(sides, shielding))
    panel = {aid: dict(catalogue[aid], route_rank=index) for index, aid in enumerate(sorted(chosen))}
    for aids in by_site.values():
        for shielding in range(3):
            if any(catalogue[aid]["recipe"][2][shielding] == 7 for aid in aids):
                assert any(aid in chosen and catalogue[aid]["recipe"][2][shielding] == 7 for aid in aids)
    return panel, dict(catalogue_actions=len(catalogue), registered_actions=len(panel),
                       candidate_sites=len(by_site), original_actions=len(previous),
                       possible_shielding_classes_verified=len(by_site) * 3)
