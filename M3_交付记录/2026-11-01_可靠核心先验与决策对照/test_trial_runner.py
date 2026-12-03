"""Public geometry-only regression for bounded path-cache lifetime."""
import importlib.util
from pathlib import Path


def test_releasing_route_cache_preserves_public_routes_costs_and_catalog():
    spec=importlib.util.spec_from_file_location('reliable_trial_runner_tested',Path(__file__).with_name('trial_runner.py'))
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    g=runner.ReliableCoreGeometry()
    actions=sorted(g.actions)
    selected=[actions[0],actions[len(actions)//2],actions[-1]]
    starts=[g.start]+[g.actions[aid]['node_id'] for aid in selected]
    pairs=[(aid,start) for aid in selected for start in starts]
    before={(aid,start):g.nominal_action_costs(aid,start) for aid,start in pairs}
    catalog_before=runner.build_public_catalog(g)
    assert runner.release_route_cache(g)>0 and not g._trees
    after={(aid,start):g.nominal_action_costs(aid,start) for aid,start in pairs}
    assert after==before
    assert runner.build_public_catalog(g)==catalog_before
    runner.release_route_cache(g)
