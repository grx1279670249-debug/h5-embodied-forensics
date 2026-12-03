"""Versioned whole-bridge executor and legacy evaluator compatibility."""
import pytest

from forensics.evaluation.h5_inventory_evaluation_v2 import score_episode
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry
from forensics.sim.h5_bridge_env import WholeBridgeConfig, WholeBridgeEnv, default_task_order, grade_contract
from forensics.sim.h5_inventory_world_v2 import MixedWorldConfig


def test_explicit_budgets_and_deferred_grade_contract():
    assert WholeBridgeConfig(100000., 48).time_budget_s == 100000.
    for budget in (0., 100001., float('inf')):
        with pytest.raises(ValueError):
            WholeBridgeConfig(budget, 48)
    assert grade_contract()['enabled'] is False
    assert grade_contract()['status'] == 'NOT_ASSESSED'
    assert grade_contract()['component_grade'] is grade_contract()['whole_bridge_grade'] is None


@pytest.fixture(scope='module')
def geometry():
    return WholeBridgeGeometry()


def test_full_task_contract_and_short_three_channel_tape_validate_with_v2(geometry):
    g = geometry
    env = WholeBridgeEnv(config=WholeBridgeConfig(20000., 4), geometry=g,
                         world_config=MixedWorldConfig(inventory_quality_min=.75))
    task = env.public_task()
    assert len(task['registry']) == len(task['scheduler_task_order']) == 34
    assert task['scheduler_task_order'] == default_task_order(g)
    assert task['grade_contract']['status'] == 'NOT_ASSESSED'
    assert all(t['grade_contract']['enabled'] is False for t in task['registry'].values())
    assert all(len(t['full_scope_patch_ids']) == 144 for t in task['registry'].values() if t['task_kind'] == 'severe')
    start = env.reset(2026110702, episode_id='bridge_test',
        inventory_overrides={t['component_id']: [] for t in g.tasks.values() if t['task_kind'] == 'inventory'},
        execution_uniform_overrides={i: {'acquisition': .999} for i in range(1, 5)},
        observation_overrides={i: {'uniform': {'false_positive': .999}} for i in range(1, 5)})
    with pytest.raises(ValueError, match='cannot reset'):
        env.reset(2026110702)
    steps = []
    for kind in ('severe', 'inventory', 'bearing'):
        candidates = [a for a in g.actions.values() if a['task_kind'] == kind and a['qualified_patch_ids']]
        # The current public node is constant during this candidate scan.
        # Building a full 34-task snapshot per candidate would dominate this test.
        node = env.snapshot()['agent']['node_id']
        aid = min(candidates, key=lambda a: g.nominal_action_costs(a['action_id'], node)['total'])['action_id']
        result = env.step({'action_id': aid})
        assert result['execution']['processing_completed']
        assert result['observations'][0]['source_id'] == 'visual_0'
        assert result['snapshot']['execution']['requests_used'] == len(steps)+1
        assert result['snapshot']['task_status']['whole_bridge_grade'] is None
        steps.append(result)
    public = dict(run_status='PASS', episode_id='bridge_test', start=start, actions=steps,
                  end=env.finish(), external_events=[])
    private = env.private_snapshot()
    assert len(private['worlds']) == 6 and len(private['inventory']) == 8 and len(private['bearings']) == 20
    assert score_episode(public, private)['status'] == 'PASS'
