"""Independent regression cases for the 2026-09-28 diagnosis."""

import pytest

from forensics.evidence.bridge_adapter import surface_step_to_observation
from forensics.evidence.replay import summarize, validate_for_task
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, ComponentSurfaceSpec, PlaneOccluder, SurfaceDefect,
)


def _cfg(offset=10.0, **kwargs):
    values = dict(extra_components=(ComponentSurfaceSpec(
        "pier_face", "pier_01", world_offset_x=offset, accessible_agents=("spatial",),
    ),), max_actions=12, switch_failure_probability=0.0, spatial_failure_increment=0.0,
        false_positive_probability=0.0, confusion_probability=0.0)
    values.update(kwargs)
    return BridgeSurfaceConfig(**values)


def test_cross_agent_failure_returns_own_pose_and_valid_replay():
    env = BridgeSurfaceEnv(_cfg(switch_failure_probability=1.0), defects=())
    events = [surface_step_to_observation(env.reset(seed=0, episode_id="failure"))]
    failed = env.step(5, agent_id="spatial")
    assert failed.agent_id == "spatial"
    assert failed.viewpoint_id == 4
    assert failed.requested_viewpoint_id == 5
    assert failed.action_failed
    event = surface_step_to_observation(failed)
    validate_for_task(env.task_spec, event)
    summary = summarize(env.task_spec, [*events, event])
    assert summary["action_failures"] == 1


def test_returning_to_ground_agent_uses_its_own_position():
    env = BridgeSurfaceEnv(_cfg(), defects=())
    env.reset(seed=0)
    first = env.step(1, agent_id="ground")
    assert first.cost == pytest.approx(1.8)
    env.step(5, agent_id="spatial")
    returned = env.step(1, agent_id="ground")
    assert returned.cost == pytest.approx(1.2)
    assert returned.viewpoint_id == 1


def test_uninvoked_agent_does_not_provide_free_observations_even_when_colocated():
    env = BridgeSurfaceEnv(_cfg(offset=0), defects=(
        SurfaceDefect("hidden", 0.3, 0.3, "crack", surface_id="pier_face"),
    ))
    reset = env.reset(seed=0)
    assert reset.agent_id == "ground"
    assert not reset.detections
    inaccessible = [r for r in reset.regions if r.region_id.startswith("pier_face")]
    assert inaccessible
    assert all(s.status == "unknown" and s.quality_proxy is None
               for region in inaccessible for s in region.samples)
    spatial = env.step(4, agent_id="spatial")
    assert any(s.status == "observed" for r in spatial.regions if r.region_id.startswith("pier_face")
               for s in r.samples)


def test_bound_occluder_is_invariant_under_component_translation():
    results = []
    for offset in (0.0, 10.0):
        env = BridgeSurfaceEnv(_cfg(offset=offset), defects=(), occluders=(
            PlaneOccluder(0, 1.2, 0, 1.2, surface_id="pier_face"),
        ))
        env.reset(seed=0)
        result = env.step(4, agent_id="spatial")
        samples = tuple(s for r in result.regions if r.region_id.startswith("pier_face") for s in r.samples)
        assert any(s.status == "occluded" for s in samples)
        assert all(s.status != "observed" for s in samples)
        results.append(samples)
    assert results[0] == results[1]


def test_other_agent_calls_do_not_consume_ground_random_streams():
    cfg = _cfg(switch_failure_probability=0.35, false_positive_probability=0.5)
    defects = (SurfaceDefect("target", 0.3, 0.3, "crack"),)
    for seed in range(20):
        direct = BridgeSurfaceEnv(cfg, defects=defects)
        interleaved = BridgeSurfaceEnv(cfg, defects=defects)
        direct.reset(seed=seed)
        interleaved.reset(seed=seed)
        for view in (1, 2, 0):
            expected = direct.step(view, agent_id="ground")
            interleaved.step(5, agent_id="spatial")
            actual = interleaved.step(view, agent_id="ground")
            assert actual.action_failed == expected.action_failed
            assert actual.viewpoint_id == expected.viewpoint_id
            assert actual.detections == expected.detections
            assert actual.cost == expected.cost


def test_spatial_quality_and_cost_penalties_are_explicit():
    shared = ComponentSurfaceSpec("shared", "shared", world_offset_x=10,
                                  accessible_agents=("ground", "spatial"))
    cfg = _cfg(extra_components=(shared,))
    env = BridgeSurfaceEnv(cfg, defects=())
    env.reset(seed=0)
    env.step(4, agent_id="ground")
    ground = env.step(4, agent_id="ground")
    spatial = env.step(5, agent_id="spatial")
    ground_quality = [s.quality_proxy for r in ground.regions if r.region_id.startswith("shared:")
                      for s in r.samples if s.status == "observed"]
    spatial_quality = [s.quality_proxy for r in spatial.regions if r.region_id.startswith("shared:")
                       for s in r.samples if s.status == "observed"]
    assert spatial_quality == pytest.approx([q * cfg.spatial_quality_penalty for q in ground_quality])
    assert spatial.cost == pytest.approx(ground.cost * cfg.spatial_cost_multiplier)
    assert cfg.spatial_quality_penalty < 1 and cfg.spatial_cost_multiplier > 1
    assert BridgeSurfaceConfig().spatial_failure_increment > 0


def test_spatial_failure_increment_does_not_affect_ground():
    env = BridgeSurfaceEnv(_cfg(spatial_failure_increment=1.0), defects=())
    env.reset(seed=0)
    assert not env.step(1, agent_id="ground").action_failed
    assert env.step(5, agent_id="spatial").action_failed


def test_single_category_surface_does_not_crash_on_confusion_draw():
    surface = ComponentSurfaceSpec("one_class", "one_class", world_offset_x=10,
                                   target_categories=("crack",))
    env = BridgeSurfaceEnv(_cfg(extra_components=(surface,), confusion_probability=1.0, recall_scale=1),
                          defects=(SurfaceDefect("a", 0.3, 0.3, "crack", surface_id="one_class"),))
    env.reset(seed=0)
    result = env.step(4)
    assert len(result.detections) == 1
    assert result.detections[0].category == "crack"
