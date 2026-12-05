import pytest

from forensics.inference.h5_progression_physics import load_config, p2_geometry
from forensics.sim.h5_progression_world import WorldSampler


def test_private_service_binds_one_observation_to_each_physical_capture():
    geo = p2_geometry()
    world = WorldSampler(geo, load_config("world")).draw(20261205)
    first = world.observe_far("capture", geo[0].patch_id, .8)
    assert world.observe_far("capture", geo[0].patch_id, .8) == first
    with pytest.raises(ValueError, match="physical capture"):
        world.observe_far("capture", geo[1].patch_id, .8)
    with pytest.raises(ValueError, match="physical capture"):
        world.observe_near("capture", geo[0].patch_id, ("us", 1., (0,0,0)))
    assert world.observe_far("capture", geo[0].patch_id, .8) == first
