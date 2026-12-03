"""Conservative acceleration must retain the original analytic collision result."""
import math
import random

import pytest

from forensics.sim.bridge_geometry import BridgeGeometry, BridgeConfig, Frame, Solid
from forensics.sim.bridge_reference import build_drawing_bridge


def exhaustive(geometry,a,b,margin,navigation):
    return any(s.intersects(a,b,margin=margin,open_ends=not navigation) for s in geometry.solids)


def test_full_bridge_rays_and_navigation_match_exhaustive_analytic_checks():
    geometry=build_drawing_bridge();rng=random.Random(937)
    for i in range(160):
        a=(rng.uniform(-2,82),rng.uniform(-9,9),rng.uniform(-1,10))
        b=(rng.uniform(-2,82),rng.uniform(-9,9),rng.uniform(-1,10))
        margin=(0.,.2,.45)[i%3];navigation=bool(i%2)
        assert geometry.blocked(a,b,margin=margin,navigation=navigation)==exhaustive(geometry,a,b,margin,navigation)


def test_rotated_bounds_and_boundary_contacts_do_not_drop_intersections():
    c=math.sqrt(.5);frame=Frame((1.,2.,3.),((c,c,0.),(-c,c,0.),(0.,0.,1.)))
    solids=(Solid('box','box','box',frame,(2.,3.,1.)),
        Solid('cylinder','cylinder','cylinder',frame,(1.,1.,4.)),
        Solid('prism','prism','prism',frame,(2.,2.,2.),((-1.,-1.),(1.,-1.),(0.,1.))))
    geometry=BridgeGeometry(BridgeConfig(),solids,(),())
    rng=random.Random(10)
    points=[frame.world((x,y,z)) for x in (-1.,0.,1.) for y in (-1.,0.,1.) for z in (-2.,0.,2.)]
    points += [(rng.uniform(-2,4),rng.uniform(-2,5),rng.uniform(0,6)) for _ in range(90)]
    for i,a in enumerate(points):
        for b in (a,points[(i+17)%len(points)]):
            for margin in (0.,.3):
                for navigation in (False,True):
                    assert geometry.blocked(a,b,margin=margin,navigation=navigation)==exhaustive(geometry,a,b,margin,navigation)


def test_invalid_collision_margin_still_rejected():
    geometry=build_drawing_bridge()
    for margin in (-1.,float('nan')):
        with pytest.raises(ValueError):geometry.blocked((1000.,0.,0.),(1001.,0.,0.),margin=margin)
