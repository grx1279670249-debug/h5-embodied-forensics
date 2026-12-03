"""Analytic public fixtures; no worlds, prior integration or remote calls."""
from types import SimpleNamespace
import math

import pytest

from forensics.sim.bridge_geometry import Frame, Solid, Surface
from forensics.sim.h5_bridge_surface_scope import classify_surface_point, audit_task_surface_scope


def fixture(*others):
    target = Surface('COLUMN:face', 'COLUMN', 'plane', Frame(), 1., 1., ('crack',))
    owner = Solid('COLUMN', 'COLUMN', 'box', Frame((.5, .5, -.5)), (1., 1., 1.))
    reference = Surface('REF:face', 'REF', 'plane', Frame((10., 0., 0.)), 1., 1., ('reference',))
    reference_solid = Solid('REF', 'REF', 'box', Frame((10.5, .5, -.5)), (1., 1., 1.))
    surfaces = {target.surface_id: target, reference.surface_id: reference}
    return SimpleNamespace(solids=(owner, reference_solid, *others), surface=surfaces.__getitem__), target


def test_exposed_point_is_independent_of_visibility_catalogue_or_hidden_state():
    g, s = fixture()
    before = classify_surface_point(g, s, [.5, .5])
    g.actions = {'all_views_blocked': True}
    g.private_truth = {'seed': 12345, 'damage_at_point': True}
    assert classify_surface_point(g, s, [.5, .5]) == before
    assert before['classification'] == 'external'
    assert before['other_solid_ids'] == []


def test_strict_overlap_exact_contact_and_tolerance_band_are_distinct():
    cover = Solid('TIE', 'TIE', 'box', Frame((.5, .5, 0.)), (.4, .4, .4))
    g, s = fixture(cover)
    assert classify_surface_point(g, s, [.5, .5])['inside_solid_ids'] == ['TIE']
    touching = Solid('TOUCH', 'TOUCH', 'box', Frame((.5, .5, .5)), (1., 1., 1.))
    g, s = fixture(touching)
    exact = classify_surface_point(g, s, [.5, .5])
    assert exact['classification'] == 'solid_contact_or_covered'
    assert exact['inside_solid_ids'] == [] and exact['contact_solid_ids'] == ['TOUCH']
    near = Solid('NEAR', 'NEAR', 'box', Frame((.5, .5, .5000005)), (1., 1., 1.))
    g, s = fixture(near)
    result = classify_surface_point(g, s, [.5, .5])
    assert result['classification'] == 'boundary_unknown' and result['boundary_solid_ids'] == ['NEAR']


def test_tangent_boundary_does_not_claim_outward_contact():
    neighbor = Solid('SIDE', 'SIDE', 'box', Frame((1.5, .5, 0.)), (1., 1., 1.))
    g, s = fixture(neighbor)
    result = classify_surface_point(g, s, [1., .5])
    assert result['classification'] == 'boundary_unknown'
    assert result['contact_solid_ids'] == []


def test_cylinder_and_prism_use_analytic_interiors_not_bounding_boxes():
    cylinder = Solid('ROUND', 'ROUND', 'cylinder', Frame((.5, .5, 0.)), (.2, .2, 1.))
    g, s = fixture(cylinder)
    assert classify_surface_point(g, s, [.5, .5])['classification'] == 'solid_contact_or_covered'
    assert classify_surface_point(g, s, [.69, .69])['classification'] == 'external'
    prism = Solid('PRISM', 'PRISM', 'prism', Frame((.5, .5, 0.)), (1., 1., 1.),
                  ((-.5, -.5), (.5, -.5), (0., .5)))
    g, s = fixture(prism)
    assert classify_surface_point(g, s, [.5, .5])['classification'] == 'solid_contact_or_covered'
    assert classify_surface_point(g, s, [.5, .9])['classification'] == 'external'


def test_surface_owner_and_coordinates_cannot_silently_fake_external_area():
    g, s = fixture()
    with pytest.raises(ValueError, match='outside registered'):
        classify_surface_point(g, s, [1.01, .5])
    with pytest.raises(ValueError, match='positive'):
        classify_surface_point(g, s, [.5, .5], tolerance_m=0)
    inward = Surface('COLUMN:wrong', 'COLUMN', 'plane', Frame((0., 0., -.5)), 1., 1., ('crack',))
    with pytest.raises(ValueError, match='inside its own'):
        classify_surface_point(g, inward, [.5, .5])


def test_rotated_owner_and_column_seam_have_consistent_metric_classification():
    owner = Solid('C', 'C', 'cylinder', Frame((0., 0., .5)), (.5, .5, 1.))
    shell = Surface('C:shell', 'C', 'cylinder', Frame(), math.pi, 1., ('crack',), .5)
    g = SimpleNamespace(solids=(owner,), surface=lambda _: shell)
    assert classify_surface_point(g, shell, [0., .5])['classification'] == 'external'
    assert classify_surface_point(g, shell, [math.pi, .5])['classification'] == 'external'
    rotation = ((0., 1., 0.), (0., 0., 1.), (1., 0., 0.))
    face = Surface('R:face', 'R', 'plane', Frame((0., 0., 0.), rotation), 1., 1., ('crack',))
    own = Solid('R', 'R', 'box', Frame((-.5, .5, .5)), (1., 1., 1.))
    cover = Solid('COVER', 'COVER', 'box', Frame((0., .5, .5)), (.2, .2, .2))
    g = SimpleNamespace(solids=(own, cover), surface=lambda _: face)
    assert classify_surface_point(g, face, [.5, .5])['inside_solid_ids'] == ['COVER']


def test_task_area_partition_is_conservative_and_shared_surface_is_counted_once():
    cover = Solid('COVER', 'COVER', 'box', Frame((.25, .5, 0.)), (.4, 1., 1.))
    g, s = fixture(cover)
    def task(tid, kind, points):
        patches = {str(i): dict(surface_id=s.surface_id, uv_m=uv, area_m2=1 / len(points))
                   for i, uv in enumerate(points)}
        return dict(task_id=tid, task_kind=kind, component_id=s.component_id, surface_id=s.surface_id,
                    patches=patches, full_scope_patch_ids=list(patches), reference_id='REF:face')
    registry = {'inventory:COLUMN': task('inventory:COLUMN', 'inventory', [[.25, .5], [.75, .5]]),
                'severe:COLUMN': task('severe:COLUMN', 'severe', [[.5, .5]])}
    audit = audit_task_surface_scope(g, registry)
    assert audit['task_count'] == 2 and audit['unique_target_surface_count'] == 1
    assert audit['physical_area_m2'] == pytest.approx(1.)
    assert audit['physical_area_by_class_m2']['solid_contact_or_covered'] == pytest.approx(.5)
    assert audit['physical_area_by_class_m2']['external'] == pytest.approx(.5)
    assert audit['reference_only_surface_ids'] == ['REF:face']
    assert all(math.fsum(t['area_by_class_m2'].values()) == pytest.approx(t['full_area_m2'])
               for t in audit['tasks'].values())
    assert audit['truth_filtering_performed'] is False
    registry['severe:COLUMN']['patches']['0']['area_m2'] = .9
    with pytest.raises(ValueError, match='grid area'):
        audit_task_surface_scope(g, registry)
