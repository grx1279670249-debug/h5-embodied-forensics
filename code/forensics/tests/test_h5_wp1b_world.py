import math

import numpy as np
import pytest
from scipy.special import log_ndtr

from forensics.inference.h5_progression_physics import p2_geometry, load_config, _column_probabilities
from forensics.scripts.run_progression_study import channel
from forensics.sim.h5_wp1b_survey import ImageSurvey, far_zone_quality, incidence_cos, angular_difference
from forensics.sim.h5_wp1b_world import WP1bWorldFactory, slip_at_demand, variant_hinge


Z = p2_geometry()
FAR_SEED = 361205072


def test_t15_three_dimensional_incidence_and_registered_coverage():
    survey = ImageSurvey(Z)
    assert len(survey.initial_poses)==8 and len(survey.relook_poses)==8
    world = WP1bWorldFactory(Z,'W1',channel()).draw(FAR_SEED)
    for pose in survey.initial_poses:
        cam = np.array([8.6*math.cos(math.radians(pose['azimuth_deg'])),
                        8.6*math.sin(math.radians(pose['azimuth_deg'])),pose['height_m']])
        expected = {}
        for z in Z:
            midpoint = (z.v0+z.v1)/2
            if (midpoint<2.9) != (pose['band']=='lower'):
                continue
            theta = (z.angle0+z.angle1)/2
            normal = np.array([math.cos(theta),math.sin(theta),0.])
            vector = cam - (normal*.6+np.array([0.,0.,midpoint]))
            cos = float(vector@normal/np.linalg.norm(vector))
            if cos > 0:
                expected[z.patch_id] = cos*.85
        records = world.observe_image(pose)
        assert {r['patch_id'] for r in records} == set(expected)
        qualities = [r['quality'] for r in records]
        assert any(v > .6 for v in qualities)
        for row in records:
            assert row['quality'] == pytest.approx(expected[row['patch_id']],abs=1e-13)
            if row['quality']<.3:
                assert row['report']=='unknown'
        cos_q = sorted((incidence_cos(z,pose,survey.params),far_zone_quality(z,pose,survey.params)) for z in Z)
        assert all(a[1]<=b[1]+1e-14 for a,b in zip(cos_q,cos_q[1:]))


def test_t17_surprise_uses_prior_before_record_and_costs_once_per_image():
    survey = ImageSurvey(Z)
    world = WP1bWorldFactory(Z,'W1',channel()).draw(FAR_SEED)
    class Belief:
        def __init__(self):
            self.applied = {}
            self.bearings = []
        def spall_probability(self, pid, mode):
            return .01 if pid not in self.applied else .2
        def apply_far_record(self,r):
            self.applied[r['patch_id']] = r['report']
        def apply_bearing_record(self,r):
            self.bearings.append(r)
    # A deterministic, all-seen sensor stress-tests triggering and near-duplicate target handling.
    class Instrument:
        def observe_image(self,pose):
            return [dict(row,report='seen' if row['quality']>=.3 else 'unknown')
                    for row in world.observe_image(pose)]
        def observe_bearing(self,*args):
            return world.observe_bearing(*args)
    acquired = survey.execute(Instrument(),Belief(),relook=True,bearing=True)
    repeat = survey.execute(Instrument(),Belief(),relook=True,bearing=True)
    assert acquired==repeat
    assert len(acquired['surprises'])>2
    assert len(acquired['relooks'])==2
    for r in acquired['relooks']:
        orig = survey.catalog.poses[r['original_image']]
        new = survey.catalog.poses[r['new_image']]
        assert angular_difference(orig['azimuth_deg'],new['azimuth_deg'])>=45
        assert survey.catalog.cosines[new['id'],r['patch_id']] > .5
        assert r['prior_spall'] < .05
    assert len(set(acquired['image_ids'])) == 10
    assert acquired['seconds']==33
    assert survey.execute(world,None)['seconds']==24


@pytest.mark.parametrize('axis,psi', [('L',0.),('T',math.pi/2)])
def test_t19_m8a_axes_recover_old_probabilities(axis,psi):
    sampler = WP1bWorldFactory(Z,'W5',None).sampler
    c = sampler.columns[0]
    z = np.array([-1.1,-.28,.21,.76])
    direct = np.full(len(z),'continuous')
    angle = np.full(len(z),psi)
    for mechanism,expected in zip(('B','Sprime'),_column_probabilities(Z,axis,z,sampler.params,0.)):
        h = np.zeros((len(z),len(Z)))
        for a,end in c.hinges:
            hazard,w,_,_,_ = variant_hinge(c,'continuous_azimuth',direct,z,angle,a,end,mechanism)
            h += hazard[:,None]*w
        np.testing.assert_allclose(-np.expm1(-h), expected,rtol=0,atol=1e-12)


def test_t19_m8b_integrated_hazard_and_support():
    sampler = WP1bWorldFactory(Z,'W6',None).sampler
    p,c = sampler.params,sampler.columns[0]
    z = np.array([-1.,-.2,.3,1.])
    for a,end in c.hinges:
        local = z+p['log_offset'][a]
        if a=='L':
            local = np.minimum(local, math.log(p['theta_cap']/p['theta_bb']['L']))
        for k in ('B','Sprime'):
            hazard,w,_,_,_ = variant_hinge(c,'exponential_height',np.full(len(z),'B'),z,None,a,end,k)
            beta = p['beta_bb'][a] if k=='B' else p['beta_sp']
            offset = 0 if k=='B' else math.log(p['kappa'])
            base = -log_ndtr(-(local+offset)/beta)
            np.testing.assert_allclose((hazard[:,None]*w).sum(axis=1),base,rtol=0,atol=1e-12)
            support = p['lp'][a]*(2.5 if k=='B' else 3.)
            outside = c.low>=support if end=='bottom' else c.high<=p['height']-support
            assert np.all(w[:,outside]==0)
            assert np.all(w>=0)


@pytest.mark.parametrize('setting',['W1','W2','W3','W4','W5','W6'])
def test_bearing_and_shape_nesting(setting):
    factory = WP1bWorldFactory(Z,setting,channel())
    world = factory.draw(FAR_SEED)
    private = world.private_snapshot()
    assert all((not c['b'] or c['s']) and (not c['e'] or c['s']) for c in world._cells.values())
    col = private['columns'][0]
    params = factory.sampler.params
    assert col['slip']==slip_at_demand(params,col['z'],direction=private['direction'],psi=private.get('azimuth_rad'))
    if setting in ('W3','W4'):
        assert not col['slip']
    if setting=='W5':
        assert 0 <= private['azimuth_rad'] < 2*math.pi
    r = world.observe_bearing('bearing-paired','P2_C1',.75)
    assert r == factory.draw(FAR_SEED).observe_bearing('bearing-paired','P2_C1',.75)
    assert world.observe_bearing('low','P2_C1',.2)['report']=='unknown'
    with pytest.raises(ValueError):
        world.observe_bearing('bearing-paired','P2_C1',.2)
