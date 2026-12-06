"""WP1b structural worlds and seed-bound image/bearing sensors.

The continuous-direction and exponential-height worlds preserve the old
hinge-level conditional damage probabilities at their specified demands.
Captured near readings use WP1's original persistent optical state and noise.
"""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
from scipy.special import log_ndtr

from forensics.inference.h5_progression_physics import derive_parameters, load_config
from forensics.sim.bridge_damage import rng_for
from forensics.sim.h5_progression_world import DIRECTIONS, WorldSampler, _calibrate, _local_z
from forensics.sim.h5_wp1b_survey import camera_catalog, parameters


VERSION = 'h5.wp1b.world.v1'
WORLD_SETTINGS = {
    'W1': (.20, 0., 'baseline', 'h00'),
    'W2': (.20, .20, 'baseline', 'h10'),
    'W3': (.25, 0., 'baseline', 'h01'),
    'W4': (.25, .20, 'baseline', 'h11'),
    'W5': (.20, 0., 'continuous_azimuth', None),
    'W6': (.20, 0., 'exponential_height', None),
}


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def _shared_world_mu():
    base = load_config('world')
    return _calibrate(base, derive_parameters(base))


def direction_amplitude(psi, axis):
    a = np.abs(np.cos(psi) if axis=='L' else np.sin(psi))
    # Exactly axis-aligned orientations have a zero orthogonal component.
    return np.where(a <= 4*np.finfo(float).eps, 0., a)


def slip_at_demand(params, z, *, direction=None, psi=None):
    if params['theta_cap'] is None:
        return False
    if psi is not None:
        amplitude = float(direction_amplitude(psi,'L'))
        if amplitude==0:
            return False
        z += math.log(amplitude)
    elif direction not in ('L','B'):
        return False
    uncapped = z + params['log_offset']['L']
    return bool(uncapped >= math.log(params['theta_cap']/params['theta_bb']['L']))


def variant_hinge(column, variant, direction, z, psi, axis, end, mechanism):
    """Conditional risk and normalized interval weights, before sampling hinge residuals."""
    p = column.params
    z = np.asarray(z,float)
    lp = p['lp'][axis]
    if variant=='continuous_azimuth':
        a = direction_amplitude(psi,axis)
        with np.errstate(divide='ignore'):
            projected = z + np.log(a)
        active = a > 0
    else:
        projected = z
        active = (direction == axis) | (direction == 'B')
    level = _local_z(projected,axis,p)
    is_b = mechanism=='B'
    beta = p['beta_bb'][axis] if is_b else p['beta_sp']
    standardized = (level+(0 if is_b else math.log(p['kappa'])))/beta
    hazard = np.where(active,-log_ndtr(-standardized),0.)
    if variant=='exponential_height':
        # Integrate exp(-x/Lp) over the portion inside the physical support,
        # retaining the WP1 convention of overlap / represented zone height.
        origin, sign = column.ranges[end]
        start = column.low-origin if sign==1 else origin-column.high
        finish = column.high-origin if sign==1 else origin-column.low
        cutoff = lp*(2.5 if is_b else 3.)
        lo = np.clip(start,0.,cutoff)
        hi = np.clip(finish,0.,cutoff)
        integral = np.exp(-lo/lp)*(-np.expm1(-(hi-lo)/lp))*lp
        w = integral/(column.high-column.low)*column.face[axis]
        weights = np.broadcast_to(w/w.sum(),(len(z),len(w)))
    elif variant=='continuous_azimuth':
        length = np.full(len(z),lp)
        if not is_b:
            k = p['kappa']
            stretch = np.clip(1+(k*np.exp(np.minimum(level,0))-1)/(k-1),1,2)
            length = np.minimum(lp*stretch,p['spall_max_length'])
        origin, sign = column.ranges[end]
        finish = origin + sign*length[:,None]
        low = np.maximum(column.low,np.minimum(origin,finish))
        high = np.minimum(column.high,np.maximum(origin,finish))
        face = .5*(1+np.cos(column.angle_sums-2*psi[:,None])*column.angle_sincs)
        raw = np.maximum(0.,high-low)/(column.high-column.low)*face
        weights = raw/raw.sum(axis=1,keepdims=True)
    else:
        raise ValueError('unknown model-form variant')
    return hazard, weights, standardized, active, beta


class _VariantSampler(WorldSampler):
    def __init__(self, zones, cfg, variant):
        super().__init__(zones,cfg)
        self.variant = variant
        for column in self.columns:
            a = np.array([v.angle0 for v in column.zones])
            b = np.array([v.angle1 for v in column.zones])
            column.angle_sums = a+b
            column.angle_sincs = np.sinc((b-a)/np.pi)

    def sample_batch(self, rng, count, *, audit=False):
        if type(count) is not int or count < 1 or (audit and count != 1):
            raise ValueError('invalid world sample size')
        if self.variant=='continuous_azimuth':
            psi = rng.uniform(0.,2*math.pi,count)
            direction = np.full(count,'continuous')
        else:
            psi = None
            prior = self.cfg['direction_prior']
            direction = rng.choice(DIRECTIONS,size=count,p=[prior[d] for d in DIRECTIONS])
        demand = rng.normal(self.mu,self.params['beta_demand'],count)
        outputs = []
        for column in self.columns:
            capacity = rng.normal(0.,self.params['beta_cap'],count)
            z = demand-capacity
            sites = {kind:np.zeros((count,len(column.zones)),bool) for kind in ('B','Sprime')}
            details = {}
            for axis,end in column.hinges:
                hinge = {}
                for kind in sites:
                    hazard,weight,standard,active,beta = variant_hinge(
                        column,self.variant,direction,z,psi,axis,end,kind)
                    residual = rng.standard_normal(count)
                    failed = active & (residual <= standard)
                    indices = np.flatnonzero(failed)
                    events = np.zeros_like(sites[kind])
                    if len(indices):
                        # Mark the first arrival, then independently thin the remaining
                        # Poisson intensity across the zone-weight vector.
                        w = weight[indices]
                        first = -log_ndtr(-residual[indices])
                        extra = np.maximum(0.,hazard[indices]-first)
                        hits = rng.random(w.shape) < -np.expm1(-extra[:,None]*w)
                        cdf = np.cumsum(w,axis=1)
                        cdf[:,-1] = 1
                        target = (rng.random(len(w))[:,None] >= cdf).sum(axis=1)
                        hits[np.arange(len(w)),target] = True
                        events[indices] = hits
                        sites[kind] |= events
                    if audit:
                        hinge[kind] = dict(active=bool(active[0]),failed=bool(failed[0]),
                            residual_log_drift=float(beta*residual[0]),
                            patches=[column.zones[j].patch_id for j in np.flatnonzero(events[0])])
                if audit:
                    hinge['S'] = hinge['B']['failed'] or hinge['Sprime']['failed']
                    details[axis+'_'+end] = hinge
            if audit and psi is not None:
                details['azimuth_rad'] = float(psi[0])
            b = sites['B']
            s = b | sites['Sprime']
            pe = self.cfg['exposure_probabilities']
            e = rng.random(b.shape) < np.where(b,pe['buckled'],np.where(s,pe['spall_only'],pe['intact']))
            outputs.append(dict(b=b,s=s,e=e,z=z,epsilon_c=capacity,hinges=details))
        return dict(direction=direction,log_demand=demand,columns=outputs)


class WP1bWorldFactory:
    """Construct once per worker/setting. Use only on generator-side paths."""
    def __init__(self,zones,setting,channel):
        if setting not in WORLD_SETTINGS:
            raise ValueError('unknown WP1b generating world')
        mu,junction,self.variant,self.true_hypothesis = WORLD_SETTINGS[setting]
        self.zones, self.channel, self.setting = tuple(zones),channel,setting
        cfg = load_config('world')
        cfg.update(bearing_mu_d=mu,junction_hazard_share=junction,mu_z=_shared_world_mu())
        self.sensor_params = parameters('world',None)
        self.catalog = camera_catalog(self.zones,self.sensor_params)
        self.sampler = (WorldSampler(self.zones,cfg) if self.variant=='baseline' else
                        _VariantSampler(self.zones,cfg,self.variant))
        self.config_hash = _digest(dict(mechanics=cfg,sensor=self.sensor_params,variant=self.variant))

    def draw(self,seed):
        raw = self.sampler.draw(seed,self.channel)
        truth = raw._private
        psi = None
        if self.variant=='continuous_azimuth':
            psi = truth['columns'][0]['hinges']['azimuth_rad']
            truth['azimuth_rad'] = psi
            truth['theta'] = {d: float(th*math.exp(truth['log_demand'])*direction_amplitude(psi,d))
                              for d,th in self.sampler.params['theta_reference'].items()}
        for col in truth['columns']:
            col['slip'] = slip_at_demand(self.sampler.params,col['z'],direction=truth['direction'],psi=psi)
        truth.update(generator_setting=self.setting,model_form=self.variant,true_hypothesis=self.true_hypothesis,
                     wp1b_config_sha256=self.config_hash)
        return WP1bWorld(raw,self.catalog,self.sensor_params)


class WP1bWorld:
    """Realized world. The policy receives only the newly acquired public reports."""
    def __init__(self,raw,catalog,params):
        self.raw, self.catalog, self.params = raw,catalog,params
        self._cells, self._private, self._seed = raw._cells,raw._private,raw._seed
        self._images, self._bearings = {}, {}
        self._slip = {c['column_id']:c['slip'] for c in self._private['columns']}

    @classmethod
    def from_agent(cls,raw,zones,agent_cfg):
        params = parameters('agent',agent_cfg)
        return cls(raw,camera_catalog(zones,params),params)

    def private_snapshot(self):
        return self.raw.private_snapshot()

    def observe_far(self,capture,patch,quality):
        return self.raw.observe_far(capture,patch,quality)

    def observe_near(self,capture,patch,recipe):
        return self.raw.observe_near(capture,patch,recipe)

    def _reading(self,quality,truth,detection,false_alarm,uniform):
        if not math.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError('quality must be finite in [0,1]')
        if quality < .3:
            return 'unknown'
        sensitivity = .50+(detection-.50)*min(1.,(quality-.30)/.30)
        return 'seen' if uniform < (sensitivity if truth else false_alarm) else 'not_seen'

    def observe_image(self,pose,image_id=None):
        name = pose['id']
        if name not in self.catalog.poses or pose != self.catalog.poses[name]:
            raise ValueError('unregistered camera pose')
        image_id = name if image_id is None else image_id
        if not isinstance(image_id,str) or not image_id or image_id in self._bearings:
            raise ValueError('invalid image identity')
        if image_id in self._images:
            old,records = self._images[image_id]
            if old != name:
                raise ValueError('same image registered to different poses')
            return deepcopy(records)
        records = []
        for patch in self.catalog.coverage[name]:
            q = self.catalog.qualities[name,patch]
            u = rng_for(self._seed,VERSION,'image',name,image_id,patch).random()
            report = self._reading(q,self._cells[patch]['s'],self.params['far_detection'],
                                   self.params['far_false_alarm'],u)
            records.append(dict(schema='far_spall.v2',capture_id=image_id+'|'+patch,image_id=image_id,
                                pose=dict(pose),patch_id=patch,quality=q,report=report))
        self._images[image_id] = (name,records)
        return deepcopy(records)

    def observe_bearing(self,capture,column,quality=.75):
        if not isinstance(capture,str) or not capture or capture in self._images or column not in self._slip:
            raise ValueError('invalid bearing capture or column')
        if capture in self._bearings:
            old=self._bearings[capture]
            if (old['column_id'],old['quality']) != (column,quality):
                raise ValueError('conflicting bearing capture')
            return dict(old)
        u = rng_for(self._seed,VERSION,'bearing',column,capture).random()
        report = self._reading(quality,self._slip[column],self.params['bearing_detection'],
                               self.params['bearing_false_alarm'],u)
        out = dict(schema='bearing_slip.v1',capture_id=capture,column_id=column,quality=quality,report=report)
        self._bearings[capture] = out
        return dict(out)
