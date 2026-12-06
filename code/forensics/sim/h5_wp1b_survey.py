"""WP1b camera registration and active survey using only public geometry and acquired observations."""
from functools import lru_cache
import json
import math
from pathlib import Path


CONFIGS = Path(__file__).resolve().parents[1] / 'configs' / 'progression'


@lru_cache(maxsize=2)
def _sensor_text(role):
    if role not in ('agent', 'world'):
        raise ValueError('unknown sensor configuration role')
    return (CONFIGS / f'wp1b_{role}_sensors.json').read_text(encoding='utf-8')


def load_sensor_config(role):
    cfg = json.loads(_sensor_text(role))
    if cfg['schema'] != 'h5.wp1b.sensors.v1' or cfg['role'] != role:
        raise ValueError('sensor file is not bound to its declared role')
    return cfg


def parameters(role, supplied):
    """A mechanical config may be supplied without implicitly changing the optics."""
    cfg = load_sensor_config(role)
    if supplied:
        if supplied.get('role', role) != role:
            raise ValueError('cross-role sensor settings')
        cfg.update({k: supplied[k] for k in cfg if k in supplied and k not in ('role', 'schema')})
    rates = ('q0', 'far_detection', 'far_false_alarm', 'bearing_detection',
             'bearing_false_alarm', 'bearing_quality', 'surprise_threshold')
    if (any(not 0 <= cfg[k] <= 1 for k in rates) or not 0 < cfg['band_boundary_m'] < cfg['height_m']
            or min(cfg['diameter_m'], cfg['distance_m'], cfg['image_seconds']) <= 0
            or cfg['relook_limit'] not in (0,1,2)):
        raise ValueError('invalid WP1b survey parameters')
    return cfg


def angular_difference(deg1, deg2):
    return abs(math.remainder(deg1 - deg2, 360.))


def incidence_cos(zone, pose, params):
    theta = (zone.angle0+zone.angle1)/2
    delta = theta - math.radians(pose['azimuth_deg'])
    radius = params['diameter_m']/2
    radial = radius + pose['distance_m']
    axial = pose['height_m'] - (zone.v0+zone.v1)/2
    dot = radial*math.cos(delta)-radius
    norm = math.sqrt(radial**2 + radius**2 - 2*radial*radius*math.cos(delta) + axial**2)
    return max(-1., min(1., dot/norm))


def far_zone_quality(zone, pose, params):
    return params['q0']*max(0., incidence_cos(zone,pose,params))


class _CameraCatalog:
    def __init__(self, zones, diameter, height, boundary, distance, q0):
        geometry = dict(diameter_m=diameter, q0=q0)
        self.survey, self.relooks = [], []
        self.poses, self.coverage, self.qualities, self.cosines = {}, {}, {}, {}
        self.columns = tuple(sorted({z.column_id for z in zones}))
        for column in self.columns:
            for azimuth in range(0,360,45):
                for band, h in (('lower',boundary/2), ('upper',(boundary+height)/2)):
                    name = f'{column}-az{azimuth:03d}-{band}'
                    pose = dict(id=name, azimuth_deg=float(azimuth), height_m=h, distance_m=distance,
                                band=band,column_id=column)
                    (self.survey if azimuth%90==0 else self.relooks).append(pose)
                    self.poses[name] = pose
                    image = []
                    for zone in zones:
                        if zone.column_id != column or (zone.v0+zone.v1 < 2*boundary) != (band=='lower'):
                            continue
                        cosine = incidence_cos(zone,pose,geometry)
                        if cosine <= 0.:
                            continue
                        key = (name,zone.patch_id)
                        self.cosines[key] = cosine
                        self.qualities[key] = q0*cosine
                        image.append(zone.patch_id)
                    self.coverage[name] = tuple(sorted(image))


@lru_cache(maxsize=16)
def _catalog(zones, diameter, height, boundary, distance, q0):
    return _CameraCatalog(zones,diameter,height,boundary,distance,q0)


def camera_catalog(zones, params):
    return _catalog(tuple(zones), *(params[k] for k in
                    ('diameter_m','height_m','band_boundary_m','distance_m','q0')))


class ImageSurvey:
    """Camera policy. The world argument is consumed only through its acquired sensor calls."""
    def __init__(self, zones, agent_cfg=None):
        self.params = parameters('agent',agent_cfg)
        self.catalog = camera_catalog(zones,self.params)
        self.initial_poses = tuple(self.catalog.survey)
        self.relook_poses = tuple(self.catalog.relooks)

    def agent_records(self, records):
        output = []
        for row in records:
            key = (row['pose']['id'],row['patch_id'])
            if key not in self.catalog.qualities or row['pose'] != self.catalog.poses[key[0]]:
                raise ValueError('far report outside public camera registration')
            q = self.catalog.qualities[key]
            output.append(dict(row,quality=q))
        return output

    def select_relooks(self, surprises):
        """Select distinct new images on eligible targets using pre-observation probabilities."""
        chosen, used_zones, used_images, by_column = [], set(), set(), {}
        for item in sorted(surprises, key=lambda s:(s['prior_spall'],s['patch_id'],s['image_id'])):
            target, original = item['patch_id'], self.catalog.poses[item['image_id']]
            column = original['column_id']
            if target in used_zones or by_column.get(column,0) >= self.params['relook_limit']:
                continue
            candidates = []
            for pose in self.relook_poses:
                key = (pose['id'],target)
                if (pose['id'] in used_images or angular_difference(
                        pose['azimuth_deg'],original['azimuth_deg']) < 45.
                        or self.catalog.cosines.get(key,0.) <= .5):
                    continue
                candidates.append((-self.catalog.qualities[key],pose['id']))
            if not candidates:
                continue
            _, name = min(candidates)
            chosen.append(dict(item, original_image=item['image_id'], new_image=name))
            used_images.add(name)
            used_zones.add(target)
            by_column[column] = by_column.get(column,0)+1
        return chosen

    def execute(self, world, belief=None, *, relook=False, bearing=False, mode='adaptive'):
        if belief is None and (relook or bearing):
            raise ValueError('active survey requires an agent belief')
        images, records, surprising, bearings = [], [], [], []
        def acquire(pose, allow_trigger):
            images.append(pose['id'])
            rows = self.agent_records(world.observe_image(pose))
            records.extend(rows)
            if belief is None:
                return
            for row in rows:
                if allow_trigger and row['report']=='seen' and row['quality'] >= .3:
                    prior = belief.spall_probability(row['patch_id'],mode=mode)
                    if prior < self.params['surprise_threshold']:
                        surprising.append(dict(prior_spall=float(prior), patch_id=row['patch_id'],
                                               image_id=row['image_id'], capture_id=row['capture_id']))
                belief.apply_far_record(row)
        for pose in self.initial_poses:
            acquire(pose,relook)
        selected = self.select_relooks(surprising) if relook else []
        for item in selected:
            acquire(self.catalog.poses[item['new_image']],False)
        if bearing:
            for column in self.catalog.columns:
                row = world.observe_bearing(f'bearing-{column}',column,self.params['bearing_quality'])
                belief.apply_bearing_record(row)
                bearings.append(row)
        return dict(image_ids=images,records=records,bearing_records=bearings,surprises=surprising,
                    relooks=selected, seconds=(len(images)+len(bearings))*self.params['image_seconds'])
