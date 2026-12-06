"""Public flexural damage model for a circular spiral column.

Berry & Eberhard (PEER 2003/18; 2005 buckling equation) use drift fractions
here, lengths in metres and steel strengths in MPa. The supplied P2 lengths
use nominal longitudinal yield strength in the Priestley plastic-hinge term.
The random demand coordinate is relative to each direction's *reference*
capacity. Both direction components in B share that normalized amplitude.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, roots_hermitenorm, roots_legendre

from forensics.engineering.p2_column import load_p2_column_engineering
from forensics.sim.bridge_reference import build_drawing_bridge
from forensics.sim.bridge_scope import full_column_partitions

VERSION = 'h5.progression.v1'
CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs' / 'progression'
DIRECTIONS = ('T', 'B', 'L')


def load_config(role='agent'):
    if role not in ('agent', 'world'):
        raise ValueError('role must be agent or world')
    cfg = json.loads((CONFIG_DIR / f'p2_{role}.json').read_text(encoding='utf-8'))
    if cfg['schema_version'] != VERSION or cfg['role'] != role:
        raise ValueError('progression configuration role or schema disagrees with its file')
    return cfg


@dataclass(frozen=True)
class Zone:
    patch_id: str
    column_id: str
    v0: float
    v1: float
    angle0: float
    angle1: float
    area: float

    def __post_init__(self):
        values = (self.v0, self.v1, self.angle0, self.angle1, self.area)
        if (not self.patch_id or not self.column_id or not all(map(math.isfinite, values))
                or not 0 <= self.v0 < self.v1 or not self.angle0 < self.angle1 or self.area <= 0):
            raise ValueError('invalid represented column zone')


@lru_cache(maxsize=1)
def _bridge():
    return build_drawing_bridge()


def p2_geometry(columns=('P2_C1',)):
    """Read the existing public P2 region cuts and subdivide each rectangle 3×3."""
    columns = tuple(columns)
    if len(columns) != len(set(columns)) or not columns or set(columns) - {'P2_C1', 'P2_C2'}:
        raise ValueError('distinct registered P2 columns required')
    bridge = _bridge()
    result = []
    for column in columns:
        surface = bridge.surface(column + ':shell')
        for k, (u0, u1, v0, v1) in enumerate(full_column_partitions(surface, bridge.config)):
            du, dv = (u1 - u0) / 3, (v1 - v0) / 3
            for j in range(3):
                for i in range(3):
                    pid = surface.surface_id + f':r{k:02d}:s{j}_{i}'
                    result.append(Zone(pid, column, v0+j*dv, v0+(j+1)*dv,
                                       (u0+i*du)/surface.radius, (u0+(i+1)*du)/surface.radius, du*dv))
    return tuple(sorted(result, key=lambda p: p.patch_id))


def _bearing_cap(cfg):
    if not cfg['longitudinal_cap']:
        return None
    force = cfg['bearing_mu_d'] * cfg['bearing_reaction_kn']
    fn, fo = cfg['column_nominal_force_kn'], cfg['column_overstrength_force_kn']
    dy, ductility = cfg['yield_drift'], cfg['overstrength_ductility']
    if not (0 < fn < fo and force > 0 and dy > 0 and ductility >= 1):
        raise ValueError('invalid sliding bearing / column force inputs')
    if force >= fo:
        return None
    if force <= fn:
        return dy * force / fn
    return dy * (1 + (force - fn) / (fo - fn) * (ductility - 1))


def derive_parameters(cfg):
    """Public mechanics only. An optional specimen supplies its own cantilever and materials."""
    if cfg['schema_version'] != VERSION or cfg['role'] not in ('agent', 'world'):
        raise ValueError('invalid progression schema or role')
    if cfg['bearing_evidence']:
        detection = cfg.get('bearing_detection')
        false_alarm = cfg.get('bearing_false_alarm')
        if (type(detection) not in (float, int) or type(false_alarm) not in (float, int)
                or not 0 < false_alarm < .5 <= detection < 1):
            raise ValueError('bearing evidence requires valid detection and false-alarm rates')
    if any(cfg[key] for key in ('residual_drift_evidence', 'tie_beam_evidence')):
        raise ValueError('the optional evidence channel requires a calibrated observation model')
    direction_prior = cfg['direction_prior']
    if (set(direction_prior) != set(DIRECTIONS) or any(not 0 <= w <= 1 for w in direction_prior.values())
            or not math.isclose(sum(direction_prior.values()), 1, rel_tol=0, abs_tol=1e-12)):
        raise ValueError('direction probabilities must sum to one')
    specimen = cfg.get('specimen')
    if specimen is None:
        # Restrict the profile reference to the registered public input, including on inference paths.
        if cfg['p2_column_engineering'] != '../buckling/p2_column_engineering.json':
            raise ValueError('unknown P2 engineering profile')
        path = CONFIG_DIR / cfg['p2_column_engineering']
        p = load_p2_column_engineering(_bridge(), path)
        section, bars = p['section'], p['reinforcement']
        height, diameter = section['clear_height_m'], section['diameter_m']
        rho_s = section['volumetric_spiral_ratio']
        fc, fys = cfg['expected_concrete_strength_mpa'], cfg['expected_steel_yield_mpa']
        fyl = cfg['nominal_longitudinal_yield_mpa']
        axial = p['derived']['axial_force_kn'] / (1000 * p['derived']['gross_area_m2'] * fc)
        db, pitch = bars['longitudinal_bar_diameter_mm'], bars['spiral_pitch_mm']
        reference_span = {'T': height/2, 'L': cfg['longitudinal_span_m']}
        spans = {**reference_span, 'T': cfg['transverse_span_m']}
        bridge = _bridge().config
        mid = max(bridge.tie_beam_levels_m) - bridge.column_bottom_m
        tie = [mid - bridge.tie_beam_height_m/2, mid + bridge.tie_beam_height_m/2]
        max_spall = min(tie[0], height - tie[1])/2
        profile_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        height, diameter = specimen['height_m'], specimen['diameter_m']
        axial, rho_s = specimen['axial_ratio'], specimen['spiral_ratio']
        fc, fys = specimen['concrete_strength_mpa'], specimen['spiral_yield_mpa']
        fyl, db = specimen['longitudinal_yield_mpa'], specimen['bar_diameter_mm']
        pitch = specimen['spiral_pitch_mm']
        reference_span = spans = dict.fromkeys(('T', 'L'), specimen['shear_span_m'])
        if cfg['longitudinal_cap'] or cfg['junction_hazard_share'] != 0:
            raise ValueError('test cantilever requires its own free end and no P2 bearing or tie')
        tie, max_spall, profile_hash = [], height/2, None

    factors = (height, diameter, fc, fys, fyl, db, pitch, *spans.values(),
               cfg['capacity_median_scale'], cfg['capacity_dispersion_scale'], cfg['hinge_length_scale'])
    if (not all(math.isfinite(x) and x > 0 for x in factors) or not 0 <= axial < 1
            or not 0 <= rho_s < 1 or not 0 <= cfg['junction_hazard_share'] <= 1):
        raise ValueError('invalid specimen or engineering factors')
    rho_eff = rho_s * fys / fc
    ke = 150 if pitch / db <= 6 else 0
    conf = 0.0325 * (1 + ke * rho_eff * db / (1000*diameter))
    kappa = conf / 0.016
    theta_ref, bb, sp, lp, offset = {}, {}, {}, {}, {}
    for d, span in spans.items():
        scale = (1 - axial) * (1 + span / (10*diameter)) * cfg['capacity_median_scale']
        sp[d], bb[d] = 0.016*scale, conf*scale
        theta_ref[d] = conf * (1 - axial) * (1 + reference_span[d] / (10*diameter))
        offset[d] = math.log(theta_ref[d] / bb[d])
        lp[d] = (0.08 * span + 0.022 * fyl * db / 1000) * cfg['hinge_length_scale']
    dispersion = cfg['capacity_dispersion_scale']
    cap = cfg['beta_cap'] * dispersion
    def residual(total):
        if not math.isfinite(total) or not 0 < cfg['beta_cap'] < total or not cfg['beta_demand'] > 0:
            raise ValueError('dispersions must permit a positive residual variance')
        return dispersion * math.sqrt(total**2 - cfg['beta_cap']**2)
    return dict(height=height, diameter=diameter, tie_bounds=tie, spall_max_length=max_spall,
                theta_reference=theta_ref, theta_bb=bb, theta_sp=sp, lp=lp, kappa=kappa,
                theta_cap=_bearing_cap(cfg), beta_bb={d:residual(cfg['beta_total_bb'][d]) for d in spans},
                beta_sp=residual(cfg['beta_total_sp']), beta_cap=cap, beta_demand=cfg['beta_demand'],
                log_offset=offset, axial_ratio=axial, rho_eff=rho_eff, ke=ke, spans_m=spans,
                p2_column_engineering_sha256=profile_hash, cantilever_only=specimen is not None)


def mismatch_config(cfg, case, value):
    """Make an independent variant. Freeze mu_z from the matched law before changing a capacity."""
    grid = {'M1': ('capacity_median_scale', (.70,.85,1.15,1.30)),
            'M2': ('capacity_dispersion_scale', (.7,1.4)),
            'M3': ('hinge_length_scale', (.7,1.3)), 'M4': ('transverse_span_m', (2.9,4.5)),
            'M5': ('junction_hazard_share', (0,.20)), 'M6': ('bearing_mu_d', (.20,.25))}
    result = deepcopy(cfg)
    if case == 'M7':
        if value not in (None, 'transverse', (.60,.25,.15)):
            raise ValueError('unknown direction-prior mismatch')
        result['direction_prior'] = dict(zip(DIRECTIONS, (.60,.25,.15)))
    elif case in grid and value in grid[case][1]:
        result[grid[case][0]] = value
    else:
        raise ValueError('unknown progression mismatch or level')
    if result['mu_z'] is None:
        result['mu_z'] = calibrate_mu(cfg, derive_parameters(cfg))
    return result


def _effective_z(z, d, params):
    effective = z + params['log_offset'][d]
    if d == 'L' and params['theta_cap'] is not None:
        return np.minimum(effective, math.log(params['theta_cap'] / params['theta_bb']['L']))
    return effective


def _total_hazard(z, d, params):
    return -log_ndtr(-_effective_z(z, d, params) / params['beta_bb'][d])


def _gh_rule(order):
    if type(order) is not int or not 2 <= order <= 350:
        raise ValueError('quadrature order must be an integer in [2,350]')
    x, w = roots_hermitenorm(order)
    return x, w/w.sum()


def calibrate_mu(cfg, params=None):
    """Set the no-evidence probability of at least one B in each matched column."""
    if cfg['mu_z'] is not None:
        mu = float(cfg['mu_z'])
        if not math.isfinite(mu):
            raise ValueError('mu_z must be finite')
        return mu
    if params is None:
        params = derive_parameters(cfg)
    order = cfg['quad_order']
    x, w = _gh_rule(order)
    sigma = math.hypot(params['beta_demand'], params['beta_cap'])
    t_hinges = 1 if params['cantilever_only'] else 2
    target = cfg['target_column_any']
    prior = cfg['direction_prior']
    def error(mu):
        if cfg['quad_rule'] in ('split_legendre', 'geometry_aware'):
            z, weights = _split_normal(mu, sigma, _breakpoints((), params), order)
        else:
            z, weights = mu + sigma*x, w
        ht = t_hinges * _total_hazard(z, 'T', params)
        hl = _total_hazard(z, 'L', params)
        any_b = sum(prior[d] * -np.expm1(-h) for d, h in zip(DIRECTIONS, (ht, ht+hl, hl)))
        return weights @ any_b - target
    if not 0 < target < 1 or error(-16) * error(16) >= 0:
        raise ValueError('target whole-column risk is unattainable under these directions and bearing cap')
    return float(brentq(error, -16, 16, xtol=3e-15))


def _hinges(params):
    yield 'T', 0., 1
    if not params['cantilever_only']:
        yield 'T', params['height'], -1
    yield 'L', 0., 1


def _breakpoints(zones, params):
    """Latent demand where sliding or the moving spall boundary changes regime."""
    points = set()
    if params['theta_cap'] is not None:
        points.add(math.log(params['theta_cap'] / params['theta_bb']['L']) - params['log_offset']['L'])
    k = params['kappa']
    for d, origin, sign in _hinges(params):
        lp = params['lp'][d]
        lengths = {lp, min(2*lp, params['spall_max_length'])}
        for row in zones:
            lengths.update(sign*(v-origin) for v in (row.v0,row.v1))
        for length in lengths:
            if lp <= length <= min(2*lp, params['spall_max_length']):
                points.add(math.log((1 + (length/lp-1)*(k-1))/k) - params['log_offset'][d])
    return points


def _split_normal(mu, sigma, points, order):
    # A high-precision cross-check for the clipped hazard and piecewise-linear footprints.
    # The omitted two-sided normal mass is below 4e-33.
    raw_x, raw_w = roots_legendre(order)
    lo, hi = mu-12*sigma, mu+12*sigma
    cuts = [lo, *sorted(p for p in points if lo < p < hi), hi]
    nodes, weights = [], []
    for a,b in zip(cuts, cuts[1:]):
        scale = (b-a)/2
        z = scale*raw_x + (a+b)/2
        w = scale*raw_w * np.exp(-.5*((z-mu)/sigma)**2) / (sigma*math.sqrt(2*math.pi))
        nodes.append(z)
        weights.append(w)
    w = np.concatenate(weights)
    return np.concatenate(nodes), w/w.sum()


def hinge_weights(zones, d, origin, sign, length):
    """One normalized overlap vector per hinge length; weights share its total hazard."""
    lo, hi, a, b = np.array([(p.v0,p.v1,p.angle0,p.angle1) for p in zones]).T
    mean_cos2 = 0.5 + (np.sin(2*b)-np.sin(2*a)) / (4*(b-a))
    face = np.clip(mean_cos2 if d == 'L' else 1-mean_cos2, 0, 1)
    end = origin + sign*np.atleast_1d(length)[:,None]
    overlap = np.maximum(0., np.minimum(hi,np.maximum(end,origin))-np.maximum(lo,np.minimum(end,origin)))
    scores = overlap / (hi-lo) * face
    totals = scores.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError('zone grid does not represent an active hinge')
    return scores / totals


def _column_probabilities(zones, phi, z, params, share):
    kappa = params['kappa']
    hb = np.zeros((len(z), len(zones)))
    hs = np.zeros_like(hb)
    for d, origin, sign in _hinges(params):
        if phi != 'B' and phi != d:
            continue
        ze = _effective_z(z, d, params)
        lp = params['lp'][d]
        wb = hinge_weights(zones, d, origin, sign, lp)
        if share and d == 'T':
            junction = params['tie_bounds'][0 if sign==1 else 1]
            wj = hinge_weights(zones, d, junction, -sign, lp)
            wb = (1-share)*wb + share*wj
        extent = lp * np.clip(1 + (kappa*np.exp(np.minimum(ze,0))-1)/(kappa-1), 1, 2)
        ws = hinge_weights(zones, d, origin, sign, np.minimum(extent, params['spall_max_length']))
        hb += -log_ndtr(-ze / params['beta_bb'][d])[:,None] * wb
        hs += -log_ndtr(-(ze + math.log(kappa)) / params['beta_sp'])[:,None] * ws
    return -np.expm1(-hb), -np.expm1(-hs)


@dataclass(frozen=True)
class NodeTable:
    patch_ids: tuple
    areas: np.ndarray
    p_B: np.ndarray
    p_Sprime: np.ndarray
    log_weights: np.ndarray
    direction: np.ndarray
    z: np.ndarray
    column_ids: tuple
    patch_column: np.ndarray
    mu_z: float
    node_hash: str
    cfg: dict
    params: dict
    geometry: tuple


def build_node_table(geometry, cfg):
    """Marginalize direction, shared pier drift and independent local column capacities."""
    params = derive_parameters(cfg)
    zones = sorted(geometry, key=lambda row: row.patch_id)
    ids = tuple(p.patch_id for p in zones)
    columns = tuple(sorted({p.column_id for p in zones}))
    if len(ids) != len(set(ids)) or not 1 <= len(columns) <= 2:
        raise ValueError('unique patches for one column or one two-column pier required')
    if any(p.v1 > params['height'] + 1e-10 for p in zones):
        raise ValueError('zone extends above the column')
    sigma = math.hypot(params['beta_demand'], params['beta_cap'])
    mu = calibrate_mu(cfg, params)
    rule, order = cfg['quad_rule'], cfg['quad_order']
    if rule == 'geometry_aware':
        rule = 'split_legendre' if len(columns) == 1 else 'gauss_hermite'
    if rule == 'gauss_hermite':
        x, w = _gh_rule(order)
        if len(columns) == 1:
            z, weights = (mu+sigma*x)[:,None], w
        else:
            rho = (params['beta_demand']/sigma)**2
            x1, x2 = np.meshgrid(x, x, indexing='ij')
            # Use the symmetric square root. Swapping identical columns then
            # only permutes equal-weight nodes, including at finite order.
            a = math.sqrt((1+math.sqrt(1-rho*rho))/2)
            b = rho/(2*a)
            normalized = np.stack([a*x1+b*x2, b*x1+a*x2], axis=-1)
            z = mu + sigma*normalized.reshape(-1,2)
            weights = np.outer(w,w).ravel()
    elif rule == 'split_legendre' and len(columns) == 1:
        values, weights = _split_normal(mu, sigma, _breakpoints(zones,params), order)
        z = values[:,None]
    else:
        raise ValueError('select Gauss–Hermite for paired columns or a supported single-column rule')
    column_index = np.array([columns.index(row.column_id) for row in zones])
    bb, sp, logw, directions = [], [], [], []
    for phi in DIRECTIONS:
        prob = cfg['direction_prior'][phi]
        if not prob:
            continue
        hbb = np.zeros((len(z),len(zones)))
        hsp = np.zeros_like(hbb)
        for c, cid in enumerate(columns):
            subset = [row for row in zones if row.column_id == cid]
            hbb[:,column_index==c], hsp[:,column_index==c] = _column_probabilities(
                subset, phi, z[:,c], params, cfg['junction_hazard_share'])
        bb.append(hbb)
        sp.append(hsp)
        logw.append(np.log(weights)+math.log(prob))
        directions.extend([phi]*len(weights))
    p_bb, p_sp = np.concatenate(bb), np.concatenate(sp)
    log_weights = np.concatenate(logw)
    demands = np.tile(z,(len(bb),1))
    areas = np.array([p.area for p in zones])
    digest = hashlib.sha256()
    digest.update(json.dumps([ids,columns,directions],ensure_ascii=False).encode())
    for array in (column_index,areas,p_bb,p_sp,log_weights,demands):
        digest.update(np.ascontiguousarray(array,dtype='<f8').tobytes())
    return NodeTable(ids, areas, p_bb, p_sp, log_weights, np.array(directions), demands,
                     columns, column_index, mu, digest.hexdigest(), deepcopy(cfg), params, tuple(zones))
