"""Three reproducible T10 scenarios and T5 direction diagnostics on the public P2 grid."""
import hashlib
import json
import math

import numpy as np

from forensics.inference.h5_progression_physics import build_node_table, load_config, p2_geometry
from forensics.inference.h5_progression_prior import ProgressionPriorTrust


def cardinal_pair(zones, end, axis):
    edge = min(z.v0 for z in zones) if end == 'bottom' else max(z.v1 for z in zones)
    candidates = [z for z in zones if abs((z.v0 if end == 'bottom' else z.v1) - edge) < 1e-8]
    targets = (0., math.pi) if axis == 'x' else (math.pi/2, 3*math.pi/2)
    def key(z, angle):
        distance = abs(math.remainder((z.angle0 + z.angle1)/2 - angle, 2*math.pi))
        return round(distance, 12), z.patch_id
    return [min(candidates, key=lambda z: key(z, angle)).patch_id for angle in targets]


def _scene(table, rows, report_ids):
    state = ProgressionPriorTrust(table)
    for i, (patch, report) in enumerate(rows):
        state.apply_far(f'far-{i}', patch, .8, report)
    out = state.snapshot(include_branches=True)
    adaptive = out['adaptive']
    return dict(acquired=[dict(patch=patch, quality=.8, report=report) for patch, report in rows],
                trust=adaptive['trust'], any=adaptive['any'], direction=out['direction'],
                demand=out['demand'], top3=adaptive['ranking'][:3],
                adaptive_patch={p: float(adaptive['patch'][state.positions[p]]) for p in report_ids},
                adaptive_spall={p: float(adaptive['spall'][state.positions[p]]) for p in report_ids})


def _face_monotonicity(table):
    """Assess every zone in the positive-overlap part of each signed loading face."""
    hinges = [('T', 0., 1, (math.pi/2, 3*math.pi/2)), ('T', table.params['height'], -1, (math.pi/2, 3*math.pi/2)),
              ('L', 0., 1, (0., math.pi))]
    base = ProgressionPriorTrust(table).snapshot(include_branches=True)
    records = {}
    tested = set()
    for mode in ('fixed', 'adaptive'):
        records[mode] = {'comparisons':0, 'negative_changes':0, 'largest_violation':None,
                         'by_report': {k: {'wrong_sign':0,'tested':0} for k in ('seen','not_seen')},
                         'same_azimuth_and_inside_face': {'wrong_sign':0,'tested':0, 'largest_violation':None},
                         'minimum_signed_improvement':None}
    for axis, origin, sign, faces in hinges:
        limits = sorted([origin, origin+sign*table.params['lp'][axis]])
        for normal in faces:
            group = [j for j, z in enumerate(table.geometry)
                     if min(z.v1,limits[1]) > max(z.v0,limits[0]) and
                     abs(math.remainder((z.angle0+z.angle1)/2 - normal, 2*math.pi)) <= math.pi/4 + 1e-12]
            for i in group:
                for report, multiplier in [('seen',1), ('not_seen',-1)]:
                    peers = [j for j in group if (i,j,report) not in tested]
                    if not peers:
                        continue
                    tested.update((i,j,report) for j in peers)
                    state = ProgressionPriorTrust(table)
                    state.apply_far('far', table.patch_ids[i], .8, report)
                    updated = state.snapshot(include_branches=True)
                    for mode, row in records.items():
                        ds = multiplier*(updated[mode]['patch'][peers] - base[mode]['patch'][peers])
                        j = int(np.argmin(ds))
                        value = float(ds[j])
                        def detail(k):
                            return dict(hinge=axis,origin=origin,face_rad=normal,
                                observed=table.patch_ids[i], other=table.patch_ids[k], report=report,
                                prior=float(base[mode]['patch'][k]), posterior=float(updated[mode]['patch'][k]),
                                weight_before=base[mode]['trust'], weight_after=updated[mode]['trust'],
                                by_branch={s: [float(base['branches'][s]['patch'][k]),
                                               float(updated['branches'][s]['patch'][k])] for s in ('structural','fallback')})
                        row['comparisons'] += len(peers)
                        row['negative_changes'] += int((ds < -1e-13).sum())
                        row['by_report'][report]['tested'] += len(peers)
                        row['by_report'][report]['wrong_sign'] += int((ds < -1e-13).sum())
                        obs = table.geometry[i]
                        strictly_inside = abs(math.remainder((obs.angle0+obs.angle1)/2-normal,2*math.pi)) < math.pi/4-1e-12
                        if strictly_inside:
                            ray = row['same_azimuth_and_inside_face']
                            for k,delta in zip(peers,ds):
                                peer = table.geometry[k]
                                if peer.angle0 != obs.angle0 or peer.angle1 != obs.angle1:
                                    continue
                                ray['tested'] += 1
                                if delta < -1e-13:
                                    ray['wrong_sign'] += 1
                                    if ray['largest_violation'] is None or delta < ray['largest_violation']['signed_delta']:
                                        ray['largest_violation'] = dict(detail(k), signed_delta=float(delta))
                        if row['minimum_signed_improvement'] is None or value < row['minimum_signed_improvement']:
                            row['minimum_signed_improvement'] = value
                            if value < -1e-13:
                                row['largest_violation'] = detail(peers[j])
    return records


def run():
    from forensics.scripts.check_progression_monotonicity import counterexample
    zones = p2_geometry()
    default = load_config('agent')
    table = build_node_table(zones, default)
    y, top = cardinal_pair(zones, 'bottom', 'y'), cardinal_pair(zones, 'top', 'y')
    x = cardinal_pair(zones, 'bottom', 'x')
    selected = list(dict.fromkeys(y + top + x))
    experiments = {'no_evidence': [], 'bottom_y_seen': [(p,'seen') for p in y],
                   'top_y_seen_bottom_y_not_seen': [(p,'seen') for p in top] + [(p,'not_seen') for p in y]}
    diagnostic = []
    for mu in (.20,.25):
        cfg = dict(default, bearing_mu_d=mu)
        nodes = table if cfg == default else build_node_table(zones, cfg)
        prior = _scene(nodes, [], [])['direction']
        top_positive = _scene(nodes, [(top[0],'seen')], [])['direction']
        bottom_positive = _scene(nodes, [(p,'seen') for p in x], [])['direction']
        across = _scene(nodes, [(p,'seen') for p in x] + [(p,'not_seen') for p in top], [])['direction']
        diagnostic.append(dict(bearing_mu_d=mu, theta_cap=nodes.params['theta_cap'], node_sha256=nodes.node_hash,
                               prior=prior, one_top_y_seen=top_positive, bottom_x_pair_seen=bottom_positive,
                               bottom_x_seen_and_top_y_actually_not_seen=across,
                               T_increased=top_positive['T'] > prior['T'], L_increased=bottom_positive['L'] > prior['L']))
    monotonicity = _face_monotonicity(table)
    references = {}
    adaptive = monotonicity['adaptive']
    for name,row in [('largest',adaptive['largest_violation']),
                     ('strict_same_azimuth',adaptive['same_azimuth_and_inside_face']['largest_violation'])]:
        if row is not None:
            ref = counterexample(zones,table.mu_z,row['observed'],row['other'],row['report'])
            error = max(abs(row['prior']-ref['prior']), abs(row['posterior']-ref['posterior']),
                        abs(row['weight_after']-ref['trust']))
            if error > 1e-9:
                raise AssertionError(('independent T3 posterior/trust mismatch', name, error))
            references[name] = dict(ref, maximum_absolute_difference=error)
    return dict(schema='h5.progression.examples.v1', unit='one P2_C1 column, each report from a different capture',
                config_sha256=hashlib.sha256(json.dumps(default, sort_keys=True, separators=(',',':')).encode()).hexdigest(),
                node_sha256=table.node_hash, mu_z=table.mu_z, quadrature=[default['quad_rule'],default['quad_order']],
                bearing_mu_d=default['bearing_mu_d'], fixed_tie_rule='cardinal-angle distance rounded at 12 decimals then registered patch ID',
                faces=dict(bottom_y=y,top_y=top,bottom_x=x),
                T10={name:_scene(table,rows,selected) for name, rows in experiments.items()}, T5=diagnostic,
                T3_all_signed_faces=monotonicity, T3_independent_continuous_check=references,
                T3_counting_rule='Unique ordered observed and evaluated patches per seen/not_seen reading, with height overlap in the same hinge and center angle within 45 degrees of its signed loading axis. Duplicate hinge memberships count once. Strict-azimuth subset also requires equal angular intervals and excludes the 45-degree boundary.')


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
