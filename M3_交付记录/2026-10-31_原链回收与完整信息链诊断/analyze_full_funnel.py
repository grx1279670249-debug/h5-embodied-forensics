"""Stream archived public histories against independently recovered static truth.

No simulator, inference, learned policy, network, or hidden-world generation is
imported. Private labels are evaluator-only. Diagnostic subsets differ between
policies and do not establish a causal decomposition or method ranking.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICIES = ('fixed8', 'static_belief_greedy', 'feedback_belief_greedy')
LIGHTS = ('1', '0.20')
TOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               indent=2, allow_nan=False)+'\n')


def close(left, right, message):
    require(abs(float(left)-float(right)) <= TOL, message)


def prob(value):
    require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
            'invalid probability')
    return float(value)


def zero_accumulator():
    return dict(position_records=0, area_sum=0., probability_area_sum=0.,
                initial_probability_area_sum=0., brier_area_sum=0.,
                initial_brier_area_sum=0., probability_change_area_sum=0.,
                absolute_probability_change_area_sum=0.)


def add_prediction(acc, area, p, p0, truth):
    acc['position_records'] += 1
    acc['area_sum'] += area
    acc['probability_area_sum'] += area*p
    acc['initial_probability_area_sum'] += area*p0
    acc['brier_area_sum'] += area*(p-int(truth))**2
    acc['initial_brier_area_sum'] += area*(p0-int(truth))**2
    acc['probability_change_area_sum'] += area*(p-p0)
    acc['absolute_probability_change_area_sum'] += area*abs(p-p0)


def finish_prediction(acc):
    area = acc['area_sum']
    return {**acc, **{k.removesuffix('_area_sum')+'_area_mean': v/area if area else None
                     for k, v in acc.items() if k.endswith('_area_sum') and k != 'area_sum'}}


def report_signature(report):
    return (report['patch_id'], float(report['quality']), report['qualification'], report['outcome'])


def static_view(world):
    return dict(cells={p: {k: world['cells'][p][k] for k in ('b', 'e', 'm')}
                       for p in sorted(world['cells'])},
                source_degraded=world['source_degraded'], branch=world.get('branch'),
                intensity=world.get('lambda'))


def snapshot_view(snapshot, patch_ids, areas, cells, score_point):
    require(snapshot.get('current') is True and snapshot.get('status') == 'ready'
            and snapshot.get('projection', {}).get('status') == 'ready'
            and not snapshot.get('execution_gate'), 'blocked/noncurrent snapshot cannot be backfilled')
    posterior = snapshot['posterior']
    require(posterior.get('status') == 'ok' and set(posterior['patches']) == patch_ids,
            'invalid current posterior scope')
    ps = {p: prob(posterior['patches'][p]['event']) for p in patch_ids}
    reports = snapshot['projection']['payload']['reports']
    require(len({r['id'] for r in reports}) == len(reports), 'duplicate projected report identity')
    require(all(r['patch_id'] in patch_ids and r['source_group'] == 'visual_0' for r in reports),
            'unexpected report source or patch')
    # The private evaluator recomputes the declared two primary scores directly.
    full = math.fsum(areas[p]*(ps[p]-int(cells[p]['b']))**2 for p in patch_ids)/math.fsum(areas.values())
    global_p = prob(posterior['global']['any_event'])
    global_brier = (global_p-int(any(c['b'] for c in cells.values())))**2
    close(full, score_point['metrics']['full_scope.area_brier'], 'full Brier differs from archived score')
    close(global_brier, score_point['metrics']['global_event.brier'], 'global Brier differs from archived score')
    close(global_p, score_point['metrics']['global_event.probability'], 'global probability differs')
    counts = Counter(r['patch_id'] for r in reports)
    observed = set(counts)
    diag = score_point['diagnostics']
    require(len(reports) == diag['report_count'] and len(observed) == diag['observed_positions'],
            'archived report count differs')
    require(dict(counts) == diag['report_counts_by_patch'], 'archived per-patch counts differ')
    true_count = sum(cells[p]['b'] for p in observed)
    require(true_count == diag['support']['observed_positions']['true_b_positions'],
            'archived touched B count differs')
    return ps, reports, full, global_brier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recovered', type=Path, default=HERE/'recovered_trial')
    parser.add_argument('--scores', type=Path, default=ROOT/'M3_交付记录/2026-10-29_信念反馈补证/结果回收/run_v2/trial')
    parser.add_argument('--geometry', type=Path, default=HERE/'geometry')
    parser.add_argument('--manifest', type=Path,
                        default=ROOT/'M3_交付记录/2026-10-31_信息链瓶颈与结构先验重审/最小原链回收清单.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    wall, cpu = time.monotonic(), time.process_time()
    require(not args.output.exists(), 'use a new output directory; preserve prior evidence')
    args.output.mkdir(parents=True)
    manifest_rows = json.loads(args.manifest.read_text())
    manifest = {r['path']: r for r in manifest_rows}
    require(len(manifest) == len(manifest_rows) == 1400, 'expected exact minimum manifest')
    catalog = json.loads((args.geometry/'geometry_catalog.json').read_text())
    opportunities = json.loads((args.geometry/'patch_opportunities.json').read_text())
    routes = json.loads((args.geometry/'action_start_routes.json').read_text())
    patch_ids = set(catalog['patches'])
    require(len(patch_ids) == 144 and len(catalog['actions']) == 402, 'full public catalog required')
    by_action = {a['action_id']: a for a in catalog['actions']}
    require(set(routes) == set(by_action) and all(r['reachable'] for r in routes.values()),
            'this nominal union requires all catalog actions reachable from the original start')
    supports = {aid: {r['patch_id']: float(r['quality']) for r in a['support']}
                for aid, a in by_action.items()}
    # Compute nominal opportunity independently from the published action table.
    max_q = {p: max([qs[p] for qs in supports.values() if p in qs]+[0.]) for p in patch_ids}
    require(set(opportunities) == patch_ids, 'geometry opportunity patch set differs')
    for p in patch_ids:
        require(opportunities[p]['any_reachable_q_gt_030'] == (max_q[p] > .30), 'nominal union differs')
        require(opportunities[p]['any_reachable_q_ge_080'] == (max_q[p] >= .80), 'nominal high-q differs')
    loaded_hashes = {}

    def load_compressed(rel):
        require(rel in manifest, 'undeclared recovery file')
        path = args.recovered/rel
        physical = path.read_bytes()
        phash = hashlib.sha256(physical).hexdigest()
        require(phash == manifest[rel]['file_sha256'], 'compressed SHA mismatch: '+rel)
        logical = gzip.decompress(physical)
        lhash = hashlib.sha256(logical).hexdigest()
        require(lhash == manifest[rel]['logical_sha256'], 'logical SHA mismatch: '+rel)
        loaded_hashes[rel] = dict(file_sha256=phash, logical_sha256=lhash)
        return json.loads(logical)

    paths = sorted((args.scores/'main').glob('**/evaluation/score.json'))
    require(len(paths) == 1200, 'exact main scores required')
    score_by_key = {}
    paths_by_key = {}
    for path in paths:
        s = json.loads(path.read_text())
        key = s['base_scene_id'], s['illumination'], s['policy_id']
        require(key not in score_by_key and s['replicate_id'] is None and not s['technical_failure'],
                'duplicate/replica/technical failure requires explicit analysis')
        # Keep only indexing metadata; full 205 MB of score JSON is streamed
        # one episode at a time rather than retained as Python object trees.
        score_by_key[key] = {k:s[k] for k in ('episode_id','static_world_sha256','truth_support')}
        paths_by_key[key] = path
    worlds = sorted({k[0] for k in score_by_key})
    require(len(worlds) == 200 and set(score_by_key) == {(w,l,p) for w in worlds for l in LIGHTS for p in POLICIES},
            'world pairing incomplete')
    group_counts = defaultdict(Counter)
    group_bins = defaultdict(lambda: defaultdict(zero_accumulator))
    crossed = defaultdict(lambda: defaultdict(zero_accumulator))
    negative_mimic = defaultdict(lambda: defaultdict(zero_accumulator))
    prefixes = defaultdict(lambda: defaultdict(Counter))
    prefix_predictions = defaultdict(lambda: defaultdict(lambda: defaultdict(zero_accumulator)))
    positive_rows = []
    world_rows = []
    static_rows = []
    rechecks = Counter()
    partition_names = ('no_public_support', 'public_support_never_selected',
                       'selected_but_no_received_report', 'reported_E0',
                       'reported_E1_without_reference_q', 'reported_E1_reference_q_with_M_or_C',
                       'reported_E1_reference_q_M0_Cnormal')

    for wi, world_id in enumerate(worlds):
        reference_key = world_id, '1', 'fixed8'
        private_rel = str((paths_by_key[reference_key].parent.parent/'private/audit.json.gz').relative_to(args.scores))
        private = load_compressed(private_rel)
        require(private['meta']['base_scene_id'] == world_id and private['meta']['policy_id'] == 'fixed8'
                and float(private['meta']['illumination']) == 1., 'representative private metadata differs')
        world = private['environment']['world']
        cells = world['cells']
        require(set(cells) == patch_ids and type(world['source_degraded']) is bool, 'private truth scope/type differs')
        require(all(type(cells[p][k]) is bool for p in patch_ids for k in ('b','e','m')), 'truth must be Boolean')
        s_hash = digest(static_view(world))
        bset = {p for p in patch_ids if cells[p]['b']}
        C = world['source_degraded']
        static_counts = Counter(total_positions=144, true_B=len(bset), B_E1=sum(cells[p]['e'] for p in bset),
            B_M1=sum(cells[p]['m'] for p in bset), source_degraded_world=int(C),
            B_public_support=sum(max_q[p] > .30 for p in bset),
            B_public_reference_q=sum(max_q[p] >= .80 for p in bset),
            B_E1_public_reference_q=sum(cells[p]['e'] and max_q[p] >= .80 for p in bset),
            B_E1_M0_Cnormal_public_reference_q=sum(cells[p]['e'] and not cells[p]['m'] and not C and max_q[p] >= .80 for p in bset))
        static_rows.append(dict(base_scene_id=world_id, static_world_sha256=s_hash,
                                branch=world['branch'], counts=dict(static_counts)))
        for light in LIGHTS:
            for policy in POLICIES:
                key = world_id, light, policy
                group = light, policy
                score = json.loads(paths_by_key[key].read_text())
                require(score['static_world_sha256'] == s_hash, 'shared static truth not identical across six arms')
                public_rel = str((paths_by_key[key].parent.parent/'public/episode.json.gz').relative_to(args.scores))
                public = load_compressed(public_rel)
                require(public['episode_id'] == score['episode_id'] and public['policy_id'] == policy
                        and float(public['illumination']) == float(light), 'public pairing differs')
                require(public['catalog_sha256'] == catalog['catalog_sha256'], 'frozen public catalog differs')
                require(public['run_status'] == 'PASS' and len(public['actions']) == 8, 'expected complete eight-request pilot')
                area_rows = public['start']['base_payload']['scope']['patches']
                areas = {r['id']: float(r['area_m2']) for r in area_rows}
                require(set(areas) == patch_ids and all(a>0 and math.isfinite(a) for a in areas.values()), 'scope areas differ')
                total_area = math.fsum(areas.values())
                for pid in patch_ids:
                    close(areas[pid]/total_area, cells[pid]['area_share'], 'truth area share differs')
                    close(areas[pid]/total_area, catalog['patches'][pid]['area_fraction'], 'public catalog area share differs')
                initial, initial_reports, _, _ = snapshot_view(public['start']['provenance_snapshot'],
                    patch_ids, areas, cells, score['checkpoints'][0])
                require(not initial_reports, 'initial report history must be empty')
                ps = initial
                selected_support, selected_high = set(), set()
                selected_q = defaultdict(float)
                actual_targets, actual_high = set(), set()
                reports_by_pid = {}
                previous_reports = {}
                per_position_history = {pid: [dict(prefix=0, p=initial[pid], report_count=0,
                    report_max_q=None, selected_nominal_max_q=None)] for pid in bset}
                stage_rows = []
                for prefix in range(9):
                    if prefix:
                        action = public['actions'][prefix-1]
                        execution = action['execution']
                        aid = execution['action_id']
                        require(aid in supports and execution['step_index'] == prefix, 'unknown action or prefix')
                        selected_support.update(p for p,q in supports[aid].items() if q > .30)
                        selected_high.update(p for p,q in supports[aid].items() if q >= .80)
                        for pid,q in supports[aid].items():
                            selected_q[pid] = max(selected_q[pid], q)
                        actual = action['quality_rows']
                        require(execution['acquisition_success'] or not actual,
                                'failed capture cannot publish actual quality targets')
                        if actual:
                            require(len(actual) == 144 and {r['patch_id'] for r in actual} == patch_ids,
                                    'incomplete actual quality rows')
                        for row in actual:
                            if row['model_scope_supported']:
                                pid,q = row['patch_id'],float(row['quality_proxy'])
                                require(q > .30, 'actual target below model gate')
                                actual_targets.add(pid)
                                if q >= .80:
                                    actual_high.add(pid)
                        ps, cumulative, _, _ = snapshot_view(action['provenance_snapshot'], patch_ids, areas,
                                                            cells, score['checkpoints'][prefix])
                        now = {r['id']:r for r in cumulative}
                        require(all(now.get(rid) == r for rid,r in previous_reports.items()), 'projected history changed')
                        new = [r for rid,r in now.items() if rid not in previous_reports]
                        require(Counter(report_signature(r) for r in new) == Counter(report_signature(r) for r in action['reports']),
                                'received projection differs from actual new reports')
                        for r in new:
                            reports_by_pid.setdefault(r['patch_id'], []).append(r)
                        previous_reports = now
                        rechecks['action_snapshots'] += 1
                    observed = set(reports_by_pid)
                    high = {p for p,rs in reports_by_pid.items() if any(float(r['quality']) >= .80 for r in rs)}
                    require(observed <= actual_targets <= selected_support,
                            'actual reception/target/nominal support nesting differs in core pilot')
                    row = dict(prefix=prefix, B_total=len(bset), B_selected_nominal=len(bset & selected_support),
                        B_actual_targets=len(bset & actual_targets), B_received=len(bset & observed),
                        B_received_reference_q=len(bset & high),
                        B_received_E1=sum(cells[p]['e'] for p in bset & observed),
                        B_received_E1_reference_q=sum(cells[p]['e'] for p in bset & high),
                        B_received_E1_M0_Cnormal_reference_q=sum(cells[p]['e'] and not cells[p]['m'] and not C for p in bset & high),
                        true_B_reports=sum(len(reports_by_pid.get(p, [])) for p in bset),
                        true_B_reference_q_reports=sum(float(r['quality']) >= .80 for p in bset for r in reports_by_pid.get(p, [])))
                    prefixes[group][prefix].update({k:v for k,v in row.items() if k!='prefix'})
                    if prefix:
                        decision = action['decision']
                        stage_rows.append({**row, 'action_id':aid,
                            'actual_cumulative_s':execution['cumulative_s'],
                            'acquisition_success':execution['acquisition_success'],
                            'processing_completed':execution['processing_completed'],
                            'decision_belief_used':decision['belief_used'],
                            'decision_selected_score':decision['selected_score'],
                            'selected_nominal_cost_s':decision['selected_nominal_cost_s']})
                    else:
                        stage_rows.append({**row, 'action_id':None,'actual_cumulative_s':0.})
                    for pid in bset:
                        labels=['all_B', 'E1' if cells[pid]['e'] else 'E0',
                                'received' if pid in observed else 'unreceived']
                        if pid in high: labels.append('received_reference_q')
                        if pid in high and cells[pid]['e'] and not cells[pid]['m'] and not C:
                            labels.append('received_E1_M0_Cnormal_reference_q')
                        for label in labels:
                            add_prediction(prefix_predictions[group][prefix][label],areas[pid],ps[pid],initial[pid],True)
                        if prefix:
                            rs=reports_by_pid.get(pid, [])
                            per_position_history[pid].append(dict(prefix=prefix,p=ps[pid],report_count=len(rs),
                                report_max_q=max((float(r['quality']) for r in rs),default=None),
                                selected_nominal_max_q=selected_q.get(pid)))
                final_ps, final_reports, full_brier, global_brier = snapshot_view(public['end']['provenance_snapshot'],
                    patch_ids,areas,cells,score['terminal'])
                require(final_ps == ps and {r['id']:r for r in final_reports} == previous_reports,
                        'end adds evidence or changes posterior')
                rechecks['initial_and_terminal_snapshots'] += 2
                counts = group_counts[group]
                counts.update(worlds=1, positive_worlds=int(bool(bset)), B_total=len(bset),
                              B_E1=sum(cells[p]['e'] for p in bset), B_M1=sum(cells[p]['m'] for p in bset),
                              C_degraded_worlds=int(C), B_public_support=sum(max_q[p] > .30 for p in bset),
                              B_public_reference_q=sum(max_q[p] >= .80 for p in bset),
                              B_E1_public_support=sum(cells[p]['e'] and max_q[p]>.30 for p in bset),
                              B_E1_public_support_not_selected=sum(cells[p]['e'] and max_q[p]>.30 and p not in selected_support for p in bset),
                              B_E0_public_support_not_selected=sum(not cells[p]['e'] and max_q[p]>.30 and p not in selected_support for p in bset),
                              B_E1_selected_no_report=sum(cells[p]['e'] and p in selected_support and p not in reports_by_pid for p in bset),
                              B_E1_reported=sum(cells[p]['e'] and p in reports_by_pid for p in bset))
                partition = Counter({name:0 for name in partition_names})
                for pid in patch_ids:
                    rs=reports_by_pid.get(pid, [])
                    qmax=max((float(r['quality']) for r in rs),default=None)
                    c=cells[pid]
                    strat=f"branch{world['branch']}_B{int(c['b'])}_E{int(c['e'])}_M{int(c['m'])}_C{int(C)}_seen{int(bool(rs))}_high{int(qmax is not None and qmax >= .80)}"
                    add_prediction(crossed[group][strat],areas[pid],ps[pid],initial[pid],c['b'])
                    if not c['b']:
                        label=f"B0_M{int(c['m'])}_seen{int(bool(rs))}"
                        add_prediction(negative_mimic[group][label],areas[pid],ps[pid],initial[pid],False)
                        continue
                    if max_q[pid] <= .30:
                        bin_name=partition_names[0]
                    elif pid not in selected_support:
                        bin_name=partition_names[1]
                    elif not rs:
                        bin_name=partition_names[2]
                    elif not c['e']:
                        bin_name=partition_names[3]
                    elif qmax < .80:
                        bin_name=partition_names[4]
                    elif c['m'] or C:
                        bin_name=partition_names[5]
                    else:
                        bin_name=partition_names[6]
                    partition[bin_name]+=1
                    add_prediction(group_bins[group][bin_name],areas[pid],ps[pid],initial[pid],True)
                    positive_rows.append(dict(base_scene_id=world_id,illumination=light,policy=policy,patch_id=pid,branch=world['branch'],
                        evaluator_only_truth=dict(b=True,e=c['e'],m=c['m'],source_degraded=C),
                        public_max_q=max_q[pid],selected_nominal_max_q=selected_q.get(pid),
                        actual_report_max_q=qmax,report_count=len(rs),
                        reference_q_report_count=sum(float(r['quality']) >= .80 for r in rs),
                        qualified_report_count=sum(r['qualification'] for r in rs),
                        report_outcomes=dict(Counter(r['outcome'] for r in rs)),
                        initial_B=initial[pid],terminal_B=ps[pid],diagnostic_partition=bin_name,
                        history=per_position_history[pid]))
                require(sum(partition.values())==len(bset), 'diagnostic partition does not close')
                counts.update(partition)
                world_rows.append(dict(base_scene_id=world_id,illumination=light,policy=policy,
                    source_degraded=C,branch=world['branch'],static_world_sha256=s_hash,
                    any_B=bool(bset),any_M=any(c['m'] for c in cells.values()),
                    true_B_count=len(bset),true_B_E1_count=sum(cells[p]['e'] for p in bset),
                    partition=dict(partition),prefixes=stage_rows,
                    terminal_area_brier=full_brier,terminal_global_brier=global_brier,
                    total_simulated_s=score['total_cost_s']))
        if (wi+1)%25 == 0:
            print(json.dumps({'worlds_completed':wi+1,'cpu_s':time.process_time()-cpu},ensure_ascii=False),flush=True)
    require(len(loaded_hashes)==1400 and set(loaded_hashes)==set(manifest), 'not all declared recovery files consumed')
    require(len(positive_rows)==173*6, 'true position-light-policy count differs')
    groups=[]
    for light in LIGHTS:
        for policy in POLICIES:
            g=light,policy
            counts=dict(group_counts[g])
            require(counts['worlds']==200 and counts['B_total']==173,'group denominator differs')
            groups.append(dict(illumination=light,policy=policy,counts=counts,
                partition={name:finish_prediction(group_bins[g][name]) for name in partition_names},
                static_truth_observation_cross={k:finish_prediction(v) for k,v in sorted(crossed[g].items())},
                negative_mimic_observation_diagnostics={k:finish_prediction(v) for k,v in sorted(negative_mimic[g].items())},
                prefixes=[dict(prefix=k,counts=dict(prefixes[g][k]),
                               positive_probability={name:finish_prediction(a) for name,a in prefix_predictions[g][k].items()})
                          for k in range(9)]))
    outcome_strata=[]
    for light in LIGHTS:
        for policy in POLICIES:
            all_rows=[r for r in world_rows if r['illumination']==light and r['policy']==policy]
            for name,predicate in (
                    ('branch_S',lambda r:r['branch']=='S'),('branch_F',lambda r:r['branch']=='F'),
                    ('source_degraded',lambda r:r['source_degraded']),('source_normal',lambda r:not r['source_degraded']),
                    ('mimic_world',lambda r:r['any_M']),('no_mimic_world',lambda r:not r['any_M']),
                    ('positive_world',lambda r:r['any_B']),('negative_world',lambda r:not r['any_B'])):
                subset=[r for r in all_rows if predicate(r)]
                outcome_strata.append(dict(illumination=light,policy=policy,stratum=name,worlds=len(subset),
                    mean_terminal_area_brier=math.fsum(r['terminal_area_brier'] for r in subset)/len(subset) if subset else None,
                    mean_terminal_global_brier=math.fsum(r['terminal_global_brier'] for r in subset)/len(subset) if subset else None,
                    mean_simulated_s=math.fsum(r['total_simulated_s'] for r in subset)/len(subset) if subset else None,
                    positive_position_support=sum(r['true_B_count'] for r in subset)))
    quality_summaries=[]
    def distribution(values):
        values=sorted(values)
        def quantile(p):
            at=(len(values)-1)*p;lo=int(math.floor(at));hi=int(math.ceil(at))
            return values[lo]*(hi-at)+values[hi]*(at-lo) if hi!=lo else values[lo]
        return dict(positions=len(values),minimum=min(values) if values else None,
                    median=quantile(.5) if values else None,maximum=max(values) if values else None,
                    mean=math.fsum(values)/len(values) if values else None,
                    q25=quantile(.25) if values else None,q75=quantile(.75) if values else None)
    for light in LIGHTS:
        for policy in POLICIES:
            for name,predicate in [('all_reported_B',lambda r:True),
                    ('reported_B_E1',lambda r:r['evaluator_only_truth']['e']),
                    ('reported_B_E1_M0_Cnormal',lambda r:r['evaluator_only_truth']['e'] and
                     not r['evaluator_only_truth']['m'] and not r['evaluator_only_truth']['source_degraded'])]:
                qvalues=[r['actual_report_max_q'] for r in positive_rows
                         if r['illumination']==light and r['policy']==policy
                         and r['actual_report_max_q'] is not None and predicate(r)]
                quality_summaries.append(dict(illumination=light,policy=policy,stratum=name,
                    maximum_actual_report_q_per_position=distribution(qvalues),
                    corresponding_maximum_reference_path_weight=distribution(
                        [min(1.,(q-.30)/.50)*float(light) for q in qvalues])))
    summary=dict(status='PASS',scope='archived-world and public-history evaluator only; no new inference or simulation',
        statistical_unit='200 independent base worlds; 2 lights and 3 policies are paired derivatives',
        public_geometry=dict(catalog_sha256=catalog['catalog_sha256'],actions=402,patches=144,
            public_supported_patches=sum(q>.30 for q in max_q.values()),
            public_reference_q_patches=sum(q>=.80 for q in max_q.values())),
        unique_world_truth_counts=dict(sum((Counter(r['counts']) for r in static_rows),Counter())),
        groups=groups,world_outcome_strata=outcome_strata,
        positive_position_quality_summaries=quality_summaries,
        rechecks=dict(rechecks),recovered_files_double_hash_verified=len(loaded_hashes),
        limitations=['Diagnostic partition is ordered bookkeeping, not causal attribution or probability of failure.',
                     'Selected/received/high-quality subsets differ by policy and do not provide fair method rankings.',
                     'E=0 removes direct local B information conditional on M/C; other observations can change B through joint priors.',
                     'q>=0.8 is a geometry quality reference, not evidence sufficiency, independent information or correct detection.',
                     'q<0.8 can retain information; reference-path rho is a theoretical mixture weight, not observed mutual information.',
                     'The 200 representative private artifacts supply shared static B/E/M/C only; their realized observation-noise branches are not reused for the other five arms.',
                     'Static per-action public opportunity does not imply all such actions fit within eight requests.',
                     'This subset audit does not verify all raw_engine/numerics/runtime compressed artifacts or replicas.'],
        cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall)
    save(args.output/'summary.json',summary)
    save(args.output/'positive_position_traces.json',positive_rows)
    save(args.output/'world_policy_diagnostics.json',world_rows)
    save(args.output/'unique_world_truth.json',static_rows)
    save(args.output/'consumed_double_hashes.json',loaded_hashes)
    print(json.dumps({'status':'PASS','worlds':200,'public_histories':1200,
        'positive_position_traces':len(positive_rows),'cpu_s':summary['cpu_s'],'wall_s':summary['wall_s']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
