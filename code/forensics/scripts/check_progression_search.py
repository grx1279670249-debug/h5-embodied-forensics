"""Audit paired WP1 traces. Read private records locally on the compute host.

Rebuild every rank, prefix crossing, public readout pairing, and reported count
and paired contrast. The output contains aggregate checks and file identities.
It contains no labels, individual seeds, observations, or per-world rankings.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np

from forensics.inference.h5_progression_physics import build_node_table, load_config, p2_geometry
from forensics.inference.h5_progression_prior import create_progression_belief
from forensics.inference.h5_surface_evidence import SurfaceChannel, SurfaceReport
from forensics.policies.h5_view_allocation import as_recipe

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / 'M3_交付记录/2026-12-05_WP1损伤演化先验'
PANEL = ROOT / 'M3_交付记录/2026-11-22_P2实验辨别能力与Qwen双项修复/results/public/panel.json.gz'
CHANNEL = ROOT / 'M3_交付记录/2026-11-21_H5同历史先验纠偏'
EXPECTED_ACTIVE = {'matched', 'mechanics_only', 'legacy'}
STATE = None


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def same(actual, expected, path=''):
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and actual.keys() == expected.keys(), 'different keys at '+path)
        for key in actual:
            same(actual[key], expected[key], path+'/'+key)
    elif isinstance(actual, (list, tuple)):
        require(len(actual) == len(expected), 'different lengths at '+path)
        for i, (a,b) in enumerate(zip(actual,expected)):
            same(a,b,path+'/'+str(i))
    elif isinstance(actual, float):
        require(math.isclose(actual,expected,rel_tol=2e-11,abs_tol=1e-12), 'numeric mismatch at '+path)
    else:
        require(actual == expected, 'different values at '+path)


def load_channel():
    cfg = json.loads((CHANNEL/'inputs/public/channel.json').read_text())
    model = json.loads((CHANNEL/'protocol.json').read_text())
    stage_a = load_config('agent')['stage_a_exposure']
    require(stage_a == .55, 'unexpected registered phase A exposure probability')
    return SurfaceChannel(**cfg, exposure_sensitivity=model['exposure_sensitivity'],
                          exposure_specificity=model['exposure_specificity'],
                          exposure_if_buckled=stage_a, exposure_if_not_buckled=stage_a)


def check_design(manifest, protocol, actions, zones):
    ring = {}
    for z in zones:
        ring.setdefault(round(z.v0,9), []).append(z)
    target = []
    for _, group in sorted(ring.items()):
        for i in range(4):
            def deviation(z):
                offset = math.remainder((z.angle0+z.angle1)/2-i*math.pi/2,2*math.pi)
                return round(abs(offset),12), z.patch_id
            target.append(min(group,key=deviation).patch_id)
    same(target,manifest['far_targets'],'survey_registration')
    require(len(target)==len(set(target))==48, 'far survey does not cover 4 axes x 12 heights')
    near = {}
    for aid, action in actions.items():
        near.setdefault(action['patch'], []).append(aid)
    for choices in near.values():
        choices.sort(key=lambda a:(-actions[a]['recipe'][1],a))
    require(len(near)==manifest['accessible'], 'panel/scope disagreement')
    used = set()
    diagnostic = []
    for h, a in ((0,0),(0,90),(7,90),(7,270),(2.8,90),(4.2,270)):
        def offset(z):
            ang = math.remainder((z.angle0+z.angle1)/2-math.radians(a),2*math.pi)
            return round(((z.v0+z.v1)/2-h)**2+(.6*ang)**2,12),z.patch_id
        eligible = [z for z in zones if len(near.get(z.patch_id, ())) >= 2 and z.patch_id not in used]
        pid = min(eligible,key=offset).patch_id
        used.add(pid)
        diagnostic.extend(near[pid][:2])
    same(diagnostic,manifest['fixed_route'],'common_route_registration')
    require(len(diagnostic)==len(set(diagnostic))==protocol['near_budget_sites'], 'diagnostic tape budget')
    return near


def state_for(manifest, protocol, actions):
    zones = p2_geometry()
    near = check_design(manifest,protocol,actions,zones)
    table_by_hash = {}
    models = {}
    for arm, value in manifest['arms'].items():
        cfg, node_hash = value['config'],value['nodes']
        require(digest(cfg)==value['config_sha256'], 'unbound arm config')
        if cfg['propagation'] and node_hash not in table_by_hash:
            table = build_node_table(zones,cfg)
            require(table.node_hash==node_hash, 'unbound node table')
            table_by_hash[node_hash] = table
        models[arm] = cfg, table_by_hash.get(node_hash)
    return manifest,protocol,actions,near,zones,models,load_channel()


def check_registered_arms(setting, manifest):
    world, agent = load_config('world'),load_config('agent')
    if setting=='junction':
        world['junction_hazard_share']=agent['junction_hazard_share']=.2
    elif setting=='uncapped':
        world['bearing_mu_d']=agent['bearing_mu_d']=.25
    require(digest(world)==manifest['world_config_sha256'],'settings differ from the world law')
    same(manifest['arms']['matched']['config'],agent,'matched_agent')
    base={'matched','mechanics_only','legacy','fixed','ordinary'}
    factors={'M1':'capacity_median_scale','M2':'capacity_dispersion_scale','M3':'hinge_length_scale',
             'M4':'transverse_span_m','M5':'junction_hazard_share','M6':'bearing_mu_d'}
    if setting=='capped':
        grid={'M1':(.7,.85,1.15,1.3),'M2':(.7,1.4),'M3':(.7,1.3),
              'M4':(2.9,4.5),'M6':(.25,),'M7':('transverse',)}
    else:
        grid={'M5':(0.,)} if setting=='junction' else {'M6':(.2,)}
    required=base|{f'{key}_{v}' for key,values in grid.items() for v in values}
    same(set(manifest['arms']),required,'missing comparison')
    for arm,spec in manifest['arms'].items():
        cfg=dict(agent)
        if arm=='legacy':
            cfg['propagation']=False
        elif arm not in base:
            case,val=arm.split('_')
            cfg['mu_z']=manifest['arms']['matched']['mu']
            if case=='M7':
                cfg['direction_prior']={'T':.60,'B':.25,'L':.15}
            else:
                cfg[factors[case]]=float(val)
        same(cfg,spec['config'],arm+'/isolated_mismatch')


def replay(arm, far, tape, cells):
    manifest, prot, actions, near, zones, models, ch = STATE
    cfg,table = models[arm]
    belief = create_progression_belief(zones,cfg,ch,ordinary=arm=='ordinary',table=table)
    if arm != 'mechanics_only':
        for event in far:
            belief.apply_far_record(event)
    mode = 'fixed' if arm=='fixed' else 'adaptive'
    snap = belief.snapshot()[mode]
    values = snap.get('joint_exposed', snap['patch'])
    rank = sorted(near, key=lambda p:(-values[belief.positions[p]],p))
    trust = snap['trust']
    clock = len(far)*prot['far_seconds_per_zone']
    decision = None
    chosen_time = None
    with_cue = set()
    for record in tape:
        aid = record['action']
        row = actions[aid]
        pid = row['patch']
        reading = SurfaceReport.from_wire(record['report'])
        if reading.shape=='cue':
            require(reading.contour_mask==7 and reading.exposure=='seen', 'ineligible shape cue')
            with_cue.add(pid)
        belief.apply(aid,pid,as_recipe(row['recipe']),reading)
        clock += row['fixed_s']
        if with_cue and decision is None:
            post = belief.snapshot()[mode]['patch']
            best = min(with_cue,key=lambda p:(-post[belief.positions[p]],p))
            if post[belief.positions[best]] >= prot['diagnostic_cutoff']:
                decision,chosen_time = best,clock
    called = decision is not None
    cell = cells.get(decision)
    wrong_spot = called and not cell['b']
    supported = called and cell['b'] and cell['e'] and cell['m'] != 2
    return rank, dict(claim=decision, claims=int(called), correct=int(supported),
                      wrong=int(called and not supported),wrong_location=int(wrong_spot),
                      unsupported_true_location=int(called and not wrong_spot and not supported),
                      seconds=chosen_time if called else clock, trust_far=trust,
                      trust_end=belief.snapshot()[mode]['trust'])


def inspect(path):
    manifest, prot, actions, near, _, _, _ = STATE
    with gzip.open(path,'rt') as stream:
        w = json.load(stream)
    require(str(w['seed'])+'.json.gz'==path.name and w['config_sha256']==manifest['world_config_sha256'],
            'world identity mismatch')
    require(len(w['columns'])==1 and w['columns'][0]['column_id']=='P2_C1','incorrect pier/column')
    cells = w['columns'][0]['cells']
    require(len(cells)==144 and all((not c['b'] or c['s']) and (not c['e'] or c['s'])
                                    for c in cells.values()), 'damage nesting failure')
    true = {k for k,v in cells.items() if v['b']}
    models = manifest['arms']
    require(models.keys()==w['traces'].keys()==w['witnesses'].keys(), 'missing study arm')
    same({k:v['config_sha256'] for k,v in models.items()},w['agent_configs_sha256'],'world_agent_tags')
    same({k:v['nodes'] for k,v in models.items()},w['node_hashes'],'world_node_tags')
    far, common = w['public_survey'],w['public_common']
    same([v['patch_id'] for v in far],manifest['far_targets'],'delivered_survey')
    require(len({r['capture_id'] for r in far})==len(far) and all(
        r.keys()=={'schema','capture_id','patch_id','quality','report'} and r['schema']=='far_spall.v1'
        and r['quality']==prot['far_quality'] and r['report'] in ('seen','not_seen') for r in far),
        'far schema or source identity')
    same([r['action'] for r in common],manifest['fixed_route'],'delivered_common_route')
    copies = {}
    shared = 0
    def bind(tape):
        nonlocal shared
        for row in tape:
            require(row.keys()=={'action','report'} and row['action'] in actions, 'near public schema')
            if row['action'] in copies:
                same(copies[row['action']], row['report'], 'shared_capture_readout')
                shared += 1
            copies[row['action']] = row['report']
    bind(common)
    rebuilt = {}
    for arm, trace in w['traces'].items():
        rank, scored = replay(arm,far,common,cells)
        same(rank, trace['order'], 'full_public_rank')
        require(set(rank)==near.keys() and len(rank)==len(near), 'panel candidate coverage')
        ids = [i for i,k in enumerate(rank,1) if k in true]
        first = min(ids,default=None)
        ranked = None
        if arm in EXPECTED_ACTIVE:
            tape = trace['active']
            same([r['action'] for r in tape],[near[k][0] for k in rank[:prot['near_budget_sites']]],
                 'active_route_vs_eligible_rank')
            bind(tape)
            active_rank, ranked = replay(arm,far,tape,cells)
            same(rank,active_rank,'frozen_rank_before_near')
        else:
            require(not trace['active'], 'unexpected active arm')
        rebuilt[arm] = dict(first=first,hit1=int(first==1),hit2=int(first in (1,2)),
                            hit_budget=int(first is not None and first<=prot['near_budget_sites']),
                            common=scored,ranked=ranked)
        same(rebuilt[arm],w['witnesses'][arm],arm+'/witnesses')
    return (bool(true), bool(true.intersection(near)), rebuilt, shared, len(copies), sha(path))


def aggregate(checked, source, protocol):
    positive = sum(r[0] for r in checked)
    reachable = sum(r[1] for r in checked)
    same([len(checked),positive,reachable],
         [source['worlds'],source['positive'],source['reachable_positive']],'denominators')
    for arm, target in source['arms'].items():
        records = [r[2][arm] for r in checked]
        pos = [r['first'] for r in records if r['first'] is not None]
        require(len(pos)==reachable,'unreachable first-rank denominator')
        totals = {k:sum(r[k] for r in records) for k in ('hit1','hit2','hit_budget')}
        totals.update(first_sum=sum(pos),first_mean=(sum(pos)/len(pos) if pos else None))
        for hist in ('common','ranked'):
            if hist=='ranked' and arm not in EXPECTED_ACTIVE:
                continue
            part = [r[hist] for r in records]
            sums = {k:sum(r[k] for r in part) for k in
                    ('claims','wrong_location','unsupported_true_location','correct','wrong')}
            sums.update({k:math.fsum(r[k] for r in part)/len(part)
                         for k in ('seconds','trust_far','trust_end')})
            totals[hist] = sums
        same(totals,target,arm+'/summary')
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    n_contrasts = 0
    for alt, pairs in source['matched_minus_comparator'].items():
        for name, result in pairs.items():
            if name in ('first','hit_budget'):
                use = [r for r in checked if (r[1] if name=='first' else r[0])]
                def value(a):
                    return a[name]
            else:
                history, field = name.split('_',1)
                if history == 'active':
                    history = 'ranked'
                require(history in ('common','ranked'),'unknown registered paired metric '+name)
                use = checked
                def value(a):
                    return a[history][field]
            if not use:
                require(result is None,'empty paired denominator')
                continue
            diffs = [value(r[2]['matched'])-value(r[2][alt]) for r in use]
            counts = np.asarray(diffs,dtype=float)
            grid = rng.integers(0,len(use),size=(protocol['bootstrap_draws'],len(use)))
            means = counts[grid].sum(axis=1)/len(use)
            interval = np.percentile(means,[2.5,97.5])
            same({'n':len(use),'mean':math.fsum(diffs)/len(use),'ci95':interval.tolist()},
                 result,alt+'/'+name)
            n_contrasts += 1
    return {'worlds':len(checked),'positive':positive,'reachable_positive':reachable,
            'arms':len(source['arms']),'rankings_recomputed':len(checked)*len(source['arms']),
            'replayed_histories':len(checked)*(len(source['arms'])+len(EXPECTED_ACTIVE)),
            'public_readouts_shared_and_matched':sum(r[3] for r in checked),
            'distinct_near_readouts':sum(r[4] for r in checked),
            'paired_estimates_and_bootstrap_intervals':n_contrasts,
            'private_trace_set_sha256':digest([r[5] for r in checked])}


def main():
    global STATE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=PACK/'protocol.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text())
    study_path=args.results/'study.json'
    study=json.loads(study_path.read_text())
    require(not study['smoke'] and study['protocol_sha256']==digest(protocol)
            and study['panel_sha256']==sha(PANEL),'wrong experiment or inputs')
    with gzip.open(PANEL,'rt') as f:
        actions={k:v for k,v in json.load(f)['actions'].items() if v['column']=='P2_C1'}
    require(set(study['settings'])==set(protocol['world_settings']), 'missing setting')
    results={}
    routes=[]
    for i, setting in enumerate(protocol['world_settings']):
        data=study['settings'][setting]
        manifest=data['manifest']
        check_registered_arms(setting,manifest)
        routes.append((manifest['far_targets'],manifest['fixed_route']))
        STATE=state_for(manifest,protocol,actions)
        first=protocol['first_seed']+10000*i
        directory=args.results/'private'/setting
        files=[directory/(str(s)+'.json.gz') for s in range(first,first+protocol['worlds_per_setting'])]
        require(set(files)==set(directory.glob('*.json.gz')), 'duplicate, missing or unexpected world files')
        with mp.get_context('fork').Pool(args.workers) as pool:
            checked=pool.map(inspect,files)
        results[setting]=aggregate(checked,data['metrics'],protocol)
        print(setting,'verified',len(checked),'independent worlds',flush=True)
    require(all(route==routes[0] for route in routes), 'mismatched public common survey/diagnostic routes')
    output={'schema':'h5.progression.paired_trace_audit.v1','pass':True,
            'study_file_sha256':sha(study_path),'protocol_file_sha256':sha(args.protocol),
            'panel_file_sha256':sha(PANEL),'auditor_file_sha256':sha(Path(__file__)),
            'settings':results}
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
