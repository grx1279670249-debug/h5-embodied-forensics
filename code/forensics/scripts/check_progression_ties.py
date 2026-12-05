"""Exploratory WP1 ranking sensitivity on the frozen development worlds.

For each seed, assign candidate positions using a public, outcome-independent
SHA256 permutation before opening its episode. Sort the primary scores rounded
to 12 decimal places, preserving that permutation inside each tied group.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from forensics.scripts.run_progression_study import PACK, Study, digest


ARMS = ('matched', 'legacy', 'mechanics_only')
NAMESPACE = 'h5.progression.tie-sensitivity.v1'


def permutation(candidates, seed):
    def key(patch):
        return hashlib.sha256(f'{NAMESPACE}|{seed}|{patch}'.encode()).digest(), patch
    return sorted(candidates, key=key)


def replay_scores(study, arm, far):
    stopper = study.stopper(arm)
    if arm != 'mechanics_only':
        for record in far:
            stopper.observe_far(record)
    snapshot = stopper.belief.snapshot()['adaptive']
    scores = snapshot.get('joint_exposed', snapshot['patch'])
    return {pid: float(scores[stopper.belief.positions[pid]]) for pid in study.by_patch}


def stats(rows, draws, bootstrap_seed):
    rng = np.random.default_rng(bootstrap_seed)
    pairs = {arm:{} for arm in ARMS[1:]}
    by_arm = {arm:{} for arm in ARMS}
    for metric, limit in (('first',None),('hit1',1),('hit2',2),('hit12',12)):
        subset = [row for row in rows if row['reachable' if limit is None else 'positive']]
        if not subset:
            raise ValueError('no worlds for ranking sensitivity')
        sample = rng.integers(len(subset),size=(draws,len(subset)))
        values = {}
        for arm in ARMS:
            ranks = [r[arm] for r in subset]
            values[arm] = np.array(ranks if limit is None else
                                   [rank is not None and rank <= limit for rank in ranks],dtype=float)
            by_arm[arm][metric] = dict(n=len(subset),sum=int(values[arm].sum()),mean=float(values[arm].mean()))
        for alt in ARMS[1:]:
            delta = values['matched']-values[alt]
            pairs[alt][metric] = dict(n=len(subset),mean=float(delta.mean()),
                                      ci95=np.quantile(delta[sample].mean(axis=1),[.025,.975]).tolist())
    return dict(worlds=len(rows),positive=sum(r['positive'] for r in rows),
                reachable_positive=sum(r['reachable'] for r in rows),arms=by_arm,matched_minus=pairs)


def run(source):
    with (source/'study.json').open() as f:
        primary = json.load(f)
    protocol = json.loads((PACK/'protocol.json').read_text())
    if primary['smoke'] or primary['protocol_sha256'] != digest(protocol) or protocol['near_budget_sites'] != 12:
        raise ValueError('requires the frozen 12-site main experiment')
    out = dict(schema=NAMESPACE,kind='exploratory sensitivity; frozen primary unchanged',
               file_sha256=hashlib.sha256((source/'study.json').read_bytes()).hexdigest(),
               rounding='Python round(score,12), original arm scores immediately after far survey',
               tie_break='ascending SHA256(UTF8(namespace|integer episode seed|patch ID)); common across all arms',
               bootstrap='world-level paired percentile intervals within each setting',
               bootstrap_seed=protocol['bootstrap_seed'], bootstrap_draws=protocol['bootstrap_draws'],
               hit_denominator='all positive worlds', first_denominator='reachable positive worlds', settings={})
    for index, setting in enumerate(protocol['world_settings']):
        study = Study(setting,protocol,source)
        expected_manifest = primary['settings'][setting]['manifest']['arms']
        for name in ARMS:
            _, cfg, table = study.arms[name]
            ref = expected_manifest[name]
            if digest(cfg)!=ref['config_sha256'] or (table.node_hash if table else None)!=ref['nodes']:
                raise ValueError('frozen inference inputs differ: '+name)
        fixed = {arm:replay_scores(study,arm,()) for arm in ('mechanics_only','legacy')}
        rows, input_digests = [], []
        primary_equal = {arm:0 for arm in ARMS}
        start = protocol['first_seed']+10000*index
        for seed in range(start,start+protocol['worlds_per_setting']):
            common = permutation(study.by_patch,seed)
            path = source/'private'/setting/f'{seed}.json.gz'
            raw = path.read_bytes()
            episode = json.loads(gzip.decompress(raw))
            scores = dict(fixed, matched=replay_scores(study,'matched',episode['public_survey']))
            orders = {arm:sorted(common,key=lambda patch: -round(s[patch],12)) for arm,s in scores.items()}
            # This comparison accesses only frozen ranks. The B labels enter in the evaluation below.
            for arm in ARMS:
                frozen = episode['traces'][arm]['order']
                lexical = sorted(common,key=lambda patch:(-scores[arm][patch],patch))
                primary_equal[arm] += int(lexical==frozen)
            cells = episode['columns'][0]['cells']
            buckled = {p for p,truth in cells.items() if truth['b']}
            row = {arm: next((i for i,p in enumerate(order,1) if p in buckled),None)
                   for arm,order in orders.items()}
            rows.append(dict(row,positive=bool(buckled),reachable=row['matched'] is not None))
            input_digests.append((seed,hashlib.sha256(raw).hexdigest()))
        if any(n!=len(rows) for n in primary_equal.values()):
            raise ValueError(f'primary order replay failed in {setting}: {primary_equal}')
        result = stats(rows,protocol['bootstrap_draws'],protocol['bootstrap_seed']+index)
        result.update(primary_lexical_orders_reproduced=primary_equal,source_episode_hash_list_sha256=digest(input_digests))
        out['settings'][setting] = result
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    result = run(args.source)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
