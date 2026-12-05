"""Audit the preregistered C1/F1–F4 estimates directly from saved ranks and scoring truth.

Independent of the runner, its cached witnesses, and the main scoring code. The
random stream matches the preregistration; order statistics and paired sums are
computed directly from world draws. Only aggregate results are exported.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / 'M3_交付记录/2026-11-22_P2实验辨别能力与Qwen双项修复/results/public/panel.json.gz'
REGISTRATION = (
    ('C1', 'capped', 'mechanics_only', 'legacy', 'first'),
    ('F1', 'capped', 'matched', 'mechanics_only', 'hit1'),
    ('F2', 'junction', 'matched', 'mechanics_only', 'hit1'),
    ('F3', 'junction', 'M5_0.0', 'M5_0.0_nofar', 'hit1'),
    ('F4', 'uncapped', 'M6_0.20', 'M6_0.20_nofar', 'hit1'),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def linear_percentile(sorted_sample, p):
    h = (len(sorted_sample)-1)*p
    index = math.floor(h)
    upper = math.ceil(h)
    return float(sorted_sample[index] + (h-index)*(sorted_sample[upper]-sorted_sample[index]))


def paired_statistics(left, right, indices):
    n = len(left)
    if not n:
        return dict(n=0, left_sum=0, right_sum=0, left_mean=None, right_mean=None,
                    difference=None, ci95=None, ci98_75=None)
    deltas = left-right
    bootstrap = np.sort(deltas[indices].sum(axis=1)/n)
    def interval(tail):
        return [linear_percentile(bootstrap, tail), linear_percentile(bootstrap, 1-tail)]
    return dict(n=n, left_sum=int(left.sum()), right_sum=int(right.sum()), left_mean=float(left.mean()),
                right_mean=float(right.mean()), difference=int(deltas.sum())/n,
                ci95=interval(.025), ci98_75=interval(.00625))


def check_stats(actual, expected, where):
    require(expected['population'] == 'reachable_positive', f'{where}: population')
    for key, value in actual.items():
        other = expected[key]
        if value is None:
            require(other is None, f'{where}: expected null {key}')
        else:
            require(np.shape(value) == np.shape(other) and np.allclose(value, other, rtol=0, atol=1e-13),
                    f'{where}: differs in {key}: {value} vs {other}')


def independently_rank(directory, start, n, settings_arms, candidates, protocol_sha):
    expected = {f'{s}.json.gz' for s in range(start, start+n)}
    require({p.name for p in directory.iterdir()} == expected, f'world set differs: {directory.name}')
    ranks, n_positive = [], 0
    for seed in range(start,start+n):
        with gzip.open(directory / f'{seed}.json.gz', 'rt', encoding='utf-8') as stream:
            ep = json.load(stream)
        require(ep['seed'] == seed and ep['protocol_sha256'] == protocol_sha, 'episode identity')
        cells = ep['columns'][0]['cells']
        require(candidates <= cells.keys(), 'unbound accessible patch')
        positive = {pid for pid in cells if cells[pid]['b']}
        n_positive += bool(positive)
        available = positive & candidates
        row = []
        for a in settings_arms:
            positions = {pid: i for i,pid in enumerate(ep['traces'][a]['order'], 1)}
            require(set(positions)==candidates and len(ep['traces'][a]['order'])==len(candidates),
                    f'invalid candidate ranking: {seed}, {a}')
            if available:
                row.append(min(positions[p] for p in available))
        if available:
            ranks.append(row)
    return np.asarray(ranks, dtype=np.int64).reshape(-1,len(settings_arms)), n_positive


def run(protocol_path, source, panel_path):
    protocol_sha = sha(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    require(tuple(tuple(r) for r in protocol['primary']) == REGISTRATION
            and protocol['worlds_per_setting'] == 1000 and protocol['bootstrap_draws'] == 10000
            and protocol['world_settings']==['capped','junction','uncapped'], 'registration mismatch')
    study_path = source/'study.json'
    study = json.loads(study_path.read_text())
    require(study['protocol_sha256'] == protocol_sha and study['execution']['smoke'] is False,
            'not a formal preregistered study')
    require(study['execution']['panel_sha256'] == sha(panel_path), 'unregistered camera panel')
    with gzip.open(panel_path, 'rt') as stream:
        candidates = {p['patch'] for p in json.load(stream)['actions'].values() if p['column']=='P2_C1'}
    with (source/'primary.tsv').open(encoding='utf-8', newline='') as stream:
        records = list(csv.DictReader(stream, delimiter='\t'))
    table = {r['id']:r for r in records}
    require(len(records)==len(table)==5 and set(table)==set(study['primary'])=={r[0] for r in REGISTRATION},
            'expected five distinct primary comparisons')
    out, settings = {}, {}
    for i, setting in enumerate(protocol['world_settings']):
        contrasts = [r for r in REGISTRATION if r[1] == setting]
        arms = sorted({a for _,_,l,r,_ in contrasts for a in (l,r)})
        n = protocol['worlds_per_setting']
        first = protocol['first_seed'] + i*protocol['setting_seed_stride']
        ranks, positive = independently_rank(source/'private'/setting, first, n, arms, candidates, protocol_sha)
        checked = study['settings'][setting]
        require((checked['worlds'], checked['positive'], checked['reachable_positive']) == (n, positive, len(ranks)),
                f'{setting}: denominator differs')
        rng = np.random.default_rng(np.random.SeedSequence([protocol['bootstrap_seed'],i,0]))
        indices = (rng.integers(len(ranks),size=(protocol['bootstrap_draws'],len(ranks))) if len(ranks)
                   else np.empty((protocol['bootstrap_draws'],0),dtype=int))
        settings[setting] = dict(worlds=n, positive=positive, reachable_positive=len(ranks), arms_checked=arms)
        for label, _, left, right, metric in contrasts:
            l, r = ranks[:,arms.index(left)], ranks[:,arms.index(right)]
            rank_result = paired_statistics(l,r,indices)
            hit_result = paired_statistics((l==1).astype(int),(r==1).astype(int),indices)
            result = rank_result if metric=='first' else hit_result
            published = study['primary'][label]
            require((published['setting'],published['left'],published['right'],published['result']['metric'])==
                    (setting,left,right,metric), f'{label}: key mismatch')
            check_stats(result,published['result'],label)
            check_stats(rank_result, checked['paired'][left+' - '+right]['first'], label+'/paired first')
            csvrow = table[label]
            require([csvrow[k] for k in ('setting','left','right','metric','population')]==
                    [setting,left,right,metric,'reachable_positive'],label+' TSV identifiers')
            for k in ('n','left_sum','right_sum','left_mean','right_mean','difference'):
                observed = float(csvrow[k]) if csvrow[k] else None
                require(observed == result[k], label+' TSV '+k)
            for k in ('ci95','ci98_75'):
                for j,bound in enumerate(('low','high')):
                    v = csvrow[k+'_'+bound]
                    require((v == '' if result[k] is None else math.isclose(float(v),result[k][j],rel_tol=0,abs_tol=1e-13)),
                            label+' TSV '+k)
            ci = result['ci95'] if label=='C1' else result['ci98_75']
            decision = ('undefined' if ci is None else 'positive' if ci[0]>0 else
                        'negative' if ci[1]<0 else 'includes_zero')
            opposed = bool(metric=='hit1' and len(l) and (int((l==1).sum())-int((r==1).sum()))*int((l-r).sum())>0)
            require(published['interval_decision']==decision and published['opposed']==opposed,label+' interpretation')
            row = dict(setting=setting, metric=metric, left=left, right=right, **result, interval_decision=decision,
                       opposed=opposed)
            if metric=='hit1':
                row['secondary_first_difference'] = rank_result['difference']
                # Signed total ranks describe how an increase in first-eye hits can coexist with rare longer searches.
                cross = {}
                for condition,mask in (('both_hit1',(l==1)&(r==1)),('left_only_hit1',(l==1)&(r!=1)),
                                       ('right_only_hit1',(l!=1)&(r==1)),('neither_hit1',(l!=1)&(r!=1))):
                    cross[condition] = dict(n=int(mask.sum()), rank_difference_sum=int((l-r)[mask].sum()))
                row['paired_hit1_and_first'] = cross
            out[label] = row
    return dict(schema='h5.progression.confirmatory.primary-audit.v1',passed=True, protocol_sha256=protocol_sha,
                study_sha256=sha(study_path), primary_tsv_sha256=sha(source/'primary.tsv'),
                auditor_sha256=sha(Path(__file__)), worlds=sum(s['worlds'] for s in settings.values()),
                bootstrap_draws=protocol['bootstrap_draws'],settings=settings,primary=out)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--protocol',type=Path,required=True)
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--panel',type=Path,default=PANEL)
    args=cli.parse_args()
    report=run(args.protocol,args.run,args.panel)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('PASS',report['worlds'],'worlds, five paired endpoints')
