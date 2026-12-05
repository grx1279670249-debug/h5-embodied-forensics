"""Exploratory A4 intake for an independently sealed AI reading of P1 photos."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from forensics.evaluation.h5_progression_plate import EXTENT, LABEL, TIE_SEED, ordered, plate_model
from forensics.inference.h5_progression_prior import ProgressionPriorTrust


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def intake(review, splits_path):
    table = review / "P1_AI盲读.tsv"
    photos_path = review / "原图核对.tsv"
    receipt_path = review / "P1_AI盲读_签收.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    for path in (table, photos_path):
        if sha(path) != receipt["sha256_outputs"][path.name]:
            raise ValueError(f"AI review receipt mismatch for {path.name}")
    photos = {r['file_id']: r['sha256'] for r in read_tsv(photos_path)}
    splits = {r['unit_id']: r['split'] for r in read_tsv(splits_path) if r['pool'] == 'P1'}
    rows = read_tsv(table)
    if len(rows) != len({r['zone_id'] for r in rows}) or len(rows) != receipt['coverage']['zone_count']:
        raise ValueError('incomplete or repeated AI zone records')
    seen = set()
    for r in rows:
        if r['reader_type'] != 'AI' or r['verified'] != '0' or r['unit_id'] not in splits:
            raise ValueError('invalid AI reader, verification or specimen split')
        reviewed = r['status'] == 'reviewed' and r['ai_reviewed'] == '1'
        withheld = r['status'] == 'withheld' and r['ai_reviewed'] == '0'
        if not (reviewed or withheld):
            raise ValueError('inconsistent reading status')
        if reviewed:
            if r['buckled'] not in {*LABEL, '不可判'} or r['spall'] not in {*LABEL, '不可判'}:
                raise ValueError('unsupported AI reading')
            for fid, digest in zip(r['file_ids'].split('|'), r['source_sha256s'].split('|'), strict=True):
                if photos.get(fid) != digest:
                    raise ValueError(f'unmatched reviewed source in {r["zone_id"]}')
                seen.add(fid)
    if (len(seen) != receipt['coverage']['reviewed_source_ids'] or seen != set(photos)
            or sum(r['ai_reviewed'] == '1' for r in rows) != receipt['coverage']['reviewed_zones']):
        raise ValueError('signed review coverage differs from input records')
    hashes = {p.name: sha(p) for p in (table, photos_path, receipt_path, splits_path)}
    return rows, splits, hashes


def exclusion(row):
    if row['status'] == 'withheld':
        return 'withheld'
    if row['prior_demo_exposure'] == '1':
        return 'prior_demo'
    if row['source_issue']:
        return 'flagged_source'
    if row['state'].startswith('R-'):
        return 'repaired'
    return 'included'


def counts(rows):
    return dict(zones=len(rows), specimens=len({r['unit_id'] for r in rows}),
                stages=len({(r['unit_id'], r['state']) for r in rows}),
                buckling=dict(Counter(r['buckled'] or 'blank' for r in rows)),
                spall=dict(Counter(r['spall'] or 'blank' for r in rows)))


def rank_pair(public_rows, specimen, table):
    """Use only permitted public spall readings. Both methods rank exactly the same grid."""
    unit = specimen['unit_id']
    state = public_rows[0]['state']
    readings = {r['patch']: r for r in public_rows}
    if len(readings) != len(public_rows):
        raise ValueError('duplicate physical zone within stage')
    model = ProgressionPriorTrust(table)
    def order():
        scores = {r['patch_id']: r['score'] for r in model.snapshot()['adaptive']['ranking']
                  if r['patch_id'] in readings}
        if set(scores) != set(readings):
            raise ValueError('unregistered plate face or band')
        return ordered(scores, unit, state)
    mechanics = order()
    used = set()
    for key in ordered(dict.fromkeys(readings, 0), unit, state):
        row = readings[key]
        ids = set(row['sources'].split('|'))
        if '' in ids:
            raise ValueError('missing photo identity')
        if not used.isdisjoint(ids):
            continue
        used.update(ids)
        if row['spall'] in LABEL:
            model.apply_far('|'.join(sorted(ids)), key, .6, 'seen' if LABEL[row['spall']] else 'not_seen')
    return {'mechanics_only': mechanics, 'mechanics_plus_spall': order()}


def observed_score(order, truth):
    targets = (p for p in order if p in truth)
    first = next(i for i, p in enumerate(targets, 1) if truth[p])
    return {'first': first, 'top1': int(first == 1), 'top2': int(first <= 2)}


def score_stage(rows, specimen, table, split):
    unit, state = rows[0]['unit_id'], rows[0]['state']
    public = [dict(patch=f'{r["face"]}:{r["band"]}', sources=r.get('capture_ids') or r['source_sha256s'],
                   state=state, spall=r['spall']) for r in rows]
    ranked = rank_pair(public, specimen, table) if specimen else {}
    zone = {f'{r["face"]}:{r["band"]}': r for r in rows}
    truth = {p: LABEL[r['buckled']] for p, r in zone.items() if r['buckled'] in LABEL}
    m, n = sum(truth.values()), len(truth)
    methods = {}
    if m:
        ranked['fixed'] = sorted(zone, key=lambda p: (p.rsplit(':', 1)[1], p))
        extents = {p: EXTENT[r['spall_extent']] for p, r in zone.items() if r['spall_extent'] in EXTENT}
        if truth.keys() <= extents.keys():
            ranked['extent'] = ordered({p: extents[p] for p in truth}, unit, state)
        methods.update({k: observed_score(order, truth) for k, order in ranked.items()})
        methods['random_expected'] = dict(top1=m/n, top2=1-math.comb(n-m, min(n, 2))/math.comb(n, min(n, 2)),
                                          first=(n+1)/(m+1))
    return dict(unit=unit, state=state, split=split, total=len(zone), n=n, m=m, unknown=len(zone)-n,
                discriminating=0 < m < n, scores=methods)


def analyze(review, splits_path, registry=None):
    rows, splits, hashes = intake(review, splits_path)
    eligible = [r for r in rows if exclusion(r) == 'included']
    specs = {} if registry is None else json.loads(registry.read_text(encoding='utf-8'))
    if registry is not None:
        hashes['specimen_registry'] = sha(registry)
    tables = {}
    for unit, spec in specs.items():
        if unit != spec['unit_id'] or spec['split'] != splits.get(unit):
            raise ValueError('specimen mechanics and frozen specimen split disagree')
        tables[unit] = plate_model(spec)
    groups = defaultdict(list)
    for r in eligible:
        unit, state = r['unit_id'], r['state']
        if state not in specs.get(unit, {}).get('excluded_states', ()):
            groups[unit, state].append(r)
    stages = [score_stage(rr, specs.get(unit), tables.get(unit), splits[unit]) for (unit, _), rr in sorted(groups.items())]
    positives = [s for s in stages if s['m']]
    co = [r for r in eligible if r['buckled'] == '是']
    def measures(ss):
        return dict(stages=len(ss), specimens=len({s['unit'] for s in ss}), positive_stages=sum(s['m'] > 0 for s in ss),
                    positive_specimens=len({s['unit'] for s in ss if s['m'] > 0}),
                    mixed_positive_negative_stages=sum(s['discriminating'] for s in ss))
    return dict(schema='h5.ai_blind_plate_intake.v1', analysis='exploratory; visible image labels',
                inputs_sha256=hashes, tie_seed=TIE_SEED, all_rows=len(rows), human_verified=0,
                ai_reviewed=sum(r['ai_reviewed'] == '1' for r in rows),
                repaired_reviewed=sum(r['ai_reviewed']=='1' and r['state'].startswith('R-') for r in rows),
                flagged_source_reviewed=sum(bool(r['source_issue']) and r['ai_reviewed']=='1' for r in rows),
                eligibility_disjoint=dict(Counter(exclusion(r) for r in rows)), included=counts(eligible),
                included_by_split={s:counts([r for r in eligible if splits[r['unit_id']] == s])
                                   for s in sorted(set(splits.values()))},
                a2_visible_buckling=dict(positive_zones=len(co), spall_yes=sum(r['spall']=='是' for r in co),
                    spall_determinate=sum(r['spall'] in LABEL for r in co),
                    positive_extent_at_least_25pct=sum(EXTENT.get(r['spall_extent'], -1) >= 2 for r in co),
                    extent_determinate=sum(r['spall_extent'] in EXTENT for r in co)),
                a4=measures(stages), a4_by_split={s:measures([r for r in stages if r['split']==s])
                                                   for s in sorted(set(splits.values()))},
                positive_stages=positives, missing_mechanics=sorted({s['unit'] for s in positives}-specs.keys()),
                paired_model_scored_positive_stages=sum('mechanics_only' in s['scores'] for s in positives),
                paired_model_informative_stages=sum('mechanics_only' in s['scores'] and s['discriminating'] for s in positives),
                included_by_unit={u:dict(split=splits[u], **counts([r for r in eligible if r['unit_id']==u]))
                                  for u in sorted({r['unit_id'] for r in eligible})})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--review', type=Path, required=True)
    cli.add_argument('--splits', type=Path, required=True)
    cli.add_argument('--specimens', type=Path, help='Independent per-unit mechanics and face sectors, as in the human A4 interface')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    result = analyze(args.review, args.splits, args.specimens)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
