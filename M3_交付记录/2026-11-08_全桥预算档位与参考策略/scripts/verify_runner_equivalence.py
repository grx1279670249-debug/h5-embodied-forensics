"""Same seed/policy/budget run twice: legacy full archive vs delta archive.

Pass criteria: identical decisions, identical full scores and review scores
(canonical JSON), and every delta step decodes to the legacy full step file.
Uses the already-seen seed only; a short budget keeps it a code check.
"""
import gzip, json, sys
from pathlib import Path
HERE = Path(__file__).resolve(); sys.path.insert(0, str(HERE.parent))
import episode_runner as er
from step_delta import decode
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig

def canon(v): return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
def load(p):
    with gzip.open(p, 'rt', encoding='utf-8') as f: return json.load(f)

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
g = WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))
report = {}
for policy in ('R0', 'R1', 'R2', 'R3'):
    res = {}
    for arch in ('full', 'delta'):
        res[arch] = er.run(g, out / f'{policy}_{arch}', policy=policy, tier='review_room', seed=2026110702, policy_seed=11,
                           purpose='archive-format equivalence check on seen seed', archive=arch, override=(900., 400))
    A, B = out / f'{policy}_full', out / f'{policy}_delta'
    n = res['full']['actions']
    dec_same = all(canon(load(A/'steps'/f'{i:04d}.decision.json.gz')) == canon(load(B/'steps'/f'{i:04d}.decision.json.gz')) for i in range(1, n+1))
    prev = load(B/'start.json.gz')['snapshot']; steps_same = True
    for i in range(1, n+1):
        s = decode(load(B/'steps'/f'{i:04d}.delta.json.gz'), prev); prev = s['snapshot']
        steps_same &= canon(s) == canon(load(A/'steps'/f'{i:04d}.json.gz'))
    report[policy] = dict(actions=n, delta_actions=res['delta']['actions'], decisions_identical=dec_same, steps_identical=steps_same,
        scores_identical=canon(load(A/'scores.json.gz')) == canon(load(B/'scores.json.gz')),
        review_scores_identical=canon(load(A/'review_scores.json.gz')) == canon(load(B/'review_scores.json.gz')),
        full_bytes=sum(p.stat().st_size for p in A.rglob('*') if p.is_file()),
        delta_bytes=sum(p.stat().st_size for p in B.rglob('*') if p.is_file()))
    print(policy, report[policy], flush=True)
report['all_pass'] = all(r['decisions_identical'] and r['steps_identical'] and r['scores_identical'] and r['review_scores_identical']
                         and r['actions'] == r['delta_actions'] for r in report.values() if isinstance(r, dict))
(out / 'equivalence.json').write_text(json.dumps(report, indent=2) + '\n'); print('ALL_PASS', report['all_pass'])
