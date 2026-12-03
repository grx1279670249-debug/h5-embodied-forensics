"""Verify frozen historical inputs/results and inventory new delivery files."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    failures, counts = [], {}
    for name in ('历史源码输入保护.json', '上一包主批保护.json'):
        records = json.loads((HERE / name).read_text())
        counts[name] = len(records)
        for path, record in records.items():
            wanted = record['sha256'] if isinstance(record, dict) else record
            target = ROOT / path
            if not target.is_file() or digest(target) != wanted:
                failures.append(path)
    sources = list((ROOT / 'code/forensics').glob('**/h5_bridge_*.py'))
    sources += list((ROOT / 'code/forensics/tests').glob('test_h5_bridge_*.py'))
    sources += list((HERE / 'scripts').glob('*.py')) + [HERE / 'run_bounded.py', HERE / '实施合同.md']
    result = dict(status='FAIL' if failures else 'PASS', historical_counts=counts,
                  failures=failures, source_files={str(p.relative_to(ROOT)): digest(p) for p in sorted(sources)})
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'source_files'}, ensure_ascii=False))
    raise SystemExit(bool(failures))
