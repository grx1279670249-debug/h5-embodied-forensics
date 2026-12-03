"""Bounded pytest entry point; inherited Anaconda readline workaround."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[3]


def hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / 'code/forensics').rglob('*.py'))
            if not any(part.startswith('.') or part == '__pycache__' for part in p.relative_to(ROOT).parts)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('tests', nargs='+')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    # The host's optional native readline crashes before pytest collection.
    # Batch tests need no line editing. This is the prior verified workaround.
    sys.modules['readline'] = None
    import numpy, scipy, mpmath, pytest
    before = hashes()
    (args.output / 'environment.json').write_text(json.dumps({
        'python': sys.version, 'executable': sys.executable,
        'packages': {m.__name__: m.__version__ for m in (numpy, scipy, mpmath, pytest)},
        'optional_readline_disabled': True}, indent=2) + '\n')
    rc = pytest.main(args.tests + ['-q', '-p', 'no:cacheprovider', '--junitxml=' + str(args.output / 'junit.xml')])
    assert hashes() == before, 'source changed during tests'
    (args.output / 'source_hashes.json').write_text(json.dumps({
        'status': 'PASS' if rc == 0 else 'FAIL', 'sources': before}, ensure_ascii=False, indent=2) + '\n')
    raise SystemExit(rc)
