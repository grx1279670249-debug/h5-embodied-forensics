"""One bounded process for complementary read-only delivery checks."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parents[1]


def execute(script, arguments):
    sys.argv = [str(script), *map(str, arguments)]
    try:
        runpy.run_path(str(script), run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise RuntimeError(f'{script.name} failed with status {exc.code}') from exc
    gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--functional-dir', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scripts = HERE / 'scripts'
    preflight = HERE / 'public_preflight_v2'
    episode_args = []
    for name in ('fixed_34_tasks', 'compiled_policy_48'):
        episode_args += ['--episode', args.functional_dir / name / 'public.json.gz']
    execute(scripts / 'audit_preflight.py', ['--preflight-dir', preflight, *episode_args,
            '--output', args.output / 'public_and_execution_audit.json'])
    execute(scripts / 'audit_functional_science.py', ['--functional-dir', args.functional_dir,
            '--catalog', preflight / 'catalog.json', '--output', args.output / 'science_archive_audit.json'])
    execute(scripts / 'verify_protection.py', ['--output', args.output / 'historical_protection.json'])
    frozen = json.loads((HERE / '冻结实施版本.json').read_text())
    root = HERE.parents[1]
    for path, expected in frozen['sources'].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected, path
    for path, expected in json.loads((preflight / 'source_manifest.json').read_text())['files'].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected['sha256'], path
    result = dict(status='PASS', no_worlds_generated=True, no_new_numerical_integration=True,
                  frozen_run_source_count=len(frozen['sources']),
                  files={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in sorted(args.output.glob('*.json'))})
    (args.output / 'completion.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))
