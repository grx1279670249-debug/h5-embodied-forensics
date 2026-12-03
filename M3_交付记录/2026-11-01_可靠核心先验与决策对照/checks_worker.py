"""Finite relevant checks; invoked only through the resource wrapper."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
SUITES=['test_h5_reliable_policy.py','test_h5_reliable_evaluation.py',
        'test_h5_reliable_core_world.py','test_h5_reliable_core_env.py',
        'test_h5_spatial_prior_controls.py','test_h5_quality_policy.py','test_h5_feedback_trial.py']

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scope',choices=('all','runner'),default='all')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    sys.modules['readline']=None
    import numpy, scipy, mpmath, pytest
    (args.output/'environment.json').write_text(json.dumps(dict(python=sys.version,executable=sys.executable,
        versions={m.__name__:m.__version__ for m in (numpy,scipy,mpmath,pytest)},
        threads=1,plugin_autoload_disabled=True,scientific_dependency_versions_not_changed=True),indent=2)+'\n')
    selected=SUITES if args.scope=='all' else ['test_h5_reliable_policy.py']
    raise SystemExit(pytest.main([*[str(ROOT/'code/forensics/tests'/name) for name in selected],
        str(Path(__file__).resolve().parent/'test_run_bounded.py'),
        str(Path(__file__).resolve().parent/'test_trial_runner.py'),
        '-q','-p','no:cacheprovider','--junitxml='+str(args.output/'junit.xml')]))
