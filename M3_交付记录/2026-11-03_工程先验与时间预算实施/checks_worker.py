"""Focused implementation checks inside the shared resource wrapper."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SUITES={
 'runner':[],
 'new':['test_h5_engineering_prior.py','test_h5_engineering_core_env.py','test_h5_time_policy.py',
        'test_h5_paired_belief.py','test_h5_time_evaluation.py'],
 'combined':['test_h5_engineering_prior.py','test_h5_engineering_core_env.py','test_h5_time_policy.py',
        'test_h5_paired_belief.py','test_h5_time_evaluation.py','test_h5_reliable_core_world.py',
        'test_h5_reliable_core_env.py','test_h5_reliable_policy.py','test_h5_reliable_evaluation.py'],
}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--scope',choices=SUITES,default='combined')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);sys.modules['readline']=None
    import pytest,numpy,scipy,mpmath
    (a.output/'environment.json').write_text(json.dumps(dict(python=sys.version,executable=sys.executable,
        versions={m.__name__:m.__version__ for m in (numpy,scipy,mpmath,pytest)},threads=1),indent=2)+'\n')
    tests=[str(ROOT/'code/forensics/tests'/n) for n in SUITES[a.scope]]
    tests += [str(p) for p in HERE.glob('test_*.py')]
    raise SystemExit(pytest.main(tests+['-q','-p','no:cacheprovider','--junitxml='+str(a.output/'junit.xml')]))
