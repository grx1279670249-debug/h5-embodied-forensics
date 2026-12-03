from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SUITES={
 'new':['test_h5_multi_geometry.py','test_h5_component_core.py','test_h5_multi_policy.py',
        'test_h5_multi_evaluation.py','test_h5_multi_env.py'],
 'combined':['test_h5_multi_geometry.py','test_h5_component_core.py','test_h5_multi_policy.py',
        'test_h5_multi_evaluation.py','test_h5_multi_env.py','test_h5_engineering_core_env.py',
        'test_h5_time_policy.py','test_h5_component_core.py','test_h5_time_evaluation.py'],
}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--scope',choices=SUITES,default='combined')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);sys.modules['readline']=None
    import numpy,scipy,mpmath,pytest
    (a.output/'environment.json').write_text(json.dumps(dict(python=sys.version,executable=sys.executable,
        packages={m.__name__:m.__version__ for m in (numpy,scipy,mpmath,pytest)},threads=1),indent=2)+'\n')
    tests=[str(ROOT/'code/forensics/tests'/f) for f in dict.fromkeys(SUITES[a.scope])]
    tests += [str(p) for p in HERE.glob('test_*.py')]
    raise SystemExit(pytest.main(tests+['-q','-p','no:cacheprovider','--junitxml='+str(a.output/'junit.xml')]))
