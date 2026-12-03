from pathlib import Path
import argparse,hashlib,importlib.util,json,sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SUITES=['test_h5_search_guard_policy.py','test_h5_multi_geometry.py','test_h5_component_core.py',
        'test_h5_multi_policy.py','test_h5_multi_evaluation.py','test_h5_multi_env.py',
        'test_h5_engineering_core_env.py','test_h5_time_policy.py','test_h5_time_evaluation.py']
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False);sys.modules['readline']=None
    import numpy,scipy,mpmath,pytest
    spec=importlib.util.spec_from_file_location('omission_test_sources',HERE/'omission_runner.py')
    contract=importlib.util.module_from_spec(spec);sys.modules[spec.name]=contract;spec.loader.exec_module(contract)
    extras=[str((HERE/'公开覆盖诊断_v2.json').relative_to(ROOT))]
    before=contract.source_hashes(extras)
    (args.output/'environment.json').write_text(json.dumps(dict(python=sys.version,executable=sys.executable,
        packages={m.__name__:m.__version__ for m in (numpy,scipy,mpmath,pytest)},threads=1),indent=2)+'\n')
    tests=[str(ROOT/'code/forensics/tests'/f) for f in SUITES]
    tests += [str(p) for p in sorted(HERE.glob('test_*.py'))]
    code=pytest.main(tests+['-q','-p','no:cacheprovider','--junitxml='+str(args.output/'junit.xml')])
    if contract.source_hashes(extras)!=before:raise RuntimeError('source changed during joint checks')
    (args.output/'source_hashes.json').write_text(json.dumps(dict(status='PASS' if code==0 else 'FAIL',
        sources=before,junit_sha256=hashlib.sha256((args.output/'junit.xml').read_bytes()).hexdigest()),
        ensure_ascii=False,indent=2)+'\n')
    raise SystemExit(code)
