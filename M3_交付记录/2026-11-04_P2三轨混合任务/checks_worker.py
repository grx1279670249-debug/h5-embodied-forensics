from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

def hashes():
    files=sorted(p for p in (ROOT/'code/forensics').rglob('*.py') if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache')))+sorted(HERE.glob('*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--package-only',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False);sys.modules['readline']=None
    import numpy,scipy,mpmath,pytest
    before=hashes()
    (args.output/'environment.json').write_text(json.dumps(dict(python=sys.version,executable=sys.executable,
        packages={m.__name__:m.__version__ for m in (numpy,scipy,mpmath,pytest)},threads=1),indent=2)+'\n')
    tests=sorted((ROOT/'code/forensics/tests').glob('test_h5_mixed_*.py'))
    tests += [ROOT/'code/forensics/tests'/f for f in ('test_h5_multi_geometry.py',
        'test_h5_component_core.py','test_h5_multi_env.py','test_h5_multi_evaluation.py')]
    tests += sorted(HERE.glob('test_*.py'))
    if args.package_only:tests=sorted(HERE.glob('test_*.py'))
    code=pytest.main([str(p) for p in tests]+['-q','-p','no:cacheprovider','--junitxml='+str(args.output/'junit.xml')])
    if hashes()!=before:raise RuntimeError('source changed during checks')
    (args.output/'source_hashes.json').write_text(json.dumps(dict(status='PASS' if code==0 else 'FAIL',
        sources=before,junit_sha256=hashlib.sha256((args.output/'junit.xml').read_bytes()).hexdigest()),
        ensure_ascii=False,indent=2)+'\n')
    raise SystemExit(code)
