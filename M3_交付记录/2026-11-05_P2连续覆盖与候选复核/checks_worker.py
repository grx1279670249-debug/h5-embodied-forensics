from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def hashes():
    files=[p for p in (ROOT/'code/forensics').rglob('*.py') if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache'))]
    files+=list(HERE.glob('*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--new-only',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);sys.modules['readline']=None
    import numpy,scipy,mpmath,pytest
    protected=json.loads((HERE/'上一包源码输入保护.json').read_text())
    assert all(hashlib.sha256((ROOT/q).read_bytes()).hexdigest()==h for q,h in protected.items())
    before=hashes();tests=sorted((ROOT/'code/forensics/tests').glob('test_h5_inventory_*.py'))
    if not a.new_only:
        tests+=sorted((ROOT/'code/forensics/tests').glob('test_h5_mixed_*.py'))
        tests += [ROOT/'code/forensics/tests'/f for f in ('test_h5_multi_geometry.py','test_h5_component_core.py','test_h5_multi_env.py','test_h5_multi_evaluation.py')]
    tests+=sorted(HERE.glob('test_*.py'))
    (a.output/'environment.json').write_text(json.dumps(dict(python=sys.version,executable=sys.executable,
        packages={m.__name__:m.__version__ for m in (numpy,scipy,mpmath,pytest)},threads=1),indent=2)+'\n')
    rc=pytest.main([str(q) for q in tests]+['-q','-p','no:cacheprovider','--junitxml='+str(a.output/'junit.xml')])
    assert hashes()==before,'source changed during tests'
    (a.output/'source_hashes.json').write_text(json.dumps(dict(status='PASS' if rc==0 else 'FAIL',sources=before,
        protected_sources_checked=len(protected),junit_sha256=hashlib.sha256((a.output/'junit.xml').read_bytes()).hexdigest()),ensure_ascii=False,indent=2)+'\n')
    raise SystemExit(rc)
