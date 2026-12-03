"""Temporary-file hydration tests; never touches actual baseline records."""
from pathlib import Path
import hashlib,json
import pytest
from hydrate_baseline import hydrate,HydrationError

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def fixture(tmp_path):
    source=tmp_path/'old_root';target=tmp_path/'frozen_root';source.mkdir();target.mkdir()
    package='M3_交付记录/new';old='M3_交付记录/old';runtime=old+'/workflow_v1';entries=[]
    dest=target/package/'baseline_evidence';dest.mkdir(parents=True)
    files={}
    for i,body in enumerate([b'first immutable record',b'x'*(1024*1024+17)]):
        original=f'workflow_v1/episodes/ep_{i}/result.json'
        src=source/old/original;src.parent.mkdir(parents=True);src.write_bytes(body)
        path=f'baseline_evidence/records/ep_{i}/result.json'
        entries.append(dict(episode_id=f'ep_{i}',files={'result':dict(path=path,original_path=original,sha256=sha(src))}))
        files[package+'/'+path]=sha(src)
    index=dict(schema='m3.scheduler_baseline_evidence.v1',status='PASS',baseline_package=old,baseline_runtime_relative_path=runtime,entries=entries)
    ip=dest/'index.json';ip.write_text(json.dumps(index));files[str(ip.relative_to(target))]=sha(ip)
    code=target/'code.txt';code.write_text('frozen code');files['code.txt']=sha(code)
    mp=tmp_path/'source_manifest.json';mp.write_text(json.dumps(dict(files=files,file_count=len(files))))
    return source,target,package,ip,mp,index


def call(f,**kw):
    source,target,package,ip,mp,_=f
    return hydrate(target,source,sha(ip),mp,package_relative=package,**kw)


def rewrite_index(f):
    _,target,_,ip,mp,index=f;ip.write_text(json.dumps(index));m=json.loads(mp.read_text());m['files'][str(ip.relative_to(target))]=sha(ip);mp.write_text(json.dumps(m))


def test_valid_missing_copy_existing_no_overwrite_and_check_only(tmp_path):
    f=fixture(tmp_path);source,target,package,ip,mp,index=f
    ref=index['entries'][0]['files']['result'];dest=target/package/ref['path'];dest.parent.mkdir(parents=True);dest.write_bytes((source/index['baseline_package']/ref['original_path']).read_bytes())
    before=(dest.stat().st_ino,dest.stat().st_mtime_ns)
    r=call(f);assert r['status']=='PASS' and len(r['copied_records'])==1 and r['existing_records_verified']==1
    assert (dest.stat().st_ino,dest.stat().st_mtime_ns)==before
    times={p:p.stat().st_mtime_ns for p in target.rglob('*')}
    r=hydrate(target,None,sha(ip),mp,check_only=True,package_relative=package)
    assert r['status']=='PASS' and not r['copied_records'] and r['sources_verified']==0
    assert times=={p:p.stat().st_mtime_ns for p in target.rglob('*')}


def test_source_mismatch_fails_before_any_copy(tmp_path):
    f=fixture(tmp_path);source,target,package,_,_,index=f
    (source/index['baseline_package']/index['entries'][1]['files']['result']['original_path']).write_bytes(b'corrupt source')
    with pytest.raises(HydrationError,match='SHA mismatch'):call(f)
    assert not (target/package/'baseline_evidence/records').exists()


def test_existing_target_mismatch_is_not_overwritten(tmp_path):
    f=fixture(tmp_path);_,target,package,_,_,index=f
    dest=target/package/index['entries'][0]['files']['result']['path'];dest.parent.mkdir(parents=True);dest.write_bytes(b'keep this mismatch')
    with pytest.raises(HydrationError,match='SHA mismatch'):call(f)
    assert dest.read_bytes()==b'keep this mismatch'


@pytest.mark.parametrize('field,value',[('path','../escape'),('path','/tmp/escape'),('original_path','workflow_v1/../escape'),('original_path','another_runtime/file')])
def test_path_escape_rejected(tmp_path,field,value):
    f=fixture(tmp_path);f[-1]['entries'][0]['files']['result'][field]=value;rewrite_index(f)
    with pytest.raises(HydrationError):call(f)
    assert not (f[1]/f[2]/'baseline_evidence/records').exists()


@pytest.mark.parametrize('side',['source','target'])
def test_parent_symlink_rejected_even_with_matching_bytes(tmp_path,side):
    f=fixture(tmp_path);source,target,package,_,_,index=f
    if side=='source':
        directory=source/index['baseline_package']/'workflow_v1/episodes';moved=tmp_path/'outside_records';directory.rename(moved);directory.symlink_to(moved,target_is_directory=True)
    else:
        directory=target/package/'baseline_evidence/records';moved=tmp_path/'outside_records';moved.mkdir();directory.symlink_to(moved,target_is_directory=True)
    with pytest.raises((HydrationError,OSError)):call(f)


def test_index_expected_hash_and_complete_manifest_enforced(tmp_path):
    f=fixture(tmp_path);source,target,package,ip,mp,_=f
    with pytest.raises(HydrationError,match='metadata SHA'):hydrate(target,source,'0'*64,mp,package_relative=package)
    (target/'code.txt').write_text('unexpected code')
    with pytest.raises(HydrationError,match='SHA mismatch'):call(f)
    assert not (target/package/'baseline_evidence/records').exists()


def test_check_only_missing_records_does_not_create_directories(tmp_path):
    f=fixture(tmp_path)
    with pytest.raises(HydrationError,match='check-only'):call(f,check_only=True)
    assert not (f[1]/f[2]/'baseline_evidence/records').exists()
