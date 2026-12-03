import gzip,hashlib,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streaming_json as stream

@pytest.mark.parametrize('value',[None,True,-0.0,{'观测':'带换行\n及引号"', 'numbers':[1,2.5,1e-300]},
    {1:'integer',2:'two'}, {None:'none'},[{'a':{'b':{'c':{'d':[1,2,3]}}}}], {'empty':[],'other':{}}])
def test_logical_encoding_matches_reference(value,tmp_path):
    expected=stream.canonical(value)
    assert b''.join(stream.chunks(value))==expected
    path=tmp_path/'record.gz';record=stream.save_gzip(path,value)
    assert gzip.decompress(path.read_bytes())==expected
    assert record['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert record['uncompressed_sha256']==hashlib.sha256(expected).hexdigest()

def test_deep_large_container_is_chunked_without_semantic_changes(tmp_path):
    value={'a':{'b':{'c':{'d':[{'key':'x'*1000,'i':i} for i in range(2200)]}}}}
    path=tmp_path/'large.gz';record=stream.save_gzip(path,value)
    assert record['max_canonical_chunk_bytes']<=stream.CHUNK_UPPER_BYTES
    assert record['uncompressed_sha256']==hashlib.sha256(stream.canonical(value)).hexdigest()
    assert json.loads(gzip.decompress(path.read_bytes()))==value

def test_failed_stream_retains_partial_and_never_publishes_complete_file(tmp_path):
    path=tmp_path/'bad.gz'
    with pytest.raises(ValueError):stream.save_gzip(path,{'x':[1,float('nan')]})
    assert not path.exists() and path.with_name(path.name+'.partial').exists()

def test_completed_archive_is_never_overwritten(tmp_path):
    path=tmp_path/'once.gz';stream.save_gzip(path,{'x':1});before=path.read_bytes()
    with pytest.raises(FileExistsError):stream.save_gzip(path,{'x':2})
    assert path.read_bytes()==before

def test_target_created_during_stream_is_not_overwritten(tmp_path):
    path=tmp_path/'race.gz'
    def guard(extra):
        if not path.exists():path.write_bytes(b'preserve this separately created artifact')
    with pytest.raises(FileExistsError):stream.save_gzip(path,{'x':1},guard=guard)
    assert path.read_bytes()==b'preserve this separately created artifact'
    assert path.with_name(path.name+'.partial').is_file()
