"""Canonical compact JSON in bounded C-encoded subtrees, no scientific edits."""
from pathlib import Path
import gzip,hashlib,json,math,os

CHUNK_UPPER_BYTES=8*1024*1024
SCALAR_LIMIT_BYTES=8*1024*1024

def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def _small(value,limit=CHUNK_UPPER_BYTES):
    # A conservative upper bound avoids trying a giant C encoding to discover
    # that it is giant. No source collection is materialized or modified.
    pending=[value];used=0;visited=0
    while pending:
        item=pending.pop();visited+=1
        if visited>100000:return False
        if isinstance(item,str):used+=6*len(item)+2
        elif item is None:used+=4
        elif isinstance(item,bool):used+=5
        elif isinstance(item,int):used+=len(str(item))+2
        elif isinstance(item,float):used+=32
        elif isinstance(item,dict):
            used+=2+4*len(item)
            if used>limit or visited+len(pending)+2*len(item)>100000:return False
            for key,v in item.items():pending.append(key);pending.append(v)
        elif isinstance(item,(list,tuple)):
            used+=2+len(item)
            if used>limit or visited+len(pending)+len(item)>100000:return False
            pending.extend(item)
        else:return False
        if used>limit:return False
    return True
def _key(key):
    if isinstance(key,str):return canonical(key)
    # Delegate all supported JSON key conversions and failures to the exact
    # reference encoder, including non-string numeric/None keys.
    return canonical({key:None})[1:-6]
def chunks(value,depth=0):
    if depth>=4 and _small(value):
        encoded=canonical(value)
        if len(encoded)>CHUNK_UPPER_BYTES:raise ValueError('canonical subtree exceeded its conservative bound')
        yield encoded;return
    if isinstance(value,dict):
        yield b'{'
        for index,key in enumerate(sorted(value)):
            if index:yield b','
            yield _key(key);yield b':'
            yield from chunks(value[key],depth+1)
        yield b'}'
    elif isinstance(value,(list,tuple)):
        yield b'['
        for index,item in enumerate(value):
            if index:yield b','
            yield from chunks(item,depth+1)
        yield b']'
    else:
        if isinstance(value,str) and len(value)*6+2>SCALAR_LIMIT_BYTES:raise ValueError('single scalar exceeds archive safety bound')
        encoded=canonical(value)
        if len(encoded)>SCALAR_LIMIT_BYTES:raise ValueError('single scalar exceeds archive safety bound')
        yield encoded

class _Sink:
    def __init__(self,raw,guard):self.raw=raw;self.guard=guard;self.hash=hashlib.sha256();self.bytes=0
    def write(self,data):
        if data:
            self.guard(len(data));self.raw.write(data);self.hash.update(data);self.bytes+=len(data)
        return len(data)
    def flush(self):return self.raw.flush()
    def tell(self):return self.raw.tell()

def save_gzip(path,value,*,guard=lambda extra:None):
    path=Path(path);partial=path.with_name(path.name+'.partial')
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    logical=hashlib.sha256();maximum=0;logical_bytes=0
    with partial.open('xb') as output:
        sink=_Sink(output,guard)
        with gzip.GzipFile(filename='',mode='wb',fileobj=sink,compresslevel=6,mtime=0) as compressed:
            buffer=bytearray()
            for block in chunks(value):
                logical.update(block);logical_bytes+=len(block);maximum=max(maximum,len(block));buffer.extend(block)
                if len(buffer)>=512*1024:compressed.write(buffer);buffer.clear()
            if buffer:compressed.write(buffer)
        output.flush();os.fsync(output.fileno())
        record=dict(bytes=sink.bytes,sha256=sink.hash.hexdigest(),uncompressed_sha256=logical.hexdigest(),
            logical_bytes=logical_bytes,max_canonical_chunk_bytes=maximum,archive_format='streamed_compact_canonical_json_gzip_v1')
    # Atomic no-overwrite publication, including a target created after the
    # initial existence check. Both paths are on the same output filesystem.
    os.link(partial,path)
    partial.unlink()
    return record
