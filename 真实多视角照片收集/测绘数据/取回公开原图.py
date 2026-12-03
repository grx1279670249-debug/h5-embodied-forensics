"""从 KU Leuven 的公开 ZIP 成员直接取回原始 JPEG。默认取十个示例组，可用 --all 获取完整人工多视角组。"""
import argparse
import csv
import hashlib
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

def read_table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def download_one(row, archive, destination):
    path = destination / '原图' / row['bridge'] / Path(row['image_path']).name
    expected_hash = row['image_sha256']
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
        return
    start = int(archive['local_header_offset'])
    size = int(archive['bytes'])
    if size != int(archive['compressed_bytes']):
        raise ValueError('当前取件器只读取原样存储的 JPEG')
    url = 'https://rdr.kuleuven.be/api/access/datafile/' + archive['datafile_id']
    request = Request(url, headers={'Range': f'bytes={start}-{start + size + 511}',
                                    'Accept-Encoding': 'identity'})
    temp = path.with_name(path.name + f'.{os.getpid()}.part')
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as remote:
                if remote.status != 206 or not remote.headers['Content-Range'].startswith(f'bytes {start}-'):
                    raise ValueError('源站未返回请求的分段')
                header = remote.read(30)
                if header[:4] != b'PK\x03\x04' or struct.unpack_from('<H',header,8)[0] != 0:
                    raise ValueError('ZIP 成员与目录不符')
                name_length, extra_length = struct.unpack_from('<HH', header, 26)
                if remote.read(name_length).decode('utf-8') != archive['member']:
                    raise ValueError('文件名与索引不符')
                remote.read(extra_length)
                digest = hashlib.sha256()
                left = size
                with temp.open('wb') as output:
                    while left:
                        block = remote.read(min(left, 256 * 1024))
                        if not block:
                            raise IOError('原图传输中断')
                        output.write(block)
                        digest.update(block)
                        left -= len(block)
            if digest.hexdigest() != expected_hash:
                raise ValueError('原图与发布方 SHA-256 不符')
            temp.replace(path)
            print('OK', row['bridge'], path.name, flush=True)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='获取 288 个已建立多视角对应的人工标注组')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error('workers 应为 1–16')
    root = Path(__file__).resolve().parent
    target = args.output or root
    locations = {r['member']: r for r in read_table(root / 'UBID_全部原图位置.csv')}
    paths = {}
    name = '五桥_同实体多相机人工标注索引.csv' if args.all else '已选组_原图及定位.csv'
    for row in read_table(root / name):
        paths.setdefault(row['zip_member'], row)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(download_one, row, locations[member], target) for member, row in paths.items()]
        for job in jobs:
            job.result()

if __name__ == '__main__':
    main()
