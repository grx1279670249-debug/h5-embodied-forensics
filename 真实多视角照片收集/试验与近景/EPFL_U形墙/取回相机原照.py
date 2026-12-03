#!/usr/bin/env python3
"""Read camera JPEGs from Constantin & Beyer's six-volume Figshare archive."""
import argparse
import bisect
import csv
import os
import re
import struct
import subprocess
import tempfile
import time
import uuid
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHUNK = 32 * 1024 * 1024


def read_table(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def range_set(text):
    result = set()
    for item in text.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item)
        if not match:
            raise argparse.ArgumentTypeError("使用 79 或 76-80,82 形式")
        lo, hi = int(match[1]), int(match[2] or match[1])
        if hi < lo:
            raise argparse.ArgumentTypeError("加载步上界须大于等于下界")
        result.update(range(lo, hi + 1))
    return result


def selected(row, args):
    name = row["archive_member"]
    if args.specimen and f"_{args.specimen}_" not in name:
        return False
    if args.post and "_post_testing/" not in name:
        return False
    if args.steps is not None:
        match = re.search(r"/LS(\d+)/", name)
        if not match or int(match[1]) not in args.steps:
            return False
    return not args.filename or Path(name).name in args.filename


def valid_file(path, row):
    if not path.is_file() or path.stat().st_size != int(row["bytes"]):
        return False
    crc = 0
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            crc = zlib.crc32(block, crc)
    return f"{crc:08x}" == row["crc32_original"]


def read_http(volume, start, end):
    # HTTP endpoints may hand out stale signed redirects. Request a fresh URL on retry.
    for attempt in range(4):
        url = volume["download_url"] + "?range_request=" + uuid.uuid4().hex
        with tempfile.TemporaryDirectory() as td:
            headers = Path(td) / "response"
            result = subprocess.run(
                ["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "600", "--speed-time", "45", "--speed-limit", "1024",
                 "--max-filesize", str(end - start), "--range", f"{start}-{end-1}",
                 "-D", str(headers), url], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            expected = f"content-range: bytes {start}-{end-1}/{volume['bytes']}"
            if (result.returncode == 0 and len(result.stdout) == end - start
                    and expected in headers.read_text().lower().splitlines()):
                return result.stdout
            message = result.stderr.decode(errors="replace").strip() or "HTTP Range 长度或响应头不匹配"
        if attempt < 3:
            time.sleep(2 ** attempt)
    raise OSError(f"{volume['archive']} bytes {start}..{end-1}: {message}")


def read_span(start, end, volumes, offsets, archive_dir):
    chunks = []
    while start < end:
        i = bisect.bisect_right(offsets, start) - 1
        v = volumes[i]
        stop = min(end, offsets[i + 1])
        a, b = start - offsets[i], stop - offsets[i]
        if archive_dir:
            with (archive_dir / v["archive"]).open("rb") as f:
                f.seek(a)
                data = f.read(b - a)
            if len(data) != b - a:
                raise OSError(f"分卷长度不足: {v['archive']}")
        else:
            data = read_http(v, a, b)
        chunks.append(data)
        start = stop
    return b"".join(chunks)


def batches(rows):
    batch = []
    start = end = 0
    for row in rows:
        offset = int(row["local_header_offset"])
        # All members in this published archive have short path and ZIP extra fields.
        stop = offset + int(row["deflated_bytes"]) + 1024
        if batch and (offset > end + 65536 or stop - start > CHUNK):
            yield start, end, batch
            batch = []
        if not batch:
            start = offset
        end = stop
        batch.append(row)
    if batch:
        yield start, end, batch


def extract(row, data, base, dest):
    name = row["archive_member"]
    off = int(row["local_header_offset"]) - base
    if data[off:off + 4] != b"PK\x03\x04":
        raise ValueError(f"ZIP 成员头不符: {name}")
    path_size, extra = struct.unpack_from("<HH", data, off + 26)
    path_end = off + 30 + path_size
    if data[off + 30:path_end].decode() != name:
        raise ValueError(f"ZIP 成员名不符: {name}")
    begin = path_end + extra
    end = begin + int(row["deflated_bytes"])
    image = zlib.decompress(data[begin:end], -15)
    if len(image) != int(row["bytes"]) or f"{zlib.crc32(image):08x}" != row["crc32_original"]:
        raise ValueError(f"原始 JPEG 长度或 CRC32 不符: {name}")
    path = dest / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
        try:
            tmp.write(image)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    os.replace(partial, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--specimen", choices=["TUC", "TUD"])
    filt = p.add_mutually_exclusive_group()
    filt.add_argument("--steps", type=range_set, help="例如 78-80 或 100,103-104")
    filt.add_argument("--post", action="store_true", help="只匹配试后专门目录")
    p.add_argument("--filename", action="append", help="可重复，如 IMG_4825.JPG")
    p.add_argument("--all", action="store_true", help="全部 1,690 个 JPEG（含施工等）")
    p.add_argument("--archive-dir", type=Path, help="读取已下载的六个原分卷；省略时用网络 HTTP Range")
    p.add_argument("--list", action="store_true", help="仅列文件和大小")
    p.add_argument("--out", type=Path, help="输出根，内部保留作者目录；续取时沿用同一根")
    args = p.parse_args()
    if args.all and (args.specimen or args.steps or args.post or args.filename):
        p.error("--all 请单独用，或改用筛选参数")
    if not (args.all or args.specimen or args.steps or args.post or args.filename):
        p.error("请选择试件/阶段/文件，或 --all")
    if not args.out and not args.list:
        p.error("下载请指定 --out；估算清单请指定 --list")
    rows = [r for r in read_table("作者归档照片目录.tsv") if selected(r, args)]
    print(f"已选 {len(rows)} 张，{sum(int(r['bytes']) for r in rows):,} 字节", flush=True)
    if not rows:
        raise SystemExit("未找到符合条件的照片")
    if args.list:
        for row in rows:
            print(row["archive_member"], row["bytes"], sep="\t")
        return
    rows = [r for r in rows if not valid_file(args.out / r["archive_member"], r)]
    print(f"剩余 {len(rows)} 张", flush=True)
    volumes = read_table("原始下载分卷.tsv")
    offsets = [0]
    for volume in volumes:
        offsets.append(offsets[-1] + int(volume["bytes"]))
    done = 0
    for start, end, batch in batches(sorted(rows, key=lambda r: int(r["local_header_offset"]))):
        data = read_span(start, min(end, offsets[-1]), volumes, offsets, args.archive_dir)
        for row in batch:
            extract(row, data, start, args.out)
        done += len(batch)
        print(f"本次已校验并保存 {done}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
