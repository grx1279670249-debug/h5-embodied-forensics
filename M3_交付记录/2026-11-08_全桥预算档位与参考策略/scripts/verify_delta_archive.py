"""Convert an archived full-snapshot episode to delta form and verify exact reconstruction.

Checks for every step: canonical JSON (sort_keys, no NaN) of the decoded step
equals that of the original full step file. Writes delta files to a new
directory; the original archive is never modified.
"""
import argparse, gzip, hashlib, json, sys, time, resource
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step_delta import encode, decode


def canon(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def load(p):
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(); p.add_argument('source', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); src, out = a.source, a.output
    out.mkdir(parents=True, exist_ok=False)
    t = time.process_time()
    count = len(list((src / 'steps').glob('[0-9][0-9][0-9][0-9].json.gz')))
    prev = load(src / 'start.json.gz')['snapshot']
    dec_prev = prev
    orig_hash, dec_hash = hashlib.sha256(), hashlib.sha256()
    delta_bytes = 0; mismatches = []
    for i in range(1, count + 1):
        step = load(src / 'steps' / f'{i:04d}.json.gz')
        rec = encode(step, prev)
        path = out / f'{i:04d}.delta.json.gz'
        with gzip.GzipFile(path, 'xb', mtime=0) as f:
            f.write(canon(rec))
        delta_bytes += path.stat().st_size
        back = decode(load(path), dec_prev)
        co, cd = canon(step), canon(back)
        orig_hash.update(co); dec_hash.update(cd)
        if co != cd:
            mismatches.append(i)
        prev, dec_prev = step['snapshot'], back['snapshot']
    full_bytes = sum(f.stat().st_size for f in (src / 'steps').glob('[0-9][0-9][0-9][0-9].json.gz'))
    result = dict(steps=count, mismatching_steps=mismatches, all_steps_identical=not mismatches,
                  original_steps_canonical_sha256=orig_hash.hexdigest(), decoded_steps_canonical_sha256=dec_hash.hexdigest(),
                  full_step_bytes=full_bytes, delta_step_bytes=delta_bytes, ratio=delta_bytes / full_bytes,
                  cpu_s=time.process_time() - t, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out.parent / (out.name + '_verification.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
