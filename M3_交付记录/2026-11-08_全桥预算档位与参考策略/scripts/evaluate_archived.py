"""Score an archived episode directory with streamed steps; writes scores_streamed.json.gz."""
import argparse, gzip, json, sys, time, resource
from pathlib import Path
HERE = Path(__file__).resolve(); ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'code')); sys.path.insert(0, str(HERE.parent))
from streaming_eval import lazy_public, load
from forensics.evaluation.h5_bridge_evaluation import score_episode
from forensics.evaluation.h5_inventory_review_evaluation import score_review_episode
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig

def main():
    p = argparse.ArgumentParser(); p.add_argument('directory', type=Path); p.add_argument('--episode-id', required=True); p.add_argument('--suffix', default='streamed')
    a = p.parse_args(); d = a.directory
    full = len(list((d / 'steps').glob('[0-9][0-9][0-9][0-9].json.gz')))
    delta = len(list((d / 'steps').glob('[0-9][0-9][0-9][0-9].delta.json.gz')))
    if full and delta:
        raise ValueError('mixed full/delta step archive')
    count = full or delta
    t = time.process_time()
    pub = lazy_public(d, episode_id=a.episode_id, count=count, external_events=[], termination=None)
    priv = load(d / 'private.json.gz')
    score = score_episode(pub, priv)
    t1 = time.process_time() - t
    out = d / f'scores_{a.suffix}.json.gz'
    with gzip.open(out, 'xt', encoding='utf-8') as f:
        json.dump(score, f, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    g = WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))
    t = time.process_time()
    review = score_review_episode(pub, load(d / 'review_audit.json.gz'), geometry=g, geometry_audits=priv['review_geometry_audits'])
    t2 = time.process_time() - t
    with gzip.open(d / f'review_scores_{a.suffix}.json.gz', 'xt', encoding='utf-8') as f:
        json.dump(review, f, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    print(json.dumps(dict(steps=count, score_status=score['status'], review_status=review['status'], score_cpu_s=t1,
        review_cpu_s=t2, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scores_bytes=out.stat().st_size, checkpoints=len(score['checkpoints']))))

if __name__ == '__main__': main()
