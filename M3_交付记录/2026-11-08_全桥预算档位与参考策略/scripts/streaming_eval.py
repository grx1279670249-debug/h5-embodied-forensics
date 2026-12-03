"""Evaluate an archived episode without materializing the full public tape.

The frozen evaluators consume public['actions'] only by one sequential
iteration (and never by index or len()), so a lazy sequence that reads each
step from the archived steps/NNNN.json.gz is semantically identical. The
streamed values are the same files that were concatenated into public.json.gz;
end/start/external events come from the archived files. Equality of the
streamed bytes and public.json.gz is checked separately (sha of concatenation).
"""
import gzip, json, sys
from pathlib import Path

from step_delta import decode


class LazySteps(list):
    """list subclass so isinstance(actions, list) holds; iteration streams from disk.

    Reads full steps (NNNN.json.gz) when present, otherwise delta records
    (NNNN.delta.json.gz) decoded against the previous snapshot, starting from
    start['snapshot']. Delta archives were verified byte-identical on decode.
    """
    def __init__(self, directory, count, start_snapshot=None):
        super().__init__()
        self._d, self._n, self._start = Path(directory), count, start_snapshot
    def __iter__(self):
        prev = self._start
        for i in range(1, self._n + 1):
            full = self._d / f'{i:04d}.json.gz'
            if full.exists():
                with gzip.open(full, 'rt', encoding='utf-8') as f:
                    step = json.load(f)
            else:
                with gzip.open(self._d / f'{i:04d}.delta.json.gz', 'rt', encoding='utf-8') as f:
                    step = decode(json.load(f), prev)
            prev = step['snapshot']
            yield step
    def __len__(self):
        return self._n
    def __getitem__(self, k):
        raise TypeError('random access is not part of the streaming evaluator contract')

def load(p):
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        return json.load(f)

def lazy_public(directory, *, episode_id, count, external_events, termination):
    d = Path(directory)
    start = load(d / 'start.json.gz')
    return dict(schema_version='h5.whole_bridge_development_public_episode.v1', run_status='PASS',
                episode_id=episode_id, start=start, actions=LazySteps(d / 'steps', count, start['snapshot']),
                end=load(d / 'end.json.gz'), external_events=external_events,
                controller_termination=termination, formal_effectiveness_claim=False, full_task_complete=False,
                engineering_grade=None, engineering_grade_status='NOT_ASSESSED')
