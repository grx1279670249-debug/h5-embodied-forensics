"""Archive-only delta encoding of per-step snapshots (layer ③, experimenter record).

The robot's runtime state, fact ledger, policies and evaluators are unchanged.
Each step is stored as the step without its snapshot plus a structural diff of
the snapshot against the previous published snapshot (step 1 against
start['snapshot']). Decoding is copy-on-write: unchanged subtrees are shared
with the previous snapshot, changed paths get fresh containers, nothing that
was previously returned is mutated.

Diff grammar (JSON):
  {"=": value}                      replace whole value
  {"+": [items]}                    list: previous list followed by items
  {"d": {key: diff}, "x": [keys]}   dict: per-key diffs, deleted keys
Equal values produce no entry. Only dicts recurse; other changed values are
replaced, except lists that extend their predecessor (append).
"""
from __future__ import annotations

SCHEMA = 'h5.whole_bridge_step_delta.v1'


def diff(a, b):
    if type(a) is dict and type(b) is dict:
        d = {}
        for k, v in b.items():
            if k not in a:
                d[k] = {'=': v}
            elif a[k] != v or type(a[k]) is not type(v):
                d[k] = diff(a[k], v)
        x = [k for k in a if k not in b]
        out = {}
        if d:
            out['d'] = d
        if x:
            out['x'] = x
        return out if out else {'d': {}}
    if type(a) is list and type(b) is list and len(b) > len(a) and b[:len(a)] == a:
        return {'+': b[len(a):]}
    return {'=': b}


def apply(a, delta):
    if '=' in delta:
        return delta['=']
    if '+' in delta:
        return a + delta['+']
    out = dict(a)
    for k in delta.get('x', ()):
        del out[k]
    for k, sub in delta.get('d', {}).items():
        out[k] = apply(a.get(k), sub) if k in a else sub['=']
    return out


def encode(step, previous_snapshot):
    body = {k: v for k, v in step.items() if k != 'snapshot'}
    return dict(schema_version=SCHEMA, step=body, snapshot_delta=diff(previous_snapshot, step['snapshot']))


def decode(record, previous_snapshot):
    if record.get('schema_version') != SCHEMA:
        raise ValueError('unknown step delta schema')
    step = dict(record['step'])
    step['snapshot'] = apply(previous_snapshot, record['snapshot_delta'])
    return step
