"""Predeclared model-A inputs; never choose cases from outcomes or truth."""
from __future__ import annotations

import copy
import hashlib
import json
from itertools import product
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'fixtures/h5_offline_v1/public/case_0001.json'
SOURCE_SHA256 = '4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297'
NOISES = {
    'center': ['0.50', '0.05', '0.40', '0.05'],
    'eta25': ['0.25', '0.075', '0.60', '0.075'],
    'eta75': ['0.75', '0.025', '0.20', '0.025'],
    'uniform': ['0.25', '0.25', '0.25', '0.25'],
}
LIGHTS = ('1', '0.60', '0.20')
OUTCOMES = ((False, 'indeterminate'), (True, 'buckling_cue'),
            (True, 'suspected'), (True, 'local_no_detection'))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode()


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def base_payload(illumination='1', noise='center'):
    """Build the declared public prior without generating a world."""
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('frozen original public prior changed')
    data = json.loads(raw)
    data['reports'] = []
    data['schema_version'] = 'h5.model_a.v1'
    data['observation_model'] = {
        'schema_version': 'h5.observation_a.v1',
        'illumination': illumination,
        'noise_distribution': copy.deepcopy(NOISES[noise]),
    }
    return data


def report(pid, index, outcome_index, quality, prefix='math'):
    admitted, outcome = OUTCOMES[outcome_index]
    return dict(id=f'{prefix}:{index}:{pid}', patch_id=pid, source_group='visual_0',
                repeat_group='visual_0:' + pid, modality='visual', quality=quality,
                qualification=admitted, outcome=outcome)


def development_plan(actions):
    """8 ID-selected train groups, 96 paired arms, 16 declared mechanisms."""
    bases = []
    index = 0
    while len(bases) < 8:
        name = f'model_a_dev_{index:06d}'
        sha = hashlib.sha256(name.encode()).hexdigest()
        if int(sha[:8], 16) % 10 < 6:
            bases.append(dict(base_scene_id=name, split='train',
                              seed=int(sha[:16], 16), sha256=sha))
        index += 1
    natural = []
    for b, base in enumerate(bases):
        for l, light in enumerate(LIGHTS):
            for n, noise in enumerate(NOISES):
                natural.append(dict(id=f'episode_{len(natural):04d}', **base,
                                    pair_group=b, illumination=light, noise=noise,
                                    actions=list(actions), kind='natural_development'))
    mechanisms = []
    target = 'P2_C1:shell:r00:s1_1'
    for index, (b, e, m, c) in enumerate(product((False, True), repeat=4)):
        mechanisms.append(dict(
            id=f'mechanism_{index:04d}', seed=42000 + index,
            illumination='0.60', noise='center', actions=list(actions),
            kind='directed_mechanism_fixture',
            reset=dict(cell_overrides={target: dict(b=b, e=e, m=m)},
                       source_degraded_override=c,
                       execution_uniform_overrides={str(t): {'acquisition': 0.99}
                                                    for t in range(1, 9)})))
    return dict(schema_version='h5.model_a.design.v1', natural=natural,
                mechanisms=mechanisms, source_sha256=SOURCE_SHA256,
                boundaries={'max_requests': 8, 'time_budget_s': 600,
                            'test_data_generated': False,
                            'selection_from_outcomes': False})


def analytic_inputs():
    """432 nonempty + 12 empty public mathematical inputs, with no execution."""
    for light in LIGHTS:
        for noise in NOISES:
            base = base_payload(light, noise)
            tag = f'g{light}_{noise}'
            yield 'empty_' + tag, copy.deepcopy(base)
            pids = sorted(p['id'] for p in base['scope']['patches'])
            for k, length, phase in product((1, 2, 4), (1, 2, 8), range(4)):
                payload = copy.deepcopy(base)
                for t in range(length):
                    for i, pid in enumerate(pids[:k]):
                        payload['reports'].append(report(
                            pid, t, (i + t + phase) % 4,
                            ('0.80', '0.55', '0.300001')[(i + t) % 3]))
                yield f'analytic_{tag}_k{k}_t{length}_p{phase}', payload


def long_inputs():
    """18 declared histories, each yielded with every complete-round prefix."""
    for light, length, mode in product(LIGHTS, (8, 32), ('positive', 'conflict', 'cycle')):
        base = base_payload(light, 'center')
        pids = sorted(p['id'] for p in base['scope']['patches'])
        tag = f'long_g{light}_t{length}_{mode}'
        yield tag + '_prefix000', copy.deepcopy(base)
        for t in range(length):
            for i, pid in enumerate(pids):
                outcome = 1 if mode == 'positive' else (1 if t % 2 == 0 else 3) if mode == 'conflict' else (i+t) % 4
                base['reports'].append(report(pid, t, outcome, ('0.80', '0.55')[t % 2]))
            yield tag + f'_prefix{t+1:03d}', copy.deepcopy(base)


def legacy_inputs():
    """All old cases, exact report prefixes; alter only the new schema fields."""
    for path in sorted(SOURCE.parent.glob('case_*.json')):
        data = json.loads(path.read_text())
        for size in range(len(data['reports']) + 1):
            old = copy.deepcopy(data)
            old['reports'] = old['reports'][:size]
            adapted = copy.deepcopy(old)
            adapted['schema_version'] = 'h5.model_a.v1'
            adapted['observation_model'] = base_payload()['observation_model']
            yield path.stem + f'_prefix{size:03d}', old, adapted
