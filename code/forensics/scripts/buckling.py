"""Generate, run, replay and evaluate the single-column development protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

from forensics.engineering.p2_column import load_p2_column_engineering
from forensics.engineering.run_config import read_run_settings, write_run_engineering
from forensics.sim.buckling_env import BucklingEnv, BucklingConfig
from forensics.sim.buckling_world import WorldConfig
from forensics.state.buckling_state import BucklingEvidenceLedger
from forensics.evidence.buckling_contract import replay
from forensics.evidence.bridge_state_contract import write_json, write_jsonl, read_jsonl
from forensics.evaluation.buckling_eval import evaluate, aggregate
from forensics.scripts.bridge_state import split_for_base, code_hash


def choose_action(start, ledger, policy, rng):
    """Public-only functional policies, not calibrated H5 or trained H6."""
    candidates = start['task']['actions']
    if policy in {'visual_sequence', 'first_cue'}:
        candidates = [a for a in candidates if a['modality']=='visual']
    else:
        candidates = [a for a in candidates if a['modality']=='visual' or (
            a['nominal_contact_available'] and (a['method']!='relative_change' or a['baseline_available']))]
    if not candidates:
        return None
    if policy=='random':
        return {'action_id':rng.choice(candidates)['id']}
    visited = {r['execution']['action_id'] for r in ledger.records}
    action = next((a for a in candidates if a['id'] not in visited), None)
    return None if action is None else {'action_id':action['id']}


def run_episode(env, seed=0, episode_id='episode_000', *, policy='visual_sequence',
                actions=None, reset_kwargs=None, out=None, engineering=None):
    if out is not None and Path(out).exists():
        raise FileExistsError('refuse overwrite: ' + str(out))
    start = env.reset(seed, episode_id=episode_id, **(reset_kwargs or {}))
    ledger = BucklingEvidenceLedger(start); records = []; inputs = []
    rng = random.Random(13)  # policy randomness is independent of private world seed
    scripted = None if actions is None else iter(actions)
    support = []
    while not ledger.ended:
        action = next(scripted, None) if scripted is not None else choose_action(start, ledger, policy, rng)
        if action is None: break
        inputs.append(dict(action=action, prior=start['prior'], state=ledger.report()))
        result = env.step(action); ledger.apply(result); records.append(result)
        if policy=='first_cue' and ledger.positive_cue_ids():
            support = ledger.positive_cue_ids()[:1]
            break
    # Evidence judgment and termination reason remain separate, including a
    # valid observation arriving on the final allowed action.
    reason = (records[-1]['end_reason'] if records and records[-1]['ended'] else
              'positive_declared' if support else 'transferred')
    end = env.finish(reason, ledger.report(support))
    private = env._evaluation_snapshot()
    metrics = evaluate(start, records, private, end)
    result = dict(start=start, records=records, end=end, private=private, metrics=metrics)
    if out is not None:
        out = Path(out); (out/'public').mkdir(parents=True); (out/'private').mkdir()
        write_json(out/'public/start.json', start); write_jsonl(out/'public/executions.jsonl', records)
        write_jsonl(out/'public/model_inputs.jsonl', inputs); write_json(out/'public/end.json', end)
        write_json(out/'private/truth.json', private); write_json(out/'private/evaluation.json', metrics)
        write_json(out/'private/run_metadata.json', dict(seed=seed, base_scene_id=f'buckling_base_{seed}',
            split=split_for_base(f'buckling_base_{seed}'), config=asdict(env.config), policy=policy,
            code_hash=code_hash(), pairing='same base scene and per-action occurrence noise; group all variants together',
            interpretation='functional development run; no H5 training or risk calibration'))
        write_run_engineering(out, engineering)
        manifest = {str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(out.rglob('*')) if p.is_file()}
        write_json(out/'private/artifact_sha256.json', manifest)
    return result


def _run_config(path):
    default = Path(__file__).resolve().parents[1] / 'configs/buckling/default.json'
    data, profile_path = read_run_settings(path, default)
    if 'world' in data:
        data['world'] = WorldConfig(**data['world'])
    return BucklingConfig(**data), profile_path


def load_config(path):
    return _run_config(path)[0]


def load_environment(path=None):
    config, profile_path = _run_config(path)
    env = BucklingEnv(config)
    engineering = None if profile_path is None else load_p2_column_engineering(env._geometry, profile_path)
    return env, engineering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['generate','run','smoke','fixed-suite','replay','evaluate'])
    parser.add_argument('--out', type=Path); parser.add_argument('--input', type=Path)
    parser.add_argument('--config'); parser.add_argument('--seed', type=int, default=15000)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--policy', choices=['visual_sequence','first_cue','random'], default='visual_sequence')
    parser.add_argument('--prior', choices=['informative','uniform','miscalibrated'], default='informative')
    args = parser.parse_args()
    if args.command in {'replay','evaluate'}:
        if args.input is None: parser.error('--input required')
        start = json.loads((args.input/'public/start.json').read_text())
        records = read_jsonl(args.input/'public/executions.jsonl')
        result = replay(start, records) if args.command=='replay' else evaluate(start, records,
            json.loads((args.input/'private/truth.json').read_text()), json.loads((args.input/'public/end.json').read_text()))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False)); return
    if args.out is None: parser.error('--out required')
    if args.out.exists(): raise FileExistsError('refuse overwrite: ' + str(args.out))
    if args.command=='fixed-suite':
        from forensics.scripts.buckling_delivery import deliver
        print(json.dumps(deliver(args.out),ensure_ascii=False,allow_nan=False)); return
    env, engineering = load_environment(args.config)
    if args.command=='generate':
        start = env.reset(args.seed, prior_mode=args.prior)
        (args.out/'public').mkdir(parents=True); (args.out/'private').mkdir()
        write_json(args.out/'public/start.json', start); write_json(args.out/'private/truth.json', env._evaluation_snapshot())
        write_run_engineering(args.out, engineering)
        print('Generated public scope/prior and isolated private three-layer world'); return
    if args.command=='run':
        result = run_episode(env, args.seed, policy=args.policy, reset_kwargs={'prior_mode':args.prior},
                             out=args.out, engineering=engineering)
        print(json.dumps(result['metrics'], ensure_ascii=False, allow_nan=False)); return
    if args.episodes < 1: parser.error('positive --episodes required')
    args.out.mkdir(parents=True)
    metrics = []; manifest = []
    for index in range(args.episodes):
        seed = args.seed+index; eid = f'episode_{index:04d}'; base = f'buckling_base_{seed}'
        result = run_episode(env, seed, eid, policy=args.policy, reset_kwargs={'prior_mode':args.prior},
                             out=args.out/eid, engineering=engineering)
        metrics.append(result['metrics'])
        manifest.append(dict(public_id=eid, seed=seed, base_scene_id=base, split=split_for_base(base)))
    summary = aggregate(metrics)
    write_json(args.out/'aggregate.json', summary); write_json(args.out/'private_manifest.json', manifest)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__=='__main__':
    main()
