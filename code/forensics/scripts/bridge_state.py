"""CLI: generate, run, replay, evaluate, fixed-suite and smoke (no GUI/network)."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict,replace
from pathlib import Path

from forensics.engineering.p2_column import load_p2_column_engineering
from forensics.engineering.run_config import read_run_settings, write_run_engineering
from forensics.evidence.bridge_state_contract import write_json,write_jsonl,read_jsonl,replay,public_copy
from forensics.evaluation.bridge_state_eval import evaluate,aggregate
from forensics.sim.bridge_state_env import BridgeStateEnv,BridgeStateConfig,InvalidAction
from forensics.sim.bridge_observation import ObservationConfig
from forensics.sim.bridge_geometry import BridgeConfig
from forensics.sim.bridge_reference import DrawingBridgeConfig
from forensics.sim.bridge_agents import AgentConfig
from forensics.sim.bridge_scenarios import fixed_scenario,SCENARIOS
from forensics.state.bridge_state import BridgeEvidenceState

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs/bridge_state/default.json'


def choose_action(start,state,policy,rng):
    candidates=start['task']['candidates']
    if not candidates:return None
    if policy=='random':c=rng.choice(candidates)
    elif policy=='coverage':
        # Public, transparent baseline: local gap/visits then nominal path cost.
        options=[(state.action_features(c['id']),c) for c in candidates if c['mode']=='measure']
        options=[(f,c) for f,c in options if f['nominal_path_s'] is not None]
        if not options:return None
        _,c=min(options,key=lambda fc:(not fc[0]['region_gap'],fc[0]['visits'],fc[0]['nominal_path_s'],fc[1]['id']))
    else:raise ValueError('unknown policy')
    return dict(type='inspect',agent_id=c['agent_id'],action_id=c['id'])


def run_episode(env,seed=0,episode_id='episode_000',policy='random',actions=None,reset_kwargs=None,out=None,*,engineering=None):
    started=time.perf_counter();start=env.reset(seed,episode_id=episode_id,**(reset_kwargs or {}));state=BridgeEvidenceState(start)
    results=[];model_inputs=[];rng=random.Random(seed+991);invalid=0
    script=None if actions is None else iter(actions)
    while not state.ended:
        if script is not None:action=next(script,None)
        else:action=choose_action(start,state,policy,rng)
        if action is None:break
        try:features=state.action_features(action['action_id'])
        except (ValueError,KeyError,TypeError):
            invalid+=1
            if invalid>=3:break
            continue
        try:result=env.step(action)
        except InvalidAction:
            invalid+=1
            if invalid>=3:break
            continue
        model_inputs.append(dict(execution_id=result['execution']['id'],action=dict(action),
            state_features=features,history_event_ids=list(state.events)))
        results.append(result);state.apply(result)
        if policy=='coverage' and state.rule_can_declare() and not state.ended:
            break
    reason=(results[-1]['end_reason'] if results and results[-1]['ended'] else
            'execution_error' if invalid>=3 else 'declared_complete' if state.rule_can_declare() else 'transferred')
    end=env.finish(reason,state.report());private=env._evaluation_snapshot();metrics=evaluate(start['task'],private,end)
    wall=time.perf_counter()-started
    replay(start['task'],results)
    if out is not None:
        out=Path(out)
        if out.exists():raise FileExistsError('output already exists; preserve previous run: '+str(out))
        (out/'public').mkdir(parents=True);(out/'private').mkdir()
        write_run_engineering(out, engineering)
        write_json(out/'public/start.json',start);write_jsonl(out/'public/executions.jsonl',results)
        write_jsonl(out/'public/model_inputs.jsonl',model_inputs)
        write_json(out/'public/end.json',end);write_json(out/'private/truth.json',private)
        write_json(out/'private/evaluation.json',metrics)
        seen=set();qualified=set();measured=set();labels=[]
        acquisitions={a['execution_id']:a for a in private['acquisitions']}
        instances={d['truth_id'] for d in private['defects'] if d['task_kind']=='instances'}
        for result in results:
            ex=result['execution'];audit=acquisitions.get(ex['id'],{})
            current={x for x in audit.get('detection_truth_ids',[]) if x in instances}
            coverage=audit.get('coverage',{});now_good={k for k,q in coverage.items() if q>=start['task']['quality_threshold']}
            now_attributes={(d['truth_id'],p) for d in audit.get('attribute_evidence',[]) if d['truth_id'] is not None for p in d['measured_properties']}
            labels.append(dict(execution_id=ex['id'],new_true_instances=len(current-seen),
                newly_qualified_samples=len(now_good-qualified),new_measured_attributes=len(now_attributes-measured),
                actually_visible_samples=len(coverage),mean_observed_quality=None if not coverage else sum(coverage.values())/len(coverage),
                simulated_cost_s=ex['elapsed_s'],navigation_success=ex['navigation_success'],acquisition_success=ex['acquisition_success']))
            seen|=current;qualified|=now_good;measured|=now_attributes
        write_jsonl(out/'private/supervision.jsonl',labels)
        write_json(out/'private/run_metadata.json',dict(wall_clock_s=wall,code_hash=code_hash(),
            config=asdict(env.config),policy=policy,seed=seed,invalid_actions=invalid,
            pairing='same base world; RNG indexed by stable agent and its action occurrence, not identical across differing actions'))
    return dict(start=start,results=results,end=end,private=private,metrics=metrics,wall_clock_s=wall,model_inputs=model_inputs)


def code_hash():
    root=Path(__file__).resolve().parents[1]
    files=sorted(p for folder in ('sim','evidence','state','evaluation','scripts','engineering') for p in (root/folder).glob('*.py'))
    h=hashlib.sha256()
    for p in files:h.update(str(p.relative_to(root)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def split_for_base(base_scene_id:str) -> str:
    bucket=int(hashlib.sha256(base_scene_id.encode()).hexdigest()[:8],16)%10
    return 'train' if bucket<6 else 'selection' if bucket<8 else 'calibration' if bucket==8 else 'test'


def _read_config(path):
    data, profile_path = read_run_settings(path, DEFAULT_CONFIG)
    if 'bridge' in data:
        cls=DrawingBridgeConfig if data['bridge'].get('prototype')=='four_box_reference_v1' else BridgeConfig
        if cls is DrawingBridgeConfig:
            # Pre-repair JSON has no revision field: never silently reinterpret
            # an archived explicit bridge configuration using new defaults.
            data['bridge'].setdefault('geometry_revision','legacy_2026_10_02')
        data['bridge']=cls(**data['bridge'])
    else:data['bridge']=DrawingBridgeConfig()
    if 'observation' in data:data['observation']=ObservationConfig(**data['observation'])
    if 'agent_ids' in data:data['agent_ids']=tuple(data['agent_ids'])
    if 'agent_configs' in data:data['agent_configs']=tuple(AgentConfig(**a) for a in data['agent_configs'])
    return BridgeStateConfig(**data), profile_path


def load_config(path):
    config, _ = _read_config(path)
    return config


def load_environment(path=None):
    config, profile_path = _read_config(path)
    env = BridgeStateEnv(config)
    engineering = None if profile_path is None else load_p2_column_engineering(env._geometry, profile_path)
    return env, engineering


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['generate','run','replay','evaluate','fixed-suite','smoke'])
    parser.add_argument('--out',type=Path);parser.add_argument('--input',type=Path);parser.add_argument('--config')
    parser.add_argument('--seed',type=int,default=1000);parser.add_argument('--episodes',type=int,default=100)
    parser.add_argument('--policy',choices=['random','coverage'],default='random')
    args=parser.parse_args()
    if args.command in {'replay','evaluate'}:
        source=args.input
        start=json.loads((source/'public/start.json').read_text())
        if args.command=='replay':result=replay(start['task'],read_jsonl(source/'public/executions.jsonl'))
        else:result=evaluate(start['task'],json.loads((source/'private/truth.json').read_text()),json.loads((source/'public/end.json').read_text()))
        print(json.dumps(result,ensure_ascii=False,allow_nan=False));return
    if args.out is None:parser.error('--out required')
    if args.out.exists():raise FileExistsError('refuse overwrite: '+str(args.out))
    if args.command != 'fixed-suite':
        env, engineering = load_environment(args.config)
    if args.command=='run':
        result=run_episode(env,args.seed,policy=args.policy,out=args.out,engineering=engineering)
        print(json.dumps(result['metrics'],ensure_ascii=False));return
    args.out.mkdir(parents=True)
    if args.command=='generate':
        start=env.reset(args.seed)
        (args.out/'public').mkdir();(args.out/'private').mkdir()
        write_run_engineering(args.out, engineering)
        write_json(args.out/'public/start.json',start);write_json(args.out/'private/truth.json',env._evaluation_snapshot())
        print('Generated public task and separately stored private world');return
    metrics=[];manifest=[]
    if args.command=='fixed-suite':
        for index,sid in enumerate(SCENARIOS):
            env,actions,reset=fixed_scenario(sid)
            result=run_episode(env,100+index,f'episode_{index:03d}',actions=actions,reset_kwargs=reset,out=args.out/f'episode_{index:03d}')
            metrics.append(result['metrics']);manifest.append(dict(public_id=f'episode_{index:03d}',scenario=sid,description=SCENARIOS[sid],seed=100+index))
    else:
        if args.episodes<1:parser.error('positive episode count required')
        for i in range(args.episodes):
            result=run_episode(env,args.seed+i,f'episode_{i:04d}',args.policy,out=args.out/f'episode_{i:04d}',engineering=engineering)
            metrics.append(result['metrics']);manifest.append(dict(public_id=f'episode_{i:04d}',base_scene=f'base_{args.seed+i}',seed=args.seed+i,
                split=split_for_base(f'base_{args.seed+i}')))
    write_json(args.out/'private_manifest.json',manifest);write_json(args.out/'aggregate.json',aggregate(metrics))
    print(json.dumps(aggregate(metrics),ensure_ascii=False))


if __name__=='__main__':main()
