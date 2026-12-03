"""Reproducible 2026-10-14 geometry/work-order engineering delivery.

Each stage writes a fresh directory. Historical outputs are never overwritten.
These are functional cases and short random episodes, not H5/H6 experiments.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from forensics.evidence.bridge_state_contract import write_json, replay
from forensics.evaluation.bridge_state_eval import aggregate
from forensics.scripts.bridge_state import load_config, run_episode, code_hash, split_for_base
from forensics.scripts.reference_bridge_delivery import export_geometry
from forensics.sim.bridge_reference import reference_parameters
from forensics.sim.bridge_state_env import BridgeStateEnv
from forensics.sim.bridge_observation import ObservationConfig


def fresh(path):
    path=Path(path)
    if path.exists():
        raise FileExistsError('Preserve previous evidence; choose a fresh directory: '+str(path))
    path.mkdir(parents=True)
    return path


def task_inventory(env):
    task=env._task
    candidate_components={c['component_id'] for c in task['candidates']}
    by_component={}
    for region in task['regions']:
        row=by_component.setdefault(region['component_id'],dict(regions=0,samples=0,area_m2=0.,
            task_kind=region['task_kind'],candidate_count=0))
        row['regions']+=1;row['samples']+=len(region['samples']);row['area_m2']+=region['area_m2']
    for candidate in task['candidates']:
        by_component[candidate['component_id']]['candidate_count']+=1
    return dict(task_id=task['id'],scope=task['scope'],regions=len(task['regions']),
        samples=sum(len(r['samples']) for r in task['regions']),candidates=len(task['candidates']),
        components=by_component,components_without_candidates=sorted(set(by_component)-candidate_components),
        regions_without_candidates=[r['id'] for r in task['regions'] if not any(c['region_id']==r['id'] for c in task['candidates'])],
        graph_summary={aid:dict(nodes=len(g.nodes),edges=len(g.edges),reachable=len(g.reachable()),
            start=g.start,x_range_m=[min(n.position[0] for n in g.nodes.values()),max(n.position[0] for n in g.nodes.values())])
            for aid,g in env._graphs.items()},source_hash=code_hash(),
        claims='nominal geometry and executable work-order inventory; not evidence completeness or calibrated risk')


def model_stage(cfg,out):
    out=fresh(out);started=time.perf_counter();env=BridgeStateEnv(cfg)
    geometry=export_geometry(env._geometry)
    geometry['geometry_revision']=cfg.bridge.geometry_revision
    write_json(out/'bridge_geometry.json',geometry)
    write_json(out/'parameters.json',reference_parameters(cfg.bridge))
    write_json(out/'environment_config.json',asdict(cfg))
    write_json(out/'public_task.json',env._task)
    inventory=task_inventory(env);inventory['build_wall_clock_s']=time.perf_counter()-started
    write_json(out/'task_inventory.json',inventory)
    from forensics.scripts.repair_previews import previews
    (out/'previews').mkdir();previews(env._geometry,env._task,out/'previews')
    return inventory


def scripted_candidates(env,whole=True):
    candidates=[c for c in env._task['candidates'] if c['mode']=='measure']
    selected=[]
    supports=('A0','P1','P2','P3','A4') if whole else ('P2',)
    for support in supports:
        for i in range(1,5):
            cid=f'{support}_B_G{i}'
            options=[c for c in candidates if c['component_id']==cid and c['agent_id']=='spatial'
                     and c.get('nominal_measurement_opportunity',False)]
            if not options:
                raise AssertionError('No executable nominal bearing candidate: '+cid)
            selected.append(min(options,key=lambda c:(c['nominal_distance_m'],c['id'])))
        if support.startswith('P'):
            for i in (1,2):
                options=[c for c in candidates if c['component_id']==f'{support}_C{i}' and c['agent_id']=='spatial']
                if not options:raise AssertionError('No column candidate')
                selected.append(min(options,key=lambda c:(c['nominal_distance_m'],c['id'])))
    for cid in ('RAIL_L','RAIL_R'):
        options=sorted((c for c in candidates if c['component_id']==cid and c['agent_id']=='ground'),
            key=lambda c:(c['camera_position_m'][0],c['id']))
        if options:
            selected.extend([options[0],options[len(options)//2],options[-1]])
    return [dict(action_id=c['id'],agent_id=c['agent_id']) for c in selected]


def write_visualization(env,result,path):
    world=[]
    for defect in result['private']['defects']:
        surface=env._geometry.surface(defect['surface_id'])
        world.append(dict(truth_id=defect['truth_id'],surface_id=defect['surface_id'],category=defect['category'],
            task_kind=defect['task_kind'],attributes=defect['attributes'],
            center_world_m=surface.point(defect['u_m'],defect['v_m']),
            support_world_m=[surface.point(u,v) for u,v in defect['support_uv_m']]))
    write_json(path/'visualization_only.json',dict(access='renderer_and_human_only_not_policy_input',world_defects=world))


def cases_stage(cfg,out):
    out=fresh(out);index=[]
    ideal=replace(cfg,platform_profile='ideal',observation=ObservationConfig(ideal=True),max_actions=64,time_budget_s=3600.)
    specs=[('whole_bridge_traverse',ideal),
        ('p2_complete_column_scope',replace(ideal,scope='p2_mixed')),
        ('ground_only_keeps_below_deck_gaps',replace(ideal,agent_ids=('ground',),max_actions=12)),
        ('noisy_whole_bridge_short_episode',replace(cfg,max_actions=8,time_budget_s=240.))]
    for i,(purpose,config) in enumerate(specs):
        env=BridgeStateEnv(config)
        if purpose=='ground_only_keeps_below_deck_gaps':
            candidates=[c for c in env._task['candidates'] if c['agent_id']=='ground' and c['mode']=='measure']
            actions=[dict(action_id=c['id'],agent_id=c['agent_id']) for c in candidates[::max(1,len(candidates)//8)][:8]]
        elif purpose=='noisy_whole_bridge_short_episode':actions=None
        else:actions=scripted_candidates(env,whole=config.scope=='whole_bridge')
        eid=f'episode_{i:03d}';directory=out/eid
        result=run_episode(env,7100+i,eid,actions=actions,policy='random',out=directory)
        validation=replay(result['start']['task'],result['results'])
        if purpose=='whole_bridge_traverse':
            assert all(r['execution']['navigation_success'] and r['execution']['acquisition_success'] for r in result['results'])
            assert len(result['results'])==len(actions)
            observed_assets={p['surface_id'] for p in result['end']['report']['assets']}
            expected={r['surface_id'] for r in result['start']['task']['regions'] if r['task_kind']=='known_asset'}
            assert observed_assets==expected,('bearing acquisition missing',expected-observed_assets)
            measurements_ready=all(p['attributes'].get(key,{}).get('status')=='estimated'
                for p in result['end']['report']['assets'] for key in ('offset_m','gap_m'))
            assert measurements_ready, 'bearing visits must produce actual reference-supported measurements'
        if purpose=='ground_only_keeps_below_deck_gaps':
            assert result['end']['end_reason']!='declared_complete'
            assert any('_B_G' in rid for rid in result['metrics']['coverage_gaps'])
        write_visualization(env,result,directory)
        index.append(dict(episode_id=eid,purpose=purpose,seed=7100+i,replay=validation,
            observed_asset_count=len(result['end']['report']['assets']),end_reason=result['end']['end_reason'],
            source_hash=code_hash(),configuration=asdict(config),wall_clock_s=result['wall_clock_s']))
        print(json.dumps(dict(finished=eid,purpose=purpose,actions=validation['executions']),ensure_ascii=False),flush=True)
    write_json(out/'episode_index.json',dict(episodes=index,claims='functional engineering cases; no H5/H6 effectiveness claim'))
    return dict(cases=len(index),all_replays_passed=True,source_hash=code_hash())


def smoke_stage(cfg,out,count):
    out=fresh(out)
    # Short executions exercise independent layouts and serialization without
    # presenting a development runtime budget as the later calibrated protocol.
    config=replace(cfg,max_actions=8,time_budget_s=240.,samples_per_axis=2)
    env=BridgeStateEnv(config);metrics=[];manifest=[]
    for i in range(count):
        seed=8100+i;eid=f'episode_{i:04d}'
        result=run_episode(env,seed,eid,policy='random',out=out/eid)
        metrics.append(result['metrics']);manifest.append(dict(episode_id=eid,seed=seed,
            base_scene=f'base_{seed}',stable_split=split_for_base(f'base_{seed}'),use='engineering_smoke_only',
            replay=replay(result['start']['task'],result['results'])))
        if (i+1)%10==0:print(json.dumps(dict(smoke_completed=i+1,total=count)),flush=True)
    summary=aggregate(metrics)
    summary.update(configuration=asdict(config),source_hash=code_hash(),
        note='100 short random engineering episodes if count=100; not calibrated research trials or full-work-order success evidence')
    write_json(out/'aggregate.json',summary);write_json(out/'private_manifest.json',manifest)
    return summary


def sensitivity_stage(cfg,out):
    out=fresh(out);rows=[]
    variants=[('baseline',cfg),
        ('priority_half',replace(cfg,column_priority_bottom_m=.5,column_priority_top_m=.25,column_priority_connection_margin_m=.125)),
        ('priority_large',replace(cfg,column_priority_bottom_m=1.5,column_priority_top_m=.75,column_priority_connection_margin_m=.375)),
        ('coarser_motion',replace(cfg,motion_max_step_m=6.)),
        ('finer_surface_samples',replace(cfg,samples_per_axis=4))]
    baseline=None
    for label,config in variants:
        started=time.perf_counter();env=BridgeStateEnv(config);inventory=task_inventory(env)
        areas={cid:r['area_m2'] for cid,r in inventory['components'].items()}
        if baseline is None:baseline=areas
        assert areas.keys()==baseline.keys()
        assert all(abs(areas[cid]-baseline[cid])<1e-8 for cid in areas)
        rows.append(dict(variant=label,configuration=asdict(config),inventory=inventory,
            priority_area_by_component_m2=env._task.get('priority_area_by_component_m2'),
            wall_clock_s=time.perf_counter()-started))
        print(json.dumps(dict(sensitivity_completed=label)),flush=True)
    result=dict(variants=rows,all_required_areas_preserved=True,
        claims='input geometry/availability sensitivity only; no risk, accuracy or cost-performance inference',source_hash=code_hash())
    write_json(out/'sensitivity.json',result);return dict(variants=len(rows),all_required_areas_preserved=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['model','cases','smoke','sensitivity'])
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=100)
    args=parser.parse_args();cfg=load_config(args.config)
    if args.episodes<1:parser.error('positive episode count required')
    functions=dict(model=model_stage,cases=cases_stage,sensitivity=sensitivity_stage)
    result=smoke_stage(cfg,args.out,args.episodes) if args.stage=='smoke' else functions[args.stage](cfg,args.out)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__':main()
