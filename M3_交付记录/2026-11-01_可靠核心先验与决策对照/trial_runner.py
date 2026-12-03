"""Frozen 24-world reliable-core decision comparison; no outcome-based selection."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

from forensics.evaluation.h5_reliable_evaluation import score_episode, summarize, compact_score
from forensics.inference.h5_spatial_prior_controls import build_variant, VARIANTS
from forensics.policies.h5_reliable_policy import (
    POLICIES, CompiledReliableCatalog, build_public_catalog, public_context,
)
from forensics.sim.h5_feedback_driver import (
    _belief, _ready, _timed, _verify_snapshot, canonical, digest, json_copy,
)
from forensics.sim.h5_reliable_core_env import ReliableCoreEnv, ReliableCoreConfig, ReliableCoreGeometry
from forensics.sim.h5_reliable_core_world import ReliableCoreWorld, make_reliable_payload

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VERSION='h5.reliable_prior_decision_trial.v1'
HQ='high_quality_area_cost_greedy'
MAX_REQUESTS=32
BUDGET_S=600.
SEEDS=tuple(range(2026110100,2026110124))
MAX_OUTPUT_BYTES=5*1024**3
MIN_FREE_BYTES=10*1024**3
_OUTPUT_ROOT=None
_OUTPUT_BYTES=0
_FILE_BYTES={}


def require(value,message):
    if not value: raise ValueError(message)


def set_output_root(root):
    global _OUTPUT_ROOT,_OUTPUT_BYTES,_FILE_BYTES
    _OUTPUT_ROOT=root.resolve()
    _FILE_BYTES={p.resolve():p.stat().st_size for p in root.rglob('*') if p.is_file()}
    _OUTPUT_BYTES=sum(_FILE_BYTES.values())


def write_bytes(path,data,*,exclusive=True):
    global _OUTPUT_BYTES
    path=path.resolve()
    require(_OUTPUT_ROOT is not None and path.is_relative_to(_OUTPUT_ROOT),'write outside trial output')
    # Include both old and new files during atomic replacement, not just the net size.
    require(_OUTPUT_BYTES+len(data)<=MAX_OUTPUT_BYTES,'5GiB cumulative artifact write limit reached')
    path.parent.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(path.parent).free-len(data)>=MIN_FREE_BYTES,'disk reserve exhausted')
    if exclusive:
        with path.open('xb') as f:f.write(data)
    else:
        temp=path.with_suffix(path.suffix+'.tmp')
        with temp.open('xb') as f:f.write(data)
        temp.replace(path)
    _OUTPUT_BYTES+=len(data)-_FILE_BYTES.get(path,0)
    _FILE_BYTES[path]=len(data)


def save(path,value,*,exclusive=True):
    write_bytes(path,canonical(value),exclusive=exclusive)


def save_gzip(path,value):
    logical=canonical(value)
    compressed=gzip.compress(logical,compresslevel=1,mtime=0)
    write_bytes(path,compressed)
    return dict(file_sha256=hashlib.sha256(compressed).hexdigest(),
                logical_sha256=hashlib.sha256(logical).hexdigest(),
                file_bytes=path.stat().st_size,logical_bytes=len(logical))


def source_hashes():
    paths=[p for p in (ROOT/'code/forensics').rglob('*.py')
           if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache'))]
    paths.extend(p for p in (ROOT/'code/forensics/fixtures').rglob('*') if p.is_file())
    paths.extend(HERE.glob('*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}


def static_view(world):
    return dict(cells={p:{k:world['cells'][p][k] for k in ('b','e','m')} for p in sorted(world['cells'])},
                source_degraded=world['source_degraded'],branch=world['branch'],intensity=world['lambda'])


def release_route_cache(geometry):
    """Release deterministic public shortest-path memoization between episodes."""
    count=len(geometry._trees)
    geometry._trees.clear()
    return count


def outcome_signature(public):
    # Ignore profile/episode aliases, retaining actual actions, costs, failures and reports.
    result=[]
    for step in public['actions']:
        ex=step['execution']
        result.append(dict(execution={k:ex[k] for k in ('action_id','actual_node','actual_position_m',
            'cost_s','cumulative_s','acquisition_success','processing_completed','failure_reason')},
            reports=[{k:r[k] for k in ('patch_id','quality','qualification','outcome')} for r in step['reports']],
            quality_rows=step['quality_rows']))
    return digest(result)


def prepare(output):
    require(not output.exists(),'new preparation directory required')
    output.mkdir(parents=True)
    set_output_root(output)
    geometry=ReliableCoreGeometry();catalog=build_public_catalog(geometry)
    require(len(catalog['patches'])==144 and len(catalog['actions'])==402,'full public catalog required')
    require(len(geometry.supported_patch_ids)==132 and len(geometry.unsupported_patch_ids)==12,'support changed')
    world=make_reliable_payload()
    agents={};audits={}
    for variant in VARIANTS:
        agents[variant],audits[variant]=build_variant(world,variant)
        require(variant=='center' or audits[variant]['changed_probability_positions']>0,'prior control is identity')
    require(len({digest(x) for x in agents.values()})==3,'priors not distinct')
    worlds=[dict(world_index=i,base_scene_id=f'reliable_dev_20261101_{i:04d}',seed=seed,split='development')
            for i,seed in enumerate(SEEDS)]
    episodes=[]
    for w in worlds:
        for policy in POLICIES:
            for variant in VARIANTS:
                index=len(episodes)
                episodes.append(dict(index=index,episode_id=f'episode_{index:04d}',
                    world_index=w['world_index'],base_scene_id=w['base_scene_id'],
                    policy_id=policy,prior_variant=variant,illumination='1',
                    output=f'episodes/episode_{index:04d}'))
    require(len(episodes)==216,'approved size differs')
    manifest=dict(schema_version=VERSION+'.private_manifest',visibility='runner_private_never_policy_input',
        worlds=worlds,episodes=episodes,world_payload=world,agent_payloads=agents,prior_audits=audits,
        catalog_sha256=digest(catalog),supported_patch_ids=list(geometry.supported_patch_ids),
        unsupported_patch_ids=list(geometry.unsupported_patch_ids),source_hashes=source_hashes(),
        contract=dict(max_requests=32,time_budget_s=600,max_pose_requests=3,independent_worlds=24,
            policies=list(POLICIES),priors=list(VARIANTS),prefixes=[0,8,16,32],
            core='E1 M0 normal_source g1 q>=.8 with original normal errors and capture failure',
            world_selection='fixed consecutive seed interval before generating any outcomes',
            no_completion_claim=True,model_api_calls=0,training=False,technical_failure='retain_and_stop',
            probability_tolerance='1e-9 over all 439 main/refined probabilities',
            route_cache_lifetime='one episode; recompute identical public routes across episodes',
            max_output_bytes=MAX_OUTPUT_BYTES,min_disk_free_bytes=MIN_FREE_BYTES,
            final_statistical_unit='world; prior/policy variants paired; development only'))
    save(output/'catalog.json',catalog);save(output/'manifest.json',manifest)
    write_bytes(output/'manifest.sha256',(digest(manifest)+'\n').encode())
    save(output/'preparation.json',dict(status='PREPARED',episodes=216,worlds=24,
        worlds_drawn=0,posteriors_computed=0,manifest_sha256=digest(manifest)))
    return manifest


def run_episode(spec,world_record,world_payload,agent_payload,geometry,catalog,directory):
    directory.mkdir(parents=True,exist_ok=False)
    started,cpu=time.monotonic(),time.process_time()
    patch_ids=set(catalog['patches']);policy=spec['policy_id']
    runtime=dict(calls=[],timing_basis='CPU/wall separate from simulated action cost')
    public=dict(schema_version=VERSION+'.episode',episode_id=spec['episode_id'],policy_id=policy,
        agent_prior_variant=spec['prior_variant'],illumination='1',catalog_sha256=catalog['catalog_sha256'],
        catalog_file_sha256=digest(catalog),
        run_status='RUNNING',start=None,actions=[],end=None,deliveries=[],decisions=[],publication_events=[])
    private=dict(meta=copy.deepcopy(spec),source_world=copy.deepcopy(world_record),environment=None)
    validation=dict(passed=False,full_probability_leaf_count=439,threshold='1e-9',checkpoints=[],
                    refined_by_input={},end_is_alias=False)
    cache={};attempts=Counter();env=None;failure=None;reason=None;score=None
    used=0;elapsed=0.;expected=None
    try:
        expected=static_view(ReliableCoreWorld(world_payload,world_record['seed']).snapshot())
        env=ReliableCoreEnv(world_base_payload=world_payload,agent_base_payload=agent_payload,
            config=ReliableCoreConfig(max_actions=MAX_REQUESTS,time_budget_s=BUDGET_S),geometry=geometry)
        start=_timed(runtime,'engine_reset',env.reset,world_record['seed'],episode_id=spec['episode_id'])
        require(static_view(env.private_snapshot()['world'])==expected,'world depends on agent prior')
        private['static_world_match']=True
        # ReliableCoreEnv already returns detached plain JSON. Keep that object
        # instead of copying the complete accumulated ledger a second time.
        public['start']=start;public['task']=copy.deepcopy(start['task'])
        public['task'].update(selection_protocol=policy,policy_id=policy,planned_script=None,
                              completion_rule_enabled=False)
        snapshot=start['provenance_snapshot']
        require(_verify_snapshot(snapshot,'start',validation,cache,runtime,patch_ids)['status']=='PASS','start blocked')
        initial=_belief(snapshot,patch_ids)
        node,position=start['agent']['node_id'],start['agent']['actual_position_m']
        selector=CompiledReliableCatalog(catalog)
        public['publication_events'].append(dict(prefix=0,simulated_s=0.,posterior_ready=True))
        while used<MAX_REQUESTS:
            context=_timed(runtime,'public_context',public_context,initial,snapshot,geometry=geometry,
                catalog=catalog,current_node=node,current_position_m=position,elapsed_s=elapsed,
                requests_used=used,time_budget_s=BUDGET_S,illumination=1.,pose_attempts=attempts,
                compiled_catalog=selector)
            before=digest(context)
            decision=_timed(runtime,'decision',selector.choose,context,policy)
            require(digest(context)==before,'policy mutated public state')
            public['decisions'].append(dict(context_before=context,decision=json_copy(decision),context_sha256=before))
            if decision['status']!='chosen':
                require(decision['status']=='terminated' and decision['action_id'] is None,'unexpected selector state')
                reason=decision.get('termination_reason') or decision['status'];break
            aid=decision['action_id'];candidate=next(a for a in catalog['actions'] if a['action_id']==aid)
            require(decision['pose_group_id']==candidate['pose_group_id'],'pose binding differs')
            attempts[candidate['pose_group_id']]+=1
            require(attempts[candidate['pose_group_id']]<=3,'pose cap exceeded')
            step=_timed(runtime,'engine_step',env.step,{'action_id':aid})
            public['actions'].append(step);used+=1
            ex=step['execution']
            require(ex['step_index']==used and ex['cumulative_s']>=elapsed,'cost/request order differs')
            elapsed=ex['cumulative_s'];node=ex['actual_node'];position=ex['actual_position_m']
            snapshot=step['provenance_snapshot']
            require(_verify_snapshot(snapshot,f'action_{used:02d}',validation,cache,runtime,patch_ids)['status']=='PASS',
                    'current inference unavailable or failed; never use stale posterior')
            public['publication_events'].append(dict(prefix=used,simulated_s=elapsed,posterior_ready=True))
            save(directory/'progress.json',dict(status='RUNNING',completed_requests=used,simulated_s=elapsed),exclusive=False)
            if step['ended']:
                reason='engine:'+str(step['end_reason'])
                require(step['end_reason']!='analysis_blocked','engine inference blocked');break
        reason=reason or 'request_cap_reached'
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        reason='technical_failure'
    finally:
        if env is not None and public['start'] is not None:
            try:
                end=_timed(runtime,'engine_finish',env.finish)
                public['end']=end;public['end']['driver_end_reason']=reason
                public['deliveries']=env.deliveries();private['environment']=env.private_snapshot()
                require(static_view(private['environment']['world'])==expected,'static world changed')
                if failure is None:
                    require(_ready(end['provenance_snapshot']),'end blocked')
                    check=_verify_snapshot(end['provenance_snapshot'],'end',validation,cache,runtime,patch_ids)
                    require(check['status']=='PASS' and not check['refined_recomputed'],'end must alias verified state')
                    validation['end_is_alias']=True
                    for record,verified in zip([public['start']]+public['actions'],validation['checkpoints']):
                        past=record['provenance_snapshot'];identity=digest(past['projection']['payload'])
                        require(identity==verified['input_sha256'] and past['posterior']==cache[identity]['main'],
                                'a previously returned public snapshot was mutated by later execution')
                    validation['detached_public_history_unchanged']=True
                    public['run_status']='PASS'
                    score=score_episode(public,private,list(geometry.supported_patch_ids))
            except BaseException as exc:
                if failure is None:failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
                reason='technical_finalization_failure'
        status='FAIL' if failure else 'PASS';public['run_status']=status
        validation.update(passed=failure is None,new_refined_inferences=len(validation['refined_by_input']))
        if failure:private['technical_failure']=failure;public['technical_failure']={'type':failure['type'],'reason':reason}
        runtime.update(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-started)
    artifacts={'public/episode.json.gz':public,'private/audit.json.gz':private,
               'validation/numerics.json.gz':validation,'evaluation/score.json.gz':score,'runtime.json.gz':runtime}
    hashes={name:save_gzip(directory/name,value) for name,value in artifacts.items()}
    save(directory/'receipt.json',dict(status=status,episode_id=spec['episode_id'],files=hashes,
        static_world_match=private.get('static_world_match',False)))
    if failure:return dict(status='FAIL',spec=spec,failure=failure),None
    row=dict(status='PASS',episode_id=spec['episode_id'],world_index=spec['world_index'],
        policy_id=policy,prior_variant=spec['prior_variant'],requests=used,simulated_s=elapsed,
        world_static_sha256=digest(expected),outcome_signature=outcome_signature(public),
        cpu_s=runtime['cpu_s'],wall_s=runtime['wall_s'],files=hashes)
    return row,score


def disk_guard(output):
    total=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    require(total<=MAX_OUTPUT_BYTES,'5GiB trial output limit exceeded')
    require(shutil.disk_usage(output).free>=MIN_FREE_BYTES,'10GiB free-space reserve exhausted')
    return total


def run(prepared,output,mode):
    require(not output.exists(),'new run directory required; no silent retry or resume')
    manifest=json.loads((prepared/'manifest.json').read_text())
    require(digest(manifest)==(prepared/'manifest.sha256').read_text().strip(),'manifest changed')
    require(source_hashes()==manifest['source_hashes'],'source/input changed after freeze')
    catalog=json.loads((prepared/'catalog.json').read_text())
    require(digest(catalog)==manifest['catalog_sha256'],'catalog changed')
    geometry=ReliableCoreGeometry();require(build_public_catalog(geometry)==catalog,'public geometry changed')
    output.mkdir(parents=True);set_output_root(output);disk_guard(output)
    save(output/'run_started.json',dict(status='RUNNING',mode=mode,manifest_sha256=digest(manifest),
        python=sys.version,executable=sys.executable,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    specs=manifest['episodes']
    if mode=='smoke':
        specs=[s for s in specs if s['world_index']==0 and (s['policy_id']==HQ or s['prior_variant']=='center')]
        require(len(specs)==5,'smoke must have three HQ priors and two center belief selectors')
    worlds={w['world_index']:w for w in manifest['worlds']}
    rows=[];scores=[];cpu=time.process_time();wall=time.monotonic()
    try:
        for spec in specs:
            disk_guard(output)
            save(output/'current_episode.json',dict(status='RUNNING',spec=spec),exclusive=False)
            row,score=run_episode(spec,worlds[spec['world_index']],manifest['world_payload'],
                manifest['agent_payloads'][spec['prior_variant']],geometry,catalog,output/spec['output'])
            rows.append(row)
            save(output/'completed_rows.json',rows,exclusive=False)
            require(row['status']=='PASS','episode failed; retained artifacts and stopping')
            scores.append(compact_score(score))
            del score
            print(json.dumps({k:v for k,v in row.items() if k!='files'},ensure_ascii=False),flush=True)
            same=[r for r in rows if r['world_index']==spec['world_index']]
            require(len({r['world_static_sha256'] for r in same})==1,'paired world mismatch')
            hq=[r for r in same if r['policy_id']==HQ]
            require(len({r['outcome_signature'] for r in hq})<=1,'HQ actions/reports differ across priors')
            release_route_cache(geometry)
            gc.collect()
        require(source_hashes()==manifest['source_hashes'],'source/input changed during run')
        output_bytes=disk_guard(output)
        if mode=='main':
            summary=summarize(scores,expected_base_ids=[w['base_scene_id'] for w in manifest['worlds']],expected_worlds=24)
        else:
            summary=dict(status='PASS',sample_role='five compatibility repeats of first frozen development world; not extra samples',
                episodes=len(rows),independent_worlds=1,
                actual_cpu_s=math.fsum(r['cpu_s'] for r in rows),
                estimated_main_cpu_s_from_mean=216*math.fsum(r['cpu_s'] for r in rows)/len(rows),
                estimated_main_cpu_s_from_slowest=216*max(r['cpu_s'] for r in rows),
                estimation_is_not_guarantee=True,HQ_prior_invariant_passed=True,
                requests_per_episode=[r['requests'] for r in rows])
        save(output/'summary.json',summary)
        save(output/'completion.json',dict(status='PASS',mode=mode,episodes=len(rows),
            manifest_sha256=digest(manifest),summary_sha256=digest(summary),
            cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall,
            output_bytes_before_summary=output_bytes,source_files_unchanged=True,
            all_439_probability_checks_passed=True,all_paired_worlds_match=True,HQ_prior_invariant_passed=True))
        return 0
    except BaseException as exc:
        save(output/'completion.json',dict(status='FAIL',mode=mode,completed=sum(r['status']=='PASS' for r in rows),
            attempted=len(rows),expected=len(specs),error_type=type(exc).__name__,message=str(exc),
            traceback=traceback.format_exc(),cpu_s=time.process_time()-cpu,no_automatic_retry=True))
        return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('prepare','smoke','main'),required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--prepared',type=Path)
    args=p.parse_args()
    if args.mode=='prepare':
        prepare(args.output.resolve());print('PREPARED: 24 worlds / 216 episodes; no worlds drawn',flush=True)
    else:
        require(args.prepared is not None,'--prepared is required')
        raise SystemExit(run(args.prepared.resolve(),args.output.resolve(),args.mode))


if __name__=='__main__':main()
