"""Frozen 48-episode development pilot over four previously archived worlds.

The source/world manifest is runner-private. Selectors receive only the old
strict public JSON context and (for HQ) separately versioned public counts.
No old science module, fixture, evaluator policy list, or result is rewritten.
Prepare first; run once. A failed episode is retained and stops the batch.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

from forensics.evaluation.h5_feedback_evaluation import score_prediction
from forensics.inference.h5_spatial_prior_controls import build_variant, VARIANTS
from forensics.policies.h5_feedback_policy import CompiledCatalog
from forensics.policies.h5_quality_policy import (
    CompiledQualityCatalog, POLICY_ID as HQ_POLICY, high_quality_counts_from_snapshot,
)
from forensics.scripts.h5_model_a_design import base_payload
from forensics.sim.h5_feedback_driver import (
    _belief, _ready, _timed, _verify_snapshot, build_public_catalog, canonical,
    digest, json_copy, public_context, require,
)
from forensics.sim.h5_model_a_env import ModelAConfig
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_separated_env import SeparatedModelAEnv


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECOVERY = ROOT/'M3_交付记录/2026-10-31_原链回收与完整信息链诊断'
POLICIES = ('feedback_belief_greedy', HQ_POLICY)
LIGHTS = ('1', '0.20')
VERSION = 'h5.quality_spatial_prior_pilot.v1'
MAX_REQUESTS = 8
BUDGET_S = 600.


def compact_hash(value):
    raw=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def static_view(world):
    return dict(cells={p:{k:world['cells'][p][k] for k in ('b','e','m')}
                       for p in sorted(world['cells'])},
                source_degraded=world['source_degraded'],branch=world.get('branch'),
                intensity=world.get('lambda'))


def write_json(path, value, *, exclusive=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb' if exclusive else 'wb') as stream:
        stream.write(canonical(value))


def write_gzip(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    logical=canonical(value)
    with path.open('xb') as stream:
        with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=stream,mtime=0) as zipped:
            zipped.write(logical)
    return dict(file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                logical_sha256=hashlib.sha256(logical).hexdigest(),
                file_bytes=path.stat().st_size,logical_bytes=len(logical))


def read_bound_gzip(path, binding):
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==binding['file_sha256'],'source compressed SHA differs')
    logical=gzip.decompress(raw)
    require(hashlib.sha256(logical).hexdigest()==binding['logical_sha256'],'source logical SHA differs')
    return json.loads(logical)


def source_hashes():
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted((ROOT/'code/forensics').rglob('*.py'))
             if not any(s in p.parts for s in ('.venv','__pycache__','.pytest_cache'))}
    sources[str(Path(__file__).resolve().relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return sources


def prepare(output):
    require(not output.exists(),'preparation requires a new output directory')
    output.mkdir(parents=True)
    verification=json.loads((RECOVERY/'压缩及逻辑SHA核对.json').read_text())
    require(verification['status']=='PASS' and verification['files']==1400,'minimum source recovery not verified')
    bindings={r['path']:r for r in json.loads((RECOVERY/'预期压缩及逻辑SHA256.json').read_text())}
    worlds=[]
    # Exact physical first-four rule, fixed before any new pilot outcomes.
    for index in range(4):
        suffix=f'world_{index:04d}/feedback_episode_{index:04d}_0_0/private/audit.json.gz'
        rel='main/'+suffix
        archived=read_bound_gzip(RECOVERY/'recovered_trial'/rel,bindings[rel])
        env=archived['environment'];world=env['world']
        require(env['seed']==world['seed'],'source seed binding differs')
        expected=static_view(world)
        compatibility={}
        for li,light in enumerate(LIGHTS):
            p=f'main/world_{index:04d}/feedback_episode_{index:04d}_{li}_2/public/episode.json.gz'
            require(p in bindings,'missing original center feedback source')
            compatibility[light]=copy.deepcopy(bindings[p])
        worlds.append(dict(world_index=index,base_scene_id=archived['meta']['base_scene_id'],
            seed=env['seed'],source_private=copy.deepcopy(bindings[rel]),
            expected_static=expected,expected_static_sha256=compact_hash(expected),
            center_feedback_sources=compatibility))
    geometry=get_geometry();catalog=build_public_catalog(geometry)
    write_json(output/'frozen/catalog.json',catalog)
    configurations={}
    for light in LIGHTS:
        world=base_payload(light,'center')
        light_name='bright' if light=='1' else 'weak'
        world_path=f'frozen/{light_name}/world.json'
        write_json(output/world_path,world)
        configurations[light]=dict(world_path=world_path,world_sha256=digest(world),agents={})
        for variant in VARIANTS:
            agent,audit=build_variant(world,variant)
            if variant != 'center':
                require(audit['changed_probability_positions'] > 0,
                        'declared spatial intervention is an identity on the actual frozen fixture')
            path=f'frozen/{light_name}/{variant}.json'
            write_json(output/path,agent)
            write_json(output/f'frozen/{light_name}/{variant}_audit.json',audit)
            configurations[light]['agents'][variant]=dict(path=path,sha256=digest(agent))
        require(len({r['sha256'] for r in configurations[light]['agents'].values()}) == len(VARIANTS),
                'spatial controls must be distinct on the actual frozen fixture')
    episodes=[]
    for world in worlds:
        for light in LIGHTS:
            for policy in POLICIES:
                for variant in VARIANTS:
                    index=len(episodes)
                    episodes.append(dict(index=index,episode_id=f'episode_{index:04d}',
                        world_index=world['world_index'],illumination=light,
                        policy_id=policy,prior_variant=variant,output=f'episodes/episode_{index:04d}'))
    require(len(episodes)==48,'frozen pilot size changed')
    manifest=dict(schema_version=VERSION+'.private_manifest',
        visibility='runner_private_never_policy_input',source_world_rule='physical world_0000 through world_0003; no outcome selection',
        worlds=worlds,episodes=episodes,configurations=configurations,
        catalog_path='frozen/catalog.json',catalog_sha256=digest(catalog),
        catalog_content_sha256=catalog['catalog_sha256'],source_hashes=source_hashes(),
        contract=dict(max_requests=8,time_budget_s=600,max_requests_per_pose=3,
            source_worlds=4,lights=list(LIGHTS),policies=list(POLICIES),agent_priors=list(VARIANTS),
            completion_rule_enabled=False,technical_failure='retain_current_artifacts_and_stop_no_retry',
            sample_role='four old development worlds; no formal superiority or significance claim',
            main_refined_probability_tolerance='1e-9',new_training=False,model_api_calls=0))
    write_json(output/'manifest.json',manifest)
    (output/'manifest.sha256').write_text(digest(manifest)+'\n')
    write_json(output/'preparation.json',dict(status='PREPARED',manifest_sha256=digest(manifest),
        episodes=48,worlds=4,scientific_episodes_executed=0,python=sys.version,
        python_executable=sys.executable,platform=platform.platform()))
    return manifest


def task_view(original, policy):
    task=copy.deepcopy(original)
    task.update(engine_schema_version=original['schema_version'],engine_task_id=original['id'],
        schema_version=VERSION+'.task',id='p2_c1_quality_spatial_prior_development_v1',
        selection_protocol=policy,policy_id=policy,planned_script=None,
        posterior_feedback_enabled=policy=='feedback_belief_greedy',
        completion_rule_enabled=False,effective_confirmation_evaluation_enabled=False,
        max_requests_per_nominal_pose=3,nominal_quality_is_not_acquired_evidence=True)
    if 'main_script' in task:
        task['baseline_reference_script']=task.pop('main_script')
    return task


def score_snapshot(snapshot, truth, areas, prefix, cost):
    require(_ready(snapshot),'cannot score a stale/blocked posterior')
    reports=snapshot['projection']['payload']['reports']
    seen={r['patch_id'] for r in reports}
    high={r['patch_id'] for r in reports if float(r['quality'])>=.8}
    result=score_prediction(snapshot['posterior'],truth['cells'],areas,seen)
    return dict(prefix=prefix,simulated_s=cost,score=result,
        diagnostics=dict(report_count=len(reports),observed_positions=len(seen),high_quality_positions=len(high),
            true_B_positions=sum(c['b'] for c in truth['cells'].values()),
            observed_true_B_positions=sum(truth['cells'][p]['b'] for p in seen),
            high_quality_true_B_positions=sum(truth['cells'][p]['b'] for p in high),
            true_B_reports=sum(truth['cells'][r['patch_id']]['b'] for r in reports),
            high_quality_true_B_reports=sum(truth['cells'][r['patch_id']]['b'] and float(r['quality'])>=.8 for r in reports)))


def public_high_quality_counts(snapshot, patch_ids):
    """Serialize the trusted public engine boundary before strict policy IO.

    In-memory numerical diagnostics can contain tuples; the backend contract
    accepts only JSON. This copies the public snapshot, preserving scientific
    numbers and reports rather than weakening the policy's input validator.
    """
    return high_quality_counts_from_snapshot(json_copy(snapshot), sorted(patch_ids))


def outcome_signature(public):
    """Only executed physical/report science fields, no run/profile identities."""
    rows=[]
    for step in public['actions']:
        ex=step['execution']
        rows.append(dict(action_id=ex['action_id'],actual_node=ex['actual_node'],
            actual_position_m=ex['actual_position_m'],cost_s=ex['cost_s'],
            cumulative_s=ex['cumulative_s'],acquisition_success=ex['acquisition_success'],
            processing_completed=ex['processing_completed'],failure_reason=ex['failure_reason'],
            reports=[{k:r[k] for k in ('patch_id','quality','qualification','outcome')} for r in step['reports']],
            quality_rows=step['quality_rows']))
    return rows


def compare_science(left,right):
    """Identity aliases ignored; finite floats checked at the old 1e-9 scale."""
    if isinstance(left,dict):
        require(isinstance(right,dict) and set(left)==set(right),'science fields changed')
        for key in left:compare_science(left[key],right[key])
    elif isinstance(left,list):
        require(isinstance(right,list) and len(left)==len(right),'science sequence length differs')
        for a,b in zip(left,right):compare_science(a,b)
    elif type(left) in (int,float) and type(right) in (int,float):
        require(math.isfinite(left) and math.isfinite(right) and abs(left-right)<=1e-9,'science numeric value differs')
    else:
        require(left==right,'science value differs')


def run_episode(spec, world_record, world_payload, agent_payload, geometry, catalog, directory):
    directory.mkdir(parents=True,exist_ok=False)
    started,started_cpu=time.monotonic(),time.process_time()
    policy=spec['policy_id'];patch_ids=set(catalog['patches'])
    runtime=dict(calls=[],timing_basis='simulated execution seconds are separate from CPU/wall; engine includes SH')
    public=dict(schema_version=VERSION+'.episode',episode_id=spec['episode_id'],policy_id=policy,
        agent_prior_variant=spec['prior_variant'],illumination=spec['illumination'],catalog_sha256=catalog['catalog_sha256'],
        run_status='RUNNING',start=None,actions=[],end=None,deliveries=[],decisions=[],publication_events=[])
    private=dict(meta=copy.deepcopy(spec),source_world=copy.deepcopy(world_record),environment=None)
    validation=dict(passed=False,full_probability_leaf_count=439,threshold='1e-9',
                    checkpoints=[],refined_by_input={},end_is_alias=False)
    scores=dict(schema_version=VERSION+'.evaluation',visibility='private_evaluation_only',
        source_world_index=world_record['world_index'],policy_id=policy,prior_variant=spec['prior_variant'],
        illumination=spec['illumination'],engineering_completion_assessed=False,checkpoints=[],terminal=None)
    cache={};attempts=Counter();env=None;failure=None;reason=None
    elapsed=0.;used=0
    try:
        env=SeparatedModelAEnv(world_base_payload=world_payload,agent_base_payload=agent_payload,
            config=ModelAConfig(max_actions=8,time_budget_s=600.),geometry=geometry)
        start=_timed(runtime,'engine_reset',env.reset,world_record['seed'],episode_id=spec['episode_id'])
        generated=static_view(env.private_snapshot()['world'])
        require(generated==world_record['expected_static']
                and compact_hash(generated)==world_record['expected_static_sha256'],
                'same archived source world was not reproduced exactly')
        private['static_world_match']=True
        public['start']=copy.deepcopy(start)
        public['start']['task']=task_view(start['task'],policy)
        public['task']=copy.deepcopy(public['start']['task'])
        snapshot=start['provenance_snapshot']
        check=_verify_snapshot(snapshot,'start',validation,cache,runtime,patch_ids)
        require(check['status']=='PASS','initial posterior is not ready')
        initial=_belief(snapshot,patch_ids)
        node,position=start['agent']['node_id'],start['agent']['actual_position_m']
        areas={r['id']:float(r['area_m2']) for r in world_payload['scope']['patches']}
        scores['checkpoints'].append(score_snapshot(snapshot,generated,areas,0,0.))
        public['publication_events'].append(dict(prefix=0,simulated_s=0.,posterior_ready=True))
        selector=CompiledQualityCatalog(catalog) if policy==HQ_POLICY else CompiledCatalog(catalog)
        while used<8:
            context=_timed(runtime,'public_context',public_context,initial,snapshot,geometry=geometry,
                catalog=catalog,current_node=node,current_position_m=position,elapsed_s=elapsed,
                requests_used=used,time_budget_s=600.,illumination=spec['illumination'],pose_attempts=attempts)
            counts=public_high_quality_counts(snapshot,patch_ids)
            context_hash,counts_hash=digest(context),digest(counts)
            decision=(_timed(runtime,'decision',selector.choose,context,counts) if policy==HQ_POLICY
                      else _timed(runtime,'decision',selector.choose,context,'feedback_belief_greedy'))
            require(digest(context)==context_hash and digest(counts)==counts_hash,'selector mutated public data')
            public['decisions'].append(dict(context_before=context,high_quality_report_counts=counts,
                decision=json_copy(decision),context_sha256=context_hash,high_quality_counts_sha256=counts_hash))
            if decision['status']!='chosen':
                reason=decision.get('termination_reason') or decision['status']
                require(decision['status']=='terminated' and decision['action_id'] is None,
                        'selector blocked or returned unsupported status')
                break
            aid=decision['action_id'];candidate=next(a for a in catalog['actions'] if a['action_id']==aid)
            require(decision['pose_group_id']==candidate['pose_group_id'],'selected pose binding differs')
            attempts[candidate['pose_group_id']]+=1
            require(attempts[candidate['pose_group_id']]<=3,'pose cap exceeded')
            step=_timed(runtime,'engine_step',env.step,{'action_id':aid})
            public['actions'].append(copy.deepcopy(step))
            execution=step['execution'];used+=1
            require(execution['step_index']==used and execution['cumulative_s']>=elapsed,'execution prefix/cost differs')
            elapsed=execution['cumulative_s'];node=execution['actual_node'];position=execution['actual_position_m']
            snapshot=step['provenance_snapshot']
            check=_verify_snapshot(snapshot,f'action_{used:02d}',validation,cache,runtime,patch_ids)
            require(check['status']=='PASS','current posterior blocked; never backfill')
            scores['checkpoints'].append(score_snapshot(snapshot,generated,areas,used,elapsed))
            public['publication_events'].append(dict(prefix=used,simulated_s=elapsed,posterior_ready=True))
            write_json(directory/'progress.json',dict(status='RUNNING',completed_requests=used,
                last_action=aid,last_primary_scores=dict(area_brier=scores['checkpoints'][-1]['score']['local']['full_scope']['area_brier'],
                    global_brier=scores['checkpoints'][-1]['score']['global_event']['brier']),
                scope='partial marker only; full current episode is not claimed complete'),exclusive=False)
            if step['ended']:
                reason='engine:'+str(step['end_reason'])
                require(step['end_reason']!='analysis_blocked','engine inference blocked')
                break
        reason=reason or 'request_cap_reached'
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        reason='technical_failure'
    finally:
        if env is not None and public['start'] is not None:
            try:
                end=_timed(runtime,'engine_finish',env.finish)
                public['end']=copy.deepcopy(end);public['end']['driver_end_reason']=reason
                public['deliveries']=env.deliveries();private['environment']=env.private_snapshot()
                require(compact_hash(static_view(private['environment']['world']))==world_record['expected_static_sha256'],
                        'static world changed during episode')
                if failure is None:
                    end_snapshot=end['provenance_snapshot']
                    require(_ready(end_snapshot) and digest(end_snapshot['projection']['payload']) in cache,
                            'end introduced new/blocked inference input')
                    end_check=_verify_snapshot(end_snapshot,'end',validation,cache,runtime,patch_ids)
                    require(end_check['status']=='PASS' and end_check['refined_recomputed'] is False,'end is not a verified alias')
                    validation['end_is_alias']=True
                    scores['terminal']=score_snapshot(end_snapshot,generated,areas,used,elapsed)
                    if policy=='feedback_belief_greedy' and spec['prior_variant']=='center':
                        binding=world_record['center_feedback_sources'][spec['illumination']]
                        old=read_bound_gzip(RECOVERY/'recovered_trial'/binding['path'],binding)
                        compare_science(outcome_signature(public),outcome_signature(old))
                        validation['legacy_center_feedback_execution_reports_match']=True
                        validation['legacy_posterior_values_compared']=False
            except BaseException as exc:
                if failure is None:
                    failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
                reason='technical_finalization_failure'
        status='FAIL' if failure else 'PASS'
        public['run_status']=status
        scores.update(status=status,termination=reason,action_count=used,total_simulated_s=elapsed)
        validation.update(passed=failure is None,new_refined_inferences=len(validation['refined_by_input']),
                          validated_same_input_aliases=sum(r.get('alias_of') is not None for r in validation['checkpoints']))
        if failure:
            private['technical_failure']=failure
            public['technical_failure']=dict(type=failure['type'],reason=reason)
        runtime['totals']={category:{key:math.fsum(r[key] for r in runtime['calls'] if r['category']==category)
                                    for key in ('cpu_s','wall_s')}
                           for category in sorted({r['category'] for r in runtime['calls']})}
        runtime.update(cpu_s=time.process_time()-started_cpu,wall_s=time.monotonic()-started,
                       simulated_seconds_not_added_to_cpu=True)
    artifacts=dict(public=public,private=private,validation=validation,scores=scores,runtime=runtime)
    names=dict(public='public/episode.json.gz',private='private/audit.json.gz',
               validation='validation/numerics.json.gz',scores='evaluation/score.json.gz',runtime='runtime.json.gz')
    hashes={name:write_gzip(directory/name,artifacts[field]) for field,name in names.items()}
    receipt=dict(status=status,episode_id=spec['episode_id'],files=hashes,
                 static_world_match=private.get('static_world_match',False),
                 known_partial_progress='progress.json' if (directory/'progress.json').exists() else None)
    write_json(directory/'receipt.json',receipt)
    if failure:
        return dict(status='FAIL',episode_id=spec['episode_id'],failure_type=failure['type'])
    return dict(status='PASS',episode_id=spec['episode_id'],world_index=spec['world_index'],
        illumination=spec['illumination'],policy_id=policy,prior_variant=spec['prior_variant'],
        area_brier=scores['terminal']['score']['local']['full_scope']['area_brier'],
        global_brier=scores['terminal']['score']['global_event']['brier'],
        diagnostics=scores['terminal']['diagnostics'],total_simulated_s=elapsed,requests=used,
        action_ids=[r['execution']['action_id'] for r in public['actions']],
        outcome_signature=outcome_signature(public),cpu_s=runtime['cpu_s'],wall_s=runtime['wall_s'])


def run(output):
    manifest=json.loads((output/'manifest.json').read_text())
    require(digest(manifest)==(output/'manifest.sha256').read_text().strip(),'frozen manifest changed')
    require(source_hashes()==manifest['source_hashes'],'source files changed after preparation')
    require(not (output/'run_started.json').exists(),'no automatic resume/retry of a started batch')
    write_json(output/'run_started.json',dict(status='RUNNING',manifest_sha256=digest(manifest),
        python=sys.version,executable=sys.executable,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    catalog=json.loads((output/manifest['catalog_path']).read_text())
    require(digest(catalog)==manifest['catalog_sha256'],'frozen catalog changed')
    geometry=get_geometry()
    require(build_public_catalog(geometry)==catalog,'runtime public geometry changed')
    configurations={}
    for light,entry in manifest['configurations'].items():
        world=json.loads((output/entry['world_path']).read_text());require(digest(world)==entry['world_sha256'],'world config changed')
        for variant,agent_row in entry['agents'].items():
            agent=json.loads((output/agent_row['path']).read_text());require(digest(agent)==agent_row['sha256'],'agent config changed')
            configurations[light,variant]=world,agent
    worlds={w['world_index']:w for w in manifest['worlds']}
    rows=[];started=time.monotonic();cpu=time.process_time()
    for spec in manifest['episodes']:
        write_json(output/'current_episode.json',dict(status='RUNNING',spec=spec),exclusive=False)
        world,agent=configurations[spec['illumination'],spec['prior_variant']]
        row=run_episode(spec,worlds[spec['world_index']],world,agent,geometry,catalog,output/spec['output'])
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k not in ('outcome_signature','diagnostics','action_ids')},ensure_ascii=False),flush=True)
        write_json(output/'completed_rows.json',[{k:v for k,v in r.items() if k!='outcome_signature'} for r in rows],exclusive=False)
        if row['status']!='PASS':
            write_json(output/'completion.json',dict(status='FAIL',completed=len(rows)-1,failed_episode=row,
                unattempted=len(manifest['episodes'])-len(rows),no_retry=True,cpu_s=time.process_time()-cpu))
            return 1
    try:
        require(len(rows)==48 and all(r['status']=='PASS' for r in rows),'incomplete pilot')
        invariants=[]
        for wi in range(4):
            for light in LIGHTS:
                group=[r for r in rows if r['world_index']==wi and r['illumination']==light and r['policy_id']==HQ_POLICY]
                require(len(group)==3,'HQ prior pairing missing')
                for row in group[1:]:compare_science(group[0]['outcome_signature'],row['outcome_signature'])
                invariants.append(dict(world_index=wi,illumination=light,quality_policy_actions_and_reports_equal_across_priors=True))
        means=[]
        for light in (*LIGHTS,'both'):
            for policy in POLICIES:
                for variant in VARIANTS:
                    group=[r for r in rows if r['policy_id']==policy and r['prior_variant']==variant
                           and (light=='both' or r['illumination']==light)]
                    means.append(dict(illumination=light,policy_id=policy,prior_variant=variant,
                        independent_worlds=4,episodes=len(group),
                        means={key:math.fsum(r[key] for r in group)/len(group) for key in
                               ('area_brier','global_brier','total_simulated_s','requests')},
                        diagnostic_means={key:math.fsum(r['diagnostics'][key] for r in group)/len(group)
                                          for key in group[0]['diagnostics']}))
        summary=dict(status='PASS',schema_version=VERSION+'.summary',episodes=48,independent_worlds=4,
            sample_role='old development worlds; not new test data, no significance or superiority conclusion',
            all_static_world_matches=True,all_ready_main_refined_checks=True,
            quality_policy_prior_invariants=invariants,means=means,
            cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-started)
        require(source_hashes()==manifest['source_hashes'],'source files changed during pilot')
        write_json(output/'summary.json',summary)
        write_json(output/'completion.json',dict(status='PASS',episodes=48,summary_sha256=digest(summary),
            manifest_sha256=digest(manifest),source_files_unchanged=source_hashes()==manifest['source_hashes']))
    except BaseException as exc:
        write_json(output/'completion.json',dict(status='FAIL',episodes=len(rows),phase='paired_summary',
            error_type=type(exc).__name__,message=str(exc),no_retry=True))
        return 1
    return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();output=args.output.resolve()
    if not output.exists():
        prepare(output)
    elif args.prepare_only:
        raise ValueError('prepare-only requires new output; frozen preparation cannot be overwritten')
    if args.prepare_only:
        print(json.dumps(dict(status='PREPARED',output=str(output),episodes=48),ensure_ascii=False))
        return
    raise SystemExit(run(output))


if __name__=='__main__':
    main()
