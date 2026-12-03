"""Frozen P2 omission comparison: public preparation, seen preflight, four shards.

The original executor, observation law, component beliefs and evaluator are
reused unchanged. New/seen cases are predeclared and are never selected from B.
Only the selection dispatch differs from the archived shared-execution runner.
Each shard owns fresh output and never waits on or retries another shard.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy,gc,hashlib,importlib.util,json,math,sys,time,traceback
from pathlib import Path

from forensics.sim.h5_multi_geometry import P2MultiGeometry,COMPONENT_IDS
from forensics.sim.h5_multi_env import P2MultiEnv,MultiConfig
from forensics.inference.h5_component_core import ComponentBinding,build_component_priors
from forensics.policies.h5_multi_policy import build_public_catalog,public_context,CompiledMultiCatalog
from forensics.policies.h5_search_guard_policy import choose_search_action
from forensics.evaluation.h5_multi_evaluation import score_episode

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'M3_交付记录/2026-11-03_P2双柱公共接口与共享执行'
BASE_PREPARED=OLD/'prepared_v2'
PLAN_PATH=HERE/'experiment_plan.json'
PROTECTION_PATH=HERE/'旧冻结源码输入保护.json'
VERSION='h5.p2_omission_trial.v1'
POLICIES=('discovery_greedy','search_review_risk_greedy','coverage_count_cost','first_pass_risk')
MAX_REQUESTS=864
TIME_BUDGET_S=1200.
MAX_OUTPUT_BYTES=5*1024**3
MIN_FREE_BYTES=10*1024**3

_helper_spec=importlib.util.spec_from_file_location('h5_omission_shared_archive_helpers',OLD/'validate_delivery.py')
shared=importlib.util.module_from_spec(_helper_spec)
sys.modules[_helper_spec.name]=shared
_helper_spec.loader.exec_module(shared)
# These functions retain their original module globals and disk accounting;
# no old class, global configuration, selector or run() function is patched.
require=shared.require
canonical=shared.canonical
digest=shared.digest
set_output_root=shared.set_output_root
write_bytes=shared.write_bytes
save=shared.save
append_execution_trace=shared.append_execution_trace
archive_artifacts=shared.archive_artifacts
accept_history_transfer=shared.accept_history_transfer
disk_guard=shared.disk_guard
check_snapshot=shared.check_snapshot
static_worlds=shared.static_worlds
_timed=shared._timed


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    result=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def relative_source(path):
    path=Path(path).resolve()
    require(path.is_relative_to(ROOT),'frozen input must be inside the project')
    require(path.is_file(),'missing frozen input: '+str(path))
    return str(path.relative_to(ROOT))


def source_hashes(extra_paths=()):
    paths=[p for p in (ROOT/'code/forensics').rglob('*.py')
           if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache'))]
    paths.extend(p for p in (ROOT/'code/forensics/fixtures').rglob('*') if p.is_file())
    paths.extend(HERE.glob('*.py'))
    paths.extend((OLD/'validate_delivery.py',PLAN_PATH,PROTECTION_PATH,
                  BASE_PREPARED/'manifest.json',BASE_PREPARED/'manifest.sha256',
                  BASE_PREPARED/'catalog.json',BASE_PREPARED/'geometry.json'))
    paths.extend(ROOT/relative for relative in extra_paths)
    return {relative_source(p):file_hash(p) for p in sorted(set(paths))}


def assert_hashes(values,label):
    require(type(values) is dict and bool(values),label+': nonempty path/hash map required')
    for relative,expected in values.items():
        path=ROOT/relative
        require(path.resolve().is_relative_to(ROOT) and path.is_file(),label+': missing '+relative)
        require(file_hash(path)==expected,label+': changed '+relative)


def validate_plan(plan):
    require(plan.get('schema_version')=='h5.p2_omission_plan.v1','wrong omission plan schema')
    require(plan.get('visibility')=='runner_private_never_selector_input','plan visibility must remain private')
    require(plan.get('policies')==list(POLICIES),'four frozen policy arms required')
    worlds=plan.get('worlds');episodes=plan.get('episodes');preflight=plan.get('preflight')
    require(type(worlds) is list and len(worlds)==10,'eight new plus two seen worlds required')
    require([w.get('world_index') for w in worlds]==list(range(10)),'world indices must be complete and ordered')
    require(len({w.get('scene_id') for w in worlds})==10 and all(type(w.get('scene_id')) is str and w['scene_id'] for w in worlds),
            'distinct neutral scene IDs required')
    seeds=[w.get('global_seed') for w in worlds]
    require(all(type(s) is int for s in seeds) and len(set(seeds))==10,'distinct private integer seeds required')
    require([w.get('role') for w in worlds]==['new_development']*8+['seen_diagnostic']*2,'new and seen strata must remain distinct')
    require(type(episodes) is list and len(episodes)==40,'complete ten-world by four-policy matrix required')
    identities=set();pairs=set()
    for e in episodes:
        wi=e.get('world_index');policy=e.get('policy_id');eid=e.get('episode_id')
        require(type(wi) is int and 0<=wi<10 and policy in POLICIES,'episode world/policy is unregistered')
        require(type(eid) is str and eid and '/' not in eid and eid not in identities,'unique safe episode ID required')
        require(e.get('output')=='episodes/'+eid,'episode output must be identity-bound')
        require(e.get('role')==worlds[wi]['role'],'episode role cannot relabel seen worlds as new')
        require(type(e.get('shard')) is int and e['shard']==POLICIES.index(policy),'policy-to-shard partition changed')
        identities.add(eid);pairs.add((wi,policy))
    require(pairs=={(wi,p) for wi in range(10) for p in POLICIES},'matrix has duplicated or omitted world/policy pairs')
    require(type(preflight) is list and len(preflight)==2,'two preregistered resource-preflight cases required')
    require([e.get('policy_id') for e in preflight]==list(POLICIES[2:]),'preflight must cover both new selectors')
    for e in preflight:
        eid=e.get('episode_id')
        require(type(eid) is str and eid and '/' not in eid and eid not in identities,'preflight identity must be distinct')
        require(e.get('output')=='episodes/'+eid and e.get('world_index')==8 and
                e.get('global_seed')==worlds[8]['global_seed'] and e.get('role')=='resource_preflight_seen_world',
                'resource preflight must use the preregistered seen world without relabeling')
        identities.add(eid)
    contract=plan.get('contract',{})
    required=dict(time_budget_s=TIME_BUDGET_S,max_requests=MAX_REQUESTS,pose_cap=3,report_cap_per_position=32,
        component_initial_any_event_probability=.5,independent_component_latents=True,core_observation_unchanged=True,
        agent_prior_variant='structural',bridge_probability_enabled=False,engineering_completion_enabled=False,
        new_world_selection_from_truth=False,seen_worlds_pooled_with_new=False)
    require(all(contract.get(k)==v and type(contract.get(k)) is type(v) for k,v in required.items()),'frozen scientific contract differs')
    resource=plan.get('resource_plan',{})
    require(resource.get('main_shards')==4 and resource.get('threads_per_worker')==1 and
            resource.get('automatic_retry') is False and resource.get('startup_confirmation_only') is True,
            'resource/concurrency contract differs')
    require(resource.get('per_shard_output_limit_bytes')==MAX_OUTPUT_BYTES and resource.get('disk_reserve_bytes')==MIN_FREE_BYTES,
            'output or disk reserve differs')
    return plan


def select_specs(plan,mode,shard=None):
    validate_plan(plan)
    require(mode in ('preflight','shard'),'execution mode must be preflight or shard')
    if mode=='preflight':
        require(shard is None,'preflight does not accept shard selection')
        return copy.deepcopy(plan['preflight'])
    require(type(shard) is int and 0<=shard<4,'exactly one registered shard 0..3 required')
    result=[copy.deepcopy(e) for e in plan['episodes'] if e['shard']==shard]
    require(len(result)==10 and {e['world_index'] for e in result}==set(range(10)),'selected shard incomplete')
    return result


def _coverage_sources(explicit):
    paths=[Path(p).resolve() for p in explicit]
    if not paths:
        for path in HERE.glob('*.json'):
            value=read(path)
            if isinstance(value,dict) and value.get('contract',{}).get('no_hidden_truth_or_old_missed_target_input') is True:
                paths.append(path.resolve())
    records=[]
    for path in sorted(set(paths)):
        value=read(path);c=value.get('contract',{});scope=value.get('scope',{})
        require(c.get('worlds_drawn')==c.get('reports_generated')==c.get('posteriors_computed')==0 and
                c.get('no_hidden_truth_or_old_missed_target_input') is True,'coverage diagnostic must remain public-only')
        require(scope.get('full_positions')==288 and scope.get('supported_positions')==264 and scope.get('unsupported_positions')==24,
                'coverage diagnostic scope differs')
        require(c.get('budget_s')==TIME_BUDGET_S,'coverage diagnostic uses a different budget')
        records.append(dict(path=relative_source(path),file_sha256=file_hash(path),canonical_sha256=digest(value)))
    return records


def prepare(output,coverage_paths=()):
    require(not output.exists(),'fresh prepare directory required')
    plan=validate_plan(read(PLAN_PATH));protection=read(PROTECTION_PATH)
    assert_hashes(protection,'protected old source/input')
    base=read(BASE_PREPARED/'manifest.json')
    require(digest(base)==(BASE_PREPARED/'manifest.sha256').read_text().strip(),'old prepared manifest changed')
    assert_hashes(base['source_hashes'],'old registered source/input')
    catalog=read(BASE_PREPARED/'catalog.json');geometry_record=read(BASE_PREPARED/'geometry.json')
    require(digest(catalog)==base['catalog_sha256'] and digest(geometry_record)==base['geometry_sha256'],'old public inputs changed')
    g=P2MultiGeometry()
    require(build_public_catalog(g)==catalog and g.public_task_geometry()==geometry_record,'current public scope/geometry changed')
    priors={cid:build_component_priors(ComponentBinding(entry)) for cid,entry in g.components.items()}
    require(priors==base['component_priors'],'component priors changed')
    g.clear_route_cache()
    coverage=_coverage_sources(coverage_paths);extras=[r['path'] for r in coverage]
    sources=source_hashes(extras)
    manifest=dict(schema_version=VERSION+'.private_manifest',visibility='runner_private_never_selector_input',
        experiment_plan=plan,experiment_plan_sha256=digest(plan),component_ids=list(COMPONENT_IDS),
        component_priors=priors,catalog_sha256=digest(catalog),geometry_sha256=digest(geometry_record),
        base_prepared_manifest_sha256=digest(base),old_source_protection=protection,
        old_source_protection_file_sha256=file_hash(PROTECTION_PATH),source_hashes=sources,
        extra_source_paths=extras,public_coverage_diagnostics=coverage,
        contract=dict(plan['contract'],probability_leaf_count_per_component=439,numerical_tolerance=1e-9,
            paired_world_checks_across_shards='required in final independent audit; each shard is only one policy',
            new_worlds_and_seen_diagnostics_reported_separately=True,new_model_api_calls=0))
    output.mkdir(parents=True);set_output_root(output);disk_guard(output)
    save(output/'catalog.json',catalog);save(output/'geometry.json',geometry_record)
    save(output/'manifest.json',manifest);write_bytes(output/'manifest.sha256',(digest(manifest)+'\n').encode())
    save(output/'preparation.json',dict(status='PREPARED',worlds_drawn=0,posteriors_computed=0,
        new_independent_worlds=8,seen_diagnostic_worlds=2,main_episodes=40,main_shards=4,
        preflight_episodes=2,public_coverage_diagnostics=len(coverage),manifest_sha256=digest(manifest)))
    require(source_hashes(extras)==sources,'source/input changed during preparation')
    return manifest


def _with_terminal_summary(row,score,public,reason):
    decisions=[d['decision'] for d in public['decisions']]
    row.update(termination_reason=reason,
        selection_decisions_by_phase=dict(Counter(d.get('first_pass',{}).get('phase','legacy') for d in decisions)),
        zero_risk_fallback_decisions=sum(d.get('first_pass',{}).get('zero_risk_count_cost_fallback',False) for d in decisions),
        all_decision_inputs_public=True,truth_used_to_select_cases_or_actions=False,
        terminal_overall=None,terminal_components=None,initial_overall=None,cost_by_stage_s=None)
    if score is not None:
        row.update(terminal_overall=copy.deepcopy(score['terminal']['overall']),
            terminal_components=copy.deepcopy(score['terminal']['components']),
            initial_overall=copy.deepcopy(score['initial']['overall']),
            cost_by_stage_s=copy.deepcopy(score['cost_by_stage_s']))
    return row


def run_episode(spec,global_seed,g,catalog,directory,*,fixed=None):
    directory.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();cpu=time.process_time();env=None;failure=None;reason=None;score=None;facts=None
    used=0;elapsed=0.;initial_worlds=None
    runtime=dict(calls=[],numerics=[],simulated_cost_is_not_compute_time=True)
    public=dict(schema_version=VERSION+'.episode',episode_id=spec['episode_id'],policy_id=spec['policy_id'],
        role=spec['role'],catalog_sha256=catalog['catalog_sha256'],run_status='RUNNING',start=None,actions=[],end=None,decisions=[])
    private=dict(run_specification=copy.deepcopy(spec))
    try:
        config=MultiConfig(max_actions=4 if fixed else MAX_REQUESTS,time_budget_s=TIME_BUDGET_S)
        env=P2MultiEnv(geometry=g,config=config)
        controls={i:{'acquisition':.999} for i in range(1,5)} if fixed else None
        start=_timed(runtime,'reset',env.reset,global_seed,episode_id=spec['episode_id'],execution_uniform_overrides=controls)
        public['start']=start;public['task']=copy.deepcopy(start['task']);snapshot=start['snapshot']
        initial_worlds=static_worlds(env.private_snapshot())
        runtime['numerics'].append(dict(prefix=0,checks=check_snapshot(snapshot)))
        initial={pid:row['event'] for c in snapshot['components'].values() for pid,row in c['posterior']['patches'].items()}
        selector=None if fixed else CompiledMultiCatalog(catalog)
        while used<config.max_actions:
            if fixed:
                aid=fixed['actions'][used]
                decision=dict(status='chosen',action_id=aid,component_id=g.actions[aid]['component_id'],
                    selection_basis='preregistered_public_geometry_script',script_slot=used+1)
            else:
                context=_timed(runtime,'public_context',public_context,snapshot,initial,geometry=g,catalog=catalog,compiled_catalog=selector)
                identity=digest(context)
                decision=_timed(runtime,'choose',choose_search_action,selector,context,spec['policy_id'])
                require(digest(context)==identity,'selector mutated the public input')
                public['decisions'].append(dict(context_before=context,context_sha256=identity,decision=decision))
                if decision['status']!='chosen':
                    require(decision['status']=='terminated' and decision['action_id'] is None,'blocked or invalid selection')
                    reason=decision['termination_reason'];break
                aid=decision['action_id']
            cid=g.actions[aid]['component_id']
            quote=g.nominal_action_costs(aid,snapshot['agent']['node_id'])
            require(quote is not None,'chosen action has no known physical route')
            before=snapshot
            step=_timed(runtime,'step',env.step,{'action_id':aid})
            step=accept_history_transfer(env,step)
            public['actions'].append(step);used+=1
            ex=step['execution'];snapshot=step['snapshot'];elapsed=ex['cumulative_s']
            append_execution_trace(directory/'executed_progress.jsonl',dict(
                role='partial_recovery_tape_not_a_completed_episode',execution=ex,
                acquisition=step.get('acquisition'),reports=step['reports'],snapshot_id=snapshot['snapshot_id']))
            require(ex['step_index']==used,'global request count was reset')
            require(abs(elapsed-before['execution']['elapsed_s']-ex['elapsed_s'])<=1e-9,'shared cost account differs')
            if fixed:
                require(ex['acquisition_success'] and ex['processing_completed'],'fixed capture fixture was not applied')
                require(abs(ex['elapsed_s']-quote['total'])<=1e-9,'fixed actual route/cost differs from public quote')
                if used>1:require(ex['travelled_distance_m']>0 and ex['cost_s']['movement']>0,'cross-column move was free')
                public['decisions'].append(dict(decision=decision,nominal_quote=quote))
            runtime['numerics'].append(dict(prefix=used,checks=check_snapshot(snapshot,before,cid)))
            g.clear_route_cache()
            save(directory/'progress.json',dict(status='RUNNING',requests=used,elapsed_s=elapsed,current_component=cid,
                action_counts=dict(Counter(r['execution']['component_id'] for r in public['actions']))),exclusive=False)
            if step['ended']:
                require(step['end_reason'] not in ('analysis_blocked','processing_pending'),'technical execution blockage')
                reason='engine:'+str(step['end_reason']);break
        reason=reason or 'request_cap_reached'
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc());reason='technical_failure'
    finally:
        if env is not None:
            # Harvest facts independently of finish(), which may itself fail
            # after a provenance or numerical error. Never erase paid events.
            try:
                if hasattr(env,'worlds'):private={**env.private_snapshot(),'run_specification':copy.deepcopy(spec)}
                if hasattr(env,'ledger'):facts=env.ledger.audit()
            except BaseException as exc:
                if failure is None:failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        if env is not None and public['start'] is not None:
            try:
                end=_timed(runtime,'finish',env.finish);end['driver_end_reason']=reason;public['end']=end
                private={**env.private_snapshot(),'run_specification':copy.deepcopy(spec)};facts=env.ledger.audit()
                require(static_worlds(private)==initial_worlds,'private component worlds changed during execution')
                projection=env.ledger.project()
                require(projection['counts']['global_executions']==used,'factual execution count duplicated or dropped')
                require(abs(float(projection['counts']['known_execution_cost_s'])-elapsed)<=1e-9,'global physical costs differ from facts')
                if failure is None:
                    runtime['numerics'].append(dict(prefix='end',checks=check_snapshot(end['snapshot'])))
                    require(end['snapshot']['agent']==snapshot['agent'],'finish reset actual pose')
                    for cid in COMPONENT_IDS:
                        require(end['snapshot']['components'][cid]['posterior']==snapshot['components'][cid]['posterior']
                            and end['snapshot']['components'][cid]['reports']==snapshot['components'][cid]['reports'],
                            'finish changed component evidence or beliefs')
                    public['run_status']='PASS'
                    score=_timed(runtime,'score',score_episode,public,private,catalog)
                    if fixed:
                        require(used==4 and score['component_switches']==3,'fixed script incomplete')
                        require(abs(elapsed-fixed['nominal_total_cost_s'])<=1e-9,'fixed sequence global cost differs')
            except BaseException as exc:
                if failure is None:failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
                reason='technical_finalization_failure'
        status='FAIL' if failure else 'PASS';public['run_status']=status
        if failure:
            private['technical_failure']=failure;public['technical_failure']={'type':failure['type'],'reason':reason}
            if env is not None:
                private['partial_executor_state']=dict(requests=getattr(env,'_step',None),
                    elapsed_s=getattr(env,'_elapsed',None),actual_node=getattr(env,'_node',None),
                    actual_position_m=getattr(env,'_position',None),stages=copy.deepcopy(getattr(env,'_stages',[])),
                    role='failure diagnostics, not a complete public episode')
        runtime.update(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-started,termination=reason)
    artifacts={'public/episode.json.gz':public,'private/audit.json.gz':private,
               'facts/global_ledger.json.gz':facts,'evaluation/score.json.gz':score,'runtime.json.gz':runtime}
    archive_errors=[];runtime['archive_errors']=archive_errors
    hashes=archive_artifacts(directory,artifacts,archive_errors)
    execution_status=status
    if archive_errors:
        status='FAIL'
        if failure is None:failure=dict(type='ArtifactArchiveError',message='one or more artifacts are incomplete')
    receipt=dict(status=status,execution_status=execution_status,
        archive_status='FAIL' if archive_errors else 'PASS',expected_artifacts=list(artifacts),
        complete_artifact_count=len(hashes),incomplete_artifacts=archive_errors,
        episode_id=spec['episode_id'],files=hashes,technical_failure=failure)
    save(directory/'receipt.json',receipt)
    g.clear_route_cache();gc.collect()
    return _with_terminal_summary(dict(status=status,episode_id=spec['episode_id'],policy_id=spec['policy_id'],role=spec['role'],
        world_index=spec.get('world_index'),requests=used,simulated_s=elapsed,
        component_action_counts=dict(Counter(r['execution']['component_id'] for r in public['actions'])),
        component_switches=None if score is None else score['component_switches'],
        cross_component_movement_cost_s=None if score is None else score['cross_component_movement_cost_s'],
        static_worlds_sha256=None if initial_worlds is None else digest(initial_worlds),
        full_scope_area_brier=None if score is None else score['terminal']['overall']['full_scope']['area_brier'],
        component_any_brier=None if score is None else {cid:s['component_any_event']['brier'] for cid,s in score['terminal']['components'].items()},
        bridge_probability_evaluated=False,engineering_completion_assessed=False,
        cpu_s=runtime['cpu_s'],wall_s=runtime['wall_s'],files=hashes,
        episode_cpu_including_archive_s=time.process_time()-cpu,
        episode_wall_including_archive_s=time.monotonic()-started,
        failure_type=None if failure is None else failure['type']),score,public,reason)


def summarize_rows(rows,mode,shard):
    strata={}
    for role in sorted({r['role'] for r in rows}):
        group=[r for r in rows if r['role']==role]
        require(all(r['status']=='PASS' and r['terminal_overall'] is not None for r in group),'cannot summarize failed or missing scores')
        counts=('reported_positions','informative_positions','true_b_positions','supported_true_b_positions',
                'true_b_informative_positions','true_b_cue_positions')
        strata[role]=dict(episodes=len(group),independent_worlds=len({r['world_index'] for r in group}),
            actual_requests=sum(r['requests'] for r in group),
            actual_simulated_s=math.fsum(r['simulated_s'] for r in group),
            cost_by_stage_s={k:math.fsum(r['cost_by_stage_s'][k] for r in group)
                             for k in ('request_checks','movement','preparation','acquisition','processing')},
            summed_episode_position_counts={k:sum(r['terminal_overall'][k] for r in group) for k in counts},
            position_counts_are_not_independent_sample_counts=True,
            per_episode_metrics=[dict(episode_id=r['episode_id'],world_index=r['world_index'],policy_id=r['policy_id'],
                full_scope_area_brier=r['terminal_overall']['full_scope']['area_brier'],
                truth_positive_area_brier=r['terminal_overall']['truth_positive']['area_brier'],
                truth_negative_area_brier=r['terminal_overall']['truth_negative']['area_brier'],
                component_any_brier=r['component_any_brier'],termination_reason=r['termination_reason']) for r in group])
    return dict(status='PASS',scope='selected_preflight_only' if mode=='preflight' else 'selected_policy_shard_only',
        mode=mode,shard=shard,episodes=len(rows),strata=strata,new_and_seen_pooled=False,
        component_action_counts={cid:sum(r['component_action_counts'].get(cid,0) for r in rows) for cid in COMPONENT_IDS},
        actual_requests=sum(r['requests'] for r in rows),actual_simulated_s=math.fsum(r['simulated_s'] for r in rows),
        component_switches=sum(r['component_switches'] for r in rows),all_component_439_checks_passed=True,
        global_cost_counted_once=True,other_component_histories_preserved=True,
        cross_shard_world_pairing_assessed=False,cross_shard_pairing_required_in_final_audit=True,
        bridge_probability_evaluated=False,engineering_completion_assessed=False,
        formal_effectiveness_claim=False,automatic_retry=False)


def load_execution_inputs(prepared):
    manifest=read(prepared/'manifest.json')
    require(manifest.get('schema_version')==VERSION+'.private_manifest','wrong prepared omission schema')
    require(digest(manifest)==(prepared/'manifest.sha256').read_text().strip(),'frozen manifest changed')
    plan=validate_plan(manifest['experiment_plan'])
    require(digest(plan)==manifest['experiment_plan_sha256'] and read(PLAN_PATH)==plan,'preregistered plan changed')
    require(source_hashes(manifest['extra_source_paths'])==manifest['source_hashes'],'frozen source or input changed')
    assert_hashes(manifest['old_source_protection'],'protected old source/input')
    catalog=read(prepared/'catalog.json');geometry_record=read(prepared/'geometry.json')
    require(digest(catalog)==manifest['catalog_sha256'] and digest(geometry_record)==manifest['geometry_sha256'],'prepared public inputs changed')
    g=P2MultiGeometry()
    require(build_public_catalog(g)==catalog and g.public_task_geometry()==geometry_record,'runtime shared geometry differs')
    priors={cid:build_component_priors(ComponentBinding(entry)) for cid,entry in g.components.items()}
    require(priors==manifest['component_priors'],'runtime component priors changed')
    for record in manifest['public_coverage_diagnostics']:
        path=ROOT/record['path']
        require(file_hash(path)==record['file_sha256'] and digest(read(path))==record['canonical_sha256'],'public coverage diagnostic changed')
    g.clear_route_cache()
    return manifest,plan,g,catalog


def run(prepared,output,mode,shard=None):
    require(not output.exists(),'fresh execution output required; failed outputs cannot be overwritten')
    output.mkdir(parents=True);set_output_root(output)
    rows=[];specs=[];manifest=None;cpu=time.process_time();wall=time.monotonic()
    try:
        disk_guard(output)
        manifest,plan,g,catalog=load_execution_inputs(prepared)
        specs=select_specs(plan,mode,shard)
        save(output/'run_started.json',dict(status='RUNNING',mode=mode,shard=shard,
            manifest_sha256=digest(manifest),planned_episode_ids=[e['episode_id'] for e in specs],
            python=sys.version,executable=sys.executable,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        for spec in specs:
            disk_guard(output);save(output/'current_episode.json',dict(status='RUNNING',spec=spec),exclusive=False)
            world=plan['worlds'][spec['world_index']]
            seed=spec['global_seed'] if mode=='preflight' else world['global_seed']
            row=run_episode(spec,seed,g,catalog,output/spec['output'])
            rows.append(row);save(output/'completed_rows.json',rows,exclusive=False)
            print(json.dumps({k:row[k] for k in ('status','episode_id','world_index','policy_id','role','requests','simulated_s','failure_type')},ensure_ascii=False),flush=True)
            require(row['status']=='PASS','technical failure retained; no automatic retry')
            g.clear_route_cache();gc.collect()
        require(len(rows)==len(specs),'selected execution scope incomplete')
        if mode=='preflight':
            require(len(rows)==2 and len({r['static_worlds_sha256'] for r in rows})==1,'preflight policies are not paired on the same seen world')
        require(source_hashes(manifest['extra_source_paths'])==manifest['source_hashes'],'source/input changed during execution')
        summary=summarize_rows(rows,mode,shard)
        summary.update(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall,
            output_bytes_before_summary=disk_guard(output))
        save(output/'summary.json',summary)
        save(output/'completion.json',dict(status='PASS',mode=mode,shard=shard,episodes=len(rows),
            manifest_sha256=digest(manifest),summary_sha256=digest(summary),source_files_unchanged=True))
        return 0
    except BaseException as exc:
        save(output/'completion.json',dict(status='FAIL',mode=mode,shard=shard,attempted=len(rows),expected=len(specs),
            completed=sum(r['status']=='PASS' for r in rows),error_type=type(exc).__name__,message=str(exc),
            traceback=traceback.format_exc(),cpu_s=time.process_time()-cpu,no_automatic_retry=True))
        return 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('prepare','preflight','shard'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepared',type=Path)
    parser.add_argument('--shard',type=int)
    parser.add_argument('--coverage-result',type=Path,action='append',default=[])
    args=parser.parse_args()
    if args.mode=='prepare':
        require(args.prepared is None and args.shard is None,'prepare does not consume a prior manifest or shard')
        prepare(args.output.resolve(),args.coverage_result)
        print('PREPARED: 8 new worlds + 2 seen diagnostic worlds x 4 policies; no worlds drawn',flush=True)
        return 0
    require(args.prepared is not None and not args.coverage_result,'execution requires frozen --prepared and no new coverage inputs')
    return run(args.prepared.resolve(),args.output.resolve(),args.mode,args.shard)


if __name__=='__main__':raise SystemExit(main())
