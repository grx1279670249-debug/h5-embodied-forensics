"""Bounded P2 shared-executor validation, separate mechanism and closed runs.

Prepare is public geometry/configuration only. Fixed geometry scripts do not
select from B; their capture-success fixture is explicitly not performance.
Closed runs use all preregistered seeds and terminate naturally under one
shared budget. Technical failures retain available execution/facts and stop.
"""
from __future__ import annotations
import argparse
from collections import Counter
import copy,gc,gzip,hashlib,json,math,shutil,sys,time,traceback
from pathlib import Path

from forensics.sim.h5_multi_geometry import P2MultiGeometry,COMPONENT_IDS
from forensics.sim.h5_multi_env import P2MultiEnv,MultiConfig
from forensics.inference.h5_component_core import ComponentBinding,build_component_priors
from forensics.policies.h5_multi_policy import build_public_catalog,public_context,CompiledMultiCatalog
from forensics.evaluation.h5_multi_evaluation import score_episode

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VERSION='h5.p2_shared_delivery.v1'
CLOSED_SEEDS=(2026110330,2026110331)
CLOSED_POLICIES=('discovery_greedy','search_review_risk_greedy')
MAX_REQUESTS=864
TIME_BUDGET_S=1200.
FIXED_SEED=2026110329
MAX_OUTPUT_BYTES=5*1024**3
MIN_FREE_BYTES=10*1024**3
FAILURE_METADATA_RESERVE_BYTES=64*1024
_OUTPUT_ROOT=None
_OUTPUT_BYTES=0
_FILE_BYTES={}


def require(value,message):
    if not value:raise ValueError(message)


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def source_hashes():
    paths=[p for p in (ROOT/'code/forensics').rglob('*.py')
           if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache'))]
    paths.extend(p for p in (ROOT/'code/forensics/fixtures').rglob('*') if p.is_file())
    paths.extend(HERE.glob('*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}


def set_output_root(root):
    global _OUTPUT_ROOT,_OUTPUT_BYTES,_FILE_BYTES
    _OUTPUT_ROOT=root.resolve()
    _FILE_BYTES={p.resolve():p.stat().st_size for p in root.rglob('*') if p.is_file()}
    _OUTPUT_BYTES=sum(_FILE_BYTES.values())


def write_bytes(path,data,*,exclusive=True):
    global _OUTPUT_BYTES
    path=path.resolve()
    require(_OUTPUT_ROOT is not None and path.is_relative_to(_OUTPUT_ROOT),'write outside fresh validation directory')
    require(_OUTPUT_BYTES+len(data)<=MAX_OUTPUT_BYTES,'cumulative output would exceed 5GiB')
    path.parent.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(path.parent).free-len(data)>=MIN_FREE_BYTES,'10GiB disk reserve would be consumed')
    if exclusive:
        with path.open('xb') as f:f.write(data)
    else:
        temporary=path.with_suffix(path.suffix+'.tmp')
        with temporary.open('xb') as f:f.write(data)
        temporary.replace(path)
    _OUTPUT_BYTES+=len(data)-_FILE_BYTES.get(path,0);_FILE_BYTES[path]=len(data)


def save(path,value,*,exclusive=True):write_bytes(path,canonical(value),exclusive=exclusive)


def append_execution_trace(path,value):
    """Small recovery tape, not a substitute for a completed evidence ledger."""
    global _OUTPUT_BYTES
    path=path.resolve();data=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    require(_OUTPUT_ROOT is not None and path.is_relative_to(_OUTPUT_ROOT),'trace outside validation output')
    require(_OUTPUT_BYTES+len(data)<=MAX_OUTPUT_BYTES,'cumulative output would exceed 5GiB')
    require(shutil.disk_usage(path.parent).free-len(data)>=MIN_FREE_BYTES,'10GiB disk reserve would be consumed')
    with path.open('ab') as f:f.write(data);f.flush()
    _OUTPUT_BYTES+=len(data);_FILE_BYTES[path]=_FILE_BYTES.get(path,0)+len(data)


def save_gzip(path,value):
    """Complete canonical JSON streamed to bounded deterministic gzip."""
    global _OUTPUT_BYTES
    path=path.resolve()
    require(_OUTPUT_ROOT is not None and path.is_relative_to(_OUTPUT_ROOT),'archive outside validation output')
    path.parent.mkdir(parents=True,exist_ok=True)
    logical=hashlib.sha256();physical=hashlib.sha256();logical_size=0
    with path.open('xb') as raw:
        _FILE_BYTES[path]=0
        class Writer:
            def write(self,data):
                global _OUTPUT_BYTES
                if not data:return 0
                require(_OUTPUT_BYTES+len(data)<=MAX_OUTPUT_BYTES-FAILURE_METADATA_RESERVE_BYTES,
                        'cumulative output would exceed 5GiB including failure-metadata reserve')
                require(shutil.disk_usage(path.parent).free-len(data)>=MIN_FREE_BYTES+FAILURE_METADATA_RESERVE_BYTES,
                        '10GiB disk reserve and failure metadata would be consumed')
                n=raw.write(data);require(n==len(data),'short archive write')
                physical.update(data);_OUTPUT_BYTES+=n;_FILE_BYTES[path]+=n;return n
            def flush(self):raw.flush()
            def tell(self):return raw.tell()
        with gzip.GzipFile(fileobj=Writer(),mode='wb',filename='',compresslevel=1,mtime=0) as z:
            buffer=bytearray()
            for piece in json.JSONEncoder(ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).iterencode(value):
                buffer.extend(piece.encode())
                if len(buffer)>=1024**2:
                    logical.update(buffer);logical_size+=len(buffer);z.write(buffer);buffer.clear()
            buffer.extend(b'\n');logical.update(buffer);logical_size+=len(buffer);z.write(buffer)
    return dict(file_sha256=physical.hexdigest(),logical_sha256=logical.hexdigest(),
                file_bytes=path.stat().st_size,logical_bytes=logical_size)


def archive_artifacts(directory,artifacts,errors):
    """Hash only fully written artifacts; partial files remain explicitly unverified."""
    hashes={}
    for name,value in artifacts.items():
        try:hashes[name]=save_gzip(directory/name,value)
        except (MemoryError,OSError,ValueError,TypeError) as exc:
            path=directory/name
            errors.append(dict(path=name,error_type=type(exc).__name__,message=str(exc),
                exists=path.exists(),partial_bytes=path.stat().st_size if path.exists() else 0,
                complete=False,logical_sha256=None,file_sha256=None))
    return hashes


def accept_history_transfer(env,returned_step):
    """Take the executor's redundant publication list after successful return.

    The executor keeps physical state, facts and numerical caches. The caller
    becomes the explicit owner of the complete returned execution history.
    """
    transferred=env.take_public_history()
    require(type(transferred) is list and len(transferred)==1,
            'one just-published execution must transfer without silent history loss')
    require(transferred[0]==returned_step,'transferred execution differs from the public return')
    transferred.clear()
    return returned_step


def disk_guard(output):
    total=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    require(total<=MAX_OUTPUT_BYTES,'stored output exceeds 5GiB')
    require(shutil.disk_usage(output).free>=MIN_FREE_BYTES,'disk reserve below 10GiB')
    return total


def episode_plan():
    worlds=[dict(world_index=i,base_scene_id=f'p2_shared_dev_{i:04d}',global_seed=seed,split='development')
            for i,seed in enumerate(CLOSED_SEEDS)]
    episodes=[]
    for world in worlds:
        for policy in CLOSED_POLICIES:
            n=len(episodes)
            episodes.append(dict(episode_id=f'episode_{n:04d}',world_index=world['world_index'],
                policy_id=policy,role='unfiltered_closed_development',output=f'episodes/episode_{n:04d}'))
    return worlds,episodes


def fixed_design(geometry):
    """Public costs only; no seed, world, prior, report or posterior is read."""
    best={}
    for cid in COMPONENT_IDS:
        eligible=[a for a in geometry.components[cid]['action_ids']
                  if any(r['model_scope_supported'] for r in geometry.quality_rows(a))
                  and geometry.nominal_action_costs(a,geometry.start) is not None]
        require(eligible,'registered column has no qualified reachable candidate')
        best[cid]=min(eligible,key=lambda a:(geometry.nominal_action_costs(a,geometry.start)['total'],a))
    order=['P2_C1','P2_C2','P2_C1','P2_C2']
    node=geometry.start;quotes=[]
    for cid in order:
        aid=best[cid];quote=geometry.nominal_action_costs(aid,node)
        require(quote is not None,'cross-column public route missing')
        quotes.append(dict(action_id=aid,component_id=cid,from_node=node,
            to_node=geometry.actions[aid]['node_id'],quote=quote))
        node=geometry.actions[aid]['node_id']
    require(all(q['quote']['movement']>0 for q in quotes[1:]),'switching must incur real positive movement')
    total=math.fsum(q['quote']['total'] for q in quotes)
    require(total<TIME_BUDGET_S,'fixed geometry check exceeds the common bounded time envelope')
    geometry.clear_route_cache()
    return dict(selection='per-component cheapest qualified action from common initial node, stable global action ID tie break',
        components=order,actions=[best[cid] for cid in order],quotes=quotes,nominal_total_cost_s=total,
        max_actions=4,time_budget_s=TIME_BUDGET_S,capture_success_fixture=True,
        observation_noise_retained=True,counts_as_performance_sample=False)


def prepare(output):
    require(not output.exists(),'prepare requires a fresh directory')
    output.mkdir(parents=True);set_output_root(output)
    g=P2MultiGeometry();catalog=build_public_catalog(g);public_geometry=g.public_task_geometry()
    priors={cid:build_component_priors(ComponentBinding(entry)) for cid,entry in g.components.items()}
    worlds,episodes=episode_plan();fixed=fixed_design(g)
    manifest=dict(schema_version=VERSION+'.private_manifest',visibility='runner_private_never_selector_input',
        component_ids=list(COMPONENT_IDS),worlds=worlds,closed_episodes=episodes,
        fixed_episode=dict(episode_id='mechanism_0000',global_seed=FIXED_SEED,
            policy_id='fixed_public_geometry_script',role='fixed_execution_mechanism',design=fixed),
        component_priors=priors,catalog_sha256=digest(catalog),geometry_sha256=digest(public_geometry),source_hashes=source_hashes(),
        contract=dict(max_requests=MAX_REQUESTS,time_budget_s=TIME_BUDGET_S,
            pose_cap=3,report_cap_per_position=32,one_physical_position=True,one_global_budget=True,
            one_factual_execution_account=True,one_visual_source_across_components=True,
            scope_crop='requested_component_only',world_dependence='independent component S/F and Gamma latent draws',
            bridge_event_probability_computed=False,engineering_completion_claim=False,
            history_ownership='executor explicitly transfers published history to runner after equality check; factual and belief state retained',
            fixed_role='capture-success mechanism check; not natural performance',
            closed_role='two preregistered worlds x two policies; not formal effectiveness',
            require_component_switch_in_closed_run=False,select_cases_from_B_or_scores=False,
            probability_leaf_count_per_component=439,numerical_tolerance=1e-9,
            output_limit_bytes=MAX_OUTPUT_BYTES,disk_reserve_bytes=MIN_FREE_BYTES,
            no_automatic_retry=True,new_model_api_calls=0))
    save(output/'catalog.json',catalog);save(output/'geometry.json',public_geometry);save(output/'fixed_design.json',fixed)
    save(output/'manifest.json',manifest);write_bytes(output/'manifest.sha256',(digest(manifest)+'\n').encode())
    save(output/'preparation.json',dict(status='PREPARED',worlds_drawn=0,posteriors_computed=0,
        closed_worlds=2,closed_episodes=4,fixed_mechanism_episodes=1,manifest_sha256=digest(manifest)))
    return manifest


def _probabilities(posterior):
    require(posterior.get('status')=='ok','component numerical output is not ready')
    values={k:posterior['global'][k] for k in ('any_event','branch_structural','source_degraded')}
    values.update({'branch_source/'+k:v for k,v in posterior['global']['branch_source'].items()})
    for pid,row in posterior['patches'].items():
        for name in ('event','eligible','mimic'):values[pid+'/'+name]=row[name]
    require(len(values)==439,'component numerical result omitted a probability')
    require(all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in values.values()),
            'probabilities must be finite and bounded')
    return values


def check_snapshot(snapshot,previous=None,target_component=None):
    require(snapshot.get('current') is True and snapshot.get('status')=='ready' and not snapshot.get('execution_gate'),
            'current global state is blocked; no stale fallback allowed')
    require(set(snapshot['components'])==set(COMPONENT_IDS),'component snapshot omitted scope')
    require(snapshot['task_status']['bridge_event_probability'] is None
            and snapshot['task_status']['component_probability_aggregation']=='not_computed'
            and not snapshot['task_status']['full_task_complete'],'unsupported whole-work-order claim')
    checks={}
    for cid,c in snapshot['components'].items():
        require(c.get('current') is True and c.get('status')=='ready','component evidence is blocked')
        numerical=c['numerical_validation'];reported=numerical['comparison']
        require(reported['status']=='PASS' and reported['probability_leaf_count']==439
                and reported['threshold']==1e-9 and numerical['refined'] is not None,'component refinement not performed')
        main,refined=_probabilities(c['canonical_posterior']),_probabilities(numerical['refined'])
        require(set(main)==set(refined),'main/refined probability paths differ')
        difference=max(abs(main[p]-refined[p]) for p in main)
        require(difference<=1e-9 and abs(difference-reported['max_probability_absolute_difference'])<=1e-15,
                'archived component numerical comparison differs')
        require(len(c['posterior']['patches'])==144,'component posterior omitted registered positions')
        for local,row in c['canonical_posterior']['patches'].items():
            global_id=cid+local[len('P2_C1'):]
            require(row==c['posterior']['patches'][global_id],'canonical normalization changed probabilities')
        if previous is not None:
            require(c['prior_sha256']==previous['components'][cid]['prior_sha256'],'component prior changed mid-episode')
            if cid!=target_component:
                require(c['posterior']==previous['components'][cid]['posterior']
                    and c['reports']==previous['components'][cid]['reports'],
                    'untargeted component state changed or was reset')
        checks[cid]=dict(probability_leaf_count=439,max_difference=difference,input_sha256=numerical['input_sha256'])
    return checks


def static_worlds(private):
    return {cid:{k:world[k] for k in ('component_id','binding_id','branch','lambda','source_degraded','cells')}
            for cid,world in private['worlds'].items()}


def _timed(runtime,name,function,*args,**kwargs):
    cpu=time.process_time();wall=time.monotonic()
    try:return function(*args,**kwargs)
    finally:runtime['calls'].append(dict(name=name,cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall))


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
                decision=_timed(runtime,'choose',selector.choose,context,spec['policy_id'])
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
    return dict(status=status,episode_id=spec['episode_id'],policy_id=spec['policy_id'],role=spec['role'],
        world_index=spec.get('world_index'),requests=used,simulated_s=elapsed,
        component_action_counts=dict(Counter(r['execution']['component_id'] for r in public['actions'])),
        component_switches=None if score is None else score['component_switches'],
        cross_component_movement_cost_s=None if score is None else score['cross_component_movement_cost_s'],
        static_worlds_sha256=None if initial_worlds is None else digest(initial_worlds),
        full_scope_area_brier=None if score is None else score['terminal']['overall']['full_scope']['area_brier'],
        component_any_brier=None if score is None else {cid:s['component_any_event']['brier'] for cid,s in score['terminal']['components'].items()},
        bridge_probability_evaluated=False,engineering_completion_assessed=False,
        cpu_s=runtime['cpu_s'],wall_s=runtime['wall_s'],files=hashes,
        failure_type=None if failure is None else failure['type'])


def run(prepared,output,mode):
    require(not output.exists(),'fresh execution output required; failed runs cannot be overwritten')
    manifest=json.loads((prepared/'manifest.json').read_text())
    require(digest(manifest)==(prepared/'manifest.sha256').read_text().strip(),'frozen manifest changed')
    require(source_hashes()==manifest['source_hashes'],'frozen source or input changed')
    catalog=json.loads((prepared/'catalog.json').read_text());require(digest(catalog)==manifest['catalog_sha256'],'catalog changed')
    geometry_record=json.loads((prepared/'geometry.json').read_text())
    require(digest(geometry_record)==manifest['geometry_sha256'],'frozen geometry changed')
    g=P2MultiGeometry();require(build_public_catalog(g)==catalog,'runtime geometry/candidate scope changed')
    require(g.public_task_geometry()==geometry_record,'runtime shared geometry/graph differs from frozen input')
    actual_priors={cid:build_component_priors(ComponentBinding(entry)) for cid,entry in g.components.items()}
    require(actual_priors==manifest['component_priors'],'registered priors changed')
    output.mkdir(parents=True);set_output_root(output);disk_guard(output)
    save(output/'run_started.json',dict(status='RUNNING',mode=mode,manifest_sha256=digest(manifest),
        python=sys.version,executable=sys.executable,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    if mode=='fixed':
        fixed=manifest['fixed_episode'];specs=[dict(fixed,output='episodes/mechanism_0000')]
    else:specs=manifest['closed_episodes']
    rows=[];cpu=time.process_time();wall=time.monotonic()
    try:
        for spec in specs:
            disk_guard(output);save(output/'current_episode.json',dict(status='RUNNING',spec=spec),exclusive=False)
            seed=spec['global_seed'] if mode=='fixed' else manifest['worlds'][spec['world_index']]['global_seed']
            row=run_episode(spec,seed,g,catalog,output/spec['output'],fixed=spec['design'] if mode=='fixed' else None)
            rows.append(row);save(output/'completed_rows.json',rows,exclusive=False)
            print(json.dumps({k:v for k,v in row.items() if k!='files'},ensure_ascii=False),flush=True)
            require(row['status']=='PASS','technical failure retained; no automatic retry')
        if mode=='closed':
            require(len(rows)==4,'closed development matrix incomplete')
            for wi in range(2):
                group=[r for r in rows if r['world_index']==wi]
                require(len(group)==2 and len({r['static_worlds_sha256'] for r in group})==1,'paired policies have different private worlds')
        require(source_hashes()==manifest['source_hashes'],'frozen source/input changed during run')
        output_bytes=disk_guard(output)
        summary=dict(status='PASS',mode=mode,episodes=len(rows),independent_worlds=0 if mode=='fixed' else 2,
            role='capture-success mechanism fixture, not natural performance' if mode=='fixed' else 'unfiltered two-world implementation closed loop, no effectiveness conclusion',
            component_action_counts={cid:sum(r['component_action_counts'].get(cid,0) for r in rows) for cid in COMPONENT_IDS},
            component_switches=sum(r['component_switches'] for r in rows),
            actual_requests=sum(r['requests'] for r in rows),actual_simulated_s=math.fsum(r['simulated_s'] for r in rows),
            all_component_439_checks_passed=True,global_cost_counted_once=True,
            other_component_histories_preserved=True,bridge_probability_evaluated=False,
            engineering_completion_assessed=False,closed_switching_not_required=True,
            cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall,output_bytes_before_summary=output_bytes)
        save(output/'summary.json',summary);save(output/'completion.json',dict(status='PASS',mode=mode,episodes=len(rows),
            manifest_sha256=digest(manifest),summary_sha256=digest(summary),source_files_unchanged=True))
        return 0
    except BaseException as exc:
        save(output/'completion.json',dict(status='FAIL',mode=mode,attempted=len(rows),expected=len(specs),
            completed=sum(r['status']=='PASS' for r in rows),error_type=type(exc).__name__,message=str(exc),
            traceback=traceback.format_exc(),cpu_s=time.process_time()-cpu,no_automatic_retry=True))
        return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('prepare','fixed','closed'),required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--prepared',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':
        require(a.prepared is None,'prepare does not consume an existing manifest')
        prepare(a.output.resolve());print('PREPARED: fixed cross-column mechanism and 2 x 2 closed episodes; no worlds drawn',flush=True)
    else:
        require(a.prepared is not None,'frozen --prepared input required')
        raise SystemExit(run(a.prepared.resolve(),a.output.resolve(),a.mode))


if __name__=='__main__':main()
