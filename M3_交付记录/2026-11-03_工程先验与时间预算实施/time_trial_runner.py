"""Frozen four-world engineering-prior/time-budget implementation pilot.

Selection and reporting beliefs share executed evidence, but their assumed
priors may differ. Private worlds never enter selectors. The pilot is bounded
mechanism development, not a statistically powered effectiveness claim.
"""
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

from forensics.evaluation.h5_time_evaluation import score_episode, summarize, compact_score
from forensics.inference.h5_engineering_prior import build_engineering_priors
from forensics.inference.h5_paired_belief import PairedBeliefView
from forensics.policies.h5_time_policy import (
    POLICIES, CONTEXT_VERSION, CompiledTimeCatalog, build_public_catalog, public_context,
)
from forensics.sim.h5_feedback_driver import (
    _belief, _ready, _timed, _verify_snapshot, canonical, digest, json_copy,
)
from forensics.sim.h5_reliable_core_env import ReliableCoreGeometry
from forensics.sim.h5_engineering_core_env import EngineeringCoreEnv, EngineeringCoreConfig
from forensics.sim.h5_engineering_core_world import EngineeringCoreWorld

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VERSION='h5.engineering_time_decision_trial.v1'
HQ='high_quality_area_cost_greedy'
MAX_REQUESTS=432
BUDGET_S=600.
SEEDS=tuple(range(2026110300,2026110304))
TIME_GRID=(100.,200.,400.,600.)
SMOKE_ARMS=('area_ss','discovery_ss','hybrid_sn','hybrid_ss')
ARMS={
    'hq_ss':dict(policy_id=HQ,selection_prior_variant='structural',reporting_prior_variant='structural'),
    'area_ss':dict(policy_id='feedback_belief_greedy',selection_prior_variant='structural',reporting_prior_variant='structural'),
    'discovery_ss':dict(policy_id='discovery_greedy',selection_prior_variant='structural',reporting_prior_variant='structural'),
    'hybrid_nn':dict(policy_id='search_review_risk_greedy',selection_prior_variant='area_neutral',reporting_prior_variant='area_neutral'),
    'hybrid_sn':dict(policy_id='search_review_risk_greedy',selection_prior_variant='structural',reporting_prior_variant='area_neutral'),
    'hybrid_ns':dict(policy_id='search_review_risk_greedy',selection_prior_variant='area_neutral',reporting_prior_variant='structural'),
    'hybrid_ss':dict(policy_id='search_review_risk_greedy',selection_prior_variant='structural',reporting_prior_variant='structural'),
    'hybrid_mm':dict(policy_id='search_review_risk_greedy',selection_prior_variant='same_area_misaligned',reporting_prior_variant='same_area_misaligned'),
}
COMPARISONS=[
    dict(left='discovery_ss',right='area_ss',label='discovery_objective_vs_area_feedback'),
    dict(left='hybrid_ss',right='area_ss',label='local_risk_objective_vs_area_feedback'),
    dict(left='hybrid_ss',right='discovery_ss',label='search_review_vs_discovery'),
    dict(left='hybrid_ss',right='hq_ss',label='search_review_vs_quality_coverage'),
    dict(left='hybrid_ss',right='hybrid_nn',label='joint_prior_path'),
    dict(left='hybrid_sn',right='hybrid_nn',label='selection_prior_effect_report_neutral'),
    dict(left='hybrid_ns',right='hybrid_nn',label='reporting_prior_effect_selection_neutral'),
    dict(left='hybrid_ss',right='hybrid_sn',label='reporting_prior_effect_selection_structural'),
    dict(left='hybrid_ss',right='hybrid_ns',label='selection_prior_effect_report_structural'),
    dict(left='hybrid_mm',right='hybrid_ss',label='same_area_prior_misalignment'),
]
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
    """Stream the canonical JSON into deterministic gzip without a giant str.

    The complete JSON schema and history remain intact. Both SHA256 values
    cover exactly the same logical/physical bytes as ordinary whole writes.
    """
    global _OUTPUT_BYTES
    path=path.resolve()
    require(_OUTPUT_ROOT is not None and path.is_relative_to(_OUTPUT_ROOT),'write outside trial output')
    path.parent.mkdir(parents=True,exist_ok=True)
    logical_hash=hashlib.sha256();physical_hash=hashlib.sha256();logical_size=0
    with path.open('xb') as raw:
        _FILE_BYTES[path]=0
        class GuardedWriter:
            def write(self,data):
                global _OUTPUT_BYTES
                if not data:return 0
                require(_OUTPUT_BYTES+len(data)<=MAX_OUTPUT_BYTES,'5GiB cumulative artifact write limit reached')
                require(shutil.disk_usage(path.parent).free-len(data)>=MIN_FREE_BYTES,'disk reserve exhausted')
                written=raw.write(data)
                require(written==len(data),'short compressed write')
                physical_hash.update(data);_OUTPUT_BYTES+=written;_FILE_BYTES[path]+=written
                return written
            def flush(self):raw.flush()
            def tell(self):return raw.tell()
        encoder=json.JSONEncoder(ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=GuardedWriter(),mtime=0) as zipped:
            buffer=bytearray()
            for piece in encoder.iterencode(value):
                buffer.extend(piece.encode('utf-8'))
                if len(buffer)>=1024**2:
                    logical_hash.update(buffer);logical_size+=len(buffer);zipped.write(buffer);buffer.clear()
            buffer.extend(b'\n');logical_hash.update(buffer);logical_size+=len(buffer);zipped.write(buffer)
    return dict(file_sha256=physical_hash.hexdigest(),logical_sha256=logical_hash.hexdigest(),
                file_bytes=path.stat().st_size,logical_bytes=logical_size)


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
    """Release deterministic public shortest-path memoization after each step."""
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


def episode_plan():
    """A pure fixed registration; no world, observations or seed screening."""
    worlds=[dict(world_index=i,base_scene_id=f'engineering_time_dev_20261103_{i:04d}',
                 seed=seed,split='development') for i,seed in enumerate(SEEDS)]
    episodes=[]
    for world in worlds:
        for aid,arm in ARMS.items():
            index=len(episodes)
            episodes.append(dict(index=index,episode_id=f'episode_{index:04d}',
                world_index=world['world_index'],base_scene_id=world['base_scene_id'],
                arm_id=aid,**copy.deepcopy(arm),illumination='1',output=f'episodes/episode_{index:04d}'))
    require(len(worlds)==4 and len(episodes)==32,'frozen implementation pilot size differs')
    return worlds,episodes


def select_episode_specs(episodes,mode,smoke_arms=None):
    """Select only a predeclared compatibility subset; main is never reduced."""
    if mode=='main':
        require(smoke_arms is None,'main never accepts a smoke-arm subset')
        return list(episodes)
    require(mode=='smoke','execution mode must be smoke or main')
    chosen=tuple(SMOKE_ARMS if smoke_arms is None else smoke_arms)
    require(chosen and len(chosen)==len(set(chosen)) and set(chosen)<=set(SMOKE_ARMS),
            'smoke arms must be a nonempty unique subset of the frozen compatibility arms')
    require(chosen==tuple(a for a in SMOKE_ARMS if a in chosen),'smoke arms must preserve the predeclared order')
    result=[s for s in episodes if s['world_index']==0 and s['arm_id'] in chosen]
    require(tuple(s['arm_id'] for s in result)==chosen,'frozen compatibility subset is incomplete')
    return result


def initial_public_prior_audit(geometry,catalog,agents):
    """Inspect initial candidate sensitivity from the analytic public prior.

    Gamma(shape=rate=1) and pi=.5 are the declared unchanged configuration.
    This computes no conditioned posterior and draws no B/branch/sample.
    """
    selector=CompiledTimeCatalog(catalog)
    ids=sorted(catalog['patches']);areas={p['id']:float(p['area_m2']) for p in next(iter(agents.values()))['scope']['patches']}
    total=math.fsum(areas.values())
    costs={a['action_id']:geometry.nominal_action_costs(a['action_id'],geometry.start)['total'] for a in catalog['actions']}
    result={}
    for variant,base in agents.items():
        prior=base['prior'];pi=float(prior['mixture_weight'])
        require(float(prior['gamma_shape'])==float(prior['gamma_rate'])==1,'analytic prior assumes Gamma(1,1)')
        beliefs={pid:pi*float(prior['structural_probabilities'][pid])+(1-pi)*(areas[pid]/total)/(1+areas[pid]/total) for pid in ids}
        zero=dict.fromkeys(ids,0)
        context=dict(schema_version=CONTEXT_VERSION,initial_belief=beliefs,current_belief=beliefs,
            illumination=1.,remaining_budget_s=BUDGET_S,remaining_requests=MAX_REQUESTS,requests_used=0,
            max_requests=MAX_REQUESTS,current_node=geometry.start,current_position_m=list(geometry.nodes[geometry.start]),
            report_counts=zero,high_quality_report_counts=zero,informative_report_counts=zero,
            cue_report_counts=zero,negative_report_counts=zero,pose_attempts={},action_costs=costs,snapshot_ready=True)
        result[variant]=dict(initial_marginal_beliefs=beliefs,decisions={})
        for policy in POLICIES:
            result[variant]['decisions'][policy]=selector.choose(context,policy)
    release_route_cache(geometry)
    return dict(scope='public initial prior and candidate arithmetic only',worlds_drawn=0,
                conditioned_posteriors_computed=0,requires_positive_effect=False,variants=result)


def prepare(output):
    require(not output.exists(),'new preparation directory required')
    output.mkdir(parents=True)
    set_output_root(output)
    geometry=ReliableCoreGeometry();catalog=build_public_catalog(geometry)
    require(len(catalog['patches'])==144 and len(catalog['actions'])==402,'full public catalog required')
    require(len(geometry.supported_patch_ids)==132 and len(geometry.unsupported_patch_ids)==12,'support changed')
    engineering=build_engineering_priors(geometry)
    world=engineering['world_payload'];agents=engineering['agent_payloads'];audits=engineering['audit']
    require(len({digest(x) for x in agents.values()})==3,'priors not distinct')
    require(audits['same_area_changed_positions']>0,'declared same-area intervention is an identity')
    require(digest(world)==digest(agents['structural']),'world uses a different engineering mapping')
    worlds,episodes=episode_plan()
    initial_audit=initial_public_prior_audit(geometry,catalog,agents)
    save(output/'public_initial_decisions.json',initial_audit)
    manifest=dict(schema_version=VERSION+'.private_manifest',visibility='runner_private_never_policy_input',
        worlds=worlds,episodes=episodes,arms=copy.deepcopy(ARMS),comparisons=copy.deepcopy(COMPARISONS),
        world_payload=world,agent_payloads=agents,prior_audits=audits,
        frozen_prior_sha256={name:digest(payload['prior']) for name,payload in agents.items()},
        public_initial_decisions_sha256=digest(initial_audit),
        catalog_sha256=digest(catalog),supported_patch_ids=list(geometry.supported_patch_ids),
        unsupported_patch_ids=list(geometry.unsupported_patch_ids),source_hashes=source_hashes(),
        contract=dict(max_requests=432,time_budget_s=600,max_pose_requests=3,max_reports_per_position=32,independent_worlds=4,
            policies=list(POLICIES),priors=list(agents),prefixes=[0,8,16,32],time_grid_s=list(TIME_GRID),
            core='E1 M0 normal_source g1 q>=.8 with original normal errors and capture failure',
            world_selection='fixed consecutive seed interval before generating any outcomes',
            no_completion_claim=True,model_api_calls=0,training=False,technical_failure='retain_and_stop',
            probability_tolerance='1e-9 over all 439 main/refined probabilities',
            checked_belief_streams=['selection','reporting'],
            reporting_prior_never_enters_action_context=True,
            search_review_utility='additive_single_position_expected_Brier_reduction_not_global_VOI',
            route_cache_lifetime='one requested action; recompute identical public routes at next position',
            history_storage='complete original histories retained; streaming artifact serialization only',
            time_curve_semantics='last completed evidence in the 600-second rollout, not shorter-budget reoptimization',
            max_output_bytes=MAX_OUTPUT_BYTES,min_disk_free_bytes=MIN_FREE_BYTES,
            final_statistical_unit='four worlds; eight arms paired; limited implementation pilot, no effectiveness conclusion'))
    save(output/'catalog.json',catalog);save(output/'manifest.json',manifest)
    write_bytes(output/'manifest.sha256',(digest(manifest)+'\n').encode())
    save(output/'preparation.json',dict(status='PREPARED',episodes=32,worlds=4,
        worlds_drawn=0,posteriors_computed=0,manifest_sha256=digest(manifest)))
    return manifest


def new_validation():
    return dict(passed=False,full_probability_leaf_count=439,threshold='1e-9',
                checkpoints=[],refined_by_input={},end_is_alias=False)


def attach_belief_views(record,reporting_view,selection_base,reporting_base):
    """Freeze two inference assumptions over one immutable physical return."""
    source=record['provenance_snapshot']
    require(_ready(source),'selection evidence is not ready; never use stale belief')
    require(digest(source['projection']['payload']['prior'])==digest(selection_base['prior']),
            'selection prior differs from frozen configured prior')
    reporting=reporting_view.project(source)
    require(_ready(reporting),'reporting evidence is not ready; never use stale belief')
    require(digest(reporting['projection']['payload']['prior'])==digest(reporting_base['prior']),
            'reporting prior differs from frozen configured prior')
    require(reporting['projection']['payload']['reports']==source['projection']['payload']['reports'],
            'selection/reporting views must use the exact same executed reports, IDs and source groups')
    result=dict(record)
    result['selection_provenance_snapshot']=source
    result['provenance_snapshot']=reporting
    return result


def physical_record_before_reporting(record):
    """Retain executed facts even if a later reporting-view check fails."""
    result=dict(record)
    result['selection_provenance_snapshot']=record['provenance_snapshot']
    result['provenance_snapshot']=None
    return result


def verify_views(record,label,validation,cache,runtime,patch_ids):
    for stream,key in (('selection','selection_provenance_snapshot'),('reporting','provenance_snapshot')):
        check=_verify_snapshot(record[key],stream+':'+label,validation['streams'][stream],cache,runtime,patch_ids)
        require(check['status']=='PASS',stream+' posterior blocked; never backfill')


def run_episode(spec,world_record,world_payload,selection_base,reporting_base,geometry,catalog,directory):
    directory.mkdir(parents=True,exist_ok=False)
    started,cpu=time.monotonic(),time.process_time()
    patch_ids=set(catalog['patches']);policy=spec['policy_id']
    runtime=dict(calls=[],timing_basis='CPU/wall separate from simulated action cost')
    public=dict(schema_version=VERSION+'.episode',episode_id=spec['episode_id'],policy_id=policy,
        arm_id=spec['arm_id'],selection_prior_variant=spec['selection_prior_variant'],
        reporting_prior_variant=spec['reporting_prior_variant'],
        selection_prior_sha256=digest(selection_base['prior']),reporting_prior_sha256=digest(reporting_base['prior']),
        reporting_belief_is_primary=True,illumination='1',catalog_sha256=catalog['catalog_sha256'],
        catalog_file_sha256=digest(catalog),
        run_status='RUNNING',start=None,actions=[],end=None,deliveries=[],decisions=[],publication_events=[])
    private=dict(meta=copy.deepcopy(spec),source_world=copy.deepcopy(world_record),environment=None)
    validation=dict(passed=False,full_probability_leaf_count=439,threshold='1e-9',
        streams={name:new_validation() for name in ('selection','reporting')},
        shared_cache_semantics='identical public payloads across belief views share refined validation; checkpoint labels include stream')
    cache={};attempts=Counter();env=None;failure=None;reason=None;score=None
    used=0;elapsed=0.;expected=None
    try:
        expected=static_view(EngineeringCoreWorld(world_payload,world_record['seed']).snapshot())
        env=EngineeringCoreEnv(world_base_payload=world_payload,agent_base_payload=selection_base,
            config=EngineeringCoreConfig(max_actions=MAX_REQUESTS,time_budget_s=BUDGET_S),geometry=geometry)
        reporting_view=PairedBeliefView(reporting_base)
        raw_start=_timed(runtime,'engine_reset',env.reset,world_record['seed'],episode_id=spec['episode_id'])
        public['start']=physical_record_before_reporting(raw_start)
        start=_timed(runtime,'reporting_view',attach_belief_views,raw_start,reporting_view,selection_base,reporting_base)
        require(static_view(env.private_snapshot()['world'])==expected,'world depends on agent prior')
        private['static_world_match']=True
        # EngineeringCoreEnv already returns detached plain JSON. Keep that object
        # instead of copying the complete accumulated ledger a second time.
        public['start']=start;public['task']=copy.deepcopy(start['task'])
        public['task'].update(selection_protocol=policy,policy_id=policy,planned_script=None,
                              completion_rule_enabled=False)
        snapshot=start['selection_provenance_snapshot']
        verify_views(start,'start',validation,cache,runtime,patch_ids)
        initial=_belief(snapshot,patch_ids)
        node,position=start['agent']['node_id'],start['agent']['actual_position_m']
        selector=CompiledTimeCatalog(catalog)
        public['publication_events'].append(dict(prefix=0,simulated_s=0.,posterior_ready=True))
        while used<MAX_REQUESTS:
            context=_timed(runtime,'public_context',public_context,initial,snapshot,geometry=geometry,
                catalog=catalog,current_node=node,current_position_m=position,elapsed_s=elapsed,
                requests_used=used,time_budget_s=BUDGET_S,illumination=1.,pose_attempts=attempts,
                max_requests=MAX_REQUESTS,compiled_catalog=selector)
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
            raw_step=_timed(runtime,'engine_step',env.step,{'action_id':aid})
            public['actions'].append(physical_record_before_reporting(raw_step));used+=1
            ex=raw_step['execution']
            require(ex['step_index']==used and ex['cumulative_s']>=elapsed,'cost/request order differs')
            elapsed=ex['cumulative_s'];node=ex['actual_node'];position=ex['actual_position_m']
            step=_timed(runtime,'reporting_view',attach_belief_views,raw_step,reporting_view,selection_base,reporting_base)
            public['actions'][-1]=step
            snapshot=step['selection_provenance_snapshot']
            verify_views(step,f'action_{used:03d}',validation,cache,runtime,patch_ids)
            public['publication_events'].append(dict(prefix=used,simulated_s=elapsed,posterior_ready=True))
            save(directory/'progress.json',dict(status='RUNNING',completed_requests=used,simulated_s=elapsed),exclusive=False)
            release_route_cache(geometry)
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
                raw_end=_timed(runtime,'engine_finish',env.finish)
                public['end']=physical_record_before_reporting(raw_end)
                public['end']['driver_end_reason']=reason
                public['deliveries']=env.deliveries();private['environment']=env.private_snapshot()
                require(static_view(private['environment']['world'])==expected,'static world changed')
                if failure is None:
                    end=_timed(runtime,'reporting_view',attach_belief_views,raw_end,reporting_view,selection_base,reporting_base)
                    public['end']=end;public['end']['driver_end_reason']=reason
                    verify_views(end,'end',validation,cache,runtime,patch_ids)
                    for stream,key in (('selection','selection_provenance_snapshot'),('reporting','provenance_snapshot')):
                        stream_validation=validation['streams'][stream]
                        check=stream_validation['checkpoints'][-1]
                        require(not check['refined_recomputed'],'end must alias verified '+stream+' state')
                        stream_validation['end_is_alias']=True
                        for record,verified in zip([public['start']]+public['actions'],stream_validation['checkpoints']):
                            past=record[key];identity=digest(past['projection']['payload'])
                            require(identity==verified['input_sha256'] and past['posterior']==cache[identity]['main'],
                                    'a previously returned '+stream+' snapshot was mutated by later execution')
                    validation['detached_public_history_unchanged']=True
                    public['run_status']='PASS'
                    score=score_episode(public,private,list(geometry.supported_patch_ids),expected_arm=spec,catalog=catalog,
                        time_grid=TIME_GRID,request_cap=MAX_REQUESTS,time_budget_s=BUDGET_S,report_cap=32)
            except BaseException as exc:
                if failure is None:failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
                reason='technical_finalization_failure'
        status='FAIL' if failure else 'PASS';public['run_status']=status
        for stream in validation['streams'].values():
            stream.update(passed=failure is None,new_refined_inferences=len(stream['refined_by_input']))
        validation.update(passed=failure is None,new_refined_inferences=sum(
            len(stream['refined_by_input']) for stream in validation['streams'].values()))
        if failure:private['technical_failure']=failure;public['technical_failure']={'type':failure['type'],'reason':reason}
        runtime.update(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-started,
                       timing_excludes_final_archive_write=True)
    artifacts={'public/episode.json.gz':public,'private/audit.json.gz':private,
               'validation/numerics.json.gz':validation,'evaluation/score.json.gz':score,'runtime.json.gz':runtime}
    hashes={name:save_gzip(directory/name,value) for name,value in artifacts.items()}
    save(directory/'receipt.json',dict(status=status,episode_id=spec['episode_id'],files=hashes,
        static_world_match=private.get('static_world_match',False),
        cpu_s_including_archive=time.process_time()-cpu,wall_s_including_archive=time.monotonic()-started))
    if failure:return dict(status='FAIL',spec=spec,failure=failure),None
    row=dict(status='PASS',episode_id=spec['episode_id'],world_index=spec['world_index'],
        arm_id=spec['arm_id'],policy_id=policy,selection_prior_variant=spec['selection_prior_variant'],
        reporting_prior_variant=spec['reporting_prior_variant'],
        selection_prior_sha256=digest(selection_base['prior']),reporting_prior_sha256=digest(reporting_base['prior']),
        requests=used,simulated_s=elapsed,termination=reason,
        world_static_sha256=digest(expected),outcome_signature=outcome_signature(public),
        cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-started,files=hashes)
    return row,score


def disk_guard(output):
    total=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    require(total<=MAX_OUTPUT_BYTES,'5GiB trial output limit exceeded')
    require(shutil.disk_usage(output).free>=MIN_FREE_BYTES,'10GiB free-space reserve exhausted')
    return total


def run(prepared,output,mode,smoke_arms=None):
    require(not output.exists(),'new run directory required; no silent retry or resume')
    manifest=json.loads((prepared/'manifest.json').read_text())
    require(digest(manifest)==(prepared/'manifest.sha256').read_text().strip(),'manifest changed')
    require(source_hashes()==manifest['source_hashes'],'source/input changed after freeze')
    require(manifest['arms']==ARMS and manifest['comparisons']==COMPARISONS,'frozen arm/comparison protocol changed')
    worlds_expected,episodes_expected=episode_plan()
    require(manifest['worlds']==worlds_expected and manifest['episodes']==episodes_expected,'frozen seed/episode plan changed')
    catalog=json.loads((prepared/'catalog.json').read_text())
    require(digest(catalog)==manifest['catalog_sha256'],'catalog changed')
    geometry=ReliableCoreGeometry();require(build_public_catalog(geometry)==catalog,'public geometry changed')
    for name,base in manifest['agent_payloads'].items():
        require(digest(base['prior'])==manifest['frozen_prior_sha256'][name],'frozen agent prior changed')
    initial_audit=json.loads((prepared/'public_initial_decisions.json').read_text())
    require(digest(initial_audit)==manifest['public_initial_decisions_sha256'],'public initial sensitivity audit changed')
    specs=select_episode_specs(manifest['episodes'],mode,smoke_arms)
    output.mkdir(parents=True);set_output_root(output);disk_guard(output)
    save(output/'run_started.json',dict(status='RUNNING',mode=mode,manifest_sha256=digest(manifest),
        selected_smoke_arms=[s['arm_id'] for s in specs] if mode=='smoke' else None,
        smoke_selection_rule='predeclared compatibility order; not outcome-based sample or parameter selection',
        python=sys.version,executable=sys.executable,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    worlds={w['world_index']:w for w in manifest['worlds']}
    rows=[];scores=[];verified_reporting_pairs=set();cpu=time.process_time();wall=time.monotonic()
    try:
        for spec in specs:
            disk_guard(output)
            save(output/'current_episode.json',dict(status='RUNNING',spec=spec),exclusive=False)
            row,score=run_episode(spec,worlds[spec['world_index']],manifest['world_payload'],
                manifest['agent_payloads'][spec['selection_prior_variant']],
                manifest['agent_payloads'][spec['reporting_prior_variant']],geometry,catalog,output/spec['output'])
            rows.append(row)
            save(output/'completed_rows.json',rows,exclusive=False)
            require(row['status']=='PASS','episode failed; retained artifacts and stopping')
            scores.append(compact_score(score))
            del score
            print(json.dumps({k:v for k,v in row.items() if k!='files'},ensure_ascii=False),flush=True)
            same=[r for r in rows if r['world_index']==spec['world_index']]
            require(len({r['world_static_sha256'] for r in same})==1,'paired world mismatch')
            for arm,config in manifest['arms'].items():
                registered=[r for r in rows if r['arm_id']==arm]
                require(all(r['selection_prior_sha256']==manifest['frozen_prior_sha256'][config['selection_prior_variant']]
                    and r['reporting_prior_sha256']==manifest['frozen_prior_sha256'][config['reporting_prior_variant']]
                    for r in registered),'same arm changed a prior across worlds')
            for left,right in (('hybrid_nn','hybrid_ns'),('hybrid_sn','hybrid_ss')):
                pair=[r for r in same if r['arm_id'] in (left,right)]
                require(len({r['outcome_signature'] for r in pair})<=1,
                        'reporting prior changed physical actions/reports despite identical selection prior')
                if len(pair)==2:verified_reporting_pairs.add((spec['world_index'],left,right))
            release_route_cache(geometry)
            gc.collect()
        require(source_hashes()==manifest['source_hashes'],'source/input changed during run')
        output_bytes=disk_guard(output)
        if mode=='main':
            require(len(verified_reporting_pairs)==8,'main must verify both reporting-prior invariants in all four worlds')
            summary=summarize(scores,expected_arms=manifest['arms'],
                expected_base_ids=[w['base_scene_id'] for w in manifest['worlds']],expected_worlds=4,
                comparisons=manifest['comparisons'])
        else:
            summary=dict(status='PASS',sample_role='predeclared complete-budget compatibility subset of first frozen world; not extra samples',
                episodes=len(rows),independent_worlds=1,
                selected_smoke_arms=[s['arm_id'] for s in specs],
                actual_cpu_s=math.fsum(r['cpu_s'] for r in rows),
                estimated_main_cpu_s_from_mean=32*math.fsum(r['cpu_s'] for r in rows)/len(rows),
                estimated_main_cpu_s_from_slowest=32*max(r['cpu_s'] for r in rows),
                estimation_is_not_guarantee=True,
                reporting_prior_action_invariance_passed=True if verified_reporting_pairs else None,
                reporting_prior_action_invariance_status='PASS' if verified_reporting_pairs else 'NOT_ASSESSED',
                requests_per_episode=[r['requests'] for r in rows],simulated_s_per_episode=[r['simulated_s'] for r in rows],
                termination_per_episode=[r['termination'] for r in rows])
        save(output/'summary.json',summary)
        save(output/'completion.json',dict(status='PASS',mode=mode,episodes=len(rows),
            manifest_sha256=digest(manifest),summary_sha256=digest(summary),
            cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall,
            output_bytes_before_summary=output_bytes,source_files_unchanged=True,
            all_439_probability_checks_passed_in_both_views=True,all_paired_worlds_match=True,
            reporting_prior_action_invariance_passed=True if verified_reporting_pairs else None,
            verified_reporting_prior_pairs=[dict(world_index=w,left=left,right=right)
                for w,left,right in sorted(verified_reporting_pairs)],
            complete_time_curve_is_not_shorter_budget_reoptimization=True))
        return 0
    except BaseException as exc:
        save(output/'completion.json',dict(status='FAIL',mode=mode,completed=sum(r['status']=='PASS' for r in rows),
            attempted=len(rows),expected=len(specs),error_type=type(exc).__name__,message=str(exc),
            traceback=traceback.format_exc(),cpu_s=time.process_time()-cpu,no_automatic_retry=True))
        return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('prepare','smoke','main'),required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--prepared',type=Path)
    p.add_argument('--smoke-arms',nargs='+',choices=SMOKE_ARMS,
                   help='predeclared smoke subset in area, discovery, cross-prior, full-prior order; never affects main')
    args=p.parse_args()
    if args.mode=='prepare':
        require(args.smoke_arms is None,'prepare never selects smoke episodes')
        prepare(args.output.resolve());print('PREPARED: 4 worlds / 32 episodes; no worlds drawn',flush=True)
    else:
        require(args.prepared is not None,'--prepared is required')
        raise SystemExit(run(args.prepared.resolve(),args.output.resolve(),args.mode,args.smoke_arms))


if __name__=='__main__':main()
