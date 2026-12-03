"""Read-only audit of the new seven-artifact continuous-inventory delivery.

No world, observation or SH quadrature is generated. The frozen three-track
evaluator and production selector are replayed; this is not a second learned
confidence model or independently implemented selector. Source/phase, latent
stability, journal, all archived SH probabilities and review geometry are also
checked against their separately retained records.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import argparse,gc,gzip,hashlib,importlib.util,json,math,time

from forensics.sim.h5_inventory_geometry_v2 import InventoryGeometryV2,InventoryGeometryV2Config
from forensics.sim.h5_inventory_review_geometry import ReviewOpportunityProvider
from forensics.policies.h5_inventory_review_policy import POLICY_ID
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy
from forensics.evaluation.h5_inventory_evaluation_v2 import score_episode
from forensics.evaluation.h5_inventory_review_evaluation import score_review_episode

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
_stream_spec=importlib.util.spec_from_file_location('continuous_review_canonical_stream_helpers',HERE/'streaming_json.py')
_stream=importlib.util.module_from_spec(_stream_spec);_stream_spec.loader.exec_module(_stream)
canonical_chunks=_stream.chunks
LEGACY_PATH=ROOT/'M3_交付记录/2026-11-04_P2三轨混合任务/review_delivery.py'
_spec=importlib.util.spec_from_file_location('continuous_review_frozen_pure_helpers',LEGACY_PATH)
_legacy=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_legacy)
# These functions retain their own unchanged globals. No old loader, main,
# package path, configuration, selector or evaluator function is patched.
numerical_check=_legacy.numerical_check
check_source_chains=_legacy.check_source_chains
ARTIFACTS={'public','private','scores','facts','typed_audit','numerical','review_audit'}
MANIFEST_VERSION='h5.continuous_inventory_runner_manifest.v1'
MAIN_ROLE='registered_new_development_functional_world'
SMOKE_ROLE='seen_development_resource_preflight_not_new_world'
REFERENCE_LABEL='mixed_search_review_reference'
PROTECTIONS=('上一包源码输入保护.json','上一包主批工件保护.json')


def require(value,message):
    if not value:raise ValueError(message)


def raw(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(value):return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def package_path(relative):
    path=(HERE/relative).resolve()
    require(path.is_relative_to(HERE),'artifact outside current package')
    return path


def project_path(relative):
    path=(ROOT/relative).resolve()
    require(path.is_relative_to(ROOT),'frozen source outside project')
    return path


def verify_gzip_record(record):
    require(isinstance(record,dict) and {'path','bytes','sha256','uncompressed_sha256'}<=set(record),'complete compressed artifact descriptor required')
    path=package_path(record['path']);require(path.is_file() and path.stat().st_size==record['bytes'],'artifact missing or size differs')
    require(file_hash(path)==record['sha256'],'compressed artifact hash differs: '+record['path'])
    logical=hashlib.sha256();size=0
    with gzip.open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):logical.update(block);size+=len(block)
    require(logical.hexdigest()==record['uncompressed_sha256'],'uncompressed artifact hash differs: '+record['path'])
    if 'logical_bytes' in record:require(size==record['logical_bytes'],'logical artifact length differs: '+record['path'])
    return path


def load_artifact(record):
    """Small retained records; the large public tape uses its checked journal."""
    path=verify_gzip_record(record)
    with gzip.open(path,'rt',encoding='utf-8') as stream:return json.load(stream)


def _logical_hash(value):
    result=hashlib.sha256()
    for block in canonical_chunks(value):result.update(block)
    return result.hexdigest()


def load_public_from_journal(public_record,journal_record,*,episode_id):
    """Reconstruct only a completed v2 public artifact, then prove byte identity.

    This normal audit path refuses a missing end record. Failed prefixes and
    reconstructed termination decisions belong to a separately labelled recovery
    workflow; this function never fills either one in.
    """
    verify_gzip_record(public_record)
    path=package_path(journal_record['path'])
    require(journal_record.get('is_complete') is True and path.is_file() and
            path.stat().st_size==journal_record['bytes'] and file_hash(path)==journal_record['sha256'],
            'execution journal is incomplete or has a different physical hash')
    start=None;end=None;termination=None;pending=None;actions=[];decisions=[];records=0;ended=False
    with gzip.open(path,'rb') as stream:
        for line in stream:
            require(line.endswith(b'\n'),'journal record is truncated')
            record=json.loads(line);records+=1;kind=record.get('kind')
            require(not ended,'journal has records after its completed end')
            if kind=='start':
                require(set(record)=={'kind','start'} and records==1 and start is None,'journal start was duplicated or reordered')
                start=record['start'];require(start.get('episode_id')==episode_id,'journal episode identity differs')
            elif kind=='request':
                require(set(record)=={'kind','step_index','request','decision'} and start is not None and pending is None,
                        'journal request is incomplete or not followed by its execution')
                require(record['step_index']==len(actions)+1,'journal request index differs from the actual prefix')
                decision=record['decision'];request=record['request']
                require(decision.get('status')=='chosen' and request.get('action_id')==decision.get('action_id'),
                        'journal request differs from its chosen decision')
                expected={'action_id':decision['action_id']}
                if decision.get('review_target_track_id') is not None:expected['review_target_track_id']=decision['review_target_track_id']
                require(request==expected,'journal request changed the selected review target')
                pending=record
            elif kind=='completed_execution':
                require(set(record)=={'kind','step'} and pending is not None,'journal execution has no selected request')
                step=record['step'];ex=step['execution'];request=pending['request']
                require(ex['step_index']==len(actions)+1 and ex['action_id']==request['action_id'] and ex['episode_id']==episode_id,
                        'journal execution identity differs from the actual selected request')
                intent=step.get('request_intent')
                require((intent is None)==('review_target_track_id' not in request),'journal changed search/review intent')
                if intent is not None:require(intent['target_track_id']==request['review_target_track_id'],'journal target differs from executed review')
                actions.append(step);decisions.append(pending['decision']);pending=None
            elif kind=='end':
                require(set(record)=={'kind','end','controller_termination'} and start is not None and pending is None,
                        'journal end omits an unfinished request')
                end=record['end'];termination=record['controller_termination'];ended=True
                require(end.get('episode_id')==episode_id and end.get('actions')==len(actions),'journal end action/episode count differs')
                if termination is not None:
                    require(isinstance(termination,dict),'complete journal termination record required')
                    if termination.get('status')=='terminated':decisions.append(termination)
                    else:require(termination.get('status')=='external_smoke_step_limit','normal completed journal has an invalid termination status')
            else:raise ValueError('unsupported or private journal record kind')
    require(ended and end is not None and pending is None,'journal has no complete end record; failed prefixes need explicit recovery')
    public=dict(schema_version='h5.continuous_inventory_public_episode.v2',run_status='PASS',episode_id=episode_id,
        start=start,actions=actions,end=end,external_events=[],decisions=decisions,controller_termination=termination,
        nominal_review_opportunity_inputs_archived=False,
        nominal_review_opportunity_replay='pure public ReviewOpportunityProvider.query(snapshot)',
        full_task_complete=False,formal_effectiveness_claim=False)
    require(_logical_hash(public)==public_record['uncompressed_sha256'],
            'completed-journal public reconstruction differs byte-for-byte from archived public JSON')
    return public,records


def check_sources(mapping):
    require(isinstance(mapping,dict) and mapping,'nonempty source hash map required')
    for relative,expected in mapping.items():
        path=project_path(relative)
        require(path.is_file() and file_hash(path)==expected,'frozen source/input differs: '+relative)


def check_old_protections():
    protected=read(HERE/PROTECTIONS[0]);check_sources(protected)
    inventory=read(HERE/PROTECTIONS[1]);previous=ROOT/'M3_交付记录/2026-11-04_P2三轨混合任务/main_v1'
    require(isinstance(inventory.get('files'),dict),'protected old-main manifest missing')
    for relative,record in inventory['files'].items():
        path=(previous/relative).resolve()
        require(path.is_relative_to(previous) and path.is_file() and path.stat().st_size==record['bytes'] and
                file_hash(path)==record['sha256'],'protected old-main artifact differs: '+relative)
    return dict(source_inputs=len(protected),old_main_artifacts=len(inventory['files']))


def quote_all(g,node):
    """Exact original nominal quotes with same-destination/phase reuse."""
    memo={};quotes={}
    for aid,action in sorted(g.actions.items()):
        key=(action['node_id'],tuple(sorted(action['phase_costs'].items())))
        if key not in memo:
            record=None if node is None else g.nominal_action_costs(aid,node)
            memo[key]=None if record is None else record['total']
        quotes[aid]=memo[key]
    return quotes


def static_world(private):
    """All latent/configuration records; exclude only actual observation logs."""
    return dict(global_world_seed=private['global_world_seed'],
        worlds={cid:{k:v for k,v in w.items() if k!='observation_audits'} for cid,w in private['worlds'].items()},
        inventory=private['inventory'],bearings=private['bearings'],
        mixed_world={k:v for k,v in private['mixed_world'].items() if k!='observation_audits'},
        fixture_overrides=private['fixture_overrides'])


def _check_seed(private,seed):
    require(type(seed) is int,'registered world seed must be an integer, not a Boolean')
    require(private['global_world_seed']==private['mixed_world']['global_world_seed']==seed,'private global seed differs from registered case')
    for cid,world in private['worlds'].items():
        require(world['global_world_seed']==seed and world['component_id']==cid,'component world scope/seed differs')
        expected=int.from_bytes(hashlib.sha256(json.dumps(['h5_component_latent_world_v1',seed,cid],
            ensure_ascii=False,separators=(',',':')).encode()).digest()[:16],'big')
        require(world['component_seed']==world['seed']==expected,'component seed derivation differs')


def _no_fixtures(private):
    require(private['fixture_overrides']==dict(cells={},inventory=None,bearings=None,fixed_bias=None,execution=None,
        observation=None,obstacles=[],visibility_occluders=[],no_path=[]),'uncontrolled functional run includes fixture overrides')
    require(private['mixed_world']['fixture_overrides']==dict(inventory={},bearings={},fixed_bias={}),
            'functional mixed world includes hidden overrides')
    require(all(w['fixture_overrides']=={'cells':{}} for w in private['worlds'].values()),'functional severe world includes hidden cells')


def _check_journal(record,public):
    path=package_path(record['path'])
    require(record.get('is_complete') is True and path.stat().st_size==record['bytes'] and file_hash(path)==record['sha256'],
            'execution journal is incomplete or has a different physical hash')
    with gzip.open(path,'rb') as stream:
        def expect(value):require(stream.readline()==raw(value)+b'\n','incremental journal differs from completed public tape')
        expect(dict(kind='start',start=public['start']))
        decisions=public['decisions']
        for i,step in enumerate(public['actions'],1):
            decision=decisions[i-1];request={'action_id':decision['action_id']}
            if decision['review_target_track_id'] is not None:request['review_target_track_id']=decision['review_target_track_id']
            expect(dict(kind='request',step_index=i,request=request,decision=decision))
            expect(dict(kind='completed_execution',step=step))
        expect(dict(kind='end',end=public['end'],controller_termination=public['controller_termination']))
        require(stream.read()==b'','journal has unindexed trailing records')
    return 2+2*len(public['actions'])


def _check_spec(result,public,private,initial_private,expected,mode):
    require(result['spec']==expected and public['episode_id']==expected['episode_id'],'episode differs from declared case specification')
    require(public.get('run_status')==result.get('status')=='PASS','technically complete run required')
    require(mode in ('main','smoke','mechanisms'),'explicit supported review mode required')
    if mode=='main':
        require(expected.get('role')==MAIN_ROLE and result.get('mode')=='policy' and result.get('new_development_world') is True,
                'main case role or execution mode differs')
        require(result.get('external_smoke_step_limit') is None,'main trajectory was externally truncated')
    elif mode=='smoke':
        require(expected.get('role')==SMOKE_ROLE and result.get('new_development_world') is False,'smoke is not a declared seen development case')
        limit=result.get('external_smoke_step_limit')
        require(limit is None or (type(limit) is int and limit>0),'explicit positive smoke limit required')
        require(result['mode']==('smoke' if limit is not None else 'policy'),'smoke limit/mode differs')
    else:
        require(expected.get('role') not in (MAIN_ROLE,SMOKE_ROLE),'fixed mechanisms must have a separate declared role')
    _check_seed(private,expected['global_seed']);_check_seed(initial_private,expected['global_seed'])
    require(static_world(initial_private)==static_world(private),'latent world/configuration changed during the trajectory')
    require(not initial_private['observation_audits'] and not initial_private['execution_random_audits'] and
            not initial_private.get('review_geometry_audits',[]) and not initial_private['mixed_world']['observation_audits'] and
            all(not w['observation_audits'] for w in initial_private['worlds'].values()),'initial world contains prior acquired observations')
    task=public['start']['task']
    require(task['time_budget_s']==float(expected['budget']['time_budget_s']) and task['max_actions']==expected['budget']['max_actions'],
            'episode budget differs from declared case')
    require(task['task_sha256']==sha({k:v for k,v in task.items() if k!='task_sha256'}),'complete public task digest differs')
    require(private['mixed_world']['config']==task['observation_contract'],'private observer differs from public contract')
    if mode in ('main','smoke'):
        _no_fixtures(private);_no_fixtures(initial_private)
        require(not public.get('external_events'),'natural/resource run contains undeclared external source events')
        require(public['start']['snapshot']['agent']['node_id']==task['nominal_graph']['start'],'functional run starts from an undeclared favorable node')
        require(expected.get('policy_id')==POLICY_ID and expected.get('reference_controller')==REFERENCE_LABEL,'registered functional reference controller differs')
    require(result.get('engineering_completion_assessed') is False and result.get('formal_effectiveness_claim') is False,
            'functional case makes a new engineering/effectiveness claim')


def _policy_replay(public,result,g,mode):
    if mode=='mechanisms':
        require(not public.get('decisions'),'fixed action fixture must not be silently called a policy comparison')
        return dict(replayed_decisions=0,terminal_decision_replayed=False,externally_truncated=False,max_public_review_opportunities=0)
    task=public['start']['task'];previous=public['start']['snapshot'];decisions=public['decisions'];actions=public['actions']
    require(len(decisions) in (len(actions),len(actions)+1),'chosen action count differs from archived decisions')
    provider=ReviewOpportunityProvider(g);compiled=CompiledInventoryReviewPolicy(task);maximum=0
    for index,step in enumerate(actions):
        quotes=quote_all(g,previous['agent']['node_id']);opportunities=provider.query(previous);maximum=max(maximum,len(opportunities))
        replay=compiled.choose(previous,quotes,previous['review_state'],opportunities)
        require(replay==decisions[index] and replay['status']=='chosen' and replay['action_id']==step['execution']['action_id'],
                'public search/review decision replay differs')
        intent=step.get('request_intent')
        require((intent is None)==(replay['review_target_track_id'] is None),'executed request changed search/review mode')
        if intent is not None:
            require(intent['target_track_id']==replay['review_target_track_id'] and
                    intent['target_snapshot_id']==replay['review_target_snapshot_id'] and
                    intent['nominal_opportunity']==replay['nominal_review_opportunity'],'selected public review target differs from executed intent')
        previous=step['snapshot'];g.clear_route_cache();del quotes,opportunities,replay
    termination=public.get('controller_termination');terminal_replayed=False
    if len(decisions)>len(actions):
        quotes=quote_all(g,previous['agent']['node_id']);opportunities=provider.query(previous);maximum=max(maximum,len(opportunities))
        replay=compiled.choose(previous,quotes,previous['review_state'],opportunities)
        require(replay==decisions[-1]==termination and replay['status']=='terminated','controller termination was changed or is blocked')
        terminal_replayed=True
    truncated=isinstance(termination,dict) and termination.get('status')=='external_smoke_step_limit'
    if truncated:
        limit=result.get('external_smoke_step_limit')
        require(mode=='smoke' and type(limit) is int and len(actions)==limit and len(decisions)==len(actions) and
                termination.get('max_steps')==limit and termination.get('full_task_complete') is False,
                'truncated resource smoke was confused with a completed registered main trajectory')
        require(not actions[-1]['ended'],'an already ended smoke was mislabeled as external truncation')
    elif len(decisions)==len(actions):
        require(termination is None and actions and actions[-1]['ended'],'policy silently stopped without a terminal decision or environment end')
    del provider,compiled;g.clear_route_cache()
    return dict(replayed_decisions=len(actions),terminal_decision_replayed=terminal_replayed,externally_truncated=truncated,
        max_public_review_opportunities=maximum,full_controller_trajectory_completed=not truncated,
        opportunity_maps_reconstructed_from_public_estimates=True,opportunity_maps_saved=False,
        selector_engine='CompiledInventoryReviewPolicy; requires frozen-reference exact-prefix equivalence evidence')


def review_result(path,g,expected_spec,mode='main'):
    """Core helper for a declared main, seen-smoke or fixed-mechanism case."""
    path=Path(path).resolve();result=read(path)
    require(not (path.parent/'failure.json').exists(),'case retains a failure alongside its result index')
    require(path.parent.name==expected_spec['episode_id'],'case directory identity differs')
    require(set(result.get('artifacts',{}))==ARTIFACTS,'exactly seven scientific artifacts required')
    descriptors=result['artifacts'];journal_records=None
    if mode=='mechanisms':public=load_artifact(descriptors['public'])
    else:public,journal_records=load_public_from_journal(descriptors['public'],result['execution_journal'],episode_id=expected_spec['episode_id'])
    initial=load_artifact(result['initial_private_artifact']);private=load_artifact(descriptors['private'])
    _check_spec(result,public,private,initial,expected_spec,mode)
    task=public['start']['task'];catalog=g.public_catalog()
    require(task['geometry_catalog_sha256']==catalog['catalog_sha256'] and task['actions']==catalog['actions'] and
            task['registry']==catalog['tasks'] and task['nominal_graph']==catalog['nominal_graph'],
            'episode public geometry differs from selected frozen runtime geometry')
    computed=score_episode(public,private);saved_scores=load_artifact(descriptors['scores'])
    require(computed==saved_scores,'complete newly evaluated three-track scores differ from saved artifact')
    require(computed['terminal']==result['terminal'] and computed['action_count']==result['actions'] and
            computed['total_cost_s']==result['total_cost_s'] and computed['cost_by_stage_s']==result['cost_by_stage_s'] and
            computed['task_action_counts']==result['task_action_counts'],'episode index differs from actual scored execution')
    require(result['end_reason']==public['end']['end_reason'],'episode ending reason differs')
    del computed,saved_scores;gc.collect()
    facts=load_artifact(descriptors['facts']);typed=load_artifact(descriptors['typed_audit']);executions=[];acquisitions=[];observations=[]
    for step in public['actions']:
        ex=dict(step['execution']);obs=step['observations']
        ex['frozen_observation_sha256']=sha(obs[0]) if obs else None;executions.append(ex);observations.extend(obs)
        if step['acquisition'] is not None:acquisitions.append(step['acquisition'])
    require(facts['executions']==executions and facts['acquisitions']==acquisitions and facts['observations']==observations,
            'physical/source ledger differs from actual public tape')
    require(facts['projection']==public['end']['snapshot']['factual_projection'],'final factual projection differs')
    source_chain=check_source_chains(public,facts,typed)
    del facts,typed,executions,acquisitions,observations;gc.collect()
    stored_numerical=load_artifact(descriptors['numerical']);numerical=numerical_check(public,stored_numerical)
    del stored_numerical;gc.collect()
    stored_review=load_artifact(descriptors['review_audit'])
    review=score_review_episode(public,stored_review,geometry=g,geometry_audits=private['review_geometry_audits'])
    del stored_review;gc.collect()
    require(result['actual_review_attempts']==review['review_requests'] and
            result['review_outcomes']=={key:review['outcome_counts'].get(key,0) for key in ('support','refutation','unknown')},
            'review episode index differs from actual sidecar events')
    policy=_policy_replay(public,result,g,mode)
    returned=dict(episode_id=public['episode_id'],status='PASS',mode=mode,role=expected_spec['role'],
        global_world_seed=expected_spec['global_seed'],world_index=expected_spec.get('world_index'),
        actions=result['actions'],total_cost_s=result['total_cost_s'],artifact_hashes=len(descriptors),
        initial_latent_stability_verified=True,static_world_sha256=sha(static_world(private)),
        source_chains=source_chain,numerical=numerical,review=review,policy=policy,journal_records=journal_records,
        full_controller_trajectory_completed=policy['full_controller_trajectory_completed'] if mode!='mechanisms' else None,
        geometry_catalog_sha256=catalog['catalog_sha256'],new_worlds=0,new_observations=0,
        policy_validation='exact-equivalent task-compiled reference selector replay; not an independent selector implementation',
        score_validation='frozen simulator-independent evaluator recomputation; not a separately implemented metric suite',
        quadrature_rerun=False,formal_effectiveness_claim=False,engineering_completion_assessed=False)
    del initial,public,private
    g.clear_route_cache();gc.collect();return returned


def _current_sources(manifest):
    paths=set((ROOT/'code/forensics').rglob('*.py'))
    paths.update(p for p in (ROOT/'code/forensics/fixtures').rglob('*') if p.is_file())
    paths.update(HERE.glob('*.py'));paths.update((HERE/'independent_review').rglob('*.py'))
    inputs=manifest['input_paths'];paths.update(project_path(inputs['prepared']).rglob('*.json'))
    paths.update(project_path(inputs[k]) for k in ('contract','route_budget','registration'))
    paths.update(HERE/name for name in PROTECTIONS);paths.add(ROOT/'任务协议/P2连续覆盖与候选复核_待审批实施包_v0.1.md')
    return {str(p.resolve().relative_to(ROOT)):file_hash(p) for p in sorted(paths)
            if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache'))}


def validate_manifest(manifest_path,prepared):
    manifest=read(manifest_path);require(manifest.get('schema_version')==MANIFEST_VERSION,'unsupported frozen runner manifest')
    check_sources(manifest['sources']);require(_current_sources(manifest)==manifest['sources'],'current source/input set differs from frozen manifest')
    require(Path(prepared).resolve()==project_path(manifest['input_paths']['prepared']),'prepared catalog path differs from frozen manifest')
    inputs=manifest['input_paths'];selection=read(project_path(inputs['contract']));route=read(project_path(inputs['route_budget']))
    registration=read(project_path(inputs['registration']));catalog=read(Path(prepared)/'catalog.json')
    require(selection==manifest['selection'] and route==manifest['public_route_budget'] and registration==manifest['world_registration'],
            'frozen selection, public budget or world registration differs')
    require(manifest['geometry_config']==selection['geometry_config'] and manifest['world_config']==selection['world_config'] and
            manifest['budget']==route['budget'] and manifest['catalog_sha256']==selection['catalog_sha256']==catalog['catalog_sha256'],
            'manifest summarized configuration differs from its actual inputs')
    require(manifest['main_world_count']==4 and manifest['trajectories_per_world']==1 and manifest['worlds_generated']==0 and
            manifest['observations_generated']==0 and manifest['policy_id']==POLICY_ID and manifest['reference_controller']==REFERENCE_LABEL,
            'registered four-case functional purpose differs')
    require(registration['trajectories_per_new_world']==1 and len(registration['worlds'])==4 and
            {w['world_index'] for w in registration['worlds']}=={0,1,2,3} and len({w['seed'] for w in registration['worlds']})==4,
            'world registration omitted or reused an independent seed')
    require(all(type(w['seed']) is int and type(w['episode_id']) is str and w['episode_id'] and
                Path(w['episode_id']).name==w['episode_id'] and w['episode_id'] not in ('.','..') for w in registration['worlds']),
            'registered seeds or neutral case path identities are invalid')
    require(len({w['episode_id'] for w in registration['worlds']})==4,'registered case directory identities are duplicated')
    main=[dict(episode_id=w['episode_id'],world_index=w['world_index'],global_seed=w['seed'],role=MAIN_ROLE,
        policy_id=POLICY_ID,reference_controller=REFERENCE_LABEL,budget=manifest['budget'])
        for w in sorted(registration['worlds'],key=lambda x:x['world_index'])]
    smoke=[dict(episode_id='seen_development_smoke',global_seed=2026110450,role=SMOKE_ROLE,
        policy_id=POLICY_ID,reference_controller=REFERENCE_LABEL,budget=manifest['budget'])]
    require(manifest['main_specs']==main and manifest['smoke_specs']==smoke,'manifest cases differ from pre-registered identities')
    for name in PROTECTIONS:require(file_hash(HERE/name)==manifest['old_protection_sha256'][name],'old protection manifest changed')
    g=InventoryGeometryV2(InventoryGeometryV2Config(**manifest['geometry_config']))
    require(g.public_catalog()==catalog,'reconstructed public geometry differs from preparation')
    return manifest,g


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--mode',choices=('main','smoke'));args=parser.parse_args();started=time.process_time()
    require(not args.output.exists(),'review output must be new')
    protections=check_old_protections();manifest,g=validate_manifest(args.manifest,args.prepared)
    input_dir=args.input.resolve();require(input_dir.is_relative_to(HERE),'input outside package')
    if (input_dir/'result.json').is_file():paths=[input_dir/'result.json'];completion_path=input_dir.parent/'completion.json'
    else:paths=sorted(input_dir.glob('*/result.json'));completion_path=input_dir/'completion.json'
    require(paths,'no completed episode index found');require(not list(input_dir.rglob('failure.json')),'input retains a failure')
    indexes=[read(p) for p in paths];roles={r['spec']['role'] for r in indexes}
    mode='main' if roles=={MAIN_ROLE} else 'smoke' if roles=={SMOKE_ROLE} else None
    require(mode is not None and (args.mode is None or args.mode==mode),'registered main and smoke roles were mixed or changed')
    expected={r['episode_id']:r for r in manifest[mode+'_specs']}
    require(len(indexes)==len(expected) and {r['spec']['episode_id'] for r in indexes}==set(expected),'registered case set is incomplete or duplicated')
    if completion_path.exists():
        completion=read(completion_path)
        require(completion['status']=='PASS' and completion['mode']==mode and completion['expected_episodes']==completion['completed_episodes']==len(expected),
                'batch completion status/count differs')
        require(completion['source_manifest_sha256']==file_hash(args.manifest) and completion['source_hashes']==manifest['sources'] and
                completion['catalog_sha256']==manifest['catalog_sha256'],'batch input binding differs')
        require({r['spec']['episode_id']:r for r in completion['episodes']}=={r['spec']['episode_id']:r for r in indexes},
                'batch index differs from its actual case files')
    else:require(mode=='smoke','registered main requires a complete batch index')
    rows=[review_result(path,g,expected[path.parent.name],mode) for path in paths]
    if mode=='main':require(all(r['full_controller_trajectory_completed'] for r in rows),'main includes a truncated smoke trajectory')
    check_sources(manifest['sources']);check_old_protections();args.output.mkdir(parents=True)
    report=dict(status='PASS',mode=mode,episodes=rows,complete_registered_case_set=True,independent_new_world_count=4 if mode=='main' else 0,
        all_trajectories_complete=all(r['full_controller_trajectory_completed'] for r in rows),source_manifest_sha256=file_hash(args.manifest),
        preserved=protections,cpu_s=time.process_time()-started,new_worlds_generated=0,new_observations_generated=0,
        required_artifact_kinds=sorted(ARTIFACTS),formal_effectiveness_claim=False,engineering_completion_assessed=False)
    with (args.output/'review.json').open('x') as stream:json.dump(report,stream,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',mode=mode,episodes=len(rows),cpu_s=report['cpu_s'])),flush=True)


if __name__=='__main__':main()
