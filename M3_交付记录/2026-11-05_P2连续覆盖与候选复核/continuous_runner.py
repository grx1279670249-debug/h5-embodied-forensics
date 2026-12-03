"""Frozen public-contract runner for four registered functional trajectories.

No model comparison, tuning, world selection or private target enters policy
inputs. Resource enforcement belongs to the package's bounded outer worker;
this driver additionally guards cumulative artifacts and available disk space.
"""
from __future__ import annotations

from dataclasses import asdict,fields
from pathlib import Path
import argparse,gc,gzip,hashlib,json,os,resource,shutil,time,traceback

from forensics.sim.h5_inventory_geometry_v2 import InventoryGeometryV2,InventoryGeometryV2Config
from forensics.sim.h5_inventory_env_v2 import MixedEnv,MixedConfig
from forensics.sim.h5_inventory_world_v2 import MixedWorldConfig
from forensics.policies.h5_inventory_review_policy import choose_with_inventory_review,POLICY_ID
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy
from forensics.evaluation.h5_inventory_evaluation_v2 import score_episode
from streaming_json import save_gzip

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
LIMIT=5*1024**3
FREE_MINIMUM=10*1024**3
MANIFEST_VERSION='h5.continuous_inventory_runner_manifest.v1'
OLD_PROTECTIONS=('上一包源码输入保护.json','上一包主批工件保护.json')
REGISTRATION=HERE/'开发世界预登记.json'
REFERENCE_LABEL='mixed_search_review_reference'


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(value):return hashlib.sha256(canonical(value)).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def project_path(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT):raise ValueError('input outside project: '+str(path))
    return str(path.relative_to(ROOT))


def package_path(path):
    path=Path(path).resolve()
    if not path.is_relative_to(HERE):raise ValueError('artifact outside current package: '+str(path))
    return path


def assert_hashes(mapping):
    if not isinstance(mapping,dict):raise ValueError('frozen hash mapping required')
    for relative,expected in mapping.items():
        path=ROOT/relative
        if not path.resolve().is_relative_to(ROOT) or not path.is_file() or file_hash(path)!=expected:
            raise RuntimeError('frozen source/input differs: '+relative)


def check_old_protections():
    assert_hashes(read(HERE/'上一包源码输入保护.json'))
    inventory=read(HERE/'上一包主批工件保护.json')
    previous=ROOT/'M3_交付记录/2026-11-04_P2三轨混合任务/main_v1'
    if not isinstance(inventory.get('files'),dict):raise ValueError('prior artifact inventory missing')
    for relative,record in inventory['files'].items():
        path=previous/relative
        if not path.resolve().is_relative_to(previous) or not path.is_file() or path.stat().st_size!=record['bytes'] or file_hash(path)!=record['sha256']:
            raise RuntimeError('protected prior main artifact differs: '+relative)


def sources(prepared,contract_path,route_path):
    paths=set((ROOT/'code/forensics').rglob('*.py'))
    paths.update(p for p in (ROOT/'code/forensics/fixtures').rglob('*') if p.is_file())
    paths.update(HERE.glob('*.py'))
    paths.update((HERE/'independent_review').rglob('*.py'))
    paths.update(Path(prepared).rglob('*.json'))
    paths.update((Path(contract_path),Path(route_path),REGISTRATION))
    paths.update(HERE/name for name in OLD_PROTECTIONS)
    paths.add(ROOT/'任务协议/P2连续覆盖与候选复核_待审批实施包_v0.1.md')
    paths={p for p in paths if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache'))}
    return {project_path(p):file_hash(p) for p in sorted(paths)}


def guard(extra=0):
    size=sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file())
    if size+extra>LIMIT or shutil.disk_usage(HERE).free-extra<FREE_MINIMUM:
        raise RuntimeError('package cumulative 5 GiB/free 10 GiB output protection')


def save(path,value,compressed=False):
    path=package_path(path)
    if compressed:
        record=save_gzip(path,value,guard=guard)
        return dict(path=str(path.relative_to(HERE)),**record)
    raw=canonical(value);data=raw+b'\n'
    guard(len(data));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(data)
    return dict(path=str(path.relative_to(HERE)),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
        uncompressed_sha256=hashlib.sha256(raw).hexdigest())


def journal(path,value):
    path=package_path(path);data=gzip.compress(canonical(value)+b'\n',compresslevel=6,mtime=0)
    guard(len(data))
    with path.open('ab') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())


def quote_all(g,node):
    if node is None:return dict.fromkeys(sorted(g.actions))
    cache={};result={}
    for aid,action in sorted(g.actions.items()):
        key=(action['node_id'],tuple(sorted(action['phase_costs'].items())))
        if key not in cache:
            quote=g.nominal_action_costs(aid,node);cache[key]=None if quote is None else quote['total']
        result[aid]=cache[key]
    return result


def load_inputs(prepared,contract_path,route_path):
    """All scientific settings are explicit; dataclass defaults are not selection."""
    prepared=Path(prepared).resolve();contract_path=Path(contract_path).resolve();route_path=Path(route_path).resolve()
    for path in (prepared,contract_path,route_path):project_path(path)
    selection=read(contract_path);route=read(route_path);catalog=read(prepared/'catalog.json');registration=read(REGISTRATION)
    for label,cls in (('geometry_config',InventoryGeometryV2Config),('world_config',MixedWorldConfig)):
        if not isinstance(selection.get(label),dict) or set(selection[label])!={f.name for f in fields(cls)}:
            raise ValueError(label+' must explicitly freeze every constructor field')
    geometry_config=InventoryGeometryV2Config(**selection['geometry_config'])
    world_config=MixedWorldConfig(**selection['world_config'])
    if geometry_config.quality_min!=world_config.inventory_quality_min:
        raise ValueError('selected public geometry/observation quality differs')
    if geometry_config.registered_support_required:
        raise ValueError('new continuous-instance package requires its explicit uncoupled contract')
    if not isinstance(route.get('budget'),dict) or set(route['budget'])!={'time_budget_s','max_actions'}:
        raise ValueError('public route_budget.json must contain the exact explicit budget mapping')
    budget=asdict(MixedConfig(**route['budget']))
    if selection.get('catalog_sha256')!=catalog.get('catalog_sha256'):
        raise ValueError('selection/catalog identity differs')
    worlds=registration.get('worlds')
    if not isinstance(worlds,list) or len(worlds)!=4 or registration.get('trajectories_per_new_world')!=1:
        raise ValueError('exactly four pre-registered worlds and one trajectory each required')
    if {w.get('world_index') for w in worlds}!={0,1,2,3} or len({w.get('seed') for w in worlds})!=4:
        raise ValueError('registered four-world identities are not unique')
    ids=[w.get('episode_id') for w in worlds]
    if any(type(w.get('seed')) is not int for w in worlds) or len(set(ids))!=4 or any(
            type(eid) is not str or not eid or Path(eid).name!=eid or eid in ('.','..') for eid in ids):
        raise ValueError('registered neutral episode paths or private seeds are invalid')
    return dict(selection=selection,route=route,registration=registration,catalog=catalog,
        geometry_config=geometry_config,world_config=world_config,budget=budget,
        prepared=prepared,contract_path=contract_path,route_path=route_path)


def make_geometry(inputs):
    g=InventoryGeometryV2(inputs['geometry_config']);actual=g.public_catalog()
    if actual!=inputs['catalog'] or actual['catalog_sha256']!=inputs['selection']['catalog_sha256']:
        raise RuntimeError('runtime public geometry differs from frozen preparation')
    return g


def episode_specs(inputs,mode):
    if mode=='smoke':
        return [dict(episode_id='seen_development_smoke',global_seed=2026110450,
            role='seen_development_resource_preflight_not_new_world',policy_id=POLICY_ID,
            reference_controller=REFERENCE_LABEL,budget=inputs['budget'])]
    if mode!='main':raise ValueError('episode generation only for smoke/main')
    return [dict(episode_id=w['episode_id'],world_index=w['world_index'],global_seed=w['seed'],
        role='registered_new_development_functional_world',policy_id=POLICY_ID,reference_controller=REFERENCE_LABEL,
        budget=inputs['budget']) for w in sorted(inputs['registration']['worlds'],key=lambda r:r['world_index'])]


def run_episode(g,spec,output,*,world_config,max_steps=None):
    """One fresh complete trajectory; optional truncation is smoke-only."""
    if type(world_config) is not MixedWorldConfig:raise ValueError('explicit frozen world configuration required')
    if max_steps is not None and (type(max_steps) is not int or max_steps<1 or
            spec.get('role')!='seen_development_resource_preflight_not_new_world'):
        raise ValueError('a positive external step limit is allowed only for the seen smoke episode')
    output=package_path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.process_time();wall=time.monotonic();recovery={};cleaned=False
    try:
        row=_run_episode(g,spec,output,world_config=world_config,max_steps=max_steps,recovery=recovery)
        recovery.clear();g.clear_route_cache();gc.collect();cleaned=True
        row.update(episode_cpu_including_archive_s=time.process_time()-started,
            episode_wall_including_archive_s=time.monotonic()-wall,
            timing_includes='all scientific gzip files, stable journal end and garbage collection; excludes tiny result index write')
        save(output/'result.json',row)
        return row
    except Exception:
        error=traceback.format_exc();artifacts={};capture_errors={};env=recovery.get('env')
        getters={
            'public_partial':lambda:dict(run_status='FAIL',episode_id=spec['episode_id'],
                start=recovery.get('start'),actions=recovery.get('steps',[]),decisions=recovery.get('decisions',[]),
                external_events=[] if env is None else env.external_events()),
            'private_partial':lambda:env.private_snapshot(),'facts_partial':lambda:env.ledger.audit(),
            'typed_partial':lambda:env.typed_state.audit(),'numerical_partial':lambda:env.numerical_audit(),
            'review_partial':lambda:env.candidate_review_audit(),
        }
        for name,getter in getters.items():
            try:artifacts[name]=save(output/(name+'.json.gz'),getter(),compressed=True)
            except Exception as exc:capture_errors[name]=type(exc).__name__+': '+str(exc)
        save(output/'failure.json',dict(status='FAIL',spec=spec,traceback=error,partial_artifacts=artifacts,
            artifact_capture_errors=capture_errors,journal_is_partial_not_completed_episode=True))
        raise
    finally:
        if not cleaned:recovery.clear();g.clear_route_cache();gc.collect()


def _run_episode(g,spec,output,*,world_config,max_steps,recovery):
    started=time.process_time();env=MixedEnv(config=MixedConfig(**spec['budget']),geometry=g,world_config=world_config)
    recovery['env']=env
    start=env.reset(spec['global_seed'],episode_id=spec['episode_id'])
    task=start['task'];snapshot=start['snapshot'];steps=[];decisions=[];termination=None
    selector=CompiledInventoryReviewPolicy(task)
    recovery.update(start=start,steps=steps,decisions=decisions)
    initial_private=save(output/'initial_private.json.gz',env.private_snapshot(),compressed=True)
    journal(output/'execution_journal.jsonl.gz',dict(kind='start',start=start))
    while True:
        if max_steps is not None and len(steps)>=max_steps:
            termination=dict(status='external_smoke_step_limit',reason='explicit seen-world resource smoke truncation',
                max_steps=max_steps,full_task_complete=False);break
        quotes=quote_all(g,snapshot['agent']['node_id'])
        opportunities=env.public_review_opportunities(snapshot)
        decision=selector.choose(snapshot,quotes,snapshot['review_state'],opportunities)
        # The selector returns only eight compact summaries. The potentially
        # large input opportunity map is reconstructed by a public provider in
        # independent replay; only its complete context hash is retained here.
        decisions.append(decision);del opportunities,quotes
        if decision['status']=='blocked':raise RuntimeError('unexpected blocked execution: '+decision['reason'])
        if decision['status']!='chosen':termination=decision;break
        request={'action_id':decision['action_id']}
        if decision['review_target_track_id'] is not None:request['review_target_track_id']=decision['review_target_track_id']
        journal(output/'execution_journal.jsonl.gz',dict(kind='request',step_index=len(steps)+1,request=request,decision=decision))
        step=env.step(request);steps.append(step);snapshot=step['snapshot']
        journal(output/'execution_journal.jsonl.gz',dict(kind='completed_execution',step=step))
        if step['end_reason']=='analysis_blocked':raise RuntimeError('analysis blocked: '+repr(step['execution']))
        if step['ended']:break
    end=env.finish()
    public=dict(schema_version='h5.continuous_inventory_public_episode.v2',run_status='PASS',episode_id=spec['episode_id'],
        start=start,actions=steps,end=end,external_events=env.external_events(),decisions=decisions,
        controller_termination=termination,nominal_review_opportunity_inputs_archived=False,
        nominal_review_opportunity_replay='pure public ReviewOpportunityProvider.query(snapshot)',
        full_task_complete=False,formal_effectiveness_claim=False)
    private=env.private_snapshot()
    if 'review_geometry_audits' not in private:raise RuntimeError('private actual review geometry provenance missing')
    scores=score_episode(public,private);review=env.candidate_review_audit();artifacts={}
    getters=[('public',lambda:public),('private',lambda:private),('scores',lambda:scores),
        ('facts',env.ledger.audit),('typed_audit',env.typed_state.audit),('numerical',env.numerical_audit),('review_audit',lambda:review)]
    for name,getter in getters:
        value=getter();artifacts[name]=save(output/(name+'.json.gz'),value,compressed=True);del value
    journal(output/'execution_journal.jsonl.gz',dict(kind='end',end=end,controller_termination=termination))
    journal_path=output/'execution_journal.jsonl.gz'
    journal_record=dict(path=str(journal_path.relative_to(HERE)),bytes=journal_path.stat().st_size,
        sha256=file_hash(journal_path),format='concatenated deterministic gzip members, one stable JSON event each',
        is_complete=True)
    return dict(status='PASS',spec=spec,mode='smoke' if max_steps is not None else 'policy',
        actions=len(steps),total_cost_s=scores['total_cost_s'],cost_by_stage_s=scores['cost_by_stage_s'],
        end_reason=end['end_reason'],task_action_counts=scores['task_action_counts'],terminal=scores['terminal'],
        actual_review_attempts=len(review['events']),review_outcomes={outcome:sum(e['outcome']==outcome for e in review['events'])
            for outcome in ('support','refutation','unknown')},
        cpu_s=time.process_time()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        artifacts=artifacts,initial_private_artifact=initial_private,execution_journal=journal_record,
        new_development_world=spec.get('role')=='registered_new_development_functional_world',
        external_smoke_step_limit=max_steps,source_replay_audit_completed=False,
        engineering_completion_assessed=False,formal_effectiveness_claim=False)


def freeze(inputs,output):
    output=package_path(output);output.mkdir(parents=True,exist_ok=False)
    before=sources(inputs['prepared'],inputs['contract_path'],inputs['route_path']);g=make_geometry(inputs)
    g.clear_route_cache();del g;gc.collect();assert_hashes(before)
    manifest=dict(schema_version=MANIFEST_VERSION,sources=before,
        input_paths=dict(prepared=project_path(inputs['prepared']),contract=project_path(inputs['contract_path']),
            route_budget=project_path(inputs['route_path']),registration=project_path(REGISTRATION)),
        selection=inputs['selection'],public_route_budget=inputs['route'],world_registration=inputs['registration'],
        geometry_config=asdict(inputs['geometry_config']),world_config=asdict(inputs['world_config']),budget=inputs['budget'],
        catalog_sha256=inputs['catalog']['catalog_sha256'],policy_id=POLICY_ID,reference_controller=REFERENCE_LABEL,
        main_specs=episode_specs(inputs,'main'),smoke_specs=episode_specs(inputs,'smoke'),
        main_world_count=4,trajectories_per_world=1,worlds_generated=0,observations_generated=0,
        old_protection_sha256={name:file_hash(HERE/name) for name in OLD_PROTECTIONS},
        cumulative_artifact_limit_bytes=LIMIT,minimum_free_bytes=FREE_MINIMUM,
        purpose='functional closed-loop development only; no comparative superiority or calibrated stopping claim')
    save(output/'manifest.json',manifest)
    save(output/'manifest_receipt.json',dict(sha256=file_hash(output/'manifest.json'),worlds_generated=0))
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','smoke','main'))
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--contract',type=Path);parser.add_argument('--route-budget',type=Path)
    parser.add_argument('--manifest',type=Path);parser.add_argument('--max-steps',type=int)
    args=parser.parse_args()
    if args.max_steps is not None and args.mode!='smoke':raise ValueError('--max-steps is only a smoke resource check')
    if args.mode!='freeze' and args.manifest is None:raise ValueError('frozen manifest required')
    if args.mode=='freeze' and args.manifest is not None:raise ValueError('freeze creates a new manifest')
    guard();check_old_protections()
    contract=args.contract or args.prepared/'selection.json';route=args.route_budget or args.prepared/'route_budget.json'
    inputs=load_inputs(args.prepared,contract,route)
    if args.mode=='freeze':freeze(inputs,args.output);check_old_protections();return
    manifest=read(args.manifest)
    if manifest.get('schema_version')!=MANIFEST_VERSION:raise ValueError('runner manifest version differs')
    before=sources(args.prepared,contract,route);assert_hashes(manifest['sources'])
    if before!=manifest['sources']:raise RuntimeError('current source/input set differs from frozen manifest')
    expected_paths=dict(prepared=project_path(args.prepared),contract=project_path(contract),route_budget=project_path(route),registration=project_path(REGISTRATION))
    if manifest['input_paths']!=expected_paths:raise RuntimeError('runtime input paths differ from manifest')
    specs=episode_specs(inputs,args.mode)
    if specs!=manifest[args.mode+'_specs']:raise RuntimeError('runtime episodes differ from frozen manifest')
    output=package_path(args.output);output.mkdir(parents=True,exist_ok=False);rows=[]
    try:
        g=make_geometry(inputs)
        for spec in specs:
            assert_hashes(before)
            row=run_episode(g,spec,output/spec['episode_id'],world_config=inputs['world_config'],max_steps=args.max_steps)
            rows.append(row)
            journal(output/'completed_rows.jsonl.gz',row)
            print(json.dumps(dict(episode_id=spec['episode_id'],status='PASS',actions=row['actions'],
                cpu_s=row['episode_cpu_including_archive_s'],wall_s=row['episode_wall_including_archive_s'])),flush=True)
        assert_hashes(before);check_old_protections()
        save(output/'completion.json',dict(status='PASS',mode=args.mode,episodes=rows,
            source_manifest_sha256=file_hash(args.manifest),source_hashes=before,
            expected_episodes=len(specs),completed_episodes=len(rows),catalog_sha256=manifest['catalog_sha256'],
            purpose=manifest['purpose'],source_replay_audit_completed=False,formal_effectiveness_claim=False))
    except Exception:
        save(output/'failure.json',dict(status='FAIL',mode=args.mode,completed_episodes=rows,
            traceback=traceback.format_exc(),source_manifest_sha256=file_hash(args.manifest)))
        raise


if __name__=='__main__':main()
