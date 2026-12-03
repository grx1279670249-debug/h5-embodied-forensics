"""Frozen three-selector feedback trial: prepare, world, and summarize.

Policy inputs remain public JSON. World labels and pairing seeds belong only to
the runner/evaluator. The first four worlds are rerun into a separate directory;
runtime fields are excluded from reproduction, simulated costs are never dropped.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback


VERSION="h5.feedback.trial.v1"
ROOT=Path(__file__).resolve().parents[3]
POLICIES=("fixed8","static_belief_greedy","feedback_belief_greedy")
LIGHTS=("1","0.20")
WORLDS=200
REPLICAS=4
SOURCE_SHA="4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297"


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def stored_path(path):
    path=Path(path)
    if path.is_file():return path
    compressed=path.with_name(path.name+'.gz')
    if compressed.is_file():return compressed
    raise FileNotFoundError(path)


def logical_bytes(path):
    actual=stored_path(path)
    data=actual.read_bytes()
    return gzip.decompress(data) if actual.suffix=='.gz' else data


def read(path):
    def bad(value):raise ValueError('nonfinite JSON: '+value)
    return json.loads(logical_bytes(path),parse_constant=bad)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(canonical(value))


def need(value,message):
    if not value:raise ValueError(message)


def current_sources():
    base=ROOT/'code/forensics';result={}
    for folder,dirs,files in os.walk(base):
        dirs[:]=sorted(d for d in dirs if d not in {'.venv','__pycache__','.pytest_cache','.git','node_modules'})
        for name in sorted(files):
            p=Path(folder)/name
            if p.suffix=='.py':result[str(p.relative_to(base))]=sha(p)
    result['fixtures/h5_offline_v1/public/case_0001.json']=sha(base/'fixtures/h5_offline_v1/public/case_0001.json')
    return result


def seeds(prefix,count):
    rows=[];i=0
    while len(rows)<count:
        name=prefix+f'{i:06d}';h=hashlib.sha256(name.encode()).hexdigest()
        if int(h[:8],16)%10<6:
            rows.append(dict(base_scene_id=name,seed=int(h[:16],16),split='train',name_sha256=h))
        i+=1
    return rows


def prepare(out,spec):
    need(not out.exists(),'prepare requires a new directory')
    from forensics.sim.h5_feedback_driver import build_public_catalog
    from forensics.sim.h5_model_a_geometry import get_geometry
    need(sha(ROOT/'code/forensics/fixtures/h5_offline_v1/public/case_0001.json')==SOURCE_SHA,'original prior input changed')
    geometry=get_geometry();catalog=build_public_catalog(geometry)
    need(len(catalog['patches'])==144 and len(catalog['actions'])==402,'full public catalog required')
    worlds=seeds('model_a_feedback_v1_',WORLDS)
    old={r['seed'] for r in seeds('model_a_dev_',8)+seeds('model_a_gain_',1000)}
    need(len({r['seed'] for r in worlds})==WORLDS and not old.intersection(r['seed'] for r in worlds),'world seed collision')
    for index,world in enumerate(worlds):
        world['world_index']=index
        world['episodes']=[dict(episode_id=f'feedback_episode_{index:04d}_{li}_{pi}',
            base_scene_id=world['base_scene_id'],seed=world['seed'],policy_id=policy,
            illumination=light,max_actions=8,time_budget_s=600.)
            for li,light in enumerate(LIGHTS) for pi,policy in enumerate(POLICIES)]
    out.mkdir(parents=True)
    write(out/'public/catalog.json',catalog)
    private=dict(worlds=worlds,replica_world_indices=list(range(REPLICAS)),
        pairing='same static world and existing request-slot/patch/stage streams; reports may differ across policies')
    write(out/'private/plan.json',private)
    public=dict(schema_version=VERSION,world_count=WORLDS,policies=list(POLICIES),
        illuminations=list(LIGHTS),noise='center',max_requests=8,time_budget_s=600.,
        same_pose_request_cap=3,judgment_model='unchanged Model A SH',
        initial_prior='unchanged centre S/F mixture',prior_mismatch_applied=False,
        episode_count=1200,max_main_requests=9600,reproduction_episodes=24,
        catalog_sha256=catalog['catalog_sha256'],engineering_completion_enabled=False,
        training=False,test_data_generated=False,statistical_unit='base world')
    write(out/'public/experiment.json',public)
    manifest=dict(schema_version=VERSION,status='PREPARED',specification_sha256=sha(spec),
        public_experiment_sha256=digest(public),catalog_file_sha256=sha(out/'public/catalog.json'),
        catalog_sha256=catalog['catalog_sha256'],private_plan_sha256=digest(private),
        source_hashes=current_sources(),worlds=WORLDS,episodes=1200,replica_worlds=REPLICAS,
        replica_episodes=24,bootstrap_replicates=2000,bootstrap_seed=20261029,
        episode_storage='deterministic_gzip_v1; original JSON content hashes retained',
        scope='development feedback trial; no calibrated stopping or formal M5 result')
    shutil.copyfile(spec,out/'specification.md')
    write(out/'manifest.json',manifest)
    write(out/'preparation.json',dict(status='PREPARED',manifest_sha256=digest(manifest),
        source_worlds_generated=False,policy_or_inference_run=False))
    print(json.dumps(dict(status='PREPARED',worlds=200,episodes=1200,replica_episodes=24)),flush=True)


def verified(out):
    m=read(out/'manifest.json');p=read(out/'preparation.json')
    need(p['status']=='PREPARED' and p['manifest_sha256']==digest(m),'manifest changed')
    need(current_sources()==m['source_hashes'],'source changed after freeze')
    need(sha(out/'specification.md')==m['specification_sha256'],'specification changed')
    need(digest(read(out/'public/experiment.json'))==m['public_experiment_sha256'],'experiment protocol changed')
    need(sha(out/'public/catalog.json')==m['catalog_file_sha256'],'catalog changed')
    need(digest(read(out/'private/plan.json'))==m['private_plan_sha256'],'private plan changed')
    return m


def static_truth(environment):
    world=environment['world']
    return {k:world[k] for k in ('branch','lambda','cells','source_degraded','world_draw_audit')}


def initial_action_signature(public):
    if not public['actions']:return None
    first=public['actions'][0]
    return dict(action_id=first['execution']['action_id'],capture_success=first['execution']['acquisition_success'],
        reports=sorted((r['patch_id'],r['quality'],r['qualification'],r['outcome']) for r in first['reports']))


def run_world(out,index,*,replica=False):
    m=verified(out)
    need(type(index) is int and 0<=index<WORLDS,'world index outside frozen design')
    need(not replica or index<REPLICAS,'only first four worlds may be replayed')
    plan=read(out/'private/plan.json')['worlds'][index]
    need(plan['world_index']==index and len(plan['episodes'])==6,'private plan indexing differs')
    folder=out/('replica' if replica else 'main')/f'world_{index:04d}'
    need(not folder.exists(),'world output exists; no automatic retry or overwrite')
    folder.mkdir(parents=True)
    try:
        from forensics.sim.h5_feedback_driver import run_episode,write_episode
        from forensics.sim.h5_model_a_geometry import get_geometry
        from forensics.policies.h5_feedback_policy import CompiledCatalog
        from forensics.evaluation.h5_feedback_evaluation import score_episode
        geometry=get_geometry();catalog=read(out/'public/catalog.json');selector=CompiledCatalog(catalog)
        truth_hash=None;first={};receipts=[]
        for spec in plan['episodes']:
            episode_dir=folder/spec['episode_id']
            artifacts=run_episode(spec,geometry=geometry,catalog=catalog)
            receipt=write_episode(episode_dir,artifacts)
            score=score_episode(artifacts['public'],artifacts['private'])
            write(episode_dir/'evaluation/score.json',score)
            need(artifacts['status']=='PASS' and artifacts['validation']['passed'],
                 'driver failed; retained '+spec['episode_id'])
            for row in artifacts['public']['decisions']:
                need(selector.choose(row['context_before'],spec['policy_id'])==row['decision'],
                     'saved decision cannot be recomputed from its public context')
            need(score['status']=='PASS','episode has no valid terminal evaluation')
            this_truth=digest(static_truth(artifacts['private']['environment']))
            truth_hash=this_truth if truth_hash is None else truth_hash
            need(this_truth==truth_hash,'policies/lights did not share the same complete static world')
            first[spec['illumination'],spec['policy_id']]=initial_action_signature(artifacts['public'])
            receipts.append(dict(episode_id=spec['episode_id'],policy_id=spec['policy_id'],illumination=spec['illumination'],
                receipt_sha256=sha(episode_dir/'receipt.json'),score_sha256=sha(episode_dir/'evaluation/score.json'),
                runtime=artifacts['runtime']['totals'],action_count=score['action_count'],cost_s=score['total_cost_s']))
        for light in LIGHTS:
            need(first[light,'static_belief_greedy']==first[light,'feedback_belief_greedy'],
                 'equal initial beliefs must produce the same first action and paired reports')
        need(current_sources()==m['source_hashes'],'source changed while executing world')
        files={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
        write(folder/'completion.json',dict(status='PASS',complete=True,world_index=index,
            manifest_sha256=digest(m),role='reproduction' if replica else 'main',episodes=receipts,
            static_world_sha256=truth_hash,first_action_static_feedback_equal=True,file_hashes=files))
        print(json.dumps(dict(status='PASS',world_index=index,replica=replica,episodes=6)),flush=True)
    except BaseException as exc:
        write(folder/'failure.json',dict(status='FAIL',world_index=index,replica=replica,
            error=repr(exc),traceback=traceback.format_exc(),partial_outputs_retained=True))
        raise


def _verify_world(folder,index,manifest,role):
    c=read(folder/'completion.json')
    need(c['status']=='PASS' and c['complete'] and c['world_index']==index and c['role']==role and
         c['manifest_sha256']==digest(manifest) and len(c['episodes'])==6,'world not complete')
    files={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}-{'completion.json'}
    need(files==set(c['file_hashes']),'world file inventory differs')
    for rel,h in c['file_hashes'].items():need(sha(folder/rel)==h,'world artifact changed: '+rel)
    return c


def summarize(out):
    m=verified(out);dest=out/'summary';need(not dest.exists(),'summary output already exists')
    dest.mkdir()
    try:
        plan=read(out/'private/plan.json');scores=[];runtimes=[];reproduction=[]
        for index,world in enumerate(plan['worlds']):
            folder=out/'main'/f'world_{index:04d}'
            c=_verify_world(folder,index,m,'main')
            for episode in c['episodes']:
                scores.append(read(folder/episode['episode_id']/'evaluation/score.json'))
                runtimes.append(dict(world_index=index,**episode))
            if index<REPLICAS:
                other=out/'replica'/f'world_{index:04d}'
                rc=_verify_world(other,index,m,'reproduction')
                need(c['static_world_sha256']==rc['static_world_sha256'],'rerun private static world differs')
                compared=[]
                for episode in world['episodes']:
                    eid=episode['episode_id']
                    for rel in ['public/episode.json','private/audit.json','raw_engine/episode.json',
                                'validation/numerics.json','evaluation/score.json']:
                        left,right=logical_bytes(folder/eid/rel),logical_bytes(other/eid/rel)
                        need(left==right,
                             'scientific rerun changed: '+eid+'/'+rel)
                        compared.append(dict(episode_id=eid,logical_path=rel,
                            logical_sha256=hashlib.sha256(left).hexdigest(),
                            physical_path=str(stored_path(folder/eid/rel).relative_to(folder)),
                            physical_sha256=sha(stored_path(folder/eid/rel))))
                reproduction.append(dict(world_index=index,status='PASS',scientific_files=compared,
                    excluded_files='runtime.json(.gz) and receipts containing runtime hashes only; all scientific JSON bytes and simulated costs retained'))
        need(len(scores)==1200 and len(reproduction)==4,'complete main/reproduction cohort required')
        from forensics.evaluation.h5_feedback_evaluation import summarize as evaluate
        results=evaluate(scores,bootstrap_replicates=2000,bootstrap_seed=20261029,
                         expected_worlds=200,expected_base_ids=[w['base_scene_id'] for w in plan['worlds']])
        need(results['summary']['status']=='PASS','all worlds/pairs/terminal scores must be complete')
        for key,value in results.items():write(dest/(key+'.json'),value)
        write(dest/'reproduction.json',dict(status='PASS',worlds=reproduction,episodes=24,main_world_count=200))
        write(dest/'runtime.json',dict(rows=runtimes,
            note='decision, public_context, engine_reset/step/finish and refined_check are separate CPU/wall measurements; simulated costs are different units'))
        fields=['episode_id','base_scene_id','illumination','policy_id','requests','simulated_cost_s',
                'full_scope.area_brier','global_event.brier','termination']
        with (dest/'terminal_metrics.csv').open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for score in scores:
                writer.writerow(dict(episode_id=score['episode_id'],base_scene_id=score['base_scene_id'],
                    illumination=score['illumination'],policy_id=score['policy_id'],requests=score['action_count'],
                    simulated_cost_s=score['total_cost_s'],termination=score['termination'],
                    **{k:score['terminal']['metrics'][k] for k in ['full_scope.area_brier','global_event.brier']}))
        need(current_sources()==m['source_hashes'],'source changed before summary completion')
        files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        write(dest/'completion.json',dict(status='PASS',complete=True,manifest_sha256=digest(m),
            worlds=200,episodes=1200,reproduction_episodes=24,policies=list(POLICIES),file_hashes=files,
            scope='development B-belief feedback comparison, not engineering completion or M3/M5 acceptance'))
        print(json.dumps(dict(status='PASS',worlds=200,episodes=1200,reproduction_episodes=24)),flush=True)
    except BaseException as exc:
        write(dest/'failure.json',dict(status='INCOMPLETE',error=repr(exc),traceback=traceback.format_exc(),
            no_complete_case_filtering=True,partial_outputs_retained=True))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='phase',required=True)
    a=sub.add_parser('prepare');a.add_argument('--output',type=Path,required=True)
    a.add_argument('--spec',type=Path,default=ROOT/'任务协议/P2_C1信念反馈补证_最小闭环开发试验_执行确认版_v0.1.md')
    a=sub.add_parser('world');a.add_argument('--output',type=Path,required=True);a.add_argument('--world-index',type=int,required=True);a.add_argument('--replica',action='store_true')
    a=sub.add_parser('summarize');a.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve()
    if args.phase=='prepare':prepare(out,args.spec)
    elif args.phase=='world':run_world(out,args.world_index,replica=args.replica)
    else:summarize(out)


if __name__=='__main__':main()
