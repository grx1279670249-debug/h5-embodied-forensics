"""Bounded, source-frozen functional runs; private data never enters selectors."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import argparse,gc,gzip,hashlib,json,math,os,resource,shutil,time,traceback
from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_mixed_env import MixedEnv,MixedConfig
from forensics.policies.h5_mixed_policy import choose_mixed_action
from forensics.evaluation.h5_mixed_evaluation import score_episode

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
LIMIT=5*1024**3

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(value):return hashlib.sha256(canonical(value)).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def assert_hashes(mapping):
    for relative,expected in mapping.items():
        path=ROOT/relative
        if not path.resolve().is_relative_to(ROOT) or not path.is_file() or file_hash(path)!=expected:
            raise RuntimeError('frozen source/input differs: '+relative)
def sources():
    paths=[p for p in (ROOT/'code/forensics').rglob('*.py') if not any(x in p.parts for x in ('.venv','__pycache__','.pytest_cache'))]
    paths.extend(p for p in (ROOT/'code/forensics/fixtures').rglob('*') if p.is_file())
    paths.extend(HERE.glob('*.py'))
    paths.extend([HERE/'experiment_plan.json',HERE/'旧冻结源码输入保护.json'])
    paths.extend((HERE/'public_prepared_v1').glob('*.json'))
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(paths)}
def guard(extra=0):
    size=sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file())
    if size+extra>LIMIT or shutil.disk_usage(HERE).free-extra<10*1024**3:
        raise RuntimeError('package cumulative output/free-space protection')
def save(path,value,compressed=False):
    path=Path(path).resolve()
    if not path.is_relative_to(HERE):raise ValueError('artifact outside package')
    raw=canonical(value);data=gzip.compress(raw,compresslevel=6,mtime=0) if compressed else raw+b'\n'
    guard(len(data));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(data)
    return dict(path=str(path.relative_to(HERE)),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                uncompressed_sha256=hashlib.sha256(raw).hexdigest())
def quote_all(g,node):
    if node is None:return dict.fromkeys(sorted(g.actions))
    cache={};result={}
    for aid,a in sorted(g.actions.items()):
        key=(a['node_id'],tuple(sorted(a['phase_costs'].items())))
        if key not in cache:
            quote=g.nominal_action_costs(aid,node);cache[key]=None if quote is None else quote['total']
        result[aid]=cache[key]
    return result
def nearest(g,tid,node):
    ids=[a for a in g.tasks[tid]['action_ids'] if g.actions[a]['qualified_patch_ids'] and
         (g.tasks[tid]['task_kind']!='bearing' or g.actions[a]['reference_visibility']['measurement_qualified'])]
    return min(ids,key=lambda a:(g.nominal_action_costs(a,node)['total'],a))

def journal(path,value):
    data=gzip.compress(canonical(value)+b'\n',compresslevel=6,mtime=0);guard(len(data))
    with path.open('ab') as f:f.write(data);f.flush();os.fsync(f.fileno())

def run_episode(g,spec,output,**kwargs):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);recovery={}
    try:return _run_episode(g,spec,output,_recovery=recovery,**kwargs)
    except Exception:
        error=traceback.format_exc();artifacts={};capture_errors={};env=recovery.get('env')
        getters={'public_partial':lambda:dict(run_status='FAIL',episode_id=spec['episode_id'],
            start=recovery.get('start'),actions=recovery.get('steps',[]),decisions=recovery.get('decisions',[]),
            external_events=[] if env is None else env.external_events()),
            'private_partial':lambda:env.private_snapshot(),'facts_partial':lambda:env.ledger.audit(),
            'numerical_partial':lambda:env.numerical_audit(),'typed_partial':lambda:env.typed_state.audit()}
        for name,getter in getters.items():
            try:artifacts[name]=save(output/(name+'.json.gz'),getter(),compressed=True)
            except Exception as exc:capture_errors[name]=type(exc).__name__+': '+str(exc)
        save(output/'failure.json',dict(status='FAIL',spec=spec,traceback=error,partial_artifacts=artifacts,
            artifact_capture_errors=capture_errors,journal_is_partial_not_completed_episode=True))
        raise
    finally:recovery.clear();g.clear_route_cache();gc.collect()

def _run_episode(g,spec,output,*,_recovery,mode='policy',fixtures=None,action_sequence=None,event_hook=None):
    started=time.process_time();env=MixedEnv(config=MixedConfig(**spec['budget']),geometry=g)
    _recovery['env']=env
    start=env.reset(spec['global_seed'],episode_id=spec['episode_id'],**(fixtures or {}))
    task=start['task'];snapshot=start['snapshot'];steps=[];decisions=[];termination=None
    _recovery.update(start=start,steps=steps,decisions=decisions)
    save(output/'initial_private.json.gz',env.private_snapshot(),compressed=True)
    journal(output/'execution_journal.jsonl.gz',dict(kind='start',start=start))
    while True:
        if mode=='policy':
            quotes=quote_all(g,snapshot['agent']['node_id'])
            decision=choose_mixed_action(task,snapshot,quotes);decisions.append(decision)
            if decision['status']=='blocked':raise RuntimeError('unexpected blocked execution: '+decision['reason'])
            if decision['status']!='chosen':termination=decision;break
            aid=decision['action_id']
        else:
            if len(steps)>=len(action_sequence):break
            item=action_sequence[len(steps)]
            aid=nearest(g,item,snapshot['agent']['node_id']) if item in g.tasks else item
        journal(output/'execution_journal.jsonl.gz',dict(kind='request',step_index=len(steps)+1,
            action_id=aid,decision=decisions[-1] if mode=='policy' else None))
        step=env.step({'action_id':aid});steps.append(step);snapshot=step['snapshot']
        journal(output/'execution_journal.jsonl.gz',dict(kind='completed_execution',step=step))
        if step['end_reason']=='analysis_blocked':
            raise RuntimeError('analysis blocked: '+repr(step['execution']))
        if event_hook is not None:
            event_hook(env,step,len(steps));snapshot=env.snapshot()
            journal(output/'execution_journal.jsonl.gz',dict(kind='external_event_prefix',events=env.external_events()))
        if step['ended']:break
    end=env.finish();public=dict(schema_version='h5.mixed_public_episode.v1',run_status='PASS',
        episode_id=spec['episode_id'],start=start,actions=steps,end=end,external_events=env.external_events(),
        decisions=decisions,controller_termination=termination)
    private=env.private_snapshot();scores=score_episode(public,private)
    artifacts={}
    for name,value in [('public',public),('private',private),('scores',scores),('facts',env.ledger.audit()),
                       ('typed_audit',env.typed_state.audit()),('numerical',env.numerical_audit())]:
        artifacts[name]=save(output/(name+'.json.gz'),value,compressed=True)
    journal(output/'execution_journal.jsonl.gz',dict(kind='end',end=end,controller_termination=termination))
    row=dict(status='PASS',spec=spec,mode=mode,actions=len(steps),total_cost_s=scores['total_cost_s'],
        end_reason=end['end_reason'],task_action_counts=scores['task_action_counts'],terminal=scores['terminal'],
        cpu_s=time.process_time()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        artifacts=artifacts,engineering_completion_assessed=False)
    save(output/'result.json',row);g.clear_route_cache();del env,steps,public,private,scores;gc.collect()
    return row

def mechanisms(g,output):
    """Fixed cases are diagnostics, not sampled performance episodes."""
    output.mkdir(parents=True,exist_ok=False);rows=[]
    controls={i:{'acquisition':.999} for i in range(1,17)}
    default=dict(execution_uniform_overrides=controls)
    order=['severe:P2_C1','inventory:P2_C1','bearing:P2_B_G1','bearing:P2_B_G2',
           'severe:P2_C2','inventory:P2_C2','bearing:P2_B_G3','bearing:P2_B_G4']
    def run(name,seq,fixtures=None,budget=500.,hook=None):
        spec=dict(episode_id=name,global_seed=2026110450,role='fixed_mechanism_not_natural',
                  budget=dict(time_budget_s=budget,max_actions=16))
        row=run_episode(g,spec,output/name,mode='fixed',fixtures=dict(default,**(fixtures or {})),
                        action_sequence=seq,event_hook=hook);rows.append(row);return row
    run('all_eight_tasks',order)
    aid=nearest(g,'bearing:P2_B_G1',g.start);quote=g.nominal_action_costs(aid,g.start)
    run('capture_failure',[aid],dict(execution_uniform_overrides={1:{'acquisition':0.}}))
    run('pending_processing',[aid],budget=quote['total']-.4)
    run('partial_movement',[aid],budget=.5+quote['movement']/2)
    ref=g.tasks['bearing:P2_B_G1']['property_contracts']['offset_m']['nominal_reference_position_m']
    run('missing_reference',[aid],dict(visibility_occluders=[dict(lower_m=[v-.003 for v in ref],upper_m=[v+.003 for v in ref])]))
    run('actual_zero_and_repeat',[aid,aid],dict(bearing_overrides={'P2_B_G1':dict(offset_m=0.,gap_m=0.)},
        fixed_bias_overrides={'bearing':dict(offset_m=0.,gap_m=0.)},
        observation_overrides={i:{'normal':{'bearing':dict(offset_m=0.,gap_m=0.)}} for i in (1,2)}))
    inv=nearest(g,'inventory:P2_C1',g.start);pid=g.actions[inv]['qualified_patch_ids'][0]
    instance=dict(truth_id='fixed_private_instance',category='crack',uv_m=g.patches[pid]['uv_m'],attributes=dict(length_m=.2,width_m=.001))
    fixtures=dict(inventory_overrides={'P2_C1':[instance],'P2_C2':[]},
        fixed_bias_overrides=dict(inventory_position=[0.,0.],inventory_attributes=dict(length_m=0.,width_m=0.,area_m2=0.)),
        observation_overrides={1:dict(uniform=dict(detection={'fixed_private_instance':0.},classification={'fixed_private_instance':0.},false_positive=.999),
                                     normal=dict(position={'fixed_private_instance':[0.,0.]},attributes={'fixed_private_instance':dict(length_m=0.,width_m=0.)}))})
    def conflict(env,step,index):
        if index!=1:return
        obs=step['observations'][0];env.receive_observation(obs,'fixed_duplicate')
        changed=deepcopy(obs);changed['detections'][0]['attributes']['length_m']['value']+=.1
        env.receive_observation(changed,'fixed_conflict')
    run('inventory_source_conflict_then_other_task',[inv,'bearing:P2_B_G1'],fixtures,hook=conflict)
    unsupported=next(a for a,r in sorted(g.actions.items()) if r['task_kind']=='inventory' and not r['qualified_patch_ids'])
    run('inventory_no_information',[unsupported])
    save(output/'summary.json',dict(status='PASS',cases=rows,natural_comparison=False))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','mechanisms','smoke','main'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path)
    args=p.parse_args();assert_hashes(read(HERE/'旧冻结源码输入保护.json'))
    if args.mode=='freeze':
        args.output.mkdir(parents=True,exist_ok=False)
        save(args.output/'manifest.json',dict(schema_version='h5.mixed_manifest.v1',sources=sources(),
            plan_sha256=file_hash(HERE/'experiment_plan.json'),worlds_generated=0))
        return
    if not args.manifest:raise ValueError('frozen manifest required')
    manifest=read(args.manifest);assert_hashes(manifest['sources']);before=sources()
    if before!=manifest['sources']:raise RuntimeError('current source set differs from frozen manifest')
    g=MixedGeometry()
    if g.public_catalog()!=read(HERE/'public_prepared_v1/catalog.json'):raise RuntimeError('public geometry changed after budget construction')
    try:
        if args.mode=='mechanisms':mechanisms(g,args.output)
        else:
            plan=read(HERE/'experiment_plan.json');args.output.mkdir(parents=True,exist_ok=False)
            if args.mode=='smoke':
                specs=[dict(episode_id='full_budget_smoke',global_seed=2026110450,role='seen_development_resource_preflight',
                    budget=plan['budget_contract']['review_room'])]
            else:
                specs=[]
                for row in plan['episodes']:
                    world=next(w for w in plan['worlds'] if w['world_index']==row['world_index'])
                    specs.append(dict(row,global_seed=world['global_seed'],scene_id=world['scene_id'],
                                      budget=plan['budget_contract'][row['budget_id']]))
            rows=[]
            for spec in specs:
                row=run_episode(g,spec,args.output/spec['episode_id']);rows.append(row)
                print(json.dumps(dict(episode_id=spec['episode_id'],status='PASS',cpu_s=row['cpu_s'],actions=row['actions'])),flush=True)
            assert_hashes(before)
            save(args.output/'completion.json',dict(status='PASS',episodes=rows,source_manifest_sha256=file_hash(args.manifest),
                source_hashes=before,expected_episodes=len(specs),completed_episodes=len(rows),purpose=plan['purpose']))
    except Exception:
        if args.output.exists():save(args.output/'failure.json',dict(status='FAIL',traceback=traceback.format_exc()))
        raise
    assert_hashes(before)

if __name__=='__main__':main()
