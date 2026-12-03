"""Evaluation-only reader for immutable, signed previous scheduler evidence.

Contains private evaluation records. Never pass this bundle to a policy.
No environment, policy, detector or inference implementation is imported.
"""
from pathlib import Path
import gzip,hashlib,json

ARMS=('N-S','P-S','M-S')
WORLD_SEEDS={'aligned':tuple(range(2026111401,2026111405)),
             'uniform':tuple(range(2026111405,2026111409)),
             'reversed':tuple(range(2026111409,2026111413))}
OLD_ANALYSIS_SCHEMA='h5.column_location_attribution_episode_analysis.v1'
ROLES=('result','declared_plan','audit','analysis','source_binding','prior_freeze','world_generation_receipt','initial_private','start')


def need(ok,msg):
    if not ok:raise ValueError(msg)


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024**2),b''):h.update(part)
    return h.hexdigest()


def load(path):
    path=Path(path);opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as f:return json.load(f)


def digest(value):return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()


def static_private(value):
    if isinstance(value,dict):
        result={}
        for k,v in value.items():
            if k in ('observation_audits','execution_random_audits','review_geometry_audits'):
                need(isinstance(v,list) and not v,'baseline initial private has execution events')
            else:result[k]=static_private(v)
        return result
    if isinstance(value,list):return [static_private(v) for v in value]
    return value


def load_baseline_evidence(index_path,*,expected_index_sha256=None,project_root=None,selected_key=None):
    index_path=Path(index_path).resolve();package=index_path.parent.parent
    project=Path(project_root).resolve() if project_root is not None else package.parents[1]
    index_sha=file_sha(index_path)
    if expected_index_sha256 is not None:need(index_sha==expected_index_sha256,'baseline index SHA differs from proposal')
    index=load(index_path)
    need(index.get('schema')=='m3.scheduler_baseline_evidence.v1' and index.get('status')=='PASS','unrecognized/non-PASS baseline index')
    need(index.get('baseline_scheduler_mode')=='baseline' and index.get('old_results_are_reused_not_rerun') is True,'baseline reuse declaration differs')
    hashes={str(index_path):index_sha}
    def reference(ref):
        need(isinstance(ref,dict) and isinstance(ref.get('path'),str) and isinstance(ref.get('sha256'),str),'baseline reference needs path/SHA')
        rel=Path(ref['path']);need(not rel.is_absolute() and '..' not in rel.parts,'unsafe baseline reference')
        path=(package/rel).resolve();need(package in path.parents and path.is_file(),'baseline file missing/outside package')
        actual=file_sha(path);need(actual==ref['sha256'],'baseline file SHA changed: '+ref['path'])
        hashes[str(path)]=actual;return path
    refs={k:reference(v) for k,v in index['evidence_refs'].items()}
    need({'signoff','source_manifest','remote_manifest','proposal','registered_matrix'}<=set(refs),'baseline high-level evidence missing')
    evidence={k:load(p) for k,p in refs.items()};signoff=evidence['signoff'];manifest=evidence['source_manifest']
    need(signoff.get('technical_delivery_verdict')=='PASS' and signoff.get('remaining_mandatory_delivery_blockers')==[],
         'old package lacks completed independent technical sign-off')
    need(signoff.get('report_review_status')=='ASSISTANT_REVIEWED' and signoff.get('original_run_or_frozen_files_modified') is False
         and signoff.get('complete_original_runtime_recovered') is True,'old sign-off does not establish reviewed immutable complete evidence')
    need(any(Path(r.get('path','')).name=='remote_manifest.json' and r.get('sha256')==file_sha(refs['remote_manifest']) for r in signoff['evidence']),
         'old sign-off does not bind this original remote inventory')
    inventory=evidence['remote_manifest'];remote={r['path']:r for r in inventory['files']}
    need(len(remote)==len(inventory['files'])==inventory['count'],'ambiguous old remote inventory')
    old_proposal_sha=file_sha(refs['proposal'])
    need(manifest['proposal_sha256']==old_proposal_sha,'old source manifest refers to another proposal')
    registration=evidence['registered_matrix'];old_rows={r['episode_id']:r for r in registration['runs']}
    expected={(c,s,a) for c,seeds in WORLD_SEEDS.items() for s in seeds for a in ARMS}
    entries=index['entries'];keys=[(r['private_condition'],r['seed'],r['arm']) for r in entries]
    need(len(entries)==len(set(keys))==36 and set(keys)==expected,'baseline matrix must be exact 12 worlds times three priors')
    need(len(old_rows)==36 and registration['proposal_sha256']==old_proposal_sha,'old registered matrix is not bound to old proposal')
    need({(r['private_condition'],r['seed'],r['arm']) for r in old_rows.values()}==expected,'old registration tuple set differs')
    if selected_key is not None:need(selected_key in expected,'requested baseline tuple is not registered')
    result={};public_hashes=set();world_hashes={}
    for entry in entries:
        key=(entry['private_condition'],entry['seed'],entry['arm'])
        if selected_key is not None and key!=selected_key:continue
        need(set(ROLES)<=set(entry['files']),'baseline entry lacks raw start/private or signed outputs')
        paths={role:reference(entry['files'][role]) for role in ROLES}
        for role,path in paths.items():
            ref=entry['files'][role];original=ref['original_path']
            need(original in remote and remote[original]['sha256']==ref['sha256'] and remote[original]['size']==path.stat().st_size,
                 'baseline copy not bound to signed original inventory: '+role)
        data={role:load(path) for role,path in paths.items()};eid=entry['episode_id']
        need(eid in old_rows and all(old_rows[eid][k]==entry[k] for k in ('private_condition','seed','arm','index')),
             'baseline entry is not the old registered episode')
        for role in ('result','analysis','audit'):
            need(data[role]['status']=='PASS' and data[role]['episode_id']==eid,'baseline episode has failed/misattributed '+role)
        plan=data['declared_plan'];analysis=data['analysis'];audit=data['audit'];source=data['source_binding']
        need(tuple(plan[k] for k in ('private_condition','seed','arm'))==key and plan['execution_role']=='main'
             and plan['proposal_sha256']==old_proposal_sha,'baseline declaration differs from old registration')
        need(plan['config']==dict(time_budget_s=6332,max_actions=2263),'baseline execution budget changed')
        need(plan['source_binding_sha256']==file_sha(paths['source_binding']) and source['before_world_generation'] is True,
             'baseline original source binding absent')
        need(source['source_manifest_sha256']==file_sha(refs['source_manifest']) and source['environment']==entry['runtime_environment'],
             'baseline runtime/source manifest mismatch')
        need(analysis['schema_version']==OLD_ANALYSIS_SCHEMA and analysis['execution_role']=='main'
             and (analysis['private_condition'],analysis['world_seed'],analysis['arm'])==key
             and analysis['proposal_sha256']==old_proposal_sha,'baseline analysis schema/tuple/proposal differs')
        need([c['fraction'] for c in analysis['checkpoints']]==[.25,.5,.75,1.],'baseline checkpoints missing')
        for role,filename in [('declared_plan','declared_plan.json'),('start','start.json.gz'),('result','result.json'),
                              ('source_binding','source_binding.json'),('prior_freeze','prior_freeze.json'),('world_generation_receipt','world_generation_receipt.json')]:
            need(analysis['input_sha256'][filename]==file_sha(paths[role]),'old analysis input binding differs: '+role)
        need(data['world_generation_receipt']['initial_private_sha256']==file_sha(paths['initial_private']),
             'baseline initial private was not bound to original generation receipt')
        need(data['world_generation_receipt']['prior_freeze_sha256']==plan['prior_freeze_sha256']==file_sha(paths['prior_freeze']),
             'baseline public-prior freeze binding differs')
        private=data['initial_private'];static_sha=digest(static_private(private))
        need(private['global_world_seed']==entry['seed'],'baseline private seed differs')
        need(static_sha==entry['static_private_sha256']==audit['truth']['static_private_object_sha256'],
             'baseline static-world SHA cannot be reconstructed from its original initial private state')
        paired_sha=digest(dict(inventory=private['inventory'],bearings=private['bearings'],
            severe_cells={cid:w['cells'] for cid,w in private['worlds'].items()},fixed_bias=private['mixed_world']['fixed_bias']))
        need(paired_sha==analysis['paired_truth_sha256']==entry['analysis_paired_truth_sha256'],
             'baseline analysis paired truth SHA differs from raw initial state')
        task=data['start']['task'];task_sha=digest({k:v for k,v in task.items() if k!='task_sha256'})
        need(task_sha==task['task_sha256']==entry['public_task_sha256'],'baseline public task SHA differs from raw start')
        public_hashes.add(task_sha);world_hashes.setdefault(entry['seed'],set()).add(static_sha)
        result[key]=dict(entry=entry,analysis=analysis,audit=audit,result=data['result'],declared_plan=plan,
            static_private_sha256=static_sha,paired_truth_sha256=paired_sha,public_task_sha256=task_sha,
            runtime_environment=source['environment'],paths=paths)
    need(all(len(v)==1 for v in world_hashes.values()),'baseline priors do not share same world')
    checked_shared=0
    for rel,h in index['shared_production_sha256'].items():
        need(manifest['files'].get(rel)==h,'shared producer hash differs from old complete source manifest')
        path=(project/rel).resolve();need(project in path.parents and file_sha(path)==h,'shared production source changed: '+rel)
        checked_shared+=1
    receipt=dict(status='PASS',evaluation_only=True,scope='all 36 accepted baseline records' if selected_key is None else 'one accepted baseline record and complete registration/source anchors',
        index_path=str(index_path),index_sha256=index_sha,records_verified=len(result),source_files_verified=checked_shared,
        referenced_files_verified=len(hashes),reference_sha256=hashes,signoff_sha256=file_sha(refs['signoff']),
        old_proposal_sha256=old_proposal_sha,old_results_modified=False,baseline_rerun=False,
        raw_initial_private_hashes_reconstructed=True,raw_public_task_hashes_reconstructed=True,
        shared_worlds_in_verified_records=len(world_hashes),shared_public_tasks_in_verified_records=len(public_hashes))
    return dict(index=index,index_sha256=index_sha,entries=result,evidence=evidence,receipt=receipt)
