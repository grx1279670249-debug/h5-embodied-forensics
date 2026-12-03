"""Frozen two-policy/two-budget study contracts. No simulation is run here."""
from pathlib import Path
from collections import Counter
import copy, gzip, hashlib, importlib.util, json, math, sys

HERE=Path(__file__).resolve(); ROOT=HERE.parents[3]; PACKAGE=HERE.parents[1]
ARMS=('N-S','P-S','M-S')  # Archived location-map family; only N-S is consumed by A.
POLICIES=('A','B'); BUDGETS={6332:2263,12663:4524}
sys.path.insert(0,str(ROOT/'code'))

def need(ok,message):
    if not ok: raise ValueError(message)

def load(path):
    p=Path(path)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()

def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

PRIVATE_KEYS=frozenset(('seed','world_seed','global_world_seed','private_condition','world_condition',
    'generation_condition','distribution_condition','condition_id','truth_id','true_instance_count',
    'realized_truth','private_world','condition_label','worlds','private','truth','remaining_instances'))
def reject_private(value,seeds=(),path='$'):
    if isinstance(value,dict):
        need(not(set(value)&PRIVATE_KEYS),'private state field at '+path)
        for k,v in value.items():reject_private(v,seeds,path+'.'+k)
    elif isinstance(value,(list,tuple)):
        for i,v in enumerate(value):reject_private(v,seeds,path+f'[{i}]')
    elif isinstance(value,str):
        need(not any(str(s) in value for s in seeds),'private seed in public text')
        if path.endswith(('_id','.id','_root')):
            need(not(set(value.lower().replace(':','_').replace('-','_').split('_'))&{'aligned','uniform','reversed'}),'private condition in public identity')
    elif type(value) in (int,float):
        need(math.isfinite(value) and value not in seeds,'nonfinite/private public numeric value')

def normalized_task(task):
    t=copy.deepcopy(task)
    for k in ('time_budget_s','max_actions','task_sha256'): t.pop(k)
    return t

def verify_episode_contract(plan,task,private,proposal,*,role=None):
    role=plan['execution_role'] if role is None else role
    need(role in ('main','fixture','probe'),'unknown execution role')
    need(plan['study_policy'] in POLICIES,'unknown policy')
    need(plan['arm']==('N-S' if plan['study_policy']=='A' else 'R2'),'policy/arm mismatch')
    need(plan['scheduler_mode']==('rail_block4' if plan['study_policy']=='A' else 'public_C-pier_R2'),'scheduler mismatch')
    need(plan['world_config']==proposal['base_world_config'] and plan['geometry_config']==proposal['base_geometry_config'],'scientific configuration changed')
    need(plan['proposal_sha256']==file_sha(PACKAGE/'proposal.json'),'proposal changed')
    if role=='main':
        expected=dict(private_condition=plan['private_condition'],seed=plan['seed'],policy=plan['study_policy'],
                      budget_s=plan['config']['time_budget_s'],max_requests=plan['config']['max_actions'])
        need(expected in proposal['runs'],'unregistered main cell')
        need(BUDGETS[expected['budget_s']]==expected['max_requests'],'budget/request cap changed')
    else: need(plan['seed'] not in {r['seed'] for r in proposal['runs']},'main seed used for preparation')
    registry=task['registry']
    need(Counter(t['task_kind'] for t in registry.values())==dict(severe=6,inventory=8,bearing=20),'34-task scope changed')
    need(all(t['required_properties']==['offset_m','gap_m'] for t in registry.values() if t['task_kind']=='bearing'),'bearing properties changed')
    need(task['observation_contract']==proposal['base_world_config'],'observer changed')
    need(task['time_budget_s']==plan['config']['time_budget_s'] and task['max_actions']==plan['config']['max_actions'],'task budget differs')
    need(private['global_world_seed']==plan['seed'],'world identity differs')
    need(task['task_sha256']==digest({k:v for k,v in task.items() if k!='task_sha256'}),'public task hash mismatch')
    reject_private(task,(plan['seed'],))
    return dict(status='PASS',execution_role=role,study_policy=plan['study_policy'],arm=plan['arm'],
        seed=plan['seed'],private_condition=plan['private_condition'],budget_s=task['time_budget_s'],
        scheduler_mode=plan['scheduler_mode'],public_task_sha256=task['task_sha256'],
        normalized_public_task_sha256=digest(normalized_task(task)),main_scope_34_tasks=True,
        bearing_yz_obligations=40,public_condition_seed_isolation=True)

def verify_pairing(receipts,expected_worlds,require_count=None):
    groups={};seen=set()
    for r in receipts:
        need(r['status']=='PASS','failed audit in pairing')
        c=r['contract'];key=(c['seed'],c['study_policy'],c['budget_s'])
        need(key not in seen,'duplicate run cell');seen.add(key)
        groups.setdefault(c['seed'],[]).append(r)
    need(len(groups)==expected_worlds,'world count differs')
    if require_count is not None:need(len(receipts)==require_count,'receipt count differs')
    for seed,rows in groups.items():
        need({(r['contract']['study_policy'],r['contract']['budget_s']) for r in rows}=={(p,b) for p in POLICIES for b in BUDGETS},'four cells missing')
        need(len({r['truth']['static_private_object_sha256'] for r in rows})==1,'complete static world/fixed biases differ')
        need(len({r['contract']['normalized_public_task_sha256'] for r in rows})==1,'cross-budget task changed outside three-field whitelist')
        for budget in BUDGETS:
            need(len({r['contract']['public_task_sha256'] for r in rows if r['contract']['budget_s']==budget})==1,'same-budget task differs across policies')
    return dict(status='PASS',worlds=len(groups),episodes=len(receipts),complete_static_private_equal=True,
                same_budget_full_task_equal=True,cross_budget_whitelist=['time_budget_s','max_actions','task_sha256'])

def protection_count(receipt):
    need(receipt.get('status')=='PASS','source protection failed')
    counts=[receipt[k] for k in ('checked_files','count') if k in receipt]
    need(bool(counts) and all(type(x) is int and x>=0 for x in counts),'missing protection count')
    need(len(set(counts))==1,'contradictory protection counts')
    if 'protected_files' in receipt: need(len(receipt['protected_files'])==counts[0],'protection mapping/count differs')
    need(not receipt.get('changed') and not receipt.get('missing'),'changed/missing protected files')
    return counts[0]
