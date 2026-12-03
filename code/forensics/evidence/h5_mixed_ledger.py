"""One actual execution/capture/processing authority for typed P2 evidence.

The executor freezes the exact emitted observation. External deliveries may
retransmit it, but cannot create paid executions, processing or new evidence.
This is a JSON contract boundary, not a sandbox against arbitrary Python code.
"""
from __future__ import annotations
from collections import Counter
import copy,hashlib,json,math

VERSION='h5.mixed_factual_ledger.v1'
COST_KEYS=('request_checks','movement','preparation','acquisition','processing')
OBS_KEYS={'schema_version','id','task_id','task_kind','component_id','scope_ref','source_id',
          'execution_id','capture_root','processing_id','processing_profile','status',
          'coverage','detections','measurements','reports'}

def need(value,message):
    if not value:raise ValueError(message)

def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()

def sha(value):return hashlib.sha256(canonical(value)).hexdigest()

def clone(value):return json.loads(canonical(value))

def number(value,name,minimum=None):
    need(type(value) in (int,float) and math.isfinite(value),name+': finite number required')
    need(minimum is None or value>=minimum,name+': below allowed range')
    return float(value)

def validate_observation(obs,tasks):
    need(type(obs) is dict and set(obs)==OBS_KEYS,'typed observation envelope has missing/private/extra fields')
    canonical(obs)
    need(obs['schema_version']=='h5.mixed_observation.v1' and obs['status']=='completed','only completed processor output admitted')
    tid=obs['task_id'];need(tid in tasks,'unknown task');task=tasks[tid]
    need(obs['task_kind']==task['task_kind'] and obs['component_id']==task['component_id']
         and obs['scope_ref']==task['scope_ref'],'observation task scope differs')
    need(obs['source_id']=='visual_0','undeclared source')
    for k in ('id','execution_id','capture_root','processing_id','processing_profile'):
        need(type(obs[k]) is str and bool(obs[k]),'missing factual source '+k)
    need(obs['capture_root']==obs['execution_id']+':capture' and
         obs['processing_id']==obs['capture_root']+':processing' and
         obs['id']==obs['processing_id']+':observation','observation lineage identity differs')
    need(type(obs['coverage']) is list and type(obs['detections']) is list and
         type(obs['measurements']) is dict and type(obs['reports']) is list,'typed payload shape')
    allowed=set(task.get('patch_ids',task.get('full_scope_patch_ids',[])))
    if not allowed and isinstance(task.get('patches'),dict):allowed=set(task['patches'])
    seen=set()
    for row in obs['coverage']:
        need(type(row) is dict and set(row)=={'patch_id','status','quality'},'coverage row schema')
        pid=row['patch_id'];need(pid in allowed and pid not in seen,'coverage scope/duplicate');seen.add(pid)
        need(row['status'] in ('observed','no_information','not_observed'),'coverage state')
        if row['quality'] is not None:need(0<=number(row['quality'],'quality')<=1,'quality range')
        if row['status']=='observed':need(row['quality'] is not None,'observed support needs quality')
    kind=obs['task_kind']
    if kind=='severe':
        need(not obs['detections'] and not obs['measurements'],'severe output cannot create other task evidence')
        ids=set()
        for report in obs['reports']:
            need(report['id'] not in ids,'duplicate severe report');ids.add(report['id'])
            need(report['component_id']==obs['component_id'] and report['patch_id'] in allowed
                 and report['capture_root']==obs['capture_root'] and report['scope_ref']==obs['scope_ref'],
                 'severe report source or scope differs')
    elif kind=='inventory':need(not obs['measurements'] and not obs['reports'],'inventory output cannot create another property')
    elif kind=='bearing':need(not obs['detections'] and not obs['reports'],'bearing output cannot create another property')
    else:raise ValueError('unregistered task kind')


class MixedLedger:
    def __init__(self,tasks,actions,*,executor_token):
        self.tasks=clone(tasks);self.actions=clone(actions);self._token=executor_token
        self.executions=[];self.acquisitions=[];self._frozen={};self._accepted={}
        self._ids={};self._messages={};self._deliveries=[];self._rejected=[];self.issues=[];self.global_blocked=False
        self.cost_s=0.;self.task_blocked=set()

    def freeze_execution(self,execution,acquisition,observation,*,executor_token):
        need(executor_token is self._token,'only physical executor can create paid facts')
        ex=clone(execution);need(ex['id'] not in {r['id'] for r in self.executions},'duplicate execution identity')
        need(ex['step_index']==len(self.executions)+1,'global execution counter reset')
        aid=ex['action_id'];need(aid in self.actions,'unregistered executed action');action=self.actions[aid]
        need(ex['task_id']==action['task_id'] and ex['task_kind']==action['task_kind'] and
             ex['component_id']==action['component_id'],'execution target differs')
        need(set(ex['cost_s'])==set(COST_KEYS),'physical phase account incomplete')
        amount=math.fsum(number(v,'paid phase',0.) for v in ex['cost_s'].values())
        need(abs(amount-ex['elapsed_s'])<=1e-9 and abs(self.cost_s+amount-ex['cumulative_s'])<=1e-9,'cost reset or duplicate charge')
        phases=action['phase_costs']
        for key in phases:need(ex['cost_s'][key] in (0.,phases[key]),'partial/fictitious fixed phase charge')
        acq=None
        if acquisition is not None:
            acq=clone(acquisition)
            need(acq['id']==ex['id']+':capture' and acq['execution_ref']==ex['id'] and
                 acq['task_id']==ex['task_id'] and acq['status'] in ('captured','failed'),'capture binding differs')
            need(ex['cost_s']['acquisition']==phases['acquisition'],'capture not paid')
            need(acq['pose']['position']==action['camera_position_m'] and acq['pose']['forward']==action['forward'],'capture pose differs')
            need(ex['acquisition_success']==(acq['status']=='captured'),'capture success differs')
        else:need(not ex['acquisition_success'],'success without capture')
        if ex['processing_completed']:
            need(acquisition is not None and acquisition['status']=='captured' and
                 ex['cost_s']['processing']==phases['processing'],'completed processing lacks acquisition/payment')
        if observation is not None:
            validate_observation(observation,self.tasks)
            need(ex['processing_completed'] and observation['execution_id']==ex['id'] and
                 observation['task_id']==ex['task_id'],'unexecuted processor output')
            need(observation['processing_profile']==ex['processing_profile'],'processing profile changed')
            need(observation['coverage']==ex['frozen_coverage'],'observed scope changed after execution')
            capture=observation['capture_root'];need(capture not in self._frozen,'capture reused across tasks')
            self._frozen[capture]=dict(task_id=ex['task_id'],observation_id=observation['id'],sha256=sha(observation))
        else:need(not ex['processing_completed'],'completed processor missing its explicit empty/nonempty output')
        ex['frozen_observation_sha256']=None if observation is None else sha(observation)
        if acq is not None:self.acquisitions.append(acq)
        self.executions.append(ex);self.cost_s=ex['cumulative_s']
        return self.receive(ex['id']+':delivery',observation) if observation is not None else dict(status='no_observation')

    def receive(self,message_id,observation):
        validate_observation(observation,self.tasks);obs=clone(observation);identity=sha(obs)
        need(type(message_id) is str and message_id,'message ID required')
        old=self._messages.get(message_id)
        if old is not None and old!=identity:return self._conflict(obs,'message_identity_conflict')
        self._messages[message_id]=identity
        self._deliveries.append(dict(message_id=message_id,observation_id=obs['id'],sha256=identity,sequence=len(self._deliveries)+1))
        bound=self._frozen.get(obs['capture_root'])
        if bound is None:return self._conflict(obs,'no_executed_capture_processing_source')
        if bound['task_id']!=obs['task_id']:
            self.task_blocked.add(bound['task_id']);return self._conflict(obs,'capture_reassigned_to_another_task')
        if bound['sha256']!=identity or bound['observation_id']!=obs['id']:
            return self._conflict(obs,'actual_processor_output_conflict')
        if obs['id'] in self._ids:
            if self._ids[obs['id']]!=identity:return self._conflict(obs,'observation_identity_conflict')
            return dict(status='duplicate',new_evidence=False)
        self._ids[obs['id']]=identity;self._accepted[obs['id']]=obs
        return dict(status='accepted',new_evidence=True)

    def _conflict(self,obs,code):
        self.task_blocked.add(obs['task_id']);self.issues.append(dict(task_id=obs['task_id'],observation_id=obs['id'],code=code))
        self._rejected.append(dict(observation=clone(obs),code=code,content_is_accepted_evidence=False))
        return dict(status='conflict',new_evidence=False,code=code)

    def public_projection(self):
        return dict(executions=len(self.executions),cost_s=self.cost_s,accepted_observation_ids=list(self._accepted),
            accepted_capture_roots=[x['capture_root'] for x in self._accepted.values()],
            observation_counts_by_task=dict(Counter(x['task_id'] for x in self._accepted.values())),
            blocked_task_ids=sorted(self.task_blocked),global_execution_blocked=self.global_blocked,
            issues=clone(self.issues),source_semantics='one visual source; task changes do not create independence')

    def audit(self):
        return clone(dict(schema_version=VERSION,executions=self.executions,acquisitions=self.acquisitions,
            frozen_outputs=self._frozen,observations=list(self._accepted.values()),deliveries=self._deliveries,
            rejected_observations=self._rejected,
            issues=self.issues,cost_authority='one actual global execution account',projection=self.public_projection()))
