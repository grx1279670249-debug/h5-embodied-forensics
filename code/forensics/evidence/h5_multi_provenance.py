"""Single factual execution/source ledger for registered multiple components.

Component mathematical views consume only reports admitted by this ledger.
Costs are recorded once per global execution, never summed over belief views.
This ledger does not estimate a bridge-level damage probability.
"""
from __future__ import annotations
import copy,hashlib,json
from decimal import Decimal
from forensics.inference.h5_contract import InputError
from forensics.evidence.h5_model_a_provenance import _validate as validate_record

VERSION='h5.multi_component_factual_ledger.v1'

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(value):return hashlib.sha256(canonical(value)).hexdigest()
def need(value,message):
    if not value:raise InputError(message)


class MultiEvidenceLedger:
    def __init__(self,components,actions,profile,action_support,source_id):
        self.components=copy.deepcopy(components)
        self.action_owners={aid:a['component_id'] for aid,a in actions.items()}
        self.action_poses={aid:dict(frame_id='world',position=list(a['camera_position_m']),forward=list(a['forward'])) for aid,a in actions.items()}
        self.patch_owners={pid:cid for cid,c in components.items() for pid in c['patches']}
        self.profile=copy.deepcopy(profile)
        self.action_support=copy.deepcopy(action_support);self.source_id=source_id
        need(set(self.action_support)==set(self.action_owners),'complete nominal target support required')
        self._items={};self._messages={};self._deliveries=[];self._conflicts=[];self._cache=None

    def receive(self,message_id,record,*,_executor_receipt=False):
        need(isinstance(message_id,str) and bool(message_id),'message identity required')
        r=json.loads(canonical(record));kind=r.get('kind');cid=r.get('component_id')
        need(cid in self.components,'registered component required for factual record')
        if kind=='execution_receipt':
            need(_executor_receipt,'only the physical executor may finalize paid execution receipts')
            need(set(r)=={'kind','id','component_id','execution_ref','action_ref','phase_costs',
                'capture_root','acquisition_success','processing_completed','patch_quality','actual_node','actual_position_m'},'physical receipt fields differ')
            need(self.action_owners.get(r['action_ref'])==cid,'physical receipt action mismatch')
            need(set(r['phase_costs'])=={'request_checks','movement','preparation','acquisition','processing'},'paid phases required')
            need(all(type(v) in (int,float) and Decimal(str(v)).is_finite() and v>=0 for v in r['phase_costs'].values()),'invalid paid phase')
            need(type(r['acquisition_success']) is bool and type(r['processing_completed']) is bool,'physical stage flags required')
        elif kind=='target_manifest':
            need(set(r)=={'kind','id','component_id','acquisition_id','patch_quality'},'target manifest fields differ')
            need(isinstance(r['id'],str) and r['id'] and isinstance(r['acquisition_id'],str),'manifest identity required')
            need(isinstance(r['patch_quality'],dict),'target map required')
            for pid,q in r['patch_quality'].items():
                need(type(q) in (int,float,str) and Decimal(str(q)).is_finite()
                     and self.patch_owners.get(pid)==cid and Decimal('.8')<=Decimal(str(q))<=1,
                     'target outside selected component/reference quality')
        else:
            stripped={k:v for k,v in r.items() if k not in {'component_id','capture_root'}}
            if kind=='processing_request':
                stripped['targets']=[{k:v for k,v in t.items() if k!='component_id'} for t in stripped['targets']]
            validate_record(stripped)
        if kind=='execution':
            need(self.action_owners.get(r['action_ref'])==cid,'execution action ownership mismatch')
            need(isinstance(r['cost_s'],str),'actual global execution cost must be known')
        if kind=='acquisition':
            need(r['producer_id']==self.source_id,'component switch cannot create another visual source')
            need(r['basis']=='simulated','this executor admits only its actual simulated captures')
        if kind in {'selection','report'}:
            need(self.patch_owners.get(r['patch_id'])==cid,'report/selection ownership mismatch')
            need(r['scope_ref']==cid+':grid.v1' and r['property_id']=='buckling_presence','scope/property mismatch')
        key=(kind,r['id']);body=sha(r);sequence=len(self._deliveries)+1
        previous=self._messages.get(message_id)
        conflict=(previous is not None and previous!=(key,body)) or (key in self._items and self._items[key]['sha256']!=body)
        status='conflict' if conflict else 'duplicate' if key in self._items else 'accepted'
        if conflict:self._conflicts.append(dict(kind=kind,id=r['id'],component_id=cid,
            global_execution_conflict=kind in {'execution','execution_receipt','acquisition'},code='immutable_record_conflict'))
        elif key not in self._items:self._items[key]=dict(sequence=sequence,record=r,sha256=body)
        self._messages.setdefault(message_id,(key,body))
        self._deliveries.append(dict(sequence=sequence,message_id=message_id,kind=kind,record_id=r['id'],
            component_id=cid,status=status,record=r))
        self._cache=None
        return dict(sequence=sequence,status=status,record_id=r['id'])

    def freeze_execution(self,message_id,receipt):
        return self.receive(message_id,receipt,_executor_receipt=True)

    def project(self):
        if self._cache is not None:return copy.deepcopy(self._cache)
        by={}
        for (kind,rid),entry in self._items.items():by.setdefault(kind,{})[rid]=entry
        statuses={cid:'ready' for cid in self.components};issues=[];global_block=False
        rank={'ready':0,'pending':1,'conflict':2}
        def issue(cid,status,code,global_issue=False):
            nonlocal global_block
            if rank[status]>rank[statuses[cid]]:statuses[cid]=status
            issues.append(dict(component_id=cid,status=status,code=code,global_issue=global_issue))
            global_block=global_block or global_issue
        for c in self._conflicts:issue(c['component_id'],'conflict',c['code'],c['global_execution_conflict'])
        executions=by.get('execution',{});acquisitions=by.get('acquisition',{});data=by.get('data',{})
        requests=by.get('processing_request',{});results=by.get('processing_result',{})
        physical={}
        for e in by.get('execution_receipt',{}).values():
            row=e['record'];eid=row['execution_ref']
            if eid in physical:issue(row['component_id'],'conflict','multiple_physical_receipts_for_execution',True)
            else:physical[eid]=row
            if eid not in executions:issue(row['component_id'],'pending','orphan_physical_receipt')
        captures_by_execution={}
        for aid,e in acquisitions.items():captures_by_execution.setdefault(e['record']['execution_ref'],[]).append(aid)
        for eid,ids in captures_by_execution.items():
            if len(ids)>1:issue(acquisitions[ids[0]]['record']['component_id'],'conflict','multiple_captures_for_one_execution',True)
        for eid,e in executions.items():
            ex=e['record'];paid=physical.get(eid);cid=ex['component_id']
            if paid is None:issue(cid,'pending','physical_execution_receipt_missing');continue
            if paid['component_id']!=cid or paid['action_ref']!=ex['action_ref'] or abs(sum(Decimal(str(v)) for v in paid['phase_costs'].values())-Decimal(ex['cost_s']))>Decimal('1e-9'):
                issue(cid,'conflict','physical_execution_cost_binding_mismatch',True)
        for rid,e in data.items():
            row=e['record'];acq=acquisitions.get(row['acquisition_id'])
            if acq is None:issue(row['component_id'],'pending','orphan_data');continue
            if row['component_id']!=acq['record']['component_id'] or e['sequence']<=acq['sequence'] or acq['record']['status']!='captured' or row['parents']:
                issue(acq['record']['component_id'],'conflict','invalid_data_capture_binding')
        for rid,e in requests.items():
            row=e['record'];inputs=[data.get(x) for x in row['inputs']]
            if len(inputs)!=1 or inputs[0] is None:issue(row['component_id'],'pending','orphan_processing_request');continue
            if inputs[0]['record']['component_id']!=row['component_id'] or inputs[0]['sequence']>=e['sequence']:
                issue(row['component_id'],'conflict','invalid_processing_data_binding')
        for kind in ('selection','processing_result'):
            for e in by.get(kind,{}).values():
                row=e['record'];req=requests.get(row['processing_id'])
                if req is None:issue(row['component_id'],'pending','orphan_'+kind);continue
                if row['component_id']!=req['record']['component_id'] or e['sequence']<=req['sequence']:
                    issue(req['record']['component_id'],'conflict','invalid_'+kind+'_binding')
        manifests={}
        for entry in by.get('target_manifest',{}).values():
            r=entry['record'];aid=r['acquisition_id']
            if aid in manifests:issue(r['component_id'],'conflict','multiple_target_manifests')
            manifests[aid]=entry
            if aid not in acquisitions:issue(r['component_id'],'pending','orphan_target_manifest')
        selected=[];units={}
        for acq_id,acq_entry in acquisitions.items():
            acq=acq_entry['record'];cid=acq['component_id'];ex=executions.get(acq['execution_ref'])
            if ex is None:issue(cid,'pending','execution_not_finalized');continue
            if ex['record']['component_id']!=cid:issue(cid,'conflict','capture_execution_owner_mismatch',True);continue
            paid=physical.get(acq['execution_ref'])
            if paid is None:issue(cid,'pending','physical_execution_receipt_missing');continue
            if (paid['capture_root']!=acq_id or paid['acquisition_success']!=(acq['status']=='captured')
                or acq['pose']!=self.action_poses[ex['record']['action_ref']]
                or paid['phase_costs']['acquisition']<2.-1e-9):
                issue(cid,'conflict','capture_not_bound_to_physical_execution',True);continue
            if acq['status']=='failed':continue
            if acq['status']!='captured':issue(cid,'pending','capture_not_completed');continue
            manifest=manifests.get(acq_id)
            if manifest is None:issue(cid,'pending','targets_not_frozen');continue
            target_map=manifest['record']['patch_quality']
            if paid['patch_quality']!=target_map:issue(cid,'conflict','target_manifest_differs_from_executed_capture');continue
            nominal=self.action_support[ex['record']['action_ref']]
            if manifest['record']['component_id']!=cid or any(p not in nominal or Decimal(str(q))!=Decimal(str(nominal[p])) for p,q in target_map.items()):
                issue(cid,'conflict','targets_outside_executed_nominal_view');continue
            if not target_map:continue
            if not paid['processing_completed'] or paid['phase_costs']['processing']<.4-1e-9:
                issue(cid,'pending','actual_processing_not_completed');continue
            inputs={rid for rid,e in data.items() if e['record']['acquisition_id']==acq_id and not e['record']['parents']}
            reqs=[e for e in requests.values() if len(e['record']['inputs'])==1 and e['record']['inputs'][0] in inputs]
            if len(reqs)!=1:issue(cid,'pending' if not reqs else 'conflict','one_primary_processing_required');continue
            req=reqs[0];pid=req['record']['id']
            declared=req['record']['targets']
            if (req['record']['component_id']!=cid or req['record']['profile']!=self.profile
                or {t['patch_id'] for t in declared}!=set(target_map)
                or len(declared)!=len(target_map)
                or any(t.get('component_id')!=cid or t['scope_ref']!=cid+':grid.v1'
                       or t['property_id']!='buckling_presence' for t in declared)):
                issue(cid,'conflict','processing_profile_or_scope_mismatch');continue
            completion=[e for e in results.values() if e['record']['processing_id']==pid]
            if len(completion)!=1 or completion[0]['record']['status']!='completed':
                issue(cid,'pending','processing_not_completed');continue
            done=completion[0]
            if done['record']['component_id']!=cid:
                issue(cid,'conflict','processing_result_owner_mismatch');continue
            if Decimal(ex['record']['cost_s'])<Decimal('3.2')-Decimal('1e-9'):
                issue(cid,'conflict','reported_capture_lacks_paid_processing',True);continue
            if not acq_entry['sequence']<manifest['sequence']<req['sequence']<done['sequence']:
                issue(cid,'conflict','invalid_capture_processing_order');continue
            for patch_id,q in target_map.items():
                choices=[e for e in by.get('selection',{}).values()
                         if e['record']['processing_id']==pid and e['record']['patch_id']==patch_id]
                observed=[e for e in by.get('report',{}).values()
                          if e['record']['processing_id']==pid and e['record']['patch_id']==patch_id]
                if len(choices)!=1 or not observed:issue(cid,'pending','target_report_not_completed');continue
                choice=choices[0]
                if not req['sequence']<choice['sequence']<done['sequence']:
                    issue(cid,'conflict','selection_after_result_or_before_request');continue
                first=min(observed,key=lambda e:e['sequence']);report=first['record']
                science=lambda x:{k:x[k] for k in ('component_id','patch_id','source_group','repeat_group','modality','quality','assessment','qualification','outcome','capture_root')}
                if (first['sequence']<=done['sequence'] or any(science(e['record'])!=science(report) for e in observed)
                    or report.get('capture_root')!=acq_id or report['component_id']!=cid
                    or report['source_group']!='visual_0' or report['repeat_group']!='visual_0:'+patch_id
                    or report['assessment']!='assessed' or Decimal(report['quality'])!=Decimal(str(q))):
                    issue(cid,'conflict','report_not_bound_to_completed_capture');continue
                key=(acq_id,patch_id,report['source_group'])
                if key in units:issue(cid,'conflict','duplicate_capture_root_proposition');continue
                units[key]=report['id'];selected.append(dict(capture_root=acq_id,component_id=cid,
                    report=copy.deepcopy(report),report_aliases=[e['record']['id'] for e in observed],
                    execution_id=acq['execution_ref'],processing_id=pid))
        # Orphan observations never become facts for an estimator.
        used={x for item in selected for x in item['report_aliases']}
        for rid,e in by.get('report',{}).items():
            if rid not in used and statuses[e['record']['component_id']]=='ready':
                issue(e['record']['component_id'],'conflict','orphan_or_unregistered_report')
        costs=[Decimal(e['record']['cost_s']) for e in executions.values()]
        result=dict(schema_version=VERSION,status='conflict' if global_block else 'ready',
            global_execution_blocked=global_block,component_status=statuses,issues=issues,selected=selected,
            counts=dict(deliveries=len(self._deliveries),unique_records=len(self._items),
                global_executions=len(executions),projected_reports=len(selected),
                known_execution_cost_s=str(sum(costs,Decimal(0))),acquisitions=len(acquisitions)),
            source_semantics='one_global_visual_source; switching components does not create an independent source',
            component_probability_independence_not_inferred_from_source_ids=True)
        result['projection_id']=sha(result);self._cache=copy.deepcopy(result)
        return result

    def audit(self):
        return copy.deepcopy(dict(schema_version=VERSION,deliveries=self._deliveries,
            records=list(self._items.values()),conflicts=self._conflicts,
            cost_authority='global executions only; component belief views do not charge execution costs'))
