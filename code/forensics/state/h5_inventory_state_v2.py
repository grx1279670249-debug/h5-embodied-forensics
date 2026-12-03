"""Typed inventory and bearing evidence, separate from column-event SH beliefs.

Inputs are actual observations already admitted by the shared physical ledger.
This consumer never executes, charges, predicts, reads truth, or declares an
engineering task complete. Capture aliases cannot add evidence or precision.
Numeric uncertainty uses the best single estimate, with explicit conflicts;
association ambiguity is retained rather than resolved with hidden identities.
"""
from __future__ import annotations

from collections import Counter
import hashlib,json,math

VERSION='h5.continuous_inventory_evidence_state.v2'
OBSERVATION_VERSION='h5.mixed_observation.v1'
ASSOCIATION_RADIUS_M=.04
CONFLICT_STD_MULTIPLIER=3.
CONFLICT_ARITHMETIC_TOLERANCE=1e-12
ATTRIBUTE_REQUIREMENTS={
    'crack':('length_m','width_m'),
    'spall':('area_m2','exposed_rebar'),
    'rust':('area_m2',),
}
ATTRIBUTE_UNITS={'length_m':'m','width_m':'m','area_m2':'m2','exposed_rebar':'bool'}
ENVELOPE_FIELDS=frozenset(('schema_version','id','task_id','task_kind','component_id','scope_ref','source_id',
    'execution_id','capture_root','processing_id','processing_profile','status','coverage','detections','measurements','reports'))
COVERAGE_FIELDS=frozenset(('patch_id','status','quality'))
DETECTION_FIELDS=frozenset(('id','surface_id','uv_m','category','position_std_m','attributes'))
ATTRIBUTE_FIELDS=frozenset(('status','value','std','unit'))
MEASUREMENT_FIELDS=frozenset(('status','value','std','unit','reference_id','reference_observed','reason','axis','nominal_value'))
UNAVAILABLE_STATUSES=frozenset(('unknown','not_observable'))
PRIVATE_KEYS=frozenset(('seed','global_seed','component_seed','world_seed','truth','truth_id','truth_ids',
    'ground_truth','true_count','true_number','private_bias','private_bias_m','latent_bias','latent_bias_m'))


class MixedStateError(ValueError):pass


def need(condition,message):
    if not condition:raise MixedStateError(message)


def _plain(value):
    if value is None or type(value) in (str,bool,int):return
    if type(value) is float:
        need(math.isfinite(value),'nonfinite public number');return
    if type(value) in (list,tuple):
        for item in value:_plain(item)
        return
    if type(value) is dict:
        need(all(type(k) is str for k in value),'public JSON keys must be strings')
        need(not(set(value)&PRIVATE_KEYS),'private world field in public state input')
        for item in value.values():_plain(item)
        return
    raise MixedStateError('only finite public JSON values are accepted')


def public_copy(value):
    _plain(value)
    return json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))


def digest(value):
    return hashlib.sha256((json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()).hexdigest()


def identifier(value,label):
    need(type(value) is str and bool(value) and value==value.strip(),label+': nonempty unpadded identifier required')
    return value


def number(value,label,minimum=None,maximum=None):
    need(type(value) in (int,float) and math.isfinite(value),label+': finite number required')
    if minimum is not None:need(value>=minimum,label+': below valid domain')
    if maximum is not None:need(value<=maximum,label+': above valid domain')
    return float(value)


def pair(value,label,nonnegative=False):
    need(type(value) is list and len(value)==2,label+': two coordinates required')
    return [number(x,label,0. if nonnegative else None) for x in value]


def _record_map(value,id_fields,label):
    if type(value) is dict:return public_copy(value)
    need(type(value) is list,label+': mapping or list required')
    result={}
    for row in value:
        key=next((row[k] for k in id_fields if k in row),None)
        identifier(key,label+' id');need(key not in result,label+': duplicate id');result[key]=public_copy(row)
    return result


def _surface_id(surface):return surface.get('surface_id',surface.get('id'))


def _reference_id(task):
    reference=task.get('reference_id',task.get('reference_surface_id'))
    if 'reference_id' in task and 'reference_surface_id' in task:
        need(task['reference_id']==task['reference_surface_id'],'ambiguous public reference identity')
    return reference


def surface_distance(surface,a,b):
    """Public UV distance; cylindrical u wraps at the registered circumference."""
    du=abs(float(a[0])-float(b[0]))
    if surface.get('periodic_u',surface.get('kind')=='cylinder'):
        width=float(surface['width_m']);du%=width;du=min(du,width-du)
    return math.hypot(du,float(a[1])-float(b[1]))


def _empty_property():return dict(records=[],conflicts=[])


def _source_record(observation,reading,detection_id=None):
    out=dict(reading)
    out.update(observation_id=observation['id'],capture_root=observation['capture_root'],source_id=observation['source_id'],
        execution_id=observation['execution_id'],processing_id=observation['processing_id'])
    if detection_id is not None:out['detection_id']=detection_id
    return out


def _best_single(records):
    valid=[r for r in records if r['status']=='estimated']
    if not valid:return None
    if valid[0]['unit']=='bool':return valid[0]
    return min(valid,key=lambda r:r['std'])


def _append_property(accumulator,record):
    if record['status']=='estimated':
        for old in accumulator['records']:
            if old['status']!='estimated':continue
            if record['unit']=='bool':
                inconsistent=record['value'] is not old['value'];threshold=None
            else:
                threshold=CONFLICT_STD_MULTIPLIER*(old['std']+record['std'])
                inconsistent=abs(old['value']-record['value'])>threshold+CONFLICT_ARITHMETIC_TOLERANCE
            if inconsistent:
                accumulator['conflicts'].append(dict(kind='categorical_disagreement' if threshold is None else 'disjoint_single_estimate_intervals',
                    left_observation_id=old['observation_id'],left_capture_root=old['capture_root'],
                    right_observation_id=record['observation_id'],right_capture_root=record['capture_root'],
                    left_value=old['value'],right_value=record['value'],separation_threshold=threshold,
                    rule_basis='synthetic diagnostic, not an engineering tolerance or calibrated risk bound'))
    accumulator['records'].append(record)


def _record_reference(record):
    return {name:record[name] for name in ('observation_id','capture_root','source_id','detection_id') if name in record}


def _property_snapshot(accumulator,*,frozen=False,compact=True):
    records=accumulator['records'];best=_best_single(records)
    conflict=bool(accumulator['conflicts']);current=not frozen and not conflict and best is not None
    status=('provenance_conflict' if frozen else 'conflict' if conflict else
            'estimated' if best is not None else 'unavailable' if records else 'unobserved')
    result=dict(status=status,current=current,
        estimate_count=len(records),estimate_refs=[dict(_record_reference(r),status=r['status']) for r in records],
        best_single=public_copy(best) if current else None,historical_best_single=public_copy(best),
        conflicts=public_copy(accumulator['conflicts']),
        valid_estimate_count=sum(r['status']=='estimated' for r in records),
        capture_roots=sorted({r['capture_root'] for r in records}),
        latest_status=None if not records else records[-1]['status'],
        uncertainty_rule='best_single_no_sqrt_n_no_independence_claim',engineering_sufficiency_assessed=False)
    if not compact:result['estimates']=public_copy(records)
    return result


class MixedEvidenceState:
    """Persistent typed evidence for registered inventory and bearing tasks.

    ``registry`` maps task IDs to public task entries. Entries of kind severe
    remain the executor's separate ComponentBelief responsibility. Surface and
    patch mappings may be supplied explicitly or derived from each task's public
    embedded ``surface`` and ``patches`` records. No P2-specific ID is assumed.
    """
    def __init__(self,registry,*,surfaces=None,patches=None,association_radius_m=ASSOCIATION_RADIUS_M,source_ids=('visual_0',)):
        self.registry=_record_map(registry,('task_id','id'),'task registry')
        need(bool(self.registry),'nonempty task registry required')
        self.association_radius_m=number(association_radius_m,'association radius',0.)
        need(self.association_radius_m>0,'positive association radius required')
        self.source_ids=tuple(source_ids)
        need(self.source_ids and len(set(self.source_ids))==len(self.source_ids),'distinct public source IDs required')
        for sid in self.source_ids:identifier(sid,'source')
        self.surfaces={} if surfaces is None else _record_map(surfaces,('surface_id','id'),'surfaces')
        self.patches={} if patches is None else _record_map(patches,('id','patch_id'),'patches')
        for sid,surface in self.surfaces.items():
            identifier(sid,'surface');need(_surface_id(surface) in (None,sid),'surface mapping identity differs')
        for pid,patch in self.patches.items():
            identifier(pid,'patch');need(patch.get('id',pid)==pid,'patch mapping identity differs')
        self._tasks={};self._by_id={};self._captures={};self._aliases={};self._global_conflicts=[];self._deliveries=[]
        for tid,task in self.registry.items():
            identifier(tid,'task');need(task.get('task_id',tid)==tid,'registry task identity differs')
            kind=task.get('task_kind');need(kind in ('severe','inventory','bearing'),'unregistered task kind')
            identifier(task.get('component_id'),'component');identifier(task.get('scope_ref'),'scope')
            if kind=='severe':continue
            surface=task.get('surface')
            if surface is not None:
                sid=identifier(_surface_id(surface),'surface')
                if sid in self.surfaces:need(self._same_surface(self.surfaces[sid],surface),'inconsistent public surface geometry')
                else:self.surfaces[sid]=public_copy(surface)
            else:
                sid=identifier(task.get('surface_id'),'registered surface')
                need(sid in self.surfaces,'registered surface missing')
            surface=self.surfaces[sid]
            periodic=surface.get('periodic_u',surface.get('kind')=='cylinder')
            need(surface.get('kind') in ('plane','cylinder') and type(periodic) is bool and
                 periodic==(surface['kind']=='cylinder'),'surface periodic coordinate declaration differs')
            number(surface.get('width_m'),'surface width',0.);need(surface['width_m']>0,'positive surface width required')
            number(surface.get('height_m'),'surface height',0.);need(surface['height_m']>0,'positive surface height required')
            entries=task.get('patches',{})
            need(type(entries) is dict,'task patch mapping required')
            for pid,entry in entries.items():
                identifier(pid,'patch');need(entry.get('id',pid)==pid,'patch identity differs')
                point=public_copy(entry);point.setdefault('id',pid);point.setdefault('surface_id',sid)
                need(point['surface_id']==sid,'patch surface differs from task surface');pair(point['uv_m'],'registered patch UV')
                if pid in self.patches:
                    prior=self.patches[pid]
                    need(prior.get('surface_id',sid)==sid and prior['uv_m']==point['uv_m'],'inconsistent physical patch binding')
                else:self.patches[pid]=point
            ids=list(task.get('full_scope_patch_ids',entries))
            need(len(set(ids))==len(ids) and bool(ids),'distinct nonempty task scope required')
            need(all(pid in self.patches for pid in ids),'registered task patch missing')
            for pid in ids:
                need(self.patches[pid].get('surface_id',sid)==sid,'task patch belongs to another surface')
            if kind=='inventory':
                required=task.get('required_properties',{})
                need(type(required) is dict and set(required)==set(ATTRIBUTE_REQUIREMENTS),'inventory category requirements differ')
                need(all(set(required[c])==set(ATTRIBUTE_REQUIREMENTS[c]) for c in required),'inventory attribute requirements differ')
                properties={}
            else:
                required=task.get('required_properties')
                need(type(required) is list and required and len(set(required))==len(required),'bearing property list required')
                reference=identifier(_reference_id(task),'bearing reference surface')
                contracts=task.get('property_contracts')
                need(type(contracts) is dict and set(required)<=set(contracts),'public property contracts required')
                for name in required:
                    contract=contracts[name]
                    need(contract.get('unit')=='m','current bearing channel requires metre-valued relative measurements')
                    identifier(contract.get('axis'),'property axis');number(contract.get('nominal_value'),'property nominal value')
                    need(contract.get('reference_id',reference)==reference,'property reference differs from registered bearing reference')
                properties={name:_empty_property() for name in required}
            self._tasks[tid]=dict(task_id=tid,task_kind=kind,component_id=task['component_id'],scope_ref=task['scope_ref'],
                surface_id=sid,patch_ids=ids,required_properties=public_copy(required),frozen=False,
                accepted_observations=[],coverage={pid:dict(patch_id=pid,status='unsearched',events=[],
                    has_observed_report=False,has_zero_detection_evidence=False,has_clue_bearing_capture=False,
                    best_observed_quality=None) for pid in ids},tracks=[],ambiguities=[],properties=properties,
                provenance_conflicts=[])
        need(bool(self._tasks),'registry has no typed inventory/bearing tasks')
        self._configuration_sha256=digest(dict(registry=self.registry,surfaces=self.surfaces,patches=self.patches,
            association_radius_m=self.association_radius_m,source_ids=list(self.source_ids)))

    @staticmethod
    def _same_surface(a,b):
        return all(a.get(k)==b.get(k) for k in ('kind','width_m','height_m')) and (
            a.get('periodic_u',a.get('kind')=='cylinder')==b.get('periodic_u',b.get('kind')=='cylinder'))

    def _assert_configuration(self):
        need(self._configuration_sha256==digest(dict(registry=self.registry,surfaces=self.surfaces,patches=self.patches,
            association_radius_m=self.association_radius_m,source_ids=list(self.source_ids))),'registered public configuration changed')

    def _validate_reading(self,reading,unit,*,boolean=False):
        need(type(reading) is dict and set(reading)==ATTRIBUTE_FIELDS,'attribute fields differ')
        need(reading['unit']==unit,'attribute unit differs from declared property')
        need(reading['status'] in UNAVAILABLE_STATUSES|{'estimated'},'unknown attribute status')
        if reading['status']=='estimated':
            if boolean:
                need(type(reading['value']) is bool and reading['std'] is None,'Boolean attribute needs a Boolean value, without fabricated Gaussian precision')
            else:
                number(reading['value'],'attribute value',0.);number(reading['std'],'attribute uncertainty',0.)
        else:need(reading['value'] is None and reading['std'] is None,'unavailable attribute must not contain a value or uncertainty')

    def _validate_observation(self,observation):
        obs=public_copy(observation)
        need(type(obs) is dict and set(obs)==ENVELOPE_FIELDS,'typed observation envelope fields differ')
        for name in ('schema_version','id','task_id','component_id','scope_ref','source_id','execution_id','capture_root','processing_id'):
            identifier(obs[name],name)
        need(obs['schema_version']==OBSERVATION_VERSION,'unsupported typed observation version')
        need(obs['task_id'] in self._tasks,'observation is outside this typed state scope')
        task=self._tasks[obs['task_id']];reg=self.registry[obs['task_id']]
        need(obs['task_kind']==task['task_kind'] and obs['component_id']==task['component_id'] and obs['scope_ref']==task['scope_ref'],
             'observation ownership or task scope differs')
        need(obs['source_id'] in self.source_ids,'unregistered actual source')
        need(obs['status']=='completed','only an actually completed processing observation may update typed state')
        identifier(obs['processing_profile'],'declared processing profile')
        need(type(obs['reports']) is list and not obs['reports'],'column-event reports cannot be reinterpreted as inventory or measurement')
        need(type(obs['coverage']) is list and type(obs['detections']) is list and type(obs['measurements']) is dict,'typed body containers required')
        covered=set();observed=set()
        for row in obs['coverage']:
            need(type(row) is dict and set(row)==COVERAGE_FIELDS,'coverage fields differ')
            pid=identifier(row['patch_id'],'coverage patch');need(pid in task['coverage'] and pid not in covered,'coverage is duplicated or outside scope');covered.add(pid)
            need(row['status'] in ('observed','no_information','not_observed'),'unknown coverage status')
            if row['quality'] is not None:number(row['quality'],'coverage quality',0.,1.)
            if row['status']=='observed':
                need(row['quality'] is not None,'observed coverage needs actual quality');observed.add(pid)
                if 'quality_min_inclusive' in reg:
                    threshold=number(reg['quality_min_inclusive'],'registered quality gate',0.,1.)
                    need(row['quality']>=threshold,'observed coverage is below its registered task quality gate')
        if task['task_kind']=='inventory':
            need(not obs['measurements'],'inventory observation cannot contain bearing measurements')
            detection_ids=set()
            for detection in obs['detections']:
                need(type(detection) is dict and set(detection)==DETECTION_FIELDS,'detection fields differ')
                identifier(detection['id'],'capture-local detection id')
                need(detection['id'] not in detection_ids,'duplicate local detection identity in one capture');detection_ids.add(detection['id'])
                need(detection['surface_id']==task['surface_id'],'detection surface is outside the registered task')
                pair(detection['uv_m'],'detection UV');pair(detection['position_std_m'],'position uncertainty',True)
                category=identifier(detection['category'],'detection category');need(category in task['required_properties'],'undeclared detection category')
                need(type(detection['attributes']) is dict and set(detection['attributes'])<=set(task['required_properties'][category]),
                     'detection attribute is outside its category contract')
                for name,reading in detection['attributes'].items():
                    self._validate_reading(reading,ATTRIBUTE_UNITS[name],boolean=name=='exposed_rebar')
            need(not obs['detections'] or bool(observed) or reg.get('qualification_basis')=='continuous_instance_centre',
                 'detections require the declared continuous-centre channel or actually observed registered scope')
        else:
            need(not obs['detections'],'bearing values cannot create unknown inventory instances')
            need(set(obs['measurements'])<=set(task['required_properties']),'measurement property outside the registered obligation')
            for name,reading in obs['measurements'].items():
                need(type(reading) is dict and set(reading)==MEASUREMENT_FIELDS,'measurement fields differ')
                contract=reg['property_contracts'][name]
                need(reading['unit']==contract['unit'] and reading['axis']==contract['axis'] and
                     reading['nominal_value']==contract['nominal_value'],'measurement public coordinate/nominal contract differs')
                need(type(reading['reference_observed']) is bool,'actual reference observation flag required')
                reference=_reference_id(reg)
                need(reading['reference_id'] in (None,reference),'measurement refers to another registered reference')
                need(reading['reason'] is None or type(reading['reason']) is str,'measurement reason must be public text or null')
                need(reading['status'] in UNAVAILABLE_STATUSES|{'estimated'},'unknown measurement status')
                if reading['status']=='estimated':
                    number(reading['value'],'measurement estimate');number(reading['std'],'measurement uncertainty',0.)
                    need(reading['reference_observed'] and reading['reference_id']==reference,
                         'estimated measurement needs the declared actually observed reference')
                    need(bool(observed),'estimated measurement needs an observed target scope')
                else:need(reading['value'] is None and reading['std'] is None,'unavailable measurement must not contain an answer')
        return obs

    @staticmethod
    def _semantic_hash(obs):
        content=public_copy(obs);content.pop('id')
        content['coverage'].sort(key=lambda x:x['patch_id'])
        content['detections'].sort(key=lambda x:x['id'])
        return digest(content)

    def _freeze(self,task_ids,kind,obs,previous):
        issue=dict(kind=kind,task_ids=sorted(set(task_ids)),received_observation=public_copy(obs),
            previous_observation_id=previous['id'],capture_root=obs['capture_root'],
            current_estimates_invalidated=True,engineering_completion_claim=False)
        self._global_conflicts.append(issue)
        for tid in issue['task_ids']:
            task=self._tasks[tid];task['frozen']=True;task['provenance_conflicts'].append(public_copy(issue))
        return dict(status='conflict',new_evidence=False,frozen_task_ids=issue['task_ids'],reason=kind)

    def apply(self,observation):
        self._assert_configuration();obs=self._validate_observation(observation)
        receipt=self._apply_validated(obs)
        self._deliveries.append(dict(delivery_index=len(self._deliveries)+1,observation_id=obs['id'],task_id=obs['task_id'],
            capture_root=obs['capture_root'],source_id=obs['source_id'],semantic_content_sha256=self._semantic_hash(obs),receipt=public_copy(receipt)))
        return receipt

    def _apply_validated(self,obs):
        tid=obs['task_id'];identity=obs['id'];root=obs['capture_root'];signature=self._semantic_hash(obs)
        if identity in self._by_id:
            previous=self._by_id[identity]
            if previous['signature']!=signature:
                return self._freeze((tid,previous['task_id']),'observation_identity_conflict',obs,previous)
            return dict(status='duplicate',new_evidence=False,primary_observation_id=previous['primary_id'])
        if root in self._captures:
            previous=self._captures[root]
            if previous['task_id']!=tid or previous['source_id']!=obs['source_id']:
                return self._freeze((tid,previous['task_id']),'capture_reused_across_task_or_source',obs,previous)
            if previous['signature']!=signature:
                return self._freeze((tid,),'capture_processing_content_conflict',obs,previous)
            alias=dict(id=identity,task_id=tid,source_id=obs['source_id'],signature=signature,primary_id=previous['primary_id'])
            self._by_id[identity]=alias;self._aliases[previous['primary_id']].append(identity)
            return dict(status='duplicate',new_evidence=False,primary_observation_id=previous['primary_id'])
        task=self._tasks[tid]
        if task['frozen']:return dict(status='blocked',new_evidence=False,frozen_task_ids=[tid],reason='task_provenance_conflict')
        binding=dict(id=identity,task_id=tid,source_id=obs['source_id'],signature=signature,primary_id=identity)
        self._by_id[identity]=binding;self._captures[root]=binding;self._aliases[identity]=[identity]
        task['accepted_observations'].append(obs)
        self._apply_coverage(task,obs)
        if task['task_kind']=='inventory':self._apply_inventory(task,obs)
        else:
            for name,reading in obs['measurements'].items():
                _append_property(task['properties'][name],_source_record(obs,reading))
        return dict(status='accepted',new_evidence=True,primary_observation_id=identity,task_id=tid,
            capture_root=root,charged_cost_s=0.,independent_evidence_created=False)

    def _apply_coverage(self,task,obs):
        has_clues=bool(obs['detections'])
        for row in obs['coverage']:
            cell=task['coverage'][row['patch_id']]
            event=dict(row,observation_id=obs['id'],capture_root=obs['capture_root'],source_id=obs['source_id'],
                processing_id=obs['processing_id'],zero_detection_capture=not has_clues if task['task_kind']=='inventory' else None,
                clue_bearing_capture=has_clues,
                clue_localization='capture-level flag only; actual instance location remains in detection UV')
            cell['events'].append(event)
            if row['status']=='observed':
                cell['has_observed_report']=True
                cell['has_zero_detection_evidence'] |= task['task_kind']=='inventory' and not has_clues
                cell['has_clue_bearing_capture'] |= has_clues
                cell['best_observed_quality']=max(row['quality'],cell['best_observed_quality'] or 0.)
            if cell['has_clue_bearing_capture']:cell['status']='observed_in_clue_bearing_capture'
            elif cell['has_zero_detection_evidence']:cell['status']='observed_zero_detection'
            elif cell['has_observed_report']:cell['status']='observed'
            elif any(e['status']=='no_information' for e in cell['events']):cell['status']='no_information'
            else:cell['status']='unsearched'

    def _append_track(self,track,obs,detection):
        record=dict(observation_id=obs['id'],capture_root=obs['capture_root'],source_id=obs['source_id'],
            detection_id=detection['id'],surface_id=detection['surface_id'],uv_m=list(detection['uv_m']),
            position_std_m=list(detection['position_std_m']),attributes=public_copy(detection['attributes']))
        track['observations'].append(record)
        best=min(track['observations'],key=lambda r:math.fsum(s*s for s in r['position_std_m']))
        track['uv_m']=list(best['uv_m']);track['position_std_m']=list(best['position_std_m'])
        for name,reading in detection['attributes'].items():
            _append_property(track['attributes'][name],_source_record(obs,reading,detection['id']))

    def _apply_inventory(self,task,obs):
        incoming=sorted(obs['detections'],key=lambda d:d['id']);tracks=task['tracks'];candidates={};claims=Counter()
        for i,detection in enumerate(incoming):
            possible=[]
            for j,track in enumerate(tracks):
                if track['surface_id']==detection['surface_id'] and track['category']==detection['category']:
                    distance=surface_distance(self.surfaces[track['surface_id']],track['uv_m'],detection['uv_m'])
                    if distance<=self.association_radius_m+CONFLICT_ARITHMETIC_TOLERANCE:possible.append((j,distance))
            candidates[i]=possible
            for j,_ in possible:claims[j]+=1
        # Association is decided against the pre-capture tracks. No detection
        # can update a target first and thereby change another detection's match.
        for i,detection in enumerate(incoming):
            possible=candidates[i]
            ambiguous=len(possible)>1 or any(claims[j]>1 for j,_ in possible)
            if ambiguous:
                item=dict(ambiguity_id=task['task_id']+':ambiguity:'+str(len(task['ambiguities'])),
                    kind='multiple_nearby_tracks' if len(possible)>1 else 'same_capture_track_contention',
                    observation_id=obs['id'],capture_root=obs['capture_root'],source_id=obs['source_id'],
                    detection=public_copy(detection),candidate_tracks=[dict(track_id=tracks[j]['track_id'],distance_m=d) for j,d in possible],
                    status='unresolved',resolved_with_private_identity=False)
                task['ambiguities'].append(item)
                for j,_ in possible:tracks[j]['ambiguity_ids'].append(item['ambiguity_id'])
            elif possible:
                self._append_track(tracks[possible[0][0]],obs,detection)
            else:
                track=dict(track_id=task['task_id']+':track:'+f'{len(tracks):06d}',surface_id=detection['surface_id'],
                    category=detection['category'],uv_m=list(detection['uv_m']),position_std_m=list(detection['position_std_m']),
                    observations=[],attributes={name:_empty_property() for name in task['required_properties'][detection['category']]},ambiguity_ids=[])
                self._append_track(track,obs,detection);tracks.append(track)

    def _track_snapshot(self,track,task,*,compact=True):
        attributes={name:_property_snapshot(values,frozen=task['frozen'],compact=compact) for name,values in track['attributes'].items()}
        gaps=[name for name,record in attributes.items() if not record['current']]
        status=('provenance_conflict' if task['frozen'] else 'association_conflict' if track['ambiguity_ids'] else
                'attribute_conflict' if any(record['status']=='conflict' for record in attributes.values()) else 'clue_pending_review')
        result=dict(track_id=track['track_id'],surface_id=track['surface_id'],category=track['category'],
            uv_m=list(track['uv_m']),position_std_m=list(track['position_std_m']),
            observation_count=len(track['observations']),observation_refs=[_record_reference(r) for r in track['observations']],
            attributes=attributes,attribute_gaps=gaps,status=status,current=not task['frozen'],
            ambiguity_ids=list(track['ambiguity_ids']),capture_roots=sorted({o['capture_root'] for o in track['observations']}),
            position_reference_rule='best single summed marginal variance; no averaging or independence gain',
            track_identity_source='consumer_assigned_from_public_detections',engineering_sufficiency_assessed=False)
        if not compact:result['observations']=public_copy(track['observations'])
        return result

    @staticmethod
    def _coverage_snapshot(cell,*,compact=True):
        result={k:public_copy(v) for k,v in cell.items() if k!='events'}
        observed=[e for e in cell['events'] if e['status']=='observed']
        result.update(processed_entry_count=len(cell['events']),observed_report_count=len(observed),
            no_information_count=sum(e['status']=='no_information' for e in cell['events']),
            observed_observation_ids=[e['observation_id'] for e in observed],
            source_ids=sorted({e['source_id'] for e in observed}),
            last_event=public_copy(cell['events'][-1]) if cell['events'] else None,
            best_observed_source=public_copy(next((e for e in observed if e['quality']==cell['best_observed_quality']),None)))
        if not compact:result['events']=public_copy(cell['events'])
        return result

    @staticmethod
    def _conflict_snapshot(issue,*,compact=True):
        if not compact:return public_copy(issue)
        result={key:public_copy(value) for key,value in issue.items() if key!='received_observation'}
        result.update(received_observation_id=issue['received_observation']['id'],
            received_observation_sha256=digest(issue['received_observation']))
        return result

    def _snapshot(self,*,compact):
        self._assert_configuration();tasks={}
        for tid,task in sorted(self._tasks.items()):
            reg=self.registry[tid];tracks=[self._track_snapshot(t,task,compact=compact) for t in task['tracks']]
            properties={name:_property_snapshot(values,frozen=task['frozen'],compact=compact) for name,values in task['properties'].items()}
            covered=[p for p,c in task['coverage'].items() if c['has_observed_report']]
            if task['frozen']:evidence_status='provenance_conflict'
            elif task['ambiguities']:evidence_status='association_conflict'
            elif tracks:evidence_status='clues_pending_review'
            elif any(p['status']=='conflict' for p in properties.values()):evidence_status='measurement_conflict'
            elif any(p['current'] for p in properties.values()):evidence_status='measurements_available'
            elif any(c['has_zero_detection_evidence'] for c in task['coverage'].values()):evidence_status='observed_zero_detection'
            elif task['accepted_observations']:evidence_status='no_information'
            else:evidence_status='unsearched'
            tasks[tid]=dict(task_id=tid,task_kind=task['task_kind'],component_id=task['component_id'],scope_ref=task['scope_ref'],
                status='provenance_conflict' if task['frozen'] else 'ready',current=not task['frozen'],evidence_status=evidence_status,
                surface_id=task['surface_id'],required_properties=public_copy(task['required_properties']),
                semantic_declaration=public_copy(reg.get('semantic_declaration')),
                property_contracts=public_copy(reg.get('property_contracts',{})),
                reference_id=_reference_id(reg),accepted_observation_ids=[o['id'] for o in task['accepted_observations']],
                accepted_observation_count=len(task['accepted_observations']),
                coverage={pid:self._coverage_snapshot(cell,compact=compact) for pid,cell in task['coverage'].items()},observed_patch_ids=sorted(covered),
                unsearched_patch_ids=sorted(set(task['patch_ids'])-set(covered)),
                tracks=tracks,ambiguous_detections=public_copy(task['ambiguities']),properties=properties,
                missing_required_properties=[name for name,p in properties.items() if not p['current']],
                needs_review=bool(tracks or task['ambiguities'] or task['provenance_conflicts'] or
                    any(t['attribute_gaps'] or t['status']!='clue_pending_review' for t in tracks) or
                    any(p['status']=='conflict' for p in properties.values())),
                conflicts=[self._conflict_snapshot(c,compact=compact) for c in task['provenance_conflicts']],
                accepted_capture_roots=[o['capture_root'] for o in task['accepted_observations']],
                full_task_complete=False,completion_claim=None,engineering_sufficiency_assessed=False)
            if not compact:tasks[tid]['accepted_observations']=public_copy(task['accepted_observations'])
        result=dict(schema_version=VERSION,tasks=tasks,registered_typed_task_ids=sorted(tasks),
            unmanaged_severe_task_ids=sorted(tid for tid,t in self.registry.items() if t['task_kind']=='severe'),
            received_observation_ids=sorted(self._by_id),observation_aliases=public_copy(self._aliases),
            source_conflicts=[self._conflict_snapshot(c,compact=compact) for c in self._global_conflicts],configuration_sha256=self._configuration_sha256,
            association=dict(radius_m=self.association_radius_m,rule='same surface and category, exactly one in-radius candidate and no same-capture contention',
                periodic_u_from_registered_surface=True,ambiguities_resolved_with_truth=False),
            uncertainty=dict(rule='best_single_no_sqrt_n_no_independence_claim',
                conflict_std_multiplier=CONFLICT_STD_MULTIPLIER,arithmetic_tolerance=CONFLICT_ARITHMETIC_TOLERANCE,
                conflict_rule='abs(value_a-value_b) > 3*(std_a+std_b)+1e-12',
                conflict_rule_basis='synthetic consistency diagnostic, not an engineering tolerance'),
            capture_reuse_contract='one capture, one task, one processing; full executor ledger remains the authority',
            history_representation='source references and current estimates' if compact else 'full retained evidence for final audit',
            costs_charged_by_state=False,full_task_complete=False,completion_claim=None,
            bridge_probability_computed=False,engineering_sufficiency_assessed=False)
        return public_copy(result)

    def snapshot(self):
        """Return compact current state; original observations remain in audit()."""
        return self._snapshot(compact=True)

    def audit(self):
        """Full retained observation and source history, intended for final archival."""
        result=self._snapshot(compact=False)
        result.update(schema_version=VERSION+'.audit',deliveries=public_copy(self._deliveries),
            audit_records_are_not_additional_evidence=True)
        return result
