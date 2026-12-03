"""Source-bound inventory review sidecar; no existence probability or deletion.

Review intentions freeze only an already-public track. Outcomes use an actual
completed execution and its observed target qualification, never a private
instance ID. A qualified absence is counter-evidence, not a rejection decision.
The nine-point three-std stencil is finite and provides no probability bound.
"""
from __future__ import annotations

from collections import Counter
import math

from forensics.state.h5_mixed_state import public_copy,surface_distance
from forensics.policies.h5_feedback_policy import json_sha256

VERSION='h5.inventory_review_state.v1'
INTENT_VERSION='h5.inventory_review_intent.v1'
OPPORTUNITY_VERSION='h5.inventory_review_opportunity.v1'
OBSERVABILITY_VERSION='h5.inventory_review_observability.v1'
OBSERVABILITY_FIELDS=frozenset(('schema_version','intent_id','target_snapshot_id','task_id','action_id',
    'execution_id','capture_root','processing_id','source_id','status','quality_min','centre','template_points','template_all_qualified'))
POINT_FIELDS=frozenset(('uv_m','status','quality'))
OPPORTUNITY_FIELDS=frozenset(('schema_version','task_id','action_id','quality_min','centre','template_points','template_all_qualified'))
GEOMETRIC_STATUSES=frozenset(('observed','out_of_view','occluded'))
MATCH_RADIUS_M=.04
TEMPLATE_STD_MULTIPLIER=3.
EXECUTION_SIGNATURE_FIELDS=('execution','acquisition','observations','reports','request_intent','review_observability')


class ReviewInputError(ValueError):pass


def need(condition,message):
    if not condition:raise ReviewInputError(message)


def identity(value,label):
    need(type(value) is str and value and value==value.strip(),label+': identifier required');return value


def finite(value,label,minimum=None,maximum=None):
    need(type(value) in (int,float) and math.isfinite(value),label+': finite number required')
    if minimum is not None:need(value>=minimum,label+': below bound')
    if maximum is not None:need(value<=maximum,label+': above bound')
    return float(value)


def _pair(value,label):
    need(type(value) is list and len(value)==2,label+': UV pair required')
    return [finite(v,label) for v in value]


def freeze_public_target(pre_snapshot,target_tid,target_track_id):
    """Detached target estimate and source references from the decision prefix."""
    snapshot=pre_snapshot
    need(type(snapshot) is dict,'public decision prefix mapping required')
    need(snapshot.get('current') is True,'current public decision prefix required')
    tasks=snapshot.get('typed_state',{}).get('tasks',{})
    need(target_tid in tasks,'target task absent from public prefix')
    task=tasks[target_tid]
    need(task.get('task_kind')=='inventory' and task.get('current') is True and task.get('status')=='ready',
         'review target needs a current inventory task')
    tracks=[t for t in task.get('tracks',[]) if t.get('track_id')==target_track_id]
    need(len(tracks)==1 and tracks[0].get('current') is True,'review target must be an existing current public track')
    # The parent environment/selector validates the complete public snapshot.
    # Only the selected track is copied and checked here, avoiding repeated
    # copies of the large registered coverage table for each candidate track.
    track=public_copy(tracks[0]);uv=_pair(track['uv_m'],'public target UV');std=_pair(track['position_std_m'],'public target std')
    need(all(s>=0 for s in std),'target uncertainty must be nonnegative')
    refs=track.get('observation_refs',track.get('observations',[]))
    need(type(refs) is list and refs,'target needs an actual public detection history')
    sources=[]
    for r in refs:
        sources.append({k:identity(r.get(k),'target '+k) for k in ('observation_id','capture_root','source_id','detection_id')})
    value=dict(task_id=target_tid,track_id=target_track_id,component_id=task['component_id'],scope_ref=task['scope_ref'],
        surface_id=track['surface_id'],category=track['category'],uv_m=uv,position_std_m=std,
        base_observation_refs=sources,base_capture_roots=sorted({r['capture_root'] for r in sources}),
        base_track_status=track.get('status'),original_clue_is_not_new_review_evidence=True)
    value['target_snapshot_id']='review_target:'+json_sha256(value)
    return value


def review_template_points(target,surface):
    """Centre, axial offsets and corners; wrap u / clamp v / deduplicate."""
    u,v=_pair(target['uv_m'],'target UV');su,sv=_pair(target['position_std_m'],'target std')
    need(su>=0 and sv>=0,'nonnegative target std required')
    width=finite(surface['width_m'],'surface width',0.);height=finite(surface['height_m'],'surface height',0.)
    need(width>0 and height>0,'positive public surface dimensions required')
    periodic=surface.get('periodic_u',surface.get('kind')=='cylinder')
    need(type(periodic) is bool,'explicit surface periodicity required')
    offsets=[(0.,0.),(-3*su,0.),(3*su,0.),(0.,-3*sv),(0.,3*sv),
             (-3*su,-3*sv),(-3*su,3*sv),(3*su,-3*sv),(3*su,3*sv)]
    result=[]
    for du,dv in offsets:
        point=[(u+du)%width if periodic else min(width,max(0.,u+du)),min(height,max(0.,v+dv))]
        if point not in result:result.append(point)
    return result


def _qualified(point,minimum):
    return point['status']=='observed' and point['quality'] is not None and point['quality']>=minimum


def _check_points(value,target,surface,minimum):
    expected=review_template_points(target,surface);points=value['template_points'];centre=value['centre']
    need(type(points) is list and len(points)==len(expected),'finite review template omitted or added points')
    for row,uv in zip(points,expected):
        need(type(row) is dict and set(row)==POINT_FIELDS and row['uv_m']==uv,'review point differs from frozen public estimate template')
        need(row['status'] in GEOMETRIC_STATUSES,'unknown geometric review status')
        if row['quality'] is not None:finite(row['quality'],'review quality',0.,1.)
        need(row['status']=='observed' or row['quality'] is None,'occluded/out-of-view point cannot carry usable quality')
    need(centre==points[0],'review centre differs from first template point')
    need(type(value['template_all_qualified']) is bool and value['template_all_qualified']==all(_qualified(p,minimum) for p in points),
         'finite-template qualification declaration differs')


class InventoryReviewState:
    def __init__(self,registry,actions,surfaces,*,max_attempts_per_track=2,match_radius_m=MATCH_RADIUS_M):
        source_registry=public_copy(registry);source_actions=public_copy(actions);source_surfaces=public_copy(surfaces)
        self.registry={tid:{key:t[key] for key in ('task_id','task_kind','component_id','scope_ref','quality_min_inclusive')}
                       |dict(registered_support_required=t.get('registered_support_required',True))
                       for tid,t in source_registry.items() if t['task_kind']=='inventory'}
        action_fields=('action_id','task_id','task_kind','component_id','surface_id','node_id',
                       'camera_position_m','forward','pose_group_id','phase_costs')
        self.actions={aid:{key:a[key] for key in action_fields} for aid,a in source_actions.items() if a['task_id'] in self.registry}
        needed_surfaces={a['surface_id'] for a in self.actions.values()}
        self.surfaces={sid:{key:source_surfaces[sid][key] for key in ('surface_id','kind','width_m','height_m','periodic_u')}
                       for sid in needed_surfaces}
        need(type(max_attempts_per_track) is int and 1<=max_attempts_per_track<=3,'declared per-track review limit must be 1..3')
        self.limit=max_attempts_per_track;self.radius=finite(match_radius_m,'review match radius',0.);need(self.radius>0,'positive review radius')
        self._intents={};self._pending=None;self._targets={};self._executions={};self._captures={};self._events=[];self._conflicts=[]
        self._scheduling={tid:dict(search_requests=0,review_requests=0,last_mode=None,last_execution_id=None)
                          for tid,t in self.registry.items() if t['task_kind']=='inventory'}
        need(self._scheduling,'registered inventory tasks required')
        self._configuration=json_sha256(dict(registry=self.registry,actions=self.actions,surfaces=self.surfaces,
            max_attempts_per_track=self.limit,match_radius_m=self.radius))

    def _configuration_current(self):
        need(self._configuration==json_sha256(dict(registry=self.registry,actions=self.actions,surfaces=self.surfaces,
            max_attempts_per_track=self.limit,match_radius_m=self.radius)),'review configuration changed')

    def _target_state(self,tid,track_id):
        return self._targets.setdefault((tid,track_id),dict(task_id=tid,target_track_id=track_id,attempts=0,
            outcomes=Counter(),events=[],identity_conflicts=[],original_clue_refs=[]))

    def register_intent(self,pre_snapshot,target_tid,target_track_id,action_id,public_opportunity):
        self._configuration_current();pre=public_copy(pre_snapshot);op=public_copy(public_opportunity)
        need(target_tid in self._scheduling and action_id in self.actions,'registered inventory task/action required')
        action=self.actions[action_id];entry=self.registry[target_tid]
        need(action['task_id']==target_tid and action['task_kind']=='inventory','review action targets another task')
        target=freeze_public_target(pre,target_tid,target_track_id)
        need(target['surface_id']==action['surface_id'] and target['component_id']==entry['component_id'] and
             target['scope_ref']==entry['scope_ref'],'review estimate/action ownership differs')
        minimum=finite(entry['quality_min_inclusive'],'registered inventory quality',0.,1.)
        need(type(op) is dict and set(op)==OPPORTUNITY_FIELDS and op['schema_version']==OPPORTUNITY_VERSION,'public review opportunity schema differs')
        need(op['task_id']==target_tid and op['action_id']==action_id and op['quality_min']==minimum,'opportunity task/action/quality differs')
        _check_points(op,target,self.surfaces[target['surface_id']],minimum)
        need(_qualified(op['centre'],minimum),'review request needs nominally qualified public target centre')
        ex=pre['execution'];used=ex['requests_used'];need(type(used) is int and used>=0,'public execution prefix required')
        previous=self._targets.get((target_tid,target_track_id))
        need(previous is None or not previous['identity_conflicts'],'review target has unresolved identity conflict')
        need(previous is None or previous['attempts']<self.limit,'per-track actual review attempt limit reached')
        value=dict(schema_version=INTENT_VERSION,episode_id=identity(pre['episode_id'],'episode'),
            pre_snapshot_id=pre.get('snapshot_id',json_sha256(pre)),pre_elapsed_s=finite(ex['elapsed_s'],'pre-execution time',0.),
            pre_task_accepted_observation_ids=list(pre['typed_state']['tasks'][target_tid].get('accepted_observation_ids',[])),expected_step_index=used+1,
            task_id=target_tid,target_track_id=target_track_id,action_id=action_id,source_id='visual_0',
            target_snapshot_id=target['target_snapshot_id'],target_snapshot=target,nominal_opportunity=op,
            max_attempts_per_track=self.limit,match_radius_m=self.radius,
            purpose='new-observation candidate support/counter-evidence, not calibrated confirmation')
        value['intent_id']='inventory_review_intent:'+json_sha256(value);iid=value['intent_id']
        if self._pending is not None:
            need(self._pending==iid,'another review intent is pending; consume or cancel it before a new request')
            return public_copy(self._intents[iid]['intent'])
        need(iid not in self._intents,'an already finalized intent cannot be registered again')
        self._intents[iid]=dict(intent=value,status='registered');self._pending=iid
        state=self._target_state(target_tid,target_track_id)
        if not state['original_clue_refs']:state['original_clue_refs']=public_copy(target['base_observation_refs'])
        return public_copy(value)

    def cancel_intent(self,intent_id,reason='execution_not_started'):
        need(intent_id in self._intents and self._pending==intent_id,'only a pending unexecuted intent may be cancelled')
        self._intents[intent_id].update(status='cancelled',cancel_reason=identity(reason,'cancellation reason'))
        self._pending=None
        return dict(status='cancelled',intent_id=intent_id,actual_attempt_added=False,new_evidence=False)

    def _execution(self,step,post,*,intent=None):
        need(type(step) is dict and type(step.get('execution')) is dict,'actual executed step required')
        ex=step['execution'];tid=ex['task_id'];aid=ex['action_id']
        need(aid in self.actions and self.actions[aid]['task_id']==tid and ex['task_kind']=='inventory','actual inventory execution/action binding differs')
        identity(ex['id'],'actual execution');need(type(ex['step_index']) is int and ex['step_index']>=1,'actual execution index required')
        need(post['episode_id']==ex['episode_id'] and post['execution']['requests_used']==ex['step_index'],
             'post-state is not the immediate actual execution prefix')
        need(abs(finite(post['execution']['elapsed_s'],'post paid time')-finite(ex['cumulative_s'],'execution paid time'))<=1e-9,'post/execution cost binding differs')
        costs=ex.get('cost_s');phases=self.actions[aid]['phase_costs']
        need(type(costs) is dict and set(costs)=={'request_checks','movement','preparation','acquisition','processing'},'complete actual phase account required')
        need(all(finite(v,'paid phase',0.)>=0 for v in costs.values()),'negative actual payment')
        need(abs(math.fsum(costs.values())-finite(ex['elapsed_s'],'actual request time',0.))<=1e-9,'paid phases differ from actual request time')
        need(all(costs[k] in (0.,phases[k]) for k in phases),'fixed phase charge differs from the registered action')
        need(type(ex.get('acquisition_success')) is bool and type(ex.get('processing_completed')) is bool,'explicit actual acquisition/processing flags required')
        pose=ex.get('nominal_camera_pose',{})
        need(pose.get('position_m')==self.actions[aid]['camera_position_m'] and pose.get('forward')==self.actions[aid]['forward'],
             'actual execution nominal pose differs from registered review action')
        if ex.get('acquisition_success') or ex.get('processing_completed'):
            need(all(costs[k]==phases[k] for k in ('request_checks','preparation','acquisition')),'capture success lacks paid preceding phases')
        if ex.get('processing_completed'):need(costs['processing']==phases['processing'],'completed processing was not paid')
        acq=step.get('acquisition')
        if acq is not None:
            need(all(costs[k]==phases[k] for k in ('request_checks','preparation','acquisition')),'actual capture record lacks paid acquisition stages')
            need(acq.get('status') in ('captured','failed') and ex['acquisition_success']==(acq['status']=='captured'),'capture result and execution flags differ')
            need(acq.get('pose',{}).get('position')==self.actions[aid]['camera_position_m'] and
                 acq.get('pose',{}).get('forward')==self.actions[aid]['forward'],'actual capture pose differs from the intended registered action')
        else:need(not ex['acquisition_success'] and not ex['processing_completed'],'success/processing without an actual capture')
        if intent is not None:
            need(ex['episode_id']==intent['episode_id'] and ex['step_index']==intent['expected_step_index'] and
                 tid==intent['task_id'] and aid==intent['action_id'],'executed action differs from registered review intent')
            need(step.get('request_intent')==intent,'public step omitted or changed the registered review intention')
            need(abs(ex['cumulative_s']-intent['pre_elapsed_s']-ex['elapsed_s'])<=1e-9,'review payment does not extend its frozen pre-prefix')
        return ex

    def consume(self,intent_id,executed_step,post_snapshot):
        self._configuration_current();need(intent_id in self._intents,'unregistered review intent')
        item=self._intents[intent_id];intent=item['intent'];step=public_copy(executed_step);post=public_copy(post_snapshot)
        signature=json_sha256({key:step.get(key) for key in EXECUTION_SIGNATURE_FIELDS})
        if item['status']=='consumed':
            if item['signature']==signature:return dict(status='duplicate',intent_id=intent_id,new_evidence=False,actual_attempt_added=False)
            state=self._target_state(intent['task_id'],intent['target_track_id'])
            conflict=dict(intent_id=intent_id,reason='consumed_execution_content_changed',incoming_sha256=signature)
            state['identity_conflicts'].append(conflict);self._conflicts.append(conflict)
            return dict(status='conflict',intent_id=intent_id,new_evidence=False,actual_attempt_added=False)
        need(item['status']=='registered' and self._pending==intent_id,'review intent is not pending')
        ex=self._execution(step,post,intent=intent);need(ex['id'] not in self._executions,'one executed request cannot count as several review attempts')
        target=intent['target_snapshot'];tid=intent['task_id'];state=self._target_state(tid,intent['target_track_id'])
        meta=step.get('review_observability')
        need(type(meta) is dict and set(meta)==OBSERVABILITY_FIELDS and meta['schema_version']==OBSERVABILITY_VERSION,'actual review-observability schema differs')
        for key in ('intent_id','target_snapshot_id','task_id','action_id'):
            need(meta[key]==intent[key],'actual review-observability target binding differs: '+key)
        need(meta['quality_min']==self.registry[tid]['quality_min_inclusive'],'actual review quality contract changed')
        need(meta['status'] in ('available','unavailable'),'review observability must explicitly state availability')
        acq=step.get('acquisition');observations=step.get('observations',[])
        need(type(observations) is list and len(observations)<=1,'one current observation at most for a review request')
        obs=observations[0] if observations else None
        complete=(ex.get('acquisition_success') is True and ex.get('processing_completed') is True and
                  isinstance(acq,dict) and acq.get('status')=='captured' and obs is not None)
        expected=dict(execution_id=ex['id'],capture_root=None if acq is None else acq['id'],
            processing_id=None if obs is None else obs['processing_id'],source_id=None if obs is None else obs['source_id'])
        for key,value in expected.items():
            need(meta[key]==value or (meta['status']=='unavailable' and meta[key] is None),'actual review source binding differs: '+key)
        if acq is not None:
            need(acq['execution_ref']==ex['id'] and acq['task_id']==tid,'actual capture is bound to another execution/task')
            need(acq['id'] not in self._captures and acq['id'] not in target['base_capture_roots'],'review must use a new actual capture root')
        if obs is not None:
            need(obs['schema_version']=='h5.mixed_observation.v1' and obs['task_kind']=='inventory' and obs['status']=='completed',
                 'review requires the actual completed inventory observation')
            need(obs['task_id']==tid and obs['component_id']==target['component_id'] and obs['scope_ref']==target['scope_ref'] and
                 obs['execution_id']==ex['id'] and obs['capture_root']==expected['capture_root'] and obs['source_id']==intent['source_id'],
                 'review observation belongs to another source/task')
            need(obs['processing_profile']==ex['processing_profile'],'review processor differs from actual execution')
            need(obs['id'] not in intent['pre_task_accepted_observation_ids'],'an old observation cannot become new review evidence')
        if meta['status']=='available':
            need(complete,'failed or unfinished processing cannot supply actual review observability')
            _check_points(meta,target,self.surfaces[target['surface_id']],meta['quality_min'])
        else:
            need(meta['centre'] is None and meta['template_points']==[] and meta['template_all_qualified'] is False,
                 'unavailable review observability cannot retain nominal/imagined quality')
        outcome='unknown';reason='execution_or_processing_unavailable';nearby=[];linked=[]
        task_state=post.get('typed_state',{}).get('tasks',{}).get(tid)
        admitted=(complete and isinstance(task_state,dict) and task_state.get('current') is True and
            task_state.get('status')=='ready' and obs['id'] in task_state.get('accepted_observation_ids',[]) and
            obs['id'] in post.get('factual_projection',{}).get('accepted_observation_ids',[]))
        if complete and not admitted:reason='post_state_or_actual_source_not_current'
        elif admitted and meta['status']=='unavailable':reason='actual_observability_unavailable'
        elif admitted and not _qualified(meta['centre'],meta['quality_min']):reason='actual_target_centre_not_qualified'
        elif admitted:
            surface=self.surfaces[target['surface_id']];su,sv=target['position_std_m'];tu,tv=target['uv_m']
            for d in obs['detections']:
                if d['surface_id']!=target['surface_id']:continue
                du=abs(d['uv_m'][0]-tu)
                if surface.get('periodic_u',surface.get('kind')=='cylinder'):
                    du%=surface['width_m'];du=min(du,surface['width_m']-du)
                in_box=du<=3*su+1e-12 and abs(d['uv_m'][1]-tv)<=3*sv+1e-12
                if in_box or surface_distance(surface,target['uv_m'],d['uv_m'])<=self.radius+1e-12:nearby.append(d)
            matches=[t for t in task_state.get('tracks',[]) if t['track_id']==intent['target_track_id']]
            if len(matches)==1:
                refs=matches[0].get('observation_refs',matches[0].get('observations',[]))
                linked=[r['detection_id'] for r in refs if r['observation_id']==obs['id'] and r['capture_root']==obs['capture_root']]
            exact=[d for d in nearby if d['category']==target['category'] and
                   surface_distance(surface,target['uv_m'],d['uv_m'])<=self.radius+1e-12]
            if len(nearby)==len(exact)==1 and linked==[exact[0]['id']]:outcome='support';reason='unique_same_category_detection_linked_to_preexisting_track'
            elif nearby:reason='nearby_detection_or_track_association_ambiguous'
            elif not meta['template_all_qualified']:reason='finite_uncertainty_template_not_fully_qualified'
            elif self.registry[tid].get('registered_support_required',True) and not any(c['status']=='observed' for c in obs['coverage']):
                reason='registered_support_requirement_not_met'
            elif len(matches)!=1:reason='preexisting_target_missing_from_post_state'
            else:outcome='refutation';reason='no_nearby_detection_after_qualified_finite_template_review'
        event=dict(intent_id=intent_id,task_id=tid,target_track_id=intent['target_track_id'],action_id=intent['action_id'],
            target_snapshot_id=intent['target_snapshot_id'],execution_id=ex['id'],step_index=ex['step_index'],
            capture_root=expected['capture_root'],observation_id=None if obs is None else obs['id'],
            processing_id=expected['processing_id'],source_id=expected['source_id'],outcome=outcome,reason=reason,
            actual_attempt_added=True,new_evidence=outcome in ('support','refutation'),
            new_target_presence_evidence=outcome in ('support','refutation'),actual_observation_admitted=admitted,
            nearby_detection_ids=[d['id'] for d in nearby],post_track_linked_detection_ids=linked,
            observation_sha256=None if obs is None else json_sha256(obs),
            actual_observability=meta,independent_evidence_assumed=False,base_track_deleted=False,
            calibrated_existence_probability=None,engineering_confirmation_assessed=False)
        state['attempts']+=1;state['outcomes'][outcome]+=1;state['events'].append(event);self._events.append(event)
        self._executions[ex['id']]=dict(mode='review',task_id=tid,intent_id=intent_id)
        if acq is not None:self._captures[acq['id']]=intent_id
        schedule=self._scheduling[tid];schedule['review_requests']+=1;schedule.update(last_mode='review',last_execution_id=ex['id'])
        item.update(status='consumed',signature=signature);self._pending=None
        return public_copy(dict(event,status='recorded',actual_observability=None))

    def record_search_execution(self,executed_step,post_snapshot):
        self._configuration_current();step=public_copy(executed_step);post=public_copy(post_snapshot)
        ex=step['execution']
        if ex.get('task_kind')!='inventory':return dict(status='outside_inventory',actual_attempt_added=False)
        need(self._pending is None,'pending review cannot be relabeled as search')
        self._execution(step,post)
        need(step.get('request_intent') is None,'a review intention cannot be counted as search')
        if ex['id'] in self._executions:
            need(self._executions[ex['id']]['mode']=='search','executed request was already a review')
            return dict(status='duplicate',actual_attempt_added=False)
        self._executions[ex['id']]=dict(mode='search',task_id=ex['task_id'])
        schedule=self._scheduling[ex['task_id']];schedule['search_requests']+=1;schedule.update(last_mode='search',last_execution_id=ex['id'])
        return dict(status='recorded_search',actual_attempt_added=True,charged_cost_s=0.)

    def snapshot(self):
        self._configuration_current();tasks={tid:dict(schedule,preferred_next_mode='review' if schedule['last_mode']=='search' else 'search',candidates={})
                                            for tid,schedule in self._scheduling.items()}
        for (tid,track_id),state in sorted(self._targets.items()):
            counts=state['outcomes'];status=('conflict' if state['identity_conflicts'] or (counts['support'] and counts['refutation']) else
                'support' if counts['support'] else 'refutation' if counts['refutation'] else 'unknown')
            tasks[tid]['candidates'][track_id]=dict(target_track_id=track_id,review_evidence_status=status,
                current=not state['identity_conflicts'],actual_review_attempts=state['attempts'],
                remaining_reference_attempts=max(0,self.limit-state['attempts']),outcome_counts=dict(counts),
                original_clue_refs=public_copy(state['original_clue_refs']),
                review_event_refs=[{k:e[k] for k in ('intent_id','execution_id','capture_root','observation_id','outcome','reason')} for e in state['events']],
                identity_conflicts=public_copy(state['identity_conflicts']),
                existence_confirmed=False,candidate_rejected_or_deleted=False,calibrated_existence_probability=None,
                review_limit_reached_unresolved=state['attempts']>=self.limit)
        return public_copy(dict(schema_version=VERSION,tasks=tasks,pending_intent_id=self._pending,
            max_attempts_per_track=self.limit,match_radius_m=self.radius,
            finite_template_std_multiplier=TEMPLATE_STD_MULTIPLIER,template_is_not_continuous_or_probability_guarantee=True,
            original_clue_is_not_new_review_evidence=True,independent_evidence_assumed=False,
            full_task_complete=False,engineering_confirmation_assessed=False,costs_charged_by_sidecar=False))

    def audit(self):
        return public_copy(dict(schema_version=VERSION+'.audit',configuration_sha256=self._configuration,
            intents=self._intents,events=self._events,identity_conflicts=self._conflicts,execution_modes=self._executions,
            snapshot=self.snapshot(),audit_records_are_not_additional_evidence=True))
