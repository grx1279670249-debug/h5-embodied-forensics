"""Source audit plus production-sidecar replay for inventory review episodes.

This module independently reconstructs the public target, finite uncertainty
template, actual capture/processing references and outcome semantics. It also
replays InventoryReviewState for complete audit-record agreement. That replay
is not a second existence-confidence model. Optional pure geometry callbacks
recompute nominal and actually occluded target qualities, without a world.
The ordinary three-track physical/evidence evaluator remains separately required.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import hashlib,json,math

from forensics.state.h5_inventory_review import InventoryReviewState

VERSION='h5.inventory_review_evaluation.v1'
_POINT_FIELDS={'uv_m','status','quality'}
_OP_FIELDS={'schema_version','task_id','action_id','quality_min','centre','template_points','template_all_qualified'}
_META_FIELDS=_OP_FIELDS|{'intent_id','target_snapshot_id','execution_id','capture_root','processing_id','source_id','status'}
_PRIVATE_KEYS={'truth','truth_id','truth_ids','global_seed','global_world_seed','component_seed','seed',
               'eligible_truth_ids','instance_draws','detection_bindings','fixed_bias','is_false_positive'}
_SIGNATURE_FIELDS=('execution','acquisition','observations','reports','request_intent','review_observability')
_COST_FIELDS={'request_checks','movement','preparation','acquisition','processing'}


class ReviewEvaluationError(ValueError):pass


def _need(condition,message):
    if not condition:raise ReviewEvaluationError(message)


def _number(value,label,minimum=None,maximum=None):
    _need(type(value) in (int,float) and math.isfinite(value),label+': finite number required')
    _need(minimum is None or value>=minimum,label+': below bound')
    _need(maximum is None or value<=maximum,label+': above bound')
    return float(value)


def _sha(value):
    return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()


def _identifier(value,label):
    _need(type(value) is str and bool(value) and value.strip()==value,label+': identifier required')
    return value


def _public(value):
    if isinstance(value,dict):
        _need(not(set(value)&_PRIVATE_KEYS),'private evaluator field in public review record')
        for item in value.values():_public(item)
    elif isinstance(value,list):
        for item in value:_public(item)


def _surface(surface):
    width=_number(surface['width_m'],'surface width',0.);height=_number(surface['height_m'],'surface height',0.)
    _need(width>0 and height>0 and surface.get('kind') in ('plane','cylinder'),'registered review surface required')
    periodic=surface.get('periodic_u',surface['kind']=='cylinder')
    _need(type(periodic) is bool and periodic==(surface['kind']=='cylinder'),'surface periodicity differs from geometry')
    return width,height,periodic


def _target_from_prefix(pre,tid,track_id):
    _need(pre.get('current') is True,'review began from a noncurrent public prefix')
    task=pre.get('typed_state',{}).get('tasks',{}).get(tid)
    _need(isinstance(task,dict) and task.get('task_kind')=='inventory' and task.get('current') is True and task.get('status')=='ready',
          'review target task is unavailable in its actual decision prefix')
    rows=[r for r in task.get('tracks',[]) if r.get('track_id')==track_id]
    _need(len(rows)==1 and rows[0].get('current') is True,'review targeted an absent, future or noncurrent track')
    track=rows[0];uv=track.get('uv_m');std=track.get('position_std_m')
    _need(type(uv) is list and type(std) is list and len(uv)==len(std)==2,'target location/uncertainty pair required')
    uv=[_number(x,'target coordinate') for x in uv];std=[_number(x,'target std',0.) for x in std]
    refs=track.get('observation_refs',track.get('observations',[]))
    _need(type(refs) is list and refs,'target has no actual pre-review detection history')
    sources=[{k:_identifier(r.get(k),'target '+k) for k in ('observation_id','capture_root','source_id','detection_id')} for r in refs]
    expected=dict(task_id=tid,track_id=track_id,component_id=task['component_id'],scope_ref=task['scope_ref'],
        surface_id=track['surface_id'],category=track['category'],uv_m=uv,position_std_m=std,
        base_observation_refs=sources,base_capture_roots=sorted({r['capture_root'] for r in sources}),
        base_track_status=track.get('status'),original_clue_is_not_new_review_evidence=True)
    expected['target_snapshot_id']='review_target:'+_sha(expected)
    return expected


def _template(target,surface):
    """Independent nine-point stencil construction; no producer helper call."""
    width,height,periodic=_surface(surface);u,v=target['uv_m'];su,sv=target['position_std_m']
    _need(0<=u<=width and 0<=v<=height,'pre-review estimate lies outside its registered surface')
    offsets=((0.,0.),(-3*su,0.),(3*su,0.),(0.,-3*sv),(0.,3*sv),
             (-3*su,-3*sv),(-3*su,3*sv),(3*su,-3*sv),(3*su,3*sv))
    result=[]
    for x,y in offsets:
        point=[(u+x)%width if periodic else min(width,max(0.,u+x)),min(height,max(0.,v+y))]
        if point not in result:result.append(point)
    return result


def _qualified(row,threshold):
    return row['status']=='observed' and row['quality'] is not None and row['quality']>=threshold


def _points(record,target,surface,threshold,geometry=None,action_id=None,occluders=()):
    expected=_template(target,surface);rows=record['template_points']
    _need(type(rows) is list and len(rows)==len(expected),'finite review template dropped or added coordinates')
    for row,uv in zip(rows,expected):
        _need(type(row) is dict and set(row)==_POINT_FIELDS and row['uv_m']==uv,'review template changed the public target estimate')
        _need(row['status'] in ('observed','out_of_view','occluded'),'unknown target geometric status')
        if row['quality'] is not None:_number(row['quality'],'target geometric quality',0.,1.)
        _need(row['status']=='observed' or row['quality'] is None,'unseen target retained an observed quality')
        if geometry is not None:
            status,q=geometry.inventory_point_quality(action_id,uv,occluders)
            _need(status==row['status'],'review target visibility differs from actual geometry')
            if q is None:_need(row['quality'] is None,'actual geometry has no quality for this point')
            else:_need(row['quality'] is not None and abs(q-row['quality'])<=1e-12,'review target quality differs from actual geometry')
    _need(record['centre']==rows[0],'review centre differs from its first template coordinate')
    _need(type(record['template_all_qualified']) is bool and record['template_all_qualified']==all(_qualified(r,threshold) for r in rows),
          'review finite-template eligibility differs from the actual recorded qualities')


def _distance(surface,left,right):
    width,_,periodic=_surface(surface);du=abs(left[0]-right[0])
    if periodic:du=min(du%width,width-du%width)
    return math.hypot(du,left[1]-right[1])


def _intent(intent,pre,task,index,geometry):
    _public(intent);tid=intent.get('task_id');track=intent.get('target_track_id');aid=intent.get('action_id')
    _need(tid in task['registry'] and aid in task['actions'],'review task/action outside registered catalog')
    entry=task['registry'][tid];action=task['actions'][aid]
    _need(entry['task_kind']==action['task_kind']=='inventory' and action['task_id']==tid,'review changed task ownership')
    target=_target_from_prefix(pre,tid,track);surface=task['surfaces'][target['surface_id']]
    _need(target['surface_id']==action['surface_id'] and target['component_id']==entry['component_id'] and target['scope_ref']==entry['scope_ref'],
          'review target/action surface or component differs')
    _need(intent.get('schema_version')=='h5.inventory_review_intent.v1' and intent.get('episode_id')==pre['episode_id'],
          'review intent episode/schema differs')
    _need(intent.get('pre_snapshot_id')==pre.get('snapshot_id',_sha(pre)) and intent.get('expected_step_index')==index and
          pre['execution']['requests_used']==index-1,'review intent refers to a different actual prefix')
    _need(intent.get('pre_elapsed_s')==pre['execution']['elapsed_s'] and
          intent.get('pre_task_accepted_observation_ids')==pre['typed_state']['tasks'][tid].get('accepted_observation_ids',[]),
          'review pre-time or pre-existing observations differ')
    _need(intent.get('target_snapshot')==target and intent.get('target_snapshot_id')==target['target_snapshot_id'],
          'review target was replaced with a future/private estimate')
    _need(intent.get('source_id')=='visual_0','review changed physical source')
    contract=task['candidate_review_contract']
    _need(intent.get('max_attempts_per_track')==contract['max_attempts_per_track'] and intent.get('match_radius_m')==contract['match_radius_m'],
          'review limits or association radius changed')
    _need(intent.get('intent_id')=='inventory_review_intent:'+_sha({k:v for k,v in intent.items() if k!='intent_id'}),'review intent hash differs')
    op=intent.get('nominal_opportunity');threshold=entry['quality_min_inclusive']
    _need(type(op) is dict and set(op)==_OP_FIELDS and op['schema_version']=='h5.inventory_review_opportunity.v1',
          'review nominal opportunity schema differs')
    _need(op['task_id']==tid and op['action_id']==aid and op['quality_min']==threshold,'review nominal opportunity task/action/gate differs')
    _points(op,target,surface,threshold,geometry,aid)
    _need(_qualified(op['centre'],threshold),'nominal review target centre was not qualified')
    return target,entry,action,surface


def _actual_outcome(step,post,intent,target,entry,action,surface,seen_captures,geometry,geo_record):
    ex=step['execution'];obs_batch=step.get('observations');acq=step.get('acquisition');meta=step.get('review_observability')
    _need(type(meta) is dict and set(meta)==_META_FIELDS and meta['schema_version']=='h5.inventory_review_observability.v1',
          'actual review observability schema differs')
    _public(meta)
    for key in ('intent_id','target_snapshot_id','task_id','action_id'):_need(meta[key]==intent[key],'actual review target binding differs')
    _need(meta['quality_min']==entry['quality_min_inclusive'] and meta['status'] in ('available','unavailable'),'actual review gate/status differs')
    _need(type(obs_batch) is list and len(obs_batch)<=1,'review must have at most one actual typed observation')
    obs=obs_batch[0] if obs_batch else None
    _need(ex['task_id']==intent['task_id'] and ex['action_id']==intent['action_id'] and ex['task_kind']=='inventory' and
          ex['step_index']==intent['expected_step_index'] and ex['episode_id']==intent['episode_id'],'actual execution differs from review intention')
    _need(post['episode_id']==ex['episode_id'] and post['execution']['requests_used']==ex['step_index'] and
          abs(post['execution']['elapsed_s']-ex['cumulative_s'])<=1e-9,'review post-state is not the actual execution prefix')
    costs=ex['cost_s'];phases=action['phase_costs']
    _need(set(costs)==_COST_FIELDS and all(_number(v,'paid review phase',0.)>=0 for v in costs.values()),'invalid review phase account')
    _need(abs(math.fsum(costs.values())-ex['elapsed_s'])<=1e-9 and
          abs(intent['pre_elapsed_s']+ex['elapsed_s']-ex['cumulative_s'])<=1e-9,'review payment does not extend its pre-prefix')
    _need(all(costs[k] in (0.,phases[k]) for k in phases),'review charged a partial or fictitious fixed phase')
    _need(ex['nominal_camera_pose']==dict(position_m=action['camera_position_m'],forward=action['forward']),
          'review nominal pose differs from registered action')
    _need(type(ex.get('acquisition_success')) is bool and type(ex.get('processing_completed')) is bool,'actual review phase flags required')
    if acq is None:
        _need(not ex['acquisition_success'] and not ex['processing_completed'] and obs is None,'review evidence has no actual capture')
    else:
        _need(acq['execution_ref']==ex['id'] and acq['task_id']==intent['task_id'] and acq['id']==ex['id']+':capture',
              'review capture belongs to another executed action')
        _need(ex.get('actual_node')==action['node_id'],'review captured before reaching its registered destination')
        if 'platform_position_m' in action:
            _need(ex.get('actual_position_m')==action['platform_position_m'],'review capture position differs from actual paid endpoint')
        _need(acq['id'] not in seen_captures and acq['id'] not in target['base_capture_roots'],'review reused an earlier physical capture')
        _need(acq['pose'].get('position')==action['camera_position_m'] and acq['pose'].get('forward')==action['forward'],
              'actual review capture pose differs')
        _need(acq['status'] in ('captured','failed') and ex['acquisition_success']==(acq['status']=='captured'),'review acquisition result differs')
        _need(all(costs[k]==phases[k] for k in ('request_checks','preparation','acquisition')),'review capture lacks actual phase payment')
    if ex['processing_completed']:
        _need(ex['acquisition_success'] and costs['processing']==phases['processing'] and obs is not None,'review processing was not actually completed and paid')
    if obs is not None:
        _need(ex['processing_completed'] and obs['schema_version']=='h5.mixed_observation.v1' and obs['status']=='completed' and
              obs['task_kind']=='inventory' and obs['task_id']==intent['task_id'] and obs['component_id']==target['component_id'] and
              obs['scope_ref']==target['scope_ref'],'review observation differs from actual target task/processing')
        _need(obs['execution_id']==ex['id'] and obs['capture_root']==acq['id'] and obs['processing_id']==acq['id']+':processing' and
              obs['source_id']==intent['source_id'] and obs['processing_profile']==ex['processing_profile'],'review observation source changed')
        _need(obs['id'] not in intent['pre_task_accepted_observation_ids'],'review republished an old accepted observation')
    expected_source=dict(execution_id=ex['id'],capture_root=None if acq is None else acq['id'],
        processing_id=None if obs is None else obs['processing_id'],source_id=None if obs is None else obs['source_id'])
    _need(all(meta[k]==v for k,v in expected_source.items()),'actual observability does not identify the real physical source')
    complete=bool(ex['acquisition_success'] and ex['processing_completed'] and acq is not None and acq['status']=='captured' and obs is not None)
    if geometry is not None:
        _need(isinstance(geo_record,dict) and all(geo_record[k]==intent[k] for k in ('intent_id','action_id','target_snapshot_id')) and
              geo_record['execution_id']==ex['id'],'private actual-geometry record targets another review')
        _need(geo_record.get('actual_observability')==meta and geo_record.get('observability_sha256')==_sha(meta),
              'private actual-geometry source differs from published observability')
        _need(type(geo_record.get('occluders')) is list,'actual review occluders must be explicit')
    if meta['status']=='available':
        _need(complete,'unfinished or failed review fabricated actual observability')
        _points(meta,target,surface,meta['quality_min'],geometry,action['action_id'],() if geometry is None else geo_record['occluders'])
    else:_need(meta['centre'] is None and meta['template_points']==[] and meta['template_all_qualified'] is False,
               'unavailable review contains nominal/imagined actual qualities')
    task_state=post.get('typed_state',{}).get('tasks',{}).get(intent['task_id'])
    admitted=bool(complete and isinstance(task_state,dict) and task_state.get('current') is True and task_state.get('status')=='ready' and
        obs['id'] in task_state.get('accepted_observation_ids',[]) and obs['id'] in post.get('factual_projection',{}).get('accepted_observation_ids',[]))
    outcome='unknown';reason='execution_or_processing_unavailable';nearby=[];linked=[]
    if complete and not admitted:reason='post_state_or_actual_source_not_current'
    elif admitted and meta['status']=='unavailable':reason='actual_observability_unavailable'
    elif admitted and not _qualified(meta['centre'],meta['quality_min']):reason='actual_target_centre_not_qualified'
    elif admitted:
        width,_,periodic=_surface(surface);u,v=target['uv_m'];su,sv=target['position_std_m'];radius=intent['match_radius_m']
        for detection in obs['detections']:
            if detection['surface_id']!=target['surface_id']:continue
            du=abs(detection['uv_m'][0]-u)
            if periodic:du=min(du%width,width-du%width)
            if (du<=3*su+1e-12 and abs(detection['uv_m'][1]-v)<=3*sv+1e-12) or _distance(surface,target['uv_m'],detection['uv_m'])<=radius+1e-12:
                nearby.append(detection)
        tracks=[t for t in task_state.get('tracks',[]) if t['track_id']==intent['target_track_id']]
        if len(tracks)==1:
            linked=[r['detection_id'] for r in tracks[0].get('observation_refs',tracks[0].get('observations',[]))
                    if r['observation_id']==obs['id'] and r['capture_root']==obs['capture_root']]
        exact=[d for d in nearby if d['category']==target['category'] and _distance(surface,target['uv_m'],d['uv_m'])<=radius+1e-12]
        if len(nearby)==len(exact)==1 and linked==[exact[0]['id']]:outcome='support';reason='unique_same_category_detection_linked_to_preexisting_track'
        elif nearby:reason='nearby_detection_or_track_association_ambiguous'
        elif not meta['template_all_qualified']:reason='finite_uncertainty_template_not_fully_qualified'
        elif entry.get('registered_support_required',True) and not any(c['status']=='observed' for c in obs['coverage']):reason='registered_support_requirement_not_met'
        elif len(tracks)!=1:reason='preexisting_target_missing_from_post_state'
        else:outcome='refutation';reason='no_nearby_detection_after_qualified_finite_template_review'
    receipt=step.get('review_receipt')
    _need(isinstance(receipt,dict),'actual review omitted its sidecar receipt')
    expected=dict(intent_id=intent['intent_id'],task_id=intent['task_id'],target_track_id=intent['target_track_id'],
        action_id=intent['action_id'],target_snapshot_id=intent['target_snapshot_id'],execution_id=ex['id'],step_index=ex['step_index'],
        capture_root=expected_source['capture_root'],observation_id=None if obs is None else obs['id'],processing_id=expected_source['processing_id'],
        source_id=expected_source['source_id'],outcome=outcome,reason=reason,actual_attempt_added=True,
        new_evidence=outcome in ('support','refutation'),new_target_presence_evidence=outcome in ('support','refutation'),
        actual_observation_admitted=admitted,nearby_detection_ids=[d['id'] for d in nearby],post_track_linked_detection_ids=linked,
        observation_sha256=None if obs is None else _sha(obs),actual_observability=None,independent_evidence_assumed=False,
        base_track_deleted=False,calibrated_existence_probability=None,engineering_confirmation_assessed=False,status='recorded')
    _need(all(receipt.get(k)==v for k,v in expected.items()),'review receipt differs from independently checked evidence outcome')
    return dict(execution_id=ex['id'],task_id=intent['task_id'],target_track_id=intent['target_track_id'],outcome=outcome,reason=reason,
        actual_observation_admitted=admitted,centre_qualified=meta['status']=='available' and _qualified(meta['centre'],meta['quality_min']),
        template_all_qualified=meta['template_all_qualified'],cost_s=ex['elapsed_s'])


def score_review_episode(public,review_audit,*,geometry=None,geometry_audits=None):
    """Audit the review sidecar; call base three-track evaluation separately."""
    _need(public.get('run_status')=='PASS','review audit requires a technically completed public tape')
    _need((geometry is None)==(geometry_audits is None),'geometry replay needs both geometry and actual occluder records')
    task=public['start']['task'];initial=public['start']['snapshot'];actions=public['actions'];end=public['end']['snapshot']
    contract=task['candidate_review_contract'];limit=contract['max_attempts_per_track'];radius=contract['match_radius_m']
    _need(type(limit) is int and 1<=limit<=2,'this review package permits at most two actual attempts per track')
    _number(radius,'review matching radius',0.);_need(radius>0 and contract['finite_template_std_multiplier']==3.,'review stencil/association contract differs')
    if geometry is not None and 'geometry_catalog_sha256' in task:
        _need(geometry.public_catalog()['catalog_sha256']==task['geometry_catalog_sha256'],'review geometry differs from actual task catalog')
    replay=InventoryReviewState(task['registry'],task['actions'],task['surfaces'],max_attempts_per_track=limit,match_radius_m=radius)
    _need(initial['review_state']==replay.snapshot(),'initial review sidecar is not empty/current')
    geo_by_execution={}
    if geometry_audits is not None:
        _need(type(geometry_audits) is list,'actual review geometry audit list required')
        geo_by_execution={r['execution_id']:r for r in geometry_audits}
        _need(len(geo_by_execution)==len(geometry_audits),'duplicate actual review geometry record')
    previous=initial;seen_executions=set();seen_captures=set();seen_intents=set();attempts=Counter();details=[];counts=Counter();review_ids=set()
    external=public.get('external_events',[]);cursor=0
    def external_prefix(prefix,state):
        nonlocal cursor
        while cursor<len(external) and external[cursor]['after_step']==prefix:
            event=external[cursor]
            _need(event['before_snapshot_id']==state['snapshot_id'] and event['added_cost_s']==0.,'external event changed the physical review prefix')
            _need(event['snapshot']['review_state']==replay.snapshot(),'external base delivery rewrote review history')
            state=event['snapshot'];cursor+=1
        return state
    previous=external_prefix(0,previous)
    for index,step in enumerate(actions,1):
        ex=step['execution'];post=step['snapshot'];aid=ex['action_id'];tid=ex['task_id'];intent=step.get('request_intent')
        _need(ex['step_index']==index and ex['id'] not in seen_executions and aid in task['actions'],'review tape execution identity/order differs')
        seen_executions.add(ex['id']);_need(post['execution']['requests_used']==index,'review post-state prefix differs')
        _need(previous['review_state']==replay.snapshot(),'review decision prefix silently changed sidecar history')
        if intent is not None:
            target,entry,action,surface=_intent(intent,previous,task,index,geometry)
            _need(intent['intent_id'] not in seen_intents,'one registered review intent was executed twice')
            seen_intents.add(intent['intent_id']);key=(tid,intent['target_track_id']);attempts[key]+=1
            _need(attempts[key]<=limit,'actual per-track review attempt limit exceeded')
            checked=_actual_outcome(step,post,intent,target,entry,action,surface,seen_captures,geometry,geo_by_execution.get(ex['id']))
            expected_intent=replay.register_intent(previous,tid,intent['target_track_id'],aid,intent['nominal_opportunity'])
            _need(expected_intent==intent,'production sidecar re-created a different intent from the archived public prefix')
            receipt=replay.consume(intent['intent_id'],step,post)
            _need(receipt==step['review_receipt'],'production sidecar receipt replay differs')
            details.append(checked);counts[checked['outcome']]+=1;review_ids.add(ex['id'])
        elif ex['task_kind']=='inventory':
            _need(step.get('review_observability') is None,'search step fabricated review target qualification')
            _need(replay.record_search_execution(step,post)==step.get('review_receipt'),'inventory search counter/receipt differs')
        else:
            _need(step.get('review_observability') is None and step.get('review_receipt') is None,'noninventory step fabricated review evidence')
        _need(post['review_state']==replay.snapshot(),'published review state differs after the actual executed request')
        if step.get('acquisition') is not None:
            capture=step['acquisition']['id'];_need(capture not in seen_captures,'physical capture identity reused');seen_captures.add(capture)
        previous=external_prefix(index,post)
    _need(cursor==len(external),'unprocessed external review-prefix event')
    _need(end['review_state']==replay.snapshot() and end['review_state']['pending_intent_id'] is None,'ending changed or left an unresolved unexecuted review intent')
    _need(replay.audit()==review_audit,'retained review intents/events/signatures differ from complete production replay')
    if geometry is not None:_need(set(geo_by_execution)==review_ids,'actual review geometry audits omitted or added executions')
    _need(not review_audit['identity_conflicts'],'complete episode contains unrecorded identity-conflict control deliveries')
    terminal=replay.snapshot();blocked=[tid for tid,t in end['typed_state']['tasks'].items() if t['task_kind']=='inventory' and not t['current']]
    return dict(schema_version=VERSION,status='PASS',episode_id=public['episode_id'],review_requests=len(details),
        search_requests=sum(t['search_requests'] for t in terminal['tasks'].values()),outcome_counts=dict(counts),
        conflicted_candidate_statuses=sum(c['review_evidence_status']=='conflict' for t in terminal['tasks'].values() for c in t['candidates'].values()),
        distinct_review_targets=len(attempts),distinct_review_captures=len({r['capture_root'] for r in review_audit['events'] if r['capture_root'] is not None}),
        task_provenance_blocked_at_end=blocked,historical_outcomes_do_not_override_base_currentness=True,
        independent_source_outcome_checks=details,production_sidecar_replay_match=True,
        actual_geometry_recomputed=geometry is not None,base_three_track_evaluation_required_separately=True,
        new_worlds=0,new_observations=0,existence_probability_model_evaluated=False,engineering_confirmation_assessed=False,
        finite_template_is_not_continuous_or_probability_guarantee=True)
