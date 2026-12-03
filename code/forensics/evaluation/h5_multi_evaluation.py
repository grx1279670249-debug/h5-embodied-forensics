"""Read-only multi-column scoring; no simulator, inference or policy imports.

Column event probabilities are evaluated separately. Overall output combines
position errors, scope gaps and a single physical expense account; it never
manufactures a bridge event probability by multiplying component marginals.
"""
from __future__ import annotations
from bisect import bisect_right
from collections import Counter
from copy import deepcopy
import hashlib,json,math

VERSION='h5.multi_column_evaluation.v1'
COST_KEYS=('request_checks','movement','preparation','acquisition','processing')
TIME_GRID=(100.,200.,400.,600.,1200.)
TOL=1e-9


class EvaluationError(ValueError):pass


def _need(x,message):
    if not x:raise EvaluationError(message)


def _num(x,label,nonnegative=False):
    _need(type(x) is not bool,label+': Boolean is not a number')
    try:r=float(x)
    except (TypeError,ValueError,OverflowError) as exc:raise EvaluationError(label+': finite number required') from exc
    _need(math.isfinite(r) and (not nonnegative or r>=0),label+': invalid number')
    return r


def _prob(x,label):
    r=_num(x,label);_need(0<=r<=1,label+': probability outside [0,1]');return r


def _same(a,b,label):_need(abs(a-b)<=TOL,label)


def _hash(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _fraction(n,d):return n/d if d else None


def _pose_id(position,forward):
    _need(isinstance(position,(list,tuple)) and isinstance(forward,(list,tuple)) and len(position)==len(forward)==3,'3D nominal pose required')
    p=[0. if _num(x,'pose coordinate')==0 else _num(x,'pose coordinate') for x in position]
    f=[0. if _num(x,'pose direction')==0 else _num(x,'pose direction') for x in forward]
    _need(abs(math.hypot(*f)-1.)<=1e-12,'unit forward vector required')
    raw=(json.dumps(dict(camera_position_m=p,forward=f),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    return 'pose:'+hashlib.sha256(raw).hexdigest()


def _catalog(catalog):
    _need(isinstance(catalog,dict) and catalog.get('schema_version')=='h5.multi_column.catalog.v1','frozen multi catalog required')
    raw=(json.dumps({k:v for k,v in catalog.items() if k!='catalog_sha256'},ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    _need(hashlib.sha256(raw).hexdigest()==catalog.get('catalog_sha256'),'catalog hash differs')
    components=catalog.get('components');patches=catalog.get('patches');actions=catalog.get('actions')
    _need(isinstance(components,dict) and components and isinstance(patches,dict) and patches,'complete public scope required')
    area={p:_num(r['area_m2'],'represented area',True) for p,r in patches.items()}
    _need(all(v>0 for v in area.values()),'strictly positive area required')
    partition=set();supported=set()
    for cid,record in components.items():
        ids=set(record['patch_ids']);qualified=set(record['supported_patch_ids'])
        _need(len(ids)==len(record['patch_ids']) and not (ids&partition) and ids<=set(patches),'invalid component partition')
        _need(qualified<=ids and all(patches[p]['component_id']==cid for p in ids),'component binding/support differs')
        partition|=ids;supported|=qualified
    _need(partition==set(patches),'global scope omitted patches')
    _need(isinstance(actions,list),'public action list required')
    lookup={a['action_id']:a for a in actions};_need(len(lookup)==len(actions),'duplicate action identity')
    actual=set()
    for a in actions:
        _need(a['component_id'] in components,'unknown action component')
        _need(a['pose_group_id']==_pose_id(a['camera_position_m'],a['forward']),'global pose binding differs')
        support=[x['patch_id'] for x in a['support']]
        _need(len(set(support))==len(support),'duplicate support patch')
        for r in a['support']:
            _need(r['patch_id'] in patches and patches[r['patch_id']]['component_id']==a['component_id'],'action cropped to wrong component')
            _need(.8<=_num(r['quality'],'qualified support')<=1,'low-q support')
        actual.update(support)
    _need(actual==supported,'support union differs')
    return components,patches,area,supported,lookup


def _reports(component,cid,ids,supported):
    reports=component.get('reports');_need(isinstance(reports,list),'actual reports required')
    ridset=set();roots=set();counts=Counter()
    for r in reports:
        pid=r.get('patch_id');root=r.get('capture_root',r.get('acquisition_id'))
        _need(r.get('component_id')==cid and pid in ids and pid in supported,'report ownership or support differs')
        _need(isinstance(r.get('id'),str) and r['id'] and r['id'] not in ridset,'invalid/duplicate report id')
        _need(isinstance(root,str) and root,'capture root required')
        if 'capture_root' in r and 'acquisition_id' in r:_need(r['capture_root']==r['acquisition_id'],'capture aliases differ')
        _need(r.get('source_group')=='visual_0' and r.get('repeat_group')=='visual_0:'+pid,'actual shared source binding differs')
        _need(r.get('modality')=='visual','unsupported modality')
        key=(root,cid,pid,r['source_group']);_need(key not in roots,'duplicate capture-root proposition')
        roots.add(key);ridset.add(r['id']);counts[pid]+=1
        _need(counts[pid]<=32,'per-position report cap exceeded')
        _need(.8<=_num(r.get('quality'),'report quality')<=1,'below-gate report')
        q,y=r.get('qualification'),r.get('outcome')
        _need(type(q) is bool and ((not q and y=='indeterminate') or
            (q and y in ('buckling_cue','suspected','local_no_detection'))),'invalid R/Y')
    _need(component.get('report_counts')=={p:counts[p] for p in ids},'report counts do not match capture roots')
    return reports


def _info(r):return r['qualification'] and r['outcome'] in ('buckling_cue','local_no_detection')


def _loss(ids,probabilities,cells,areas):
    ids=sorted(ids);total=math.fsum(areas[p] for p in ids)
    return dict(positions=len(ids),area_m2=total,
        area_brier=_fraction(math.fsum(areas[p]*(probabilities[p]-int(cells[p]['b']))**2 for p in ids),total),
        position_brier=_fraction(math.fsum((probabilities[p]-int(cells[p]['b']))**2 for p in ids),len(ids)),
        mean_probability=_fraction(math.fsum(probabilities[p] for p in ids),len(ids)))


def score_snapshot(snapshot,truth_components,catalog,*,nominally_targeted=None):
    """Score one ready public snapshot against evaluator-only component truth."""
    registry,patches,areas,supported,_=_catalog(catalog)
    _need(isinstance(snapshot,dict) and snapshot.get('current') is True and snapshot.get('status')=='ready'
          and not snapshot.get('execution_gate'),'global current execution snapshot required')
    states=snapshot.get('components');_need(isinstance(states,dict) and set(states)==set(registry),'missing public component state')
    _need(isinstance(truth_components,dict) and set(truth_components)==set(registry),'truth component partition differs')
    task=snapshot.get('task_status',{})
    _need(task.get('full_task_complete') is False,'development work order must retain unverified completion')
    ex=snapshot.get('execution',{});prefix=ex.get('requests_used')
    _need(type(prefix) is int and 0<=prefix<=ex.get('max_requests',0)<=864,'global request counters invalid')
    budget=_num(ex.get('time_budget_s'),'global budget',True);elapsed=_num(ex.get('elapsed_s'),'global paid time',True)
    _need(0<budget<=1200 and elapsed<=budget+TOL,'global time budget violated')
    _same(_num(ex.get('remaining_budget_s'),'remaining global budget'),max(0.,budget-elapsed),'global budget was reset')
    _need(ex.get('remaining_requests')==ex['max_requests']-prefix,'global requests were reset')
    attempts=ex.get('pose_attempts')
    known_poses={a['pose_group_id'] for a in catalog['actions']}
    _need(isinstance(attempts,dict) and set(attempts)<=known_poses and
          all(type(n) is int and 0<=n<=3 for n in attempts.values()) and sum(attempts.values())==prefix,
          'global pose-attempt account differs')
    if nominally_targeted is not None:_need(set(nominally_targeted)<=set(patches),'attempted support outside scope')
    result={};allp={};allcells={};allreports=[];prior_hashes={};per_report={}
    for cid,reg in registry.items():
        c=states[cid];ids=set(reg['patch_ids']);csupport=set(reg['supported_patch_ids'])
        _need(c.get('component_id')==cid and c.get('current') is True and c.get('status')=='ready','component belief is blocked or stale')
        posterior=c.get('posterior',{})
        _need(posterior.get('status')=='ok' and set(posterior.get('patches',{}))==ids,'component posterior scope differs')
        prior=c.get('projection',{}).get('payload',{}).get('prior');_need(isinstance(prior,dict),'frozen component prior required')
        prior_hashes[cid]=_hash(prior)
        truth=truth_components[cid];cells=truth.get('cells')
        _need(isinstance(cells,dict) and set(cells)==ids,'truth and registered component scope differ')
        _need(all(type(x.get('b')) is bool and x.get('e') is True and x.get('m') is False for x in cells.values()),'core B/E/M semantics differ')
        probabilities={p:_prob(posterior['patches'][p]['event'],'component B probability') for p in ids}
        anyp=_prob(posterior['global']['any_event'],'component any-event probability')
        reports=_reports(c,cid,ids,csupport);seen={r['patch_id'] for r in reports}
        info={r['patch_id'] for r in reports if _info(r)};qualified={r['patch_id'] for r in reports if r['qualification']}
        cue={r['patch_id'] for r in reports if r['outcome']=='buckling_cue'}
        positives={p for p in ids if cells[p]['b']};negatives=ids-positives
        targeted=None if nominally_targeted is None else ids&set(nominally_targeted)
        funnel=None if targeted is None else dict(unsupported_true_b=len(positives-csupport),
            supported_never_targeted_true_b=len((positives&csupport)-targeted),
            targeted_without_report_true_b=len((positives&targeted)-seen),
            reported_without_information_true_b=len((positives&seen)-info),informative_true_b=len(positives&info))
        if funnel is not None:_need(sum(funnel.values())==len(positives),'component truth funnel does not partition')
        result[cid]=dict(component_id=cid,full_scope=_loss(ids,probabilities,cells,areas),
            truth_positive=_loss(positives,probabilities,cells,areas),truth_negative=_loss(negatives,probabilities,cells,areas),
            component_any_event=dict(truth=bool(positives),probability=anyp,brier=(anyp-int(bool(positives)))**2),
            report_count=len(reports),reported_positions=len(seen),qualified_positions=len(qualified),informative_positions=len(info),
            true_b_positions=len(positives),supported_true_b_positions=len(positives&csupport),
            true_b_informative_positions=len(positives&info),true_b_cue_positions=len(positives&cue),
            false_b_cue_positions=len(cue-positives),evidence_funnel=funnel,
            no_report_patch_ids=sorted(ids-seen),no_informative_patch_ids=sorted(ids-info),
            unsupported_patch_ids=sorted(ids-csupport),
            report_area_fraction=math.fsum(areas[p] for p in seen)/math.fsum(areas[p] for p in ids),
            informative_not_necessarily_correct_or_sufficient=True,engineering_completion_assessed=False)
        allp.update(probabilities);allcells.update(cells);allreports.extend(reports)
        for report in reports:
            _need(report['id'] not in per_report,'global report identity reused across components')
            per_report[report['id']]=_hash(report)
    positives={p for p in patches if allcells[p]['b']};seen={r['patch_id'] for r in allreports}
    info={r['patch_id'] for r in allreports if _info(r)}
    overall=dict(full_scope=_loss(set(patches),allp,allcells,areas),
        truth_positive=_loss(positives,allp,allcells,areas),truth_negative=_loss(set(patches)-positives,allp,allcells,areas),
        component_count=len(registry),positive_components=sum(x['component_any_event']['truth'] for x in result.values()),
        reported_positions=len(seen),informative_positions=len(info),true_b_positions=len(positives),
        supported_true_b_positions=len(positives&supported),true_b_informative_positions=len(positives&info),
        true_b_cue_positions=sum(x['true_b_cue_positions'] for x in result.values()),
        unsupported_patch_ids=sorted(set(patches)-supported),no_report_patch_ids=sorted(set(patches)-seen),
        bridge_any_probability=None,bridge_any_brier=None,bridge_probability_evaluated=False,
        engineering_completion_assessed=False,full_task_complete=False)
    return dict(prefix=prefix,time_s=elapsed,components=result,overall=overall,prior_sha256=prior_hashes,
                report_content_sha256=per_report)


def score_episode(public,private,catalog,*,time_grid=None,movement_seconds_per_m=None):
    """Validate one work-order execution tape with a single physical account."""
    registry,patches,areas,supported,actions_by_id=_catalog(catalog)
    _need(isinstance(public,dict) and isinstance(private,dict),'public/private episode records required')
    _need(public.get('run_status')=='PASS','failed/unfinished run cannot enter completed scores')
    start,actions,end=public.get('start'),public.get('actions'),public.get('end')
    _need(isinstance(start,dict) and isinstance(actions,list) and isinstance(end,dict),'complete tape required')
    _need(isinstance(start.get('snapshot'),dict) and isinstance(end.get('snapshot'),dict),'public snapshots required')
    initial_snapshot=start['snapshot'];end_snapshot=end['snapshot']
    eid=public.get('episode_id',initial_snapshot.get('episode_id'))
    _need(isinstance(eid,str) and eid and initial_snapshot.get('episode_id')==end_snapshot.get('episode_id')==eid,'episode identity differs')
    worlds=private.get('worlds');_need(isinstance(worlds,dict) and set(worlds)==set(registry),'private component worlds required')
    targeted=set();initial=score_snapshot(initial_snapshot,worlds,catalog,nominally_targeted=targeted)
    _need(initial['prefix']==0 and initial['time_s']==0 and not initial['report_content_sha256'],'initial history must be empty')
    budget=float(initial_snapshot['execution']['time_budget_s']);cap=initial_snapshot['execution']['max_requests']
    grid=tuple(t for t in TIME_GRID if t<=budget) if time_grid is None else tuple(_num(t,'time grid',True) for t in time_grid)
    _need(tuple(sorted(set(grid)))==grid and all(0<t<=budget for t in grid),'invalid time grid')
    if movement_seconds_per_m is None:
        params=start.get('task',public.get('task',{})).get('execution_parameters',{})
        speed=_num(params.get('speed_m_s'),'declared speed',True);mult=_num(params.get('time_multiplier'),'declared motion multiplier',True)
        _need(speed>0 and mult>0,'positive declared motion profile required')
        movement_seconds_per_m=mult/speed
    rate=_num(movement_seconds_per_m,'movement seconds/metre',True);_need(rate>0,'positive movement rate required')
    previous=initial;previous_snapshot=initial_snapshot;times=[0.];checkpoints=[initial]
    costs=dict.fromkeys(COST_KEYS,0.);seen_execution=set();poses=Counter();failures=Counter();last_component=None
    changes=0;switch_movement=0.;first={cid:dict(informative=None,cue=None) for cid in registry}
    all_roots={};details=[]
    for index,record in enumerate(actions,1):
        ex=record.get('execution',{});aid=ex.get('action_id')
        _need(aid in actions_by_id,'executed action outside frozen catalog')
        action=actions_by_id[aid];cid=action['component_id']
        _need(ex.get('step_index')==index and ex.get('episode_id')==eid,'global step/episode identity differs')
        _need(ex.get('component_id',cid)==cid,'executed component differs from action owner')
        identity=ex.get('id');_need(isinstance(identity,str) and identity and identity not in seen_execution,'execution identity must be globally unique')
        seen_execution.add(identity)
        stage=ex.get('cost_s');_need(isinstance(stage,dict) and set(stage)==set(COST_KEYS),'complete stage account required')
        paid={k:_num(stage[k],'cost '+k,True) for k in COST_KEYS};delta=math.fsum(paid.values())
        elapsed=_num(ex.get('cumulative_s'),'cumulative global time',True)
        _same(_num(ex.get('elapsed_s'),'request cost',True),delta,'cost stages disagree')
        _same(elapsed,previous['time_s']+delta,'switch reset or duplicated global cost')
        _need(elapsed<=budget+TOL,'global budget exceeded')
        for k in COST_KEYS:costs[k]+=paid[k]
        state=record.get('snapshot');_need(isinstance(state,dict) and state.get('episode_id')==eid,'action snapshot identity differs')
        _need(state['execution']['time_budget_s']==budget and state['execution']['max_requests']==cap,'global envelope changed')
        _need(state['execution']['requests_used']==index,'request counter reset on component switch')
        _same(_num(state['execution']['elapsed_s'],'snapshot paid time'),elapsed,'snapshot/execution costs differ')
        _need(state['agent']['node_id']==ex['actual_node'] and state['agent']['actual_position_m']==ex['actual_position_m'],'shared pose snapshot differs')
        before=previous_snapshot['agent']['actual_position_m'];after=ex['actual_position_m']
        _need(len(before)==len(after)==3,'3D actual pose required')
        straight=math.dist([_num(x,'old pose') for x in before],[_num(x,'new pose') for x in after])
        distance=_num(ex.get('travelled_distance_m'),'travelled distance',True)
        _need(distance+TOL>=straight,'actual position teleported beyond paid route')
        _same(paid['movement'],distance*rate,'movement fee differs from declared physical distance rate')
        pose=ex.get('nominal_camera_pose',{})
        _need(pose.get('position_m')==action['camera_position_m'] and pose.get('forward')==action['forward'],'nominal world pose differs from candidate')
        key=_pose_id(pose['position_m'],pose['forward'])
        poses[key]+=1;_need(poses[key]<=3,'global pose cap exceeded after component switch')
        _need({k:n for k,n in state['execution']['pose_attempts'].items() if n}==dict(poses),'pose account reset or omitted a request')
        target_ids={x['patch_id'] for x in action['support']};targeted|=target_ids
        current=score_snapshot(state,worlds,catalog,nominally_targeted=targeted)
        _need(current['prior_sha256']==initial['prior_sha256'],'component prior changed during execution')
        oldmap=previous['report_content_sha256'];newmap=current['report_content_sha256']
        _need(all(newmap.get(k)==v for k,v in oldmap.items()),'actual evidence removed or rewritten')
        introduced=set(newmap)-set(oldmap)
        raw=record.get('reports');_need(isinstance(raw,list),'executed raw report list required')
        _need({r['id'] for r in raw}==introduced,'new snapshot evidence differs from actual executed report batch')
        _need(len(raw)==len(introduced) and all(_hash(r)==newmap[r['id']] for r in raw),
              'executed report content differs from component evidence')
        _need(type(ex.get('acquisition_success')) is bool and type(ex.get('processing_completed')) is bool,'explicit capture/processing status required')
        _need(not introduced or (ex['acquisition_success'] and ex['processing_completed']),'unexecuted capture produced evidence')
        batch_roots={r.get('capture_root',r.get('acquisition_id')) for r in raw}
        _need(len(batch_roots)<=1,'one request cannot silently fabricate multiple acquisitions')
        if raw and isinstance(record.get('acquisition'),dict):
            _need(batch_roots=={record['acquisition']['id']} and record['acquisition'].get('status')=='captured',
                  'report capture root differs from the actual acquired event')
        for report in raw:
            _need(report['component_id']==cid and report['patch_id'] in target_ids,'uncropped or unsupported new report')
            root=report.get('capture_root',report.get('acquisition_id'))
            if root in all_roots:_need(all_roots[root]==identity,'capture root reused by a different execution')
            all_roots[root]=identity
            world=worlds[cid]['cells']
            if world[report['patch_id']]['b']:
                if _info(report) and first[cid]['informative'] is None:first[cid]['informative']=elapsed
                if report['outcome']=='buckling_cue' and first[cid]['cue'] is None:first[cid]['cue']=elapsed
        # The first package explicitly assumes separate component latent models.
        # Looking at one column cannot silently update another's prior/evidence.
        for other in registry:
            if other!=cid:
                _need(state['components'][other]['posterior']==previous_snapshot['components'][other]['posterior'],
                      'untargeted component belief changed without its evidence')
                _need(state['components'][other]['reports']==previous_snapshot['components'][other]['reports'],
                      'component switch lost or invented another component history')
        if last_component is not None and cid!=last_component:changes+=1;switch_movement+=paid['movement']
        last_component=cid
        reason=ex.get('failure_reason')
        if reason is not None:failures[str(reason)]+=1
        details.append(dict(prefix=index,component_id=cid,action_id=aid,execution_id=identity,time_s=elapsed,
            paid_s=delta,movement_s=paid['movement'],travelled_distance_m=distance,new_reports=len(introduced)))
        checkpoints.append(current);times.append(elapsed);previous=current;previous_snapshot=state
    _need(len(actions)<=cap and end_snapshot['execution']['requests_used']==len(actions),'terminal request count differs')
    terminal=score_snapshot(end_snapshot,worlds,catalog,nominally_targeted=targeted)
    _same(terminal['time_s'],previous['time_s'],'end introduced unrecorded cost')
    _same(math.fsum(costs.values()),terminal['time_s'],'global cost double-counted or dropped')
    _need(terminal['prior_sha256']==initial['prior_sha256'],'end changed a component prior')
    _need(terminal['components']==previous['components'] and terminal['overall']==previous['overall']
          and terminal['report_content_sha256']==previous['report_content_sha256'],'end changed evidence or scores')
    _need(end_snapshot['agent']==previous_snapshot['agent'],'finish reset physical pose')
    _need(end.get('completion_claim') is None and end.get('full_task_complete',False) is False,'uncalibrated work order cannot claim engineering completion')
    points=[]
    for at in grid:
        i=bisect_right(times,at)-1;source=checkpoints[i]
        next_time=times[i+1] if i+1<len(times) else None
        points.append(dict(requested_time_s=at,source_prefix=source['prefix'],source_time_s=source['time_s'],
            components=deepcopy(source['components']),overall=deepcopy(source['overall']),
            post_termination_extension=at>terminal['time_s'],action_in_progress=next_time is not None and source['time_s']<at<next_time,
            new_evidence_imputed=False))
    return dict(schema_version=VERSION,status='PASS',role='private_evaluation_only',episode_id=eid,
        components=sorted(registry),catalog_sha256=catalog['catalog_sha256'],initial=initial,terminal=terminal,
        checkpoints=checkpoints,time_points=points,time_curve_semantics='last completed evidence of the full-budget execution',
        action_count=len(actions),total_cost_s=terminal['time_s'],remaining_budget_s=max(0.,budget-terminal['time_s']),
        cost_by_stage_s=costs,component_switches=changes,cross_component_movement_cost_s=switch_movement,
        action_failure_counts=dict(failures),action_diagnostics=details,first_true_b_evidence_cost_s=first,
        bridge_probability_evaluated=False,engineering_completion_assessed=False,
        global_cost_counted_once=True,component_histories_preserved=True)
