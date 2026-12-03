"""Read-only artifact checks; no worlds, observations or inference are sampled."""
from copy import deepcopy
from pathlib import Path
import argparse,gzip,hashlib,json,math,time
from forensics.evaluation.h5_mixed_evaluation import score_episode
from forensics.policies.h5_mixed_policy import choose_mixed_action
from forensics.sim.h5_mixed_geometry import MixedGeometry
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ARTIFACTS={'public','private','scores','facts','typed_audit','numerical'}
MECHANISMS=('all_eight_tasks','capture_failure','pending_processing','partial_movement','missing_reference',
            'actual_zero_and_repeat','inventory_source_conflict_then_other_task','inventory_no_information')
def require(value,message):
    if not value:raise ValueError(message)
def raw(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(value):
    return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_artifact(row):
    path=HERE/row['path'];require(path.resolve().is_relative_to(HERE),'artifact outside delivery')
    data=path.read_bytes();require(len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],'compressed artifact hash differs')
    data=gzip.decompress(data);require(hashlib.sha256(data).hexdigest()==row['uncompressed_sha256'],'uncompressed artifact hash differs')
    return json.loads(data)
def check_sources(mapping):
    for relative,expected in mapping.items():
        path=ROOT/relative
        require(path.resolve().is_relative_to(ROOT) and path.is_file(),'missing source')
        require(hashlib.sha256(path.read_bytes()).hexdigest()==expected,'source hash differs: '+relative)
def quote_all(g,node):
    """Exact original quotes, memoized only for equal target node/phase costs."""
    memo={};result={}
    for aid,action in sorted(g.actions.items()):
        key=(action['node_id'],tuple(sorted(action['phase_costs'].items())))
        if key not in memo:
            quoted=None if node is None else g.nominal_action_costs(aid,node)
            memo[key]=None if quoted is None else quoted['total']
        result[aid]=memo[key]
    return result
def _semantic_hash(obs):
    value=deepcopy(obs);value.pop('id');value['coverage'].sort(key=lambda x:x['patch_id']);value['detections'].sort(key=lambda x:x['id'])
    return hashlib.sha256(raw(value)+b'\n').hexdigest()
def check_source_chains(public,facts,typed):
    """Reconstruct deliveries and retained typed inputs from executed events."""
    frozen={};messages={};accepted={};deliveries=[];rejected=[];issues=[];blocked=set();typed_inputs=[]
    def receive(message,obs):
        signature=sha(obs);code=None
        if message in messages and messages[message]!=signature:code='message_identity_conflict'
        else:
            messages[message]=signature
            deliveries.append(dict(message_id=message,observation_id=obs['id'],sha256=signature,sequence=len(deliveries)+1))
            source=frozen.get(obs['capture_root'])
            if source is None:code='no_executed_capture_processing_source'
            elif source['task_id']!=obs['task_id']:
                blocked.add(source['task_id']);code='capture_reassigned_to_another_task'
            elif source['sha256']!=signature or source['observation_id']!=obs['id']:code='actual_processor_output_conflict'
            elif obs['id'] in accepted:
                if sha(accepted[obs['id']])!=signature:code='observation_identity_conflict'
                else:return dict(status='duplicate',new_evidence=False)
            else:
                accepted[obs['id']]=obs
                if obs['task_kind']!='severe':typed_inputs.append(obs)
                return dict(status='accepted',new_evidence=True)
        blocked.add(obs['task_id']);issues.append(dict(task_id=obs['task_id'],observation_id=obs['id'],code=code))
        rejected.append(dict(observation=obs,code=code,content_is_accepted_evidence=False))
        return dict(status='conflict',new_evidence=False,code=code)
    events=public.get('external_events',[]);cursor=0
    for prefix in range(len(public['actions'])+1):
        if prefix:
            step=public['actions'][prefix-1]
            for obs in step['observations']:
                frozen[obs['capture_root']]=dict(task_id=obs['task_id'],observation_id=obs['id'],sha256=sha(obs))
                require(receive(step['execution']['id']+':delivery',obs)['status']=='accepted','physical output was not first admitted')
        while cursor<len(events) and events[cursor]['after_step']==prefix:
            event=events[cursor];require(receive(event['message_id'],event['observation'])==event['receipt'],'external ledger receipt differs')
            cursor+=1
    require(cursor==len(events),'external source event omitted')
    require(facts['frozen_outputs']==frozen and facts['deliveries']==deliveries and
            facts['observations']==list(accepted.values()) and facts['rejected_observations']==rejected and facts['issues']==issues,
            'factual frozen-output/delivery/rejection chain differs')
    require(facts['projection']['blocked_task_ids']==sorted(blocked),'factual blocked tasks differ')
    require(typed['audit_records_are_not_additional_evidence'] is True and not typed['source_conflicts'],'typed source audit unexpectedly adds a provenance event')
    require(typed['received_observation_ids']==sorted(o['id'] for o in typed_inputs) and
            typed['observation_aliases']=={o['id']:[o['id']] for o in typed_inputs},'typed consumer admitted nonphysical aliases or omitted inputs')
    expected_deliveries=[]
    for i,obs in enumerate(typed_inputs,1):
        expected_deliveries.append(dict(delivery_index=i,observation_id=obs['id'],task_id=obs['task_id'],capture_root=obs['capture_root'],
            source_id=obs['source_id'],semantic_content_sha256=_semantic_hash(obs),receipt=dict(status='accepted',new_evidence=True,
            primary_observation_id=obs['id'],task_id=obs['task_id'],capture_root=obs['capture_root'],charged_cost_s=0.,independent_evidence_created=False)))
    require(typed['deliveries']==expected_deliveries,'typed consumer source delivery differs')
    for tid,state in typed['tasks'].items():
        group=[o for o in typed_inputs if o['task_id']==tid]
        require(state['accepted_observations']==group and state['accepted_observation_count']==len(group) and
                state['accepted_observation_ids']==[o['id'] for o in group] and state['accepted_capture_roots']==[o['capture_root'] for o in group],
                'typed task source history differs')
        lookup={o['id']:o for o in group}
        for pid,cell in state['coverage'].items():
            expected=[]
            for obs in group:
                for row in obs['coverage']:
                    if row['patch_id']!=pid:continue
                    expected.append(dict(row,observation_id=obs['id'],capture_root=obs['capture_root'],source_id=obs['source_id'],
                        processing_id=obs['processing_id'],zero_detection_capture=not obs['detections'] if obs['task_kind']=='inventory' else None,
                        clue_bearing_capture=bool(obs['detections']),clue_localization='capture-level flag only; actual instance location remains in detection UV'))
            require(cell['events']==expected,'typed coverage history invented or dropped a capture')
        def property_sources(name,prop,track=None):
            for record in prop['estimates']:
                obs=lookup.get(record['observation_id']);require(obs is not None,'property refers to an unreceived observation')
                if track is None:reading=obs['measurements'][name];detection=None
                else:
                    detection=next((d for d in obs['detections'] if d['id']==record.get('detection_id')),None)
                    require(detection is not None and detection['category']==track['category'],'track property has no actual detection')
                    reading=detection['attributes'][name]
                expected=dict(reading,observation_id=obs['id'],capture_root=obs['capture_root'],source_id=obs['source_id'],
                    execution_id=obs['execution_id'],processing_id=obs['processing_id'])
                if detection is not None:expected['detection_id']=detection['id']
                require(record==expected,'typed property estimate changed its actual source')
        for name,prop in state['properties'].items():property_sources(name,prop)
        consumed=[]
        for track in state['tracks']:
            for record in track['observations']:
                obs=lookup.get(record['observation_id']);require(obs is not None,'track source observation absent')
                detection=next((d for d in obs['detections'] if d['id']==record['detection_id']),None)
                require(detection is not None and detection['category']==track['category'],'track category/source differs')
                expected=dict(observation_id=obs['id'],capture_root=obs['capture_root'],source_id=obs['source_id'],
                    detection_id=detection['id'],surface_id=detection['surface_id'],uv_m=detection['uv_m'],
                    position_std_m=detection['position_std_m'],attributes=detection['attributes'])
                require(record==expected,'retained track observation differs');consumed.append((obs['id'],detection['id']))
            for name,prop in track['attributes'].items():property_sources(name,prop,track)
        for ambiguity in state['ambiguous_detections']:
            obs=lookup.get(ambiguity['observation_id']);require(obs is not None,'ambiguity source absent')
            require(ambiguity['detection'] in obs['detections'] and ambiguity['resolved_with_private_identity'] is False,'ambiguity fabricated or resolved with truth')
            consumed.append((obs['id'],ambiguity['detection']['id']))
        if state['task_kind']=='inventory':
            expected=[(o['id'],d['id']) for o in group for d in o['detections']]
            require(Counter(consumed)==Counter(expected),'inventory detection dropped, duplicated or silently merged')
    return dict(physical_observations=len(accepted),typed_observations=len(typed_inputs),external_deliveries=len(events),
                retained_rejections=len(rejected),typed_audit_is_not_additional_evidence=True)

def expected_specs(mode,plan,g):
    if mode=='main':
        require(len(plan['worlds'])==4 and len(plan['episodes'])==12,'registered functional matrix differs')
        require({(r['world_index'],r['budget_id']) for r in plan['episodes']}==
                {(w['world_index'],b) for w in plan['worlds'] for b in ('tight','reference','review_room')},'world/budget matrix omitted or duplicated')
        worlds={w['world_index']:w for w in plan['worlds']}
        return {r['episode_id']:dict(r,global_seed=worlds[r['world_index']]['global_seed'],scene_id=worlds[r['world_index']]['scene_id'],
                                    budget=plan['budget_contract'][r['budget_id']]) for r in plan['episodes']}
    if mode=='smoke':return {'full_budget_smoke':dict(episode_id='full_budget_smoke',global_seed=2026110450,
        role='seen_development_resource_preflight',budget=plan['budget_contract']['review_room'])}
    quotes=quote_all(g,g.start);ids=g.tasks['bearing:P2_B_G1']['action_ids']
    aid=min(ids,key=lambda x:(quotes[x],x));quote=g.nominal_action_costs(aid,g.start)
    budgets={name:500. for name in MECHANISMS};budgets['pending_processing']=quote['total']-.4
    budgets['partial_movement']=.5+quote['movement']/2
    return {name:dict(episode_id=name,global_seed=2026110450,role='fixed_mechanism_not_natural',
        budget=dict(time_budget_s=budgets[name],max_actions=16)) for name in MECHANISMS}

def static_truth(private):
    return dict(severe={cid:{key:w[key] for key in ('component_id','binding_id','branch','lambda','source_degraded','cells')}
        for cid,w in private['worlds'].items()},inventory=private['inventory'],bearings=private['bearings'],
        mixed_fixed_bias=private['mixed_world']['fixed_bias'])

def check_spec(result,public,private,expected,mode):
    require(result['spec']==expected and public['episode_id']==expected['episode_id'],'episode specification differs from registered case')
    require(result['mode']==('fixed' if mode=='mechanisms' else 'policy'),'case execution mode differs')
    require(private['global_world_seed']==private['mixed_world']['global_world_seed']==expected['global_seed'] and
            all(w['global_world_seed']==expected['global_seed'] for w in private['worlds'].values()),'case seed binding differs')
    task=public['start']['task'];require(task['max_actions']==expected['budget']['max_actions'] and
        task['time_budget_s']==float(expected['budget']['time_budget_s']),'case budget binding differs')
    require(task['task_sha256']==sha({k:v for k,v in task.items() if k!='task_sha256'}),'public task digest differs')
    if mode!='mechanisms':
        require(private['fixture_overrides']==dict(cells={},inventory=None,bearings=None,fixed_bias=None,execution=None,
            observation=None,obstacles=[],visibility_occluders=[],no_path=[]),'natural/resource run contains undeclared fixtures')
        require(private['mixed_world']['fixture_overrides']==dict(inventory={},bearings={},fixed_bias={}),
                'mixed latent world has undeclared overrides')
        require(not public.get('external_events'),'policy run contains external source fixtures')
    else:
        name=expected['episode_id'];steps=public['actions']
        if name=='all_eight_tasks':require(len(steps)==8 and {s['execution']['task_id'] for s in steps}==set(task['registry']),'eight-task mechanism incomplete')
        elif name=='capture_failure':require(len(steps)==1 and steps[0]['acquisition']['status']=='failed' and not steps[0]['observations'],'capture-failure mechanism absent')
        elif name=='pending_processing':require(public['end']['end_reason']=='processing_pending' and not steps[-1]['observations'],'pending mechanism absent')
        elif name=='partial_movement':require(steps[-1]['execution']['travelled_distance_m']>0 and steps[-1]['acquisition'] is None and public['end']['end_reason']=='budget_exhausted','partial movement mechanism absent')
        elif name=='missing_reference':
            require(all(r['status']=='not_observable' and r['value'] is None and r['std'] is None and r['reference_observed'] is False
                for r in steps[0]['observations'][0]['measurements'].values()),'reference-missing mechanism fabricated measurements')
        elif name=='actual_zero_and_repeat':
            require(len(steps)==2,'repeat mechanism incomplete')
            for prop in ('offset_m','gap_m'):
                a,b=(s['observations'][0]['measurements'][prop] for s in steps)
                require(a['status']==b['status']=='estimated' and a['value']==b['value']==0. and a['std']==b['std'],
                        'actual zero/repeated-single-uncertainty mechanism differs')
        elif name=='inventory_source_conflict_then_other_task':
            require([e['receipt']['status'] for e in public['external_events']]==['duplicate','conflict'] and
                    len(steps)==2 and steps[1]['execution']['task_kind']=='bearing','source-conflict continuation mechanism incomplete')
        elif name=='inventory_no_information':
            obs=steps[0]['observations'][0];require(not obs['detections'] and not any(c['status']=='observed' for c in obs['coverage']),'unqualified scope created evidence')
def probability_values(value):
    require(value['status']=='ok','inference status')
    leaves={k:value['global'][k] for k in ('any_event','branch_structural','source_degraded')}
    leaves.update({'branch_source/'+k:v for k,v in value['global']['branch_source'].items()})
    leaves.update({p+'/'+k:row[k] for p,row in value['patches'].items() for k in ('event','eligible','mimic')})
    require(len(leaves)==439,'not all 439 probabilities retained')
    require(all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in leaves.values()),'invalid probability')
    return leaves
def numerical_check(public,numerical):
    views=numerical['views'];referenced=set();snapshots=[public['start']['snapshot']]
    snapshots.extend(r['snapshot'] for r in public['actions'])
    snapshots.extend(r['snapshot'] for r in public.get('external_events',[]));snapshots.append(public['end']['snapshot'])
    for snapshot in snapshots:
        for cid,c in snapshot['components'].items():
            if not c['current']:
                require(c['posterior'] is None and c['numerical_ref'] is None,'noncurrent probability retained');continue
            ref=c['numerical_ref'];require(ref in views,'missing numerical source');v=views[ref];referenced.add(ref)
            require(v['component_id']==cid and v['posterior']==c['posterior'] and len(v['reports'])==len(c['reports']),
                    'current belief differs from its actual report-bound numerical artifact')
            for normalized,actual in zip(v['reports'],c['reports']):
                require(all(actual[k]==value if k!='quality' else float(actual[k])==float(value)
                            for k,value in normalized.items()),'numerical input changed actual report content')
            require(v['numerical_validation']['comparison']==c['numerical_validation'],'numerical comparison changed')
    require(set(views)==referenced,'unreferenced or missing numerical inputs')
    largest=0.
    for ref,v in views.items():
        payload=v['projection']['payload'];identity=sha(payload);cid=v['component_id']
        require(ref==cid+':'+identity and v['numerical_validation']['input_sha256']==identity,'numerical input binding')
        require(sha(payload['prior'])==v['prior_sha256'],'numerical prior binding')
        prior=deepcopy(payload['prior']);prior['structural_probabilities']={cid+p[len('P2_C1'):]:x for p,x in prior['structural_probabilities'].items()}
        require(prior==public['start']['task']['severe_priors'][cid]['prior'],'numerical input changed public prior')
        require(payload['model']==public['start']['task']['severe_observation_contract']['model'],'numerical likelihood differs from declared observer')
        a=v['canonical_posterior'];b=v['numerical_validation']['refined'];left,right=probability_values(a),probability_values(b)
        require(set(left)==set(right),'main/refined proposition sets differ')
        diff=max(abs(left[k]-right[k]) for k in left);largest=max(largest,diff)
        check=v['numerical_validation']['comparison']
        require(check['status']=='PASS' and check['probability_leaf_count']==439 and check['threshold']==1e-9 and diff<=1e-9,
                'main/refined numerical tolerance exceeded')
        require(abs(diff-check['max_probability_absolute_difference'])<=1e-15,'stored numerical error differs')
        mapped=deepcopy(a);mapped['patches']={cid+p[len('P2_C1'):]:row for p,row in a['patches'].items()}
        mapped.update(component_id=cid,global_probability_scope=cid,canonical_diagnostic_coordinate_system='P2_C1')
        require(mapped==v['posterior'],'canonical/global posterior mapping differs')
        selected=v['projection']['selected'];require([r['canonical_report'] for r in selected]==payload['reports'],'numerical payload report selection differs')
        actual={r['id']:r for r in v['reports']}
        require(len(selected)==len(actual),'report source was dropped or counted twice')
        for r in selected:
            q=actual[r['global_report_id']];c=r['canonical_report']
            require(r['capture_root']==q['capture_root'] and r['global_patch_id']==q['patch_id'],'numerical report scope/source differs')
            require(cid+c['patch_id'][len('P2_C1'):]==q['patch_id'],'numerical coordinate normalization differs')
            require(all(c[k]==q[k] for k in ('quality','qualification','outcome')),'numeric report likelihood input differs')
    return dict(unique_inputs=len(views),probability_pairs=439*len(views),max_difference=largest)

def review_result(path,g,expected,mode):
    result=read(path);require(result['status']=='PASS','episode not technically complete')
    require(set(result['artifacts'])==ARTIFACTS,'not exactly six required episode artifacts')
    a={k:load_artifact(v) for k,v in result['artifacts'].items()}
    public=a['public'];private=a['private'];task=public['start']['task']
    check_spec(result,public,private,expected,mode)
    require(path.parent.name==expected['episode_id'],'case directory identity differs')
    computed=score_episode(public,private);require(computed==a['scores'],'recomputed evaluation differs')
    require(computed['terminal']==result['terminal'] and computed['action_count']==result['actions'] and
            computed['total_cost_s']==result['total_cost_s'],'episode index score differs')
    facts=a['facts'];executions=[];observations=[];acquisitions=[]
    for step in public['actions']:
        ex=dict(step['execution']);obs=step['observations']
        ex['frozen_observation_sha256']=sha(obs[0]) if obs else None;executions.append(ex);observations.extend(obs)
        if step['acquisition'] is not None:acquisitions.append(step['acquisition'])
    require(facts['executions']==executions and facts['acquisitions']==acquisitions and facts['observations']==observations,'factual ledger differs from physical tape')
    require(facts['projection']==public['end']['snapshot']['factual_projection'],'final ledger differs')
    chains=check_source_chains(public,facts,a['typed_audit'])
    numerical=numerical_check(public,a['numerical'])
    checked=0
    if result['mode']=='policy':
        previous=public['start']['snapshot'];decisions=public['decisions']
        require(not public.get('external_events'),'natural policy run includes undeclared external fixtures')
        require(len(decisions) in (len(public['actions']),len(public['actions'])+1),'decision/action count differs')
        for i,step in enumerate(public['actions']):
            node=previous['agent']['node_id'];quotes=quote_all(g,node)
            replay=choose_mixed_action(task,previous,quotes)
            require(replay==decisions[i] and replay['action_id']==step['execution']['action_id'],'public-only policy replay differs')
            checked+=1;previous=step['snapshot'];g.clear_route_cache()
        if len(decisions)>len(public['actions']):
            node=previous['agent']['node_id'];quotes=quote_all(g,node)
            require(choose_mixed_action(task,previous,quotes)==decisions[-1]==public['controller_termination'] and
                    decisions[-1]['status']=='terminated','termination replay is blocked or differs')
    return dict(episode_id=public['episode_id'],status='PASS',role=expected['role'],world_index=expected.get('world_index'),
                budget_id=expected.get('budget_id'),global_world_seed=expected['global_seed'],actions=len(public['actions']),
                static_truth_sha256=sha(static_truth(private)),source_chains=chains,
                numerical=numerical,public_only_decisions_replayed=checked,artifact_hashes=len(a),
                policy_validation='replay of frozen production selector on archived public inputs; not an independent selector implementation')

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--mode',choices=['mechanisms','smoke','main'])
    args=p.parse_args();started=time.process_time()
    manifest=read(args.manifest);require(manifest['schema_version']=='h5.mixed_manifest.v1','wrong frozen manifest')
    check_sources(manifest['sources']);check_sources(read(HERE/'旧冻结源码输入保护.json'))
    plan=read(HERE/'experiment_plan.json');require(manifest['plan_sha256']==file_hash(HERE/'experiment_plan.json'),'registered plan binding differs')
    paths=sorted(args.input.glob('*/result.json'));require(paths,'no completed episode artifacts')
    require(not (args.input/'failure.json').exists(),'input batch contains a retained failure')
    indexed=[read(path) for path in paths]
    if (args.input/'completion.json').exists():
        complete=read(args.input/'completion.json');require(complete['status']=='PASS' and complete['expected_episodes']==len(paths)==complete['completed_episodes'],'incomplete batch')
        require(complete['source_manifest_sha256']==hashlib.sha256(args.manifest.read_bytes()).hexdigest(),'completion frozen manifest differs')
        require({r['spec']['episode_id']:r for r in complete['episodes']}=={r['spec']['episode_id']:r for r in indexed},'batch index differs from episode results')
        roles={r['spec']['role'] for r in indexed}
        inferred='main' if roles=={'mixed_functional_development'} else 'smoke' if roles=={'seen_development_resource_preflight'} else None
        require(inferred is not None,'batch mixes or changes registered roles')
    else:
        summary=read(args.input/'summary.json')
        require(summary['status']=='PASS' and summary['natural_comparison'] is False and
                {r['spec']['episode_id']:r for r in summary['cases']}=={r['spec']['episode_id']:r for r in indexed},'mechanism summary absent or incomplete')
        inferred='mechanisms'
    require(args.mode is None or args.mode==inferred,'requested audit mode differs from actual batch')
    g=MixedGeometry();require(g.public_catalog()==read(HERE/'public_prepared_v1/catalog.json'),'frozen public geometry differs')
    expected=expected_specs(inferred,plan,g)
    require(len(paths)==len(expected) and {r['spec']['episode_id'] for r in indexed}==set(expected),'registered cases omitted, duplicated or substituted')
    rows=[review_result(path,g,expected[path.parent.name],inferred) for path in paths]
    paired=[]
    if inferred=='main':
        for world in plan['worlds']:
            group=[r for r in rows if r['world_index']==world['world_index']]
            require(len(group)==3 and {r['budget_id'] for r in group}=={'tight','reference','review_room'} and
                    len({r['static_truth_sha256'] for r in group})==1,'same world differs across the three budgets')
            paired.append(dict(world_index=world['world_index'],static_truth_sha256=group[0]['static_truth_sha256'],budgets=sorted(r['budget_id'] for r in group)))
    check_sources(manifest['sources'])
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='PASS',mode=inferred,source_manifest_sha256=file_hash(args.manifest),registered_plan_sha256=file_hash(HERE/'experiment_plan.json'),
        episodes=rows,paired_worlds=paired,complete_registered_case_set=True,cpu_s=time.process_time()-started,new_worlds=0,new_observations=0,
        required_artifact_kinds=sorted(ARTIFACTS),policy_validation='frozen production selector replay, not an independent selector implementation',
        quadrature_rerun=False,numerical_check='all archived main/refined probabilities and actual report input bindings',
        score_validation='recomputed using the simulator-independent evaluator; not a second separately implemented evaluator')
    (args.output/'review.json').write_bytes(raw(report)+b'\n');print(json.dumps(dict(status='PASS',episodes=len(rows),cpu_s=report['cpu_s'])))
if __name__=='__main__':main()
