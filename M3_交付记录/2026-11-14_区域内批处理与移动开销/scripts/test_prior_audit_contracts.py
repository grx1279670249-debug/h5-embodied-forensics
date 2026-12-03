"""Small adversarial contract tests: structured fixtures only, no worlds."""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import resource
import sys
import tempfile
import gzip
import time

HERE=Path(__file__).resolve();ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT/'code'),str(HERE.parent)]
from verify_contracts import reject_private,verify_proposal,digest,file_sha
from audit_prior_episode import (verify_priority_table,verify_sidecar_transition,independent_zones,
    verify_prior_generation_order,variant_hashes,verify_location_record,peak_vmsize_kib,
    verify_preparation_equivalence,independent_rail_scan,verify_scheduler_record,
    verify_scheduler_transition,verify_core_choice_preservation,verify_baseline_pair,verify_scheduler_preparation)
from forensics.inference.h5_column_location_controls import build_location_controls


def task_fixture():
    registry={};surfaces={};columns=[]
    for st in ('A0','P1','P2','P3','A4'):
        for k in range(1,5):
            cid=f'{st}_B_G{k}';registry['bearing:'+cid]=dict(component_id=cid,task_kind='bearing')
        if st in ('A0','A4'):continue
        for k in (1,2):
            cid=f'{st}_C{k}';columns.append(cid);sid=cid+':shell'
            patches={cid+':p'+str(i):dict(area_m2=2. if i==2 else 1.,uv_m=[0.,z]) for i,z in enumerate((.5,3.,6.8))}
            surfaces[sid]=dict(kind='cylinder',height_m=7.)
            registry['inventory:'+cid]=dict(task_kind='inventory',component_id=cid,surface_id=sid,
                patches=patches,full_scope_patch_ids=list(patches),quality_min_inclusive=.75)
            registry['severe:'+cid]=dict(task_kind='severe',component_id=cid)
    for cid in ('RAIL_L','RAIL_R'):registry['inventory:'+cid]=dict(task_kind='inventory',component_id=cid)
    tid='inventory:P1_C1';pids=registry[tid]['full_scope_patch_ids']
    return dict(registry=registry,column_component_ids=columns,surfaces=surfaces,
        scheduler_task_order=list(registry),bridge_config=dict(spans_m=[20.,20.,20.,20.]),
        geometry_catalog_sha256='a'*64,actions={'a':dict(task_id=tid,qualified_patch_ids=pids)})


def signed(d):
    d=deepcopy(d);d.pop('sidecar_sha256',None);d['sidecar_sha256']=digest(d);return d


def transition_fixture(arm='N-S',mode='search',success=False):
    task=task_fixture();zones=independent_zones(task);zi=2;zone=zones[zi];tid='inventory:P1_C1'
    columns={k:[] for k,e in task['registry'].items() if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    before=signed(dict(arm=arm,priority_sha256='b'*64,zone_index=zi,visit_index=2,
        accepted_requests_in_visit=0,max_accepted_requests_per_visit=8,next_task_index_by_zone={z['zone_id']:0 for z in zones},
        region_task_order_by_zone={z['zone_id']:z['task_ids'] for z in zones},search_covered_patch_ids_by_task=columns,
        last_accepted_step=0,accepted_requests_total=0,zone_transitions=[],episode_id=None,
        inventory_probability_assessed=False,engineering_completion_assessed=False))
    decision=dict(arm=arm,priority_sha256='b'*64,choose_input_sidecar_sha256=before['sidecar_sha256'],
        zone_index=zi,visit_index=2,accepted_requests_before=0,region_pointer_before=0,
        task_id=tid,action_id='a',request_mode=mode)
    ex=dict(task_id=tid,action_id='a',step_index=1,episode_id='ep_fixture',id='x1',
        processing_completed=success,acquisition_success=success)
    pids=task['actions']['a']['qualified_patch_ids']
    obs=dict(status='completed',execution_id='x1',task_id=tid,coverage=[
        dict(patch_id=pids[0],status='observed',quality=.8),dict(patch_id=pids[1],status='observed',quality=.7),
        dict(patch_id=pids[2],status='not_observed',quality=None)])
    step=dict(execution=ex,snapshot=dict(episode_id='ep_fixture'),observations=[obs] if success else [])
    after=deepcopy(before);after['accepted_requests_in_visit']=1;after['accepted_requests_total']=1
    after['last_accepted_step']=1;after['episode_id']='ep_fixture'
    after['next_task_index_by_zone'][zone['zone_id']]=(zone['task_ids'].index(tid)+1)%len(zone['task_ids'])
    if mode=='search':after['search_covered_patch_ids_by_task'][tid]=sorted(pids)
    return task,before,decision,step,signed(after)


def rail_transition_fixture():
    """Synthetic public accepted-failure record, with a real fifth-side run."""
    task,before,decision,step,after=transition_fixture('M-S')
    classes={k:{pid:'external' for pid in e['patches']} for k,e in task['registry'].items()
             if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    table=build_location_controls(task,classes);left='inventory:RAIL_L';right='inventory:RAIL_R'
    zone=independent_zones(task)[1]
    before.update(zone_index=1,visit_index=1,accepted_requests_in_visit=4,last_accepted_step=4,
                  accepted_requests_total=4,episode_id='ep_fixture',priority_sha256=table['legacy_priority_sha256'])
    before['next_task_index_by_zone'][zone['zone_id']]=1;before=signed(before)
    history=dict(visit_index=1,zone_id=zone['zone_id'],last_task_id=left,consecutive_run=4,
                 accepted_by_task={left:4,right:0})
    state=dict(rail_batching_applied=True,preference_threshold=4,hard_per_side_quota=False,region_request_cap=8,
               counter_basis='environment-accepted rail task, not achieved physical pose',last_accepted_rail_visit=history)
    binding=dict(schema_version='h5.column_location_policy.v1.control_binding',
                 inherited_policy_version='h5.column_inventory_bounded_prior_policy.v1',arm='M-S',variant='M',
                 controls_sha256=table['priority_sha256'],legacy_priority_sha256=table['legacy_priority_sha256'],
                 variant_sha256=variant_hashes(table)['M'],coverage_mode='requested_nominal_plan',
                 world_or_seed_inputs=False,inventory_bayes_posterior_used=False)
    def wrap(record,kind,payload):
        r=deepcopy(record);r.update(location_policy_version='h5.column_location_policy.v1',location_control=binding)
        r['location_'+kind+'_sha256']=digest(r)
        r.update(scheduler_version='h5.rail_batch_policy.v1',scheduler_mode='rail_block4')
        r['scheduler_state' if kind=='sidecar' else 'scheduler_trace']=deepcopy(payload)
        r['scheduler_'+kind+'_sha256']=digest(r);return r
    before=wrap(before,'sidecar',state)
    task['actions']['a']['task_id']=left
    decision.update(zone_id=zone['zone_id'],zone_index=1,visit_index=1,accepted_requests_before=4,region_pointer_before=1,
                    task_id=left,priority_sha256=table['legacy_priority_sha256'],scan_order=[right,left],
                    choose_input_sidecar_sha256=before['sidecar_sha256'],sidecar_before_sha256=before['sidecar_sha256'],
                    task_summaries=[dict(task_id=left,best={'action_id':'a'}),dict(task_id=right,best=None)])
    trace=dict(applies_to_rail=True,zone_id=zone['zone_id'],visit_index=1,region_accepted_requests_before=4,
        base_scan_order=[right,left],applied_scan_order=[right,left],preferred_task_id=right,other_task_id=left,
        effective_last_task_id=left,effective_consecutive_before=4,preference_rule='prefer_other_side_after_four',
        selected_task_id=left,preferred_feasible=False,other_feasible=True,
        fallback_reason='preferred_side_unavailable_other_selected',
        input_scheduler_sidecar_sha256=before['scheduler_sidecar_sha256'],
        post_choose_scheduler_sidecar_sha256=before['scheduler_sidecar_sha256'])
    decision=wrap(decision,'decision',trace)
    step['execution'].update(task_id=left,step_index=5)
    after={k:deepcopy(v) for k,v in before.items() if not k.startswith(('location_','scheduler_'))}
    after.update(accepted_requests_in_visit=5,last_accepted_step=5,accepted_requests_total=5)
    state=deepcopy(state);state['last_accepted_rail_visit']['consecutive_run']=5
    state['last_accepted_rail_visit']['accepted_by_task'][left]=5
    after=wrap(signed(after),'sidecar',state)
    return task,table,before,decision,step,after


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    resource.setrlimit(resource.RLIMIT_CPU,(120,resource.getrlimit(resource.RLIMIT_CPU)[1]))
    cpu=time.process_time();results=[]
    def check(name,fn,refuse=False):
        try:
            fn();ok=not refuse;error=None if ok else 'invalid input was accepted'
        except (ValueError,KeyError) as e:
            ok=refuse;error=None if ok else repr(e)
        except Exception as e:ok=False;error=repr(e)
        results.append(dict(name=name,status='PASS' if ok else 'FAIL',error=error))
    check('frozen proposal and original source binding',verify_proposal)
    for value in ({'seed':1},{'truth_id':'t'},{'world_condition':'uniform'},
                  {'id':'ep_aligned_01'},{'id':'ep_2026111401'},{'arbitrary':2026111401}):
        check('private isolation '+str(value),lambda v=value:reject_private(v,(2026111401,)),True)
    check('public scope declarations allowed',lambda:reject_private({'private_condition_disclosed':False,'engineering_ratio':[3,1],'id':'ep_0abc'}))
    task=task_fixture();classes={k:{pid:'external' for pid in e['patches']} for k,e in task['registry'].items()
        if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    table=build_location_controls(task,classes)
    check('independent priority arithmetic',lambda:verify_priority_table(task,table,classes))
    tid=next(iter(table['tasks']));pid=next(iter(table['tasks'][tid]['patches']))
    altered=deepcopy(table);altered['tasks'][tid]['patches'][pid]['pi_P']+=.01
    altered['priority_sha256']=digest({k:v for k,v in altered.items() if k!='priority_sha256'})
    check('rehashed weight corruption rejected',lambda:verify_priority_table(task,altered,classes),True)
    wrong_classes=deepcopy(classes);wrong_classes[tid][pid]='boundary_unknown'
    check('nonpublic geometry class rejected',lambda:verify_priority_table(task,table,wrong_classes),True)
    bad_m=deepcopy(table);bad_m['tasks'][tid]['patches'][pid]['pi_M']+=.01
    bad_m['priority_sha256']=digest({k:v for k,v in bad_m.items() if k!='priority_sha256'})
    check('rehashed M mass corruption rejected',lambda:verify_priority_table(task,bad_m,classes),True)
    cross_area=deepcopy(table);large=next(p for p,r in cross_area['tasks'][tid]['patches'].items() if r['area_m2']==2.)
    cross_area['tasks'][tid]['permutation']['donor_map'][pid]=large
    cross_area['priority_sha256']=digest({k:v for k,v in cross_area.items() if k!='priority_sha256'})
    check('M cross-area donor rejected',lambda:verify_priority_table(task,cross_area,classes),True)
    contaminated=deepcopy(task);contaminated['private_condition']='aligned'
    check('private construction input rejected',lambda:build_location_controls(contaminated,classes),True)
    for arm in ('N-S','P-S','M-S'):
        for success in (False,True):
            task,before,decision,step,after=transition_fixture(arm,success=success)
            check(arm+f' success={success}',lambda t=task,b=before,d=decision,s=step,z=after,a=arm:verify_sidecar_transition(b,d,s,z,t,a))
            bad=deepcopy(after);bad['search_covered_patch_ids_by_task']['inventory:P1_C2']=['P1_C2:p0'];bad=signed(bad)
            check(arm+' cross-task mask rejected',lambda t=task,b=before,d=decision,s=step,z=bad,a=arm:verify_sidecar_transition(b,d,s,z,t,a),True)
    task,before,decision,step,after=transition_fixture('M-S','review',True)
    check('review does not become search coverage',lambda:verify_sidecar_transition(before,decision,step,after,task,'M-S'))
    bad=deepcopy(after);bad['accepted_requests_in_visit']=9;bad=signed(bad)
    check('visit cap corruption rejected',lambda:verify_sidecar_transition(before,decision,step,bad,task,'M-S'),True)
    bad=deepcopy(after);bad['next_task_index_by_zone']['station:A4']=1;bad=signed(bad)
    check('unselected region pointer rejected',lambda:verify_sidecar_transition(before,decision,step,bad,task,'M-S'),True)
    check('unapproved feedback arm rejected',lambda:verify_sidecar_transition(before,decision,step,after,task,'P-F'),True)
    def rail_case(pointer,visit,last_visit,last_task,run,available,scan,selected,next_run,fallback):
        actual=independent_rail_scan(['L','R'],pointer,visit,last_visit,last_task,run,
                                     {t:({'action_id':t} if t in available else None) for t in ['L','R']})
        if (actual['scan_order'],actual['selected_task_id'],actual['consecutive_run_after'],actual['fallback']) != (scan,selected,next_run,fallback):
            raise ValueError('independent block/fallback fixture differs')
    cases=[('initial inherited pointer',1,3,None,None,0,{'L','R'},['R','L'],'R',1,False),
           ('continue real block',1,3,3,'L',3,{'L','R'},['L','R'],'L',4,False),
           ('switch after four',1,3,3,'L',4,{'L','R'},['R','L'],'R',1,False),
           ('current unavailable before four',0,3,3,'L',2,{'R'},['L','R'],'R',1,True),
           ('other unavailable allows fifth',0,3,3,'L',4,{'L'},['R','L'],'L',5,True),
           ('other unavailable allows eighth without reset',0,3,3,'L',7,{'L'},['R','L'],'L',8,True),
           ('other returns after overlong block',0,3,3,'L',6,{'L','R'},['R','L'],'R',1,False),
           ('revisit starts original pointer',1,5,3,'L',7,{'L','R'},['R','L'],'R',1,False),
           ('neither available',0,3,3,'L',4,set(),['R','L'],None,4,False)]
    for name,*args in cases:check('independent rail '+name,lambda args=args:rail_case(*args))
    check('rail fabricated zero continuing count rejected',lambda:independent_rail_scan(['L','R'],0,3,3,'L',0,{'L':{},'R':{}}),True)
    check('rail duplicate side rejected',lambda:independent_rail_scan(['L','L'],0,3,None,None,0,{'L':{}}),True)
    check('exact inherited choose AST and scoring dependencies',verify_core_choice_preservation)
    rt,rtab,rb,rd,rs,ra=rail_transition_fixture()
    check('new scheduler before sidecar binding',lambda:verify_scheduler_record(rb,rtab,'M-S','rail_block4','sidecar'))
    check('new scheduler decision binding',lambda:verify_scheduler_record(rd,rtab,'M-S','rail_block4','decision'))
    check('new scheduler after sidecar binding',lambda:verify_scheduler_record(ra,rtab,'M-S','rail_block4','sidecar'))
    check('failed fifth same-side request counted independently',lambda:verify_scheduler_transition(rb,rd,rs,ra,rt,'rail_block4'))
    check('failed fifth same-side request preserves old quota/mask',lambda:verify_sidecar_transition(rb,rd,rs,ra,rt,'M-S'))
    for key,value in [('fallback_reason',None),('effective_consecutive_before',0),('preferred_feasible',True),
                      ('applied_scan_order',['inventory:RAIL_L','inventory:RAIL_R']),
                      ('post_choose_scheduler_sidecar_sha256','0'*64)]:
        altered=deepcopy(rd);altered['scheduler_trace'][key]=value
        altered['scheduler_decision_sha256']=digest({k:v for k,v in altered.items() if k!='scheduler_decision_sha256'})
        check('rehashed false rail trace rejected '+key,
              lambda d=altered:verify_scheduler_transition(rb,d,rs,ra,rt,'rail_block4'),True)
    for field,value in [('consecutive_run',1),('accepted_by_task',{'inventory:RAIL_L':4,'inventory:RAIL_R':0})]:
        altered=deepcopy(ra);altered['scheduler_state']['last_accepted_rail_visit'][field]=value
        altered['scheduler_sidecar_sha256']=digest({k:v for k,v in altered.items() if k!='scheduler_sidecar_sha256'})
        check('rehashed failed-request history corruption rejected '+field,
              lambda z=altered:verify_scheduler_transition(rb,rd,rs,z,rt,'rail_block4'),True)
    core=deepcopy(before);core['priority_sha256']=table['legacy_priority_sha256'];core=signed(core)
    wrapped=dict(core,location_policy_version='h5.column_location_policy.v1',location_control=dict(
        schema_version='h5.column_location_policy.v1.control_binding',inherited_policy_version='h5.column_inventory_bounded_prior_policy.v1',
        arm='M-S',variant='M',controls_sha256=table['priority_sha256'],legacy_priority_sha256=table['legacy_priority_sha256'],
        variant_sha256=variant_hashes(table)['M'],coverage_mode='requested_nominal_plan',world_or_seed_inputs=False,
        inventory_bayes_posterior_used=False))
    wrapped['location_sidecar_sha256']=digest(wrapped)
    check('new wrapper preserves independent core binding',lambda:verify_location_record(wrapped,table,'M-S','sidecar'))
    for field,value in [('controls_sha256','0'*64),('variant','P'),('private_condition','uniform')]:
        invalid=deepcopy(wrapped);invalid['location_control'][field]=value
        invalid['location_sidecar_sha256']=digest({k:v for k,v in invalid.items() if k!='location_sidecar_sha256'})
        check('location binding mutation rejected '+field,lambda v=invalid:verify_location_record(v,table,'M-S','sidecar'),True)
    with tempfile.TemporaryDirectory(prefix='location_order_audit_') as temp:
        base=Path(temp);execution=base/'project';episode=base/'episode';episode.mkdir();(execution/'public').mkdir(parents=True)
        global_file=execution/'public/controls.json.gz'
        def gz(path,value):
            with gzip.open(path,'wt') as f:json.dump(value,f)
        gz(global_file,table);gz(episode/'priority_table.json.gz',table);gz(episode/'initial_private.json.gz',{'test_only':True})
        hashes={v+'-S':h for v,h in variant_hashes(table).items()}
        freeze=dict(schema_version='h5.column_location_prior_freeze.v1',stage_index=1,freeze_monotonic_ns=10,
            world_reset_started=False,all_variants=['N-S','P-S','M-S'],all_variant_sha256=hashes,
            controls_file_sha256=file_sha(episode/'priority_table.json.gz'),controls_sha256=table['priority_sha256'],
            global_controls_file_sha256=file_sha(global_file),global_controls_path=str(global_file))
        (episode/'prior_freeze.json').write_text(json.dumps(freeze))
        generation=dict(schema_version='h5.column_location_world_generation.v1',stage_index=2,
            reset_start_monotonic_ns=20,reset_end_monotonic_ns=30,prior_freeze_sha256=file_sha(episode/'prior_freeze.json'),
            controls_sha256=table['priority_sha256'],initial_private_sha256=file_sha(episode/'initial_private.json.gz'),world_kind='synthetic_damage_state')
        (episode/'world_generation_receipt.json').write_text(json.dumps(generation))
        manifest=base/'source_manifest.json';manifest.write_text(json.dumps({'files':{'public/controls.json.gz':file_sha(global_file)}}))
        plan=dict(all_variant_sha256=hashes,controls_sha256=table['priority_sha256'],
            priority_file_sha256=file_sha(episode/'priority_table.json.gz'),prior_freeze_sha256=file_sha(episode/'prior_freeze.json'))
        proposal=dict(public_controls_path='public/controls.json.gz',runs=[{'seed':s} for s in range(2026111401,2026111413)])
        runtime=dict(execution_root=str(execution),complete_manifest_path=str(manifest))
        check('all priors frozen before reset',lambda:verify_prior_generation_order(episode,plan,table,proposal,runtime))
        for field,value in [('world_reset_started',True),('freeze_monotonic_ns',40),('all_variants',['N-S','P-S'])]:
            invalid=deepcopy(freeze);invalid[field]=value;(episode/'prior_freeze.json').write_text(json.dumps(invalid))
            check('invalid generation ordering '+field,lambda:verify_prior_generation_order(episode,plan,table,proposal,runtime),True)
        (episode/'prior_freeze.json').write_text(json.dumps(freeze))
        invalid=deepcopy(generation);invalid['initial_private_sha256']='0'*64
        (episode/'world_generation_receipt.json').write_text(json.dumps(invalid))
        check('initial private binding rejected',lambda:verify_prior_generation_order(episode,plan,table,proposal,runtime),True)
    actual_proposal=json.loads((HERE.parents[1]/'proposal.json').read_text())
    evidence_path=ROOT/actual_proposal.get('legacy_np_equivalence_path',
        'M3_交付记录/2026-11-14_合成损伤与位置先验归因/preparation_evidence/legacy_np_equivalence.json')
    if evidence_path.is_file():
        evidence=json.loads(evidence_path.read_text());evidence_files=dict(evidence['source_sha256'])
        evidence_files[str(evidence_path.relative_to(ROOT))]=file_sha(evidence_path)
        evidence_files[evidence['execution']['log_path']]=evidence['execution']['log_sha256']
        evidence_files[evidence['public_controls_binding']['path']]=evidence['public_controls_binding']['sha256']
        evidence_files[actual_proposal['public_controls_path']]=file_sha(ROOT/actual_proposal['public_controls_path'])
        with gzip.open(ROOT/actual_proposal['public_controls_path'],'rt') as f:actual_table=json.load(f)
        with tempfile.TemporaryDirectory(prefix='location_compatibility_audit_') as temp:
            mp=Path(temp)/'source_manifest.json';mp.write_text(json.dumps({'files':evidence_files}))
            runtime=dict(execution_root=str(ROOT),complete_manifest_path=str(mp))
            check('real preparation compatibility source log control binding',
                  lambda:verify_preparation_equivalence(runtime,actual_table,actual_proposal))
            bad_files=dict(evidence_files);bad_files[evidence['execution']['log_path']]='0'*64
            mp.write_text(json.dumps({'files':bad_files}))
            check('compatibility missing frozen log identity rejected',
                  lambda:verify_preparation_equivalence(runtime,actual_table,actual_proposal),True)
    else:
        results.append(dict(name='real preparation compatibility source log control binding',status='PENDING',
                            error='preparation equivalence receipt not available yet'))
    rail_evidence=HERE.parents[1]/'preparation_evidence/rail_batch_equivalence.json'
    rail=json.loads(rail_evidence.read_text());rail_files=dict(rail['source_sha256'])
    rail_files.update(rail['public_fixture_input_sha256'])
    rail_files[str(rail_evidence.relative_to(ROOT))]=file_sha(rail_evidence)
    for block,key in [(rail['execution'],'log'),(rail['execution'],'test_receipt'),(rail['diagnosis'],'script')]:
        rail_files[block[key+'_path']]=block[key+'_sha256']
    rail_files[rail['diagnosis']['path']]=rail['diagnosis']['sha256']
    with tempfile.TemporaryDirectory(prefix='rail_preparation_binding_') as temp:
        mp=Path(temp)/'source_manifest.json';mp.write_text(json.dumps({'files':rail_files}))
        rr=dict(execution_root=str(ROOT),complete_manifest_path=str(mp))
        check('rail fixed tests/log/diagnosis fully source-bound',lambda:verify_scheduler_preparation(rr))
        rail_files[rail['execution']['log_path']]='0'*64
        mp.write_text(json.dumps({'files':rail_files}))
        check('rail fixed test log absent from complete freeze rejected',lambda:verify_scheduler_preparation(rr),True)
    # Read one already signed baseline for provenance tests only. Its private
    # evaluation object is never supplied to a policy or used to tune batching.
    from baseline_evidence_reader import load_baseline_evidence
    index_path=HERE.parents[1]/actual_proposal['baseline_reuse']['index']['path']
    bundle=load_baseline_evidence(index_path,project_root=ROOT,selected_key=('aligned',2026111401,'N-S'))
    record=bundle['entries'][('aligned',2026111401,'N-S')]
    bplan=deepcopy(record['declared_plan']);bplan.update(scheduler_mode='rail_block4',
        baseline_episode_id=record['entry']['episode_id'],baseline_evidence_sha256=file_sha(index_path),
        proposal_sha256=file_sha(HERE.parents[1]/'proposal.json'))
    btruth={'static_private_object_sha256':record['static_private_sha256']}
    with gzip.open(record['paths']['start'],'rt') as f:btask=json.load(f)['task']
    with gzip.open(ROOT/actual_proposal['public_controls_path'],'rt') as f:btable=json.load(f)
    files=dict(actual_proposal['shared_production_sha256'])
    files.update({str(Path(p).relative_to(ROOT)):h for p,h in bundle['receipt']['reference_sha256'].items()})
    with tempfile.TemporaryDirectory(prefix='rail_baseline_contract_') as temp:
        mp=Path(temp)/'source_manifest.json';mp.write_text(json.dumps({'files':files}))
        pairdir=Path(temp)/'episode';pairdir.mkdir()
        (pairdir/'baseline_pairing_receipt.json').write_text(json.dumps(dict(status='PASS',
            baseline_episode_id=bplan['baseline_episode_id'],baseline_evidence_sha256=bplan['baseline_evidence_sha256'],
            static_private_sha256=btruth['static_private_object_sha256'],public_task_sha256=btask['task_sha256'],before_first_action=True)))
        runtime=dict(execution_root=str(ROOT),complete_manifest_path=str(mp),
                     recorded_environment=dict(record['runtime_environment'],execution_root=str(ROOT)))
        check('one signed baseline static/public/config/environment/source pair',
              lambda:verify_baseline_pair(bplan,btask,btruth,btable,actual_proposal,runtime,directory=pairdir))
        wrong=dict(btruth,static_private_object_sha256='0'*64)
        check('paired static-state mismatch rejected',
              lambda:verify_baseline_pair(bplan,btask,wrong,btable,actual_proposal,runtime,directory=pairdir),True)
        wrong_task=deepcopy(btask);wrong_task['time_budget_s']+=1
        wrong_task['task_sha256']=digest({k:v for k,v in wrong_task.items() if k!='task_sha256'})
        check('rehashed paired public-task mismatch rejected',
              lambda:verify_baseline_pair(bplan,wrong_task,btruth,btable,actual_proposal,runtime,directory=pairdir),True)
        wrong_run=deepcopy(runtime);wrong_run['recorded_environment']['numpy']='unregistered-version'
        check('paired actual numeric environment mismatch rejected',
              lambda:verify_baseline_pair(bplan,btask,btruth,btable,actual_proposal,wrong_run,directory=pairdir),True)
        wrong_plan=deepcopy(bplan);wrong_plan['all_variant_sha256']['M-S']='0'*64
        check('paired prior map mismatch rejected',
              lambda:verify_baseline_pair(wrong_plan,btask,btruth,btable,actual_proposal,runtime,directory=pairdir),True)
        omitted=dict(files);omitted.pop(str((HERE.parents[1]/'baseline_evidence/signoff.json').relative_to(ROOT)))
        mp.write_text(json.dumps({'files':omitted}))
        check('baseline signoff absent from new complete freeze rejected',
              lambda:verify_baseline_pair(bplan,btask,btruth,btable,actual_proposal,runtime,directory=pairdir),True)
        mp.write_text(json.dumps({'files':files}))
        pair=json.loads((pairdir/'baseline_pairing_receipt.json').read_text());pair['before_first_action']=False
        (pairdir/'baseline_pairing_receipt.json').write_text(json.dumps(pair))
        check('late baseline pairing declaration rejected',
              lambda:verify_baseline_pair(bplan,btask,btruth,btable,actual_proposal,runtime,directory=pairdir),True)
    result=dict(status='PASS' if all(r['status']=='PASS' for r in results) else 'FAIL',checks=len(results),results=results,
        cpu_s=time.process_time()-cpu,new_worlds=0,new_observations=0,new_posteriors=0,
        peak_vmsize_kib=peak_vmsize_kib(),
        test_scope='structured public fixtures plus one signed historical baseline binding and negative mutations; no actual simulation',
        signed_historical_baseline_rows_read=1,private_evaluation_records_supplied_to_policy=False,
        sources={str(f.relative_to(ROOT)):file_sha(f) for f in [HERE,HERE.parent/'verify_contracts.py',HERE.parent/'audit_prior_episode.py',
            HERE.parent/'baseline_evidence_reader.py',ROOT/'code/forensics/policies/h5_rail_batch_policy.py',
            ROOT/'code/forensics/policies/h5_column_prior_policy.py',ROOT/'code/forensics/policies/h5_column_location_policy.py',
            ROOT/'code/forensics/inference/h5_column_location_controls.py',ROOT/'code/forensics/policies/h5_inventory_compiled_policy.py']})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],checks=len(results),cpu_s=result['cpu_s'],failures=[r for r in results if r['status']!='PASS']),ensure_ascii=False))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
