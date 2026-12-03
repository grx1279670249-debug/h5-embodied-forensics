"""Bounded fixed x functional delivery; no registered main world is used."""
from pathlib import Path
import argparse,gzip,hashlib,json,resource,sys,time,traceback

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code'))
from forensics.sim.h5_bearing_x import (
    BearingXGeometry,BearingXEnv,WholeBridgeGeometry,WholeBridgeGeometryConfig,
    WholeBridgeConfig,MixedWorldConfig,X,YZ,score_bearing_x,action_property_gain,
)
from forensics.evidence.h5_mixed_ledger import sha
from copy import deepcopy
from forensics.sim.h5_bridge_env import WholeBridgeEnv
from datetime import datetime,timezone
import importlib.metadata


def save(path,value):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as f:
            f.write((json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode())


def load(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return json.load(f)


def execute(out,g,name,sequence,x_values,*,budget=20000.,controls=None,occluders=(),external=None):
    out.mkdir();(out/'steps').mkdir()
    config=WholeBridgeConfig(budget,len(sequence));world=MixedWorldConfig(inventory_quality_min=.75)
    env=BearingXEnv(config=config,geometry=g,world_config=world)
    before_task=env.public_task()
    start=env.reset(2026110702,episode_id='bearing_x_functional_'+name,x_values=x_values,
        execution_uniform_overrides=controls or {i:{'acquisition':.5} for i in range(1,len(sequence)+1)},
        visibility_occluders=occluders)
    assert before_task==start['task'] and 'x_fixture' not in start['task']
    initial_private=env.private_snapshot()
    save(out/'start.json.gz',start);save(out/'initial_private.json.gz',initial_private)
    gains=[];count=0;last=None
    for aid in sequence:
        gains.append({'action_id':aid,'gain_before':action_property_gain(start['task'],env.snapshot(),aid)})
        step=env.step({'action_id':aid});count+=1;save(out/'steps'/f'{count:04d}.json.gz',step);last=step
        assert step['end_reason']!='analysis_blocked',(name,step['execution'])
        if step['ended']:break
    extra=None
    if external is not None:
        obs=deepcopy(last['observations'][0])
        if external=='conflict':obs['measurements'][X]['value']+=.001
        if external=='forged':
            obs['execution_id']='unexecuted:exec';obs['capture_root']=obs['execution_id']+':capture'
            obs['processing_id']=obs['capture_root']+':processing';obs['id']=obs['processing_id']+':observation'
        before=env.snapshot()['execution']['elapsed_s']
        extra=env.receive_observation(obs,'functional_external_delivery')
        assert env.snapshot()['execution']['elapsed_s']==before
        assert extra['new_evidence'] is False
        assert extra['status']==('duplicate' if external=='duplicate' else 'conflict')
    end=env.finish();private=env.private_snapshot();facts=env.ledger.audit()
    for filename,value in [('end',end),('private',private),('facts',facts),('typed_audit',env.typed_state.audit()),
                           ('external_events',env.external_events()),('numerical',env.numerical_audit())]:save(out/(filename+'.json.gz'),value)
    scores=score_bearing_x(start,(load(out/'steps'/f'{i:04d}.json.gz') for i in range(1,count+1)),end,private,facts)
    save(out/'scores.json.gz',scores)
    result=dict(status='PASS',name=name,requests=count,end_reason=end['end_reason'],scores=scores,
                external_receipt=extra,public_property_gains=gains,
                x_values_are_private_fixture=True,base_execution_step_reused=True)
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    source_paths={Path(__file__).resolve()}
    for name,module in list(sys.modules.items()):
        path=getattr(module,'__file__',None)
        if name.startswith('forensics.') and path and Path(path).suffix=='.py':source_paths.add(Path(path).resolve())
    source_paths.add(ROOT/'code/forensics/tests/test_h5_bearing_x.py')
    source_paths.add(ROOT/'M3_交付记录/2026-11-12_柱表观先验与有界调度/实施规格_待审批.md')
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_paths)}
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),world_constructed=False,sources=sources,
        python=sys.version,numpy=importlib.metadata.version('numpy'),scipy=importlib.metadata.version('scipy'),
        fixture_seed=2026110702,main_seed_namespace_excluded=list(range(2026111201,2026111207)),
        fixed_request_limit=40,boundary_fixture_limit=12,boundary_request_limit_per_fixture=3,
        x_values_m=[0.,.01,-.01],x_error_model='ideal zero fixed bias and zero random residual; no field precision claim')
    (out/'frozen_sources_and_inputs.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n')
    base=WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))
    g=BearingXGeometry(base);cids=sorted(g.x_action_by_component)
    x_values={cid:(0.,.01,-.01)[i%3] for i,cid in enumerate(cids)}
    sequence=[aid for cid in cids for aid in (g.yz_action_by_component[cid],g.x_action_by_component[cid])]
    fixed=execute(out/'fixed_40',g,'fixed_40',sequence,x_values)
    assert fixed['requests']==40 and fixed['scores']['current_properties']==60 and fixed['scores']['x_current']==20
    assert all(abs(r['error'])<1e-12 for r in fixed['scores']['properties'] if r['property_id']==X)
    cid=cids[0];xid=g.x_action_by_component[cid];yzid=g.yz_action_by_component[cid];boundary=[]
    for name,geometry,seq,kwargs in [
        ('no_depth',BearingXGeometry(base,depth_capable=False),[yzid,xid],{}),
        ('no_registration',BearingXGeometry(base,registration_valid=False),[yzid,xid],{}),
        ('capture_failure',g,[xid],{'controls':{1:{'acquisition':0.}}}),
        ('request_budget',g,[xid],{'budget':.1}),
        ('processing_budget',g,[xid],{'budget':g.nominal_action_costs(xid,g.start)['total']-.4}),
        ('duplicate',g,[xid],{'external':'duplicate'}),
        ('conflict',g,[xid],{'external':'conflict'}),
        ('forged_capture',g,[xid],{'external':'forged'}),
        ('yz_only',g,[yzid],{}),
    ]:
        result=execute(out/name,geometry,name,seq,x_values,**kwargs);boundary.append(result)
        if name not in ('duplicate',):assert result['scores']['x_current']==0
        if name in ('no_depth','no_registration','yz_only'):assert result['scores']['current_properties']==2
    # Actual visibility blockers lie on only one registered target/reference ray.
    for role in ('target','reference'):
        visibility=g.actions[xid]['reference_visibility'];point=visibility[role+'_marker_world_m']
        box=dict(lower_m=[v-.001 for v in point],upper_m=[v+.001 for v in point])
        seen=g.bearing_reference_visibility(xid,[box])
        assert seen[role+'_qualified'] is False
        result=execute(out/(role+'_occluded'),g,role+'_occluded',[xid],x_values,occluders=[box])
        assert result['scores']['x_current']==0;boundary.append(result)
    # One final bounded fixture checks the unchanged y/z channel against the
    # real old executor, using the same actual action, slot and private seed.
    legacy_dir=out/'legacy_yz_compatibility';legacy_dir.mkdir()
    old=WholeBridgeEnv(config=WholeBridgeConfig(20000.,1),geometry=base,
                       world_config=MixedWorldConfig(inventory_quality_min=.75))
    old_start=old.reset(2026110702,episode_id='bearing_x_functional_yz_only',
                       execution_uniform_overrides={1:{'acquisition':.5}})
    old_step=old.step({'action_id':yzid});old_end=old.finish();old_private=old.private_snapshot()
    new_step=load(out/'yz_only/steps/0001.json.gz');new_private=load(out/'yz_only/private.json.gz')
    assert old_step['observations'][0]['measurements']==new_step['observations'][0]['measurements']
    assert old_private['mixed_world']['fixed_bias']==new_private['mixed_world']['fixed_bias']
    for b in cids:
        for prop in YZ:assert old_private['bearings'][b][prop]==new_private['bearings'][b][prop]
    for name,value in [('start',old_start),('step',old_step),('end',old_end),('private',old_private),('facts',old.ledger.audit())]:
        save(legacy_dir/(name+'.json.gz'),value)
    compatibility=dict(status='PASS',measurements_identical=True,all_twenty_yz_latents_identical=True,
        fixed_bias_identical=True,real_legacy_execution_requests=1,source_profiles_separately_versioned=True)
    (legacy_dir/'comparison.json').write_text(json.dumps(compatibility,ensure_ascii=False,indent=2)+'\n')
    boundary.append(dict(name='legacy_yz_compatibility',requests=1,scores=dict(x_current=0,current_properties=2),
                         end_reason=old_end['end_reason'],external_receipt=None))
    assert len(boundary)<=12 and all(r['requests']<=3 for r in boundary)
    source_changes=[r for r,h in sources.items() if hashlib.sha256((ROOT/r).read_bytes()).hexdigest()!=h]
    assert not source_changes,source_changes
    summary=dict(status='PASS',fixed_requests=fixed['requests'],boundary_fixtures=len(boundary),
        boundary_requests=sum(r['requests'] for r in boundary),fixed_current_properties=60,
        fixed_x_values=[0.,.01,-.01],ideal_x_only=True,main_seeds_used=[],main_trials_started=0,
        fixed_x_max_absolute_error=max(abs(r['error']) for r in fixed['scores']['properties'] if r['property_id']==X),
        frozen_source_count=len(sources),source_changes=source_changes,yz_compatibility=compatibility,
        boundary_results=[dict(name=r['name'],requests=r['requests'],x_current=r['scores']['x_current'],
            current_properties=r['scores']['current_properties'],end_reason=r['end_reason'],external_receipt=r['external_receipt']) for r in boundary])
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-limit-s',type=int,default=700)
    a=p.parse_args();resource.setrlimit(resource.RLIMIT_CPU,(a.cpu_limit_s,a.cpu_limit_s));resource.setrlimit(resource.RLIMIT_AS,(6*1024**3,6*1024**3))
    t=time.process_time();wall=time.monotonic();result=dict(status='FAIL')
    try:result=run(a.output)
    except Exception:result=dict(status='FAIL',traceback=traceback.format_exc())
    result.update(cpu_s=time.process_time()-t,wall_s=time.monotonic()-wall,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'resource_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['status']=='PASS' else 1)
