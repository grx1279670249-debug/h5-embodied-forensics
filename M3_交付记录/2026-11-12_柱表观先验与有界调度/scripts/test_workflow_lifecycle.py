"""Fast process-accounting regression; never import a scientific producer."""
from pathlib import Path
import importlib.util,json,sys,tempfile,time,types
HERE=Path(__file__).resolve();sp=importlib.util.spec_from_file_location('tested_controller',HERE.parent/'workflow_controller.py')
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)

def exercise(fail_index=None):
    with tempfile.TemporaryDirectory(prefix='prior_queue_') as tmp:
        w=m.Workflow.__new__(m.Workflow);w.out=Path(tmp)/'workflow';w.out.mkdir()
        for n in ('logs','episodes','audits','analysis'):(w.out/n).mkdir()
        w.a=types.SimpleNamespace(package_root=Path(tmp),source_manifest=Path(tmp)/'unused_manifest')
        w.main_bytes=1024**2
        rel=str((m.HERE.parent/'audit_prior_episode.py').relative_to(m.ROOT));w.manifest={'files':{rel:'explicit-controller-test-stub'}}
        w.ledger=dict(concurrency=6,charged_cpu_s=7200.,main_phase_cpu_s=0.,audit_phase_cpu_s=0.,main_phase_cap_cpu_s=194400,
                      audit_phase_cap_cpu_s=64800,entries=[],main_episodes_launched=0,main_world_seeds_attempted=[],main_worlds_completed_successfully=0)
        def fake(script,*args):
            args=list(map(str,args));target=Path(args[args.index('--output')+1]);target=target/'result.json' if script=='episode_runner.py' else target
            failure=script=='episode_runner.py' and target.parent.name==f'test_{fail_index:02d}' if fail_index is not None else False
            data={'status':'FAIL' if failure else 'PASS','policy':{'status':'PASS'},'scoring':{'status':'PASS'},'audit_script_sha256':'explicit-controller-test-stub','test_only':True}
            code='from pathlib import Path;import sys;p=Path('+repr(str(target))+');p.parent.mkdir(parents=True,exist_ok=True);p.write_text('+repr(json.dumps(data))+');sys.exit('+('1' if failure else '0')+')'
            return [sys.executable,'-c',code]
        w.command=fake
        rows=[dict(index=i,episode_id=f'test_{i:02d}',arm=['N-S','P-S','N-F','P-F'][i%4],private_condition='test_only',seed=i//4) for i in range(24)]
        w.batch(rows);entries=w.ledger['entries'];assert len({(e['kind'],e['episode']) for e in entries})==len(entries)
        if fail_index is None:
            assert w.ledger['status']=='PASS' and len(entries)==72 and w.ledger['main_episodes_launched']==24 and w.ledger['main_worlds_completed_successfully']==6
        else:assert w.ledger['status']=='FAIL' and any(e['status']=='FAIL' for e in entries) and w.ledger['unlaunched']
        assert abs(w.ledger['charged_cpu_s']-7200-sum(e['cpu_s'] for e in entries))<1e-8
        return dict(status='PASS',case='all_children' if fail_index is None else 'failed_child_stops_new_main',job_count=len(entries),child_cpu_s=sum(e['cpu_s'] for e in entries))

if __name__=='__main__':
    t=time.process_time();cases=[exercise(),exercise(5)]
    r=dict(status='PASS',cases=cases,scientific_worlds=0,observations=0,cpu_s=time.process_time()-t+sum(c['child_cpu_s'] for c in cases))
    out=Path(sys.argv[1]);assert not out.exists();out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
