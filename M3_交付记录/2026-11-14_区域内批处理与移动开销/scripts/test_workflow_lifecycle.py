"""Fast process-accounting regression; never import a scientific producer."""
from pathlib import Path
import importlib.util,json,resource,sys,tempfile,time,types
HERE=Path(__file__).resolve();sys.path.insert(0,str(HERE.parent));sp=importlib.util.spec_from_file_location('tested_controller',HERE.parent/'workflow_controller.py')
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)

def exercise(fail_index=None,malformed=False):
    with tempfile.TemporaryDirectory(prefix='prior_queue_') as tmp:
        w=m.Workflow.__new__(m.Workflow);w.out=Path(tmp)/'workflow';w.out.mkdir()
        for n in ('logs','episodes','audits','analysis'):(w.out/n).mkdir()
        w.a=types.SimpleNamespace(package_root=Path(tmp),source_manifest=Path(tmp)/'source_manifest.json')
        w.main_bytes=1024**2;w.memory_limits=dict(main=1.,audit=1.,analysis=1.)
        m.can_admit=lambda memory,running:True
        rel=str((m.HERE.parent/'audit_prior_episode.py').relative_to(m.ROOT));w.manifest={'files':{rel:'explicit-controller-test-stub'}}
        m.save(w.a.source_manifest,w.manifest)
        proposal=Path(tmp)/'test_proposal.json';m.save(proposal,{'controller_test_only':True})
        gate=w.out/'main_gate.json';m.save(gate,dict(status='PASS',main_authorized=True,
            proposal_sha256=m.sha(proposal),source_manifest_sha256=m.sha(w.a.source_manifest)))
        w.main_registration=m.create_main_registration(w.a.package_root,w.out,proposal,gate,w.a.source_manifest)
        w.ledger=dict(concurrency=16,max_observed_concurrency=0,charged_cpu_s=7200.,main_phase_cpu_s=0.,audit_phase_cpu_s=0.,main_phase_cap_cpu_s=288000,
                      audit_phase_cap_cpu_s=108000,entries=[],main_episodes_launched=0,main_world_seeds_attempted=[],main_worlds_completed_successfully=0,
                      main_registration=w.main_registration)
        def fake(script,*args):
            args=list(map(str,args));target=Path(args[args.index('--output')+1]);target=target/'result.json' if script=='episode_runner.py' else target
            failure=script=='episode_runner.py' and target.parent.name==f'test_{fail_index:02d}' if fail_index is not None else False
            eid=target.parent.name if script=='episode_runner.py' else target.stem
            arm=m.ARMS[int(eid.rsplit('_',1)[1])%3]
            data=dict(status='FAIL' if failure else 'PASS',episode_id=eid,policy={'status':'PASS'},scoring={'status':'PASS'},
                scheduler={'status':'PASS','mode':'rail_block4'},contract=dict(scheduler_mode='rail_block4',execution_role='main',arm=arm),
                runtime_sources={'complete_manifest_sha256':m.sha(w.a.source_manifest)},missing_required_checks=[],
                audit_script_sha256='explicit-controller-test-stub',test_only=True)
            # Give the deliberate failure a clear opportunity to finish before
            # all successful placeholders; this tests stop-on-failure reliably.
            delay=.02 if fail_index is not None and script=='episode_runner.py' and not failure else 0
            code='from pathlib import Path;import sys,time;time.sleep('+repr(delay)+');p=Path('+repr(str(target))+');p.parent.mkdir(parents=True,exist_ok=True);p.write_text('+repr('{' if malformed and failure else json.dumps(data))+');sys.exit('+('1' if failure else '0')+')'
            return [sys.executable,'-c',code]
        w.command=fake
        rows=[dict(index=i,episode_id=f'test_{i:02d}',arm=['N-S','P-S','M-S'][i%3],private_condition='test_only',seed=i//3) for i in range(36)]
        w.batch(rows);entries=w.ledger['entries'];assert len({(e['kind'],e['episode']) for e in entries})==len(entries)
        if fail_index is None:
            assert w.ledger['status']=='PASS' and len(entries)==108 and w.ledger['main_episodes_launched']==36 and w.ledger['main_worlds_completed_successfully']==12
        else:
            assert w.ledger['status']=='FAIL' and any(e['status']=='FAIL' for e in entries) and w.ledger['unlaunched']
            first_failure=min(e['finished_utc'] for e in entries if e['status']=='FAIL')
            assert all(e['started_utc']<=first_failure for e in entries if e['kind']=='main'),'main launched after detecting failure'
            assert w.ledger['main_episodes_launched']<36
            bad=next(e for e in entries if e['kind']=='main' and e['index']==fail_index)
            assert bad['status']=='FAIL' and bad['cpu_s']>0,'failed/malformed child CPU was omitted'
        assert abs(w.ledger['charged_cpu_s']-7200-sum(e['cpu_s'] for e in entries))<1e-8
        assert m.sha(w.main_registration['path'])==w.main_registration['sha256'],'controller changed its permanent claim'
        return dict(status='PASS',case='all_children' if fail_index is None else 'malformed_child_retains_cpu' if malformed else 'failed_child_stops_new_main',job_count=len(entries),
            main_episodes_launched=w.ledger['main_episodes_launched'],permanent_claim_retained=True,child_cpu_s=sum(e['cpu_s'] for e in entries))

if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CPU,(30,resource.getrlimit(resource.RLIMIT_CPU)[1]))
    t=time.process_time();cases=[exercise(),exercise(5),exercise(5,True)]
    r=dict(status='PASS',cases=cases,scientific_worlds=0,observations=0,cpu_s=time.process_time()-t+sum(c['child_cpu_s'] for c in cases))
    assert r['cpu_s']<=30,'synthetic lifecycle tests exceeded their 30 CPU second bound'
    r['cpu_limit_s']=30;r['source_sha256']={str(p):m.sha(p) for p in (HERE,HERE.parent/'workflow_controller.py')}
    out=Path(sys.argv[1]);assert not out.exists();out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
