"""Authorized rail-batching intervention runner with reused-world identity: neutral public IDs, private condition, delta archive."""
from __future__ import annotations
import argparse,copy,gc,hashlib,importlib.util,json,resource,sys,time,traceback,shutil
from pathlib import Path
from collections import Counter
from dataclasses import asdict
HERE=Path(__file__).resolve();ROOT=HERE.parents[3];PKG=HERE.parents[1]
OLD=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略'
sys.path[:0]=[str(HERE.parent),str(ROOT/'code'),str(OLD/'scripts')]
spec=importlib.util.spec_from_file_location('frozen_prior_archive_helpers',OLD/'scripts/episode_runner.py')
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
fp=archive.fp
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_world import MixedWorldConfig
from forensics.sim.h5_column_prior_env import ColumnPriorEnv,WholeBridgeConfig
from forensics.policies.h5_column_location_policy import ARMS
from forensics.policies.h5_rail_batch_policy import RailBatchPolicy,SCHEDULERS
from baseline_evidence_reader import static_private,digest
from forensics.inference.h5_column_location_controls import validate_location_controls

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def sources():
    files=[p for p in (ROOT/'code/forensics').rglob('*.py') if not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(ROOT/'code/forensics').parts)]
    for folder in (HERE.parent,OLD/'scripts',ROOT/'M3_交付记录/2026-11-07_全桥基础环境与范围合同/scripts'):
        files+=list(folder.glob('*.py'))
    files+=[ROOT/'code/forensics/fixtures/h5_offline_v1/public/case_0001.json',PKG/'proposal.json',PKG/'授权记录.json',
            OLD/'public_route_budget_v1/budget_tiers.json',OLD/'public_route_budget_v1/route_C-pier.json',ROOT/json.loads((PKG/'proposal.json').read_text())['public_controls_path'],PKG/'baseline_evidence/index.json']
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}

class Writer(archive.DeltaEpisode):
    def append(self,step,decision,before,after):
        super().append(step,decision)
        fp.save(self.steps/f'{self.count:04d}.policy.json.gz',dict(before=before,after=after))
    def finish(self,end,events,*,episode_id,termination,initial,final):
        fp.save(self.directory/'end.json.gz',end)
        fp.save(self.directory/'episode_meta.json',dict(schema_version='h5.column_prior_delta_episode.v1',episode_id=episode_id,
            steps=self.count,external_events=events,controller_termination=termination,policy_initial=initial,policy_final=final,
            archive='copy-on-write step deltas and exact policy sidecars',formal_effectiveness_claim=False,
            full_task_complete=False,engineering_grade=None,engineering_grade_status='NOT_ASSESSED'))

def run(args):
    proposal=json.loads((PKG/'proposal.json').read_text());auth=json.loads((PKG/'授权记录.json').read_text())
    assert auth['status']=='AUTHORIZED' and auth['approved_proposal_sha256']==sha(PKG/'proposal.json')
    seeds={r['seed'] for r in proposal['runs']}
    baseline_path=PKG/proposal['baseline_reuse']['index']['path']
    assert sha(baseline_path)==proposal['baseline_reuse']['index']['sha256']
    baseline_index=json.loads(baseline_path.read_text())
    matched=[r for r in baseline_index['entries'] if r['seed']==args.seed and r['arm']==args.arm and r['private_condition']==args.private_condition]
    baseline=matched[0] if len(matched)==1 else None
    if args.execution_role=='main':
        assert args.budget==6332 and args.max_requests==2263
        assert args.scheduler==proposal['new_scheduler']['mode']=='rail_block4' and baseline is not None
        assert dict(private_condition=args.private_condition,seed=args.seed,arm=args.arm) in proposal['runs']
        gate=json.loads(Path(args.gate).read_text()) if args.gate else {}
        assert gate.get('status')=='PASS' and gate.get('main_authorized') is True,'probe gate required before any main world'
        assert args.source_manifest,'frozen execution sources required for main'
        assert gate.get('proposal_sha256')==sha(PKG/'proposal.json') and gate.get('source_manifest_sha256')==sha(args.source_manifest)
        matrix=json.loads((Path(args.gate).parent/'registered_matrix.json').read_text())
        assert matrix['proposal_sha256']==sha(PKG/'proposal.json') and matrix['gate_sha256']==sha(args.gate)
        assert matrix.get('scheduler_mode')=='rail_block4'
        assert sum(r['episode_id']==args.episode_id and r['seed']==args.seed and r['arm']==args.arm and r['private_condition']==args.private_condition for r in matrix['runs'])==1,'neutral identity must match the pre-registered main tuple'
    else:assert args.seed not in seeds,'preparation cannot sample registered main seeds'
    assert args.episode_id.startswith('ep_') and not any(x in args.episode_id for x in [str(args.seed),args.private_condition,args.arm]),'public ID must be neutral'
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    assert 16*1024**2<=args.output_limit_bytes<=4*1024**3
    fp.OUTPUT_LIMIT_BYTES=args.output_limit_bytes;fp.configure_storage(output)
    frozen=sources()
    if args.source_manifest:
        manifest=json.loads(Path(args.source_manifest).read_text())
        for rel,h in manifest['files'].items():assert sha(ROOT/rel)==h,'frozen file differs: '+rel
    import numpy,scipy,mpmath
    env_record=dict(python=sys.version,numpy=numpy.__version__,scipy=scipy.__version__,mpmath=mpmath.__version__,execution_root=str(ROOT))
    if args.execution_role=='main':
        assert all(env_record[k]==baseline['runtime_environment'][k] for k in ('python','numpy','scipy','mpmath')),'baseline numerical environment differs'
    fp.save(output/'source_binding.json',dict(files=frozen,environment=env_record,before_world_generation=True,
        source_manifest_sha256=sha(args.source_manifest) if args.source_manifest else None,
        new_env_source=str(Path(sys.modules[ColumnPriorEnv.__module__].__file__).resolve())))
    started=time.monotonic();cpu0=time.process_time();phase=Counter();env=None
    try:
        t=time.process_time();g=WholeBridgeGeometry(WholeBridgeGeometryConfig(**proposal['base_geometry_config']));phase['geometry']+=time.process_time()-t
        config=WholeBridgeConfig(args.budget,args.max_requests);wc=MixedWorldConfig(**proposal['base_world_config'])
        plan=dict(episode_id=args.episode_id,arm=args.arm,policy=args.arm,scheduler_mode=args.scheduler,baseline_episode_id=baseline['episode_id'] if baseline is not None else None,baseline_evidence_sha256=sha(baseline_path),tier='scarce' if args.budget==6332 else 'preparation',seed=args.seed,private_condition=args.private_condition,
            execution_role=args.execution_role,proposal_sha256=sha(PKG/'proposal.json'),world_config=asdict(wc),geometry_config=asdict(g.config),
            config=asdict(config),source_binding_sha256=sha(output/'source_binding.json'),archive='delta',
            budget_file_sha256=proposal['base_budget_file_sha256'],route_file_sha256=sha(archive.ROUTE_FILE),
            output_limit_bytes=args.output_limit_bytes,formal_effectiveness_claim=False,engineering_grade_status='NOT_ASSESSED')
        env=ColumnPriorEnv(condition=args.private_condition,config=config,geometry=g,world_config=wc)
        # The priority is constructed and archived before reset constructs any world.
        global_controls=ROOT/proposal['public_controls_path']
        import gzip
        priority=json.loads(gzip.decompress(global_controls.read_bytes()))
        validate_location_controls(env.public_task(),priority)
        shutil.copyfile(global_controls,output/'priority_table.json.gz')
        variant_hashes={}
        for variant in ('N','P','M'):
            values={tid:{pid:row['pi_'+variant] for pid,row in entry['patches'].items()} for tid,entry in priority['tasks'].items()}
            variant_hashes[variant+'-S']=hashlib.sha256((json.dumps(values,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
        controls_sha=priority.get('controls_sha256',priority.get('priority_sha256'))
        freeze=dict(schema_version='h5.column_location_prior_freeze.v1',stage_index=1,
            freeze_monotonic_ns=time.monotonic_ns(),world_reset_started=False,
            all_variants=['N-S','P-S','M-S'],all_variant_sha256=variant_hashes,
            controls_file_sha256=sha(output/'priority_table.json.gz'),controls_sha256=controls_sha,
            global_controls_file_sha256=sha(global_controls),global_controls_path=str(global_controls))
        fp.save(output/'prior_freeze.json',freeze)
        plan['priority_sha256']=priority['priority_sha256'];plan['priority_file_sha256']=sha(output/'priority_table.json.gz');plan['controls_sha256']=controls_sha;plan['all_variant_sha256']=variant_hashes;plan['prior_freeze_sha256']=sha(output/'prior_freeze.json')
        fp.save(output/'declared_plan.json',plan)
        t=time.process_time();reset_start=time.monotonic_ns();start=env.reset(args.seed,episode_id=args.episode_id);reset_end=time.monotonic_ns();phase['reset']+=time.process_time()-t
        policy=RailBatchPolicy(start['task'],priority,arm=args.arm,scheduler=args.scheduler)
        initial=policy.snapshot();writer=Writer(output,start);snapshot=start['snapshot'];del start
        initial_private=env.private_snapshot()
        fp.save(output/'initial_private.json.gz',initial_private)
        if args.execution_role=='main':
            actual_static=digest(static_private(initial_private))
            assert actual_static==baseline['static_private_sha256'],'reused base-world static state differs'
            assert env.public_task()['task_sha256']==baseline['public_task_sha256'],'reused public task differs'
            pair=dict(status='PASS',baseline_episode_id=baseline['episode_id'],baseline_evidence_sha256=sha(baseline_path),
                static_private_sha256=actual_static,public_task_sha256=baseline['public_task_sha256'],before_first_action=True)
        else:pair=dict(status='NOT_APPLICABLE',reason='seen non-main preparation seed',before_first_action=True)
        fp.save(output/'baseline_pairing_receipt.json',pair);del initial_private
        fp.save(output/'world_generation_receipt.json',dict(schema_version='h5.column_location_world_generation.v1',
            stage_index=2,reset_start_monotonic_ns=reset_start,reset_end_monotonic_ns=reset_end,
            prior_freeze_sha256=sha(output/'prior_freeze.json'),controls_sha256=controls_sha,
            initial_private_sha256=sha(output/'initial_private.json.gz'),world_kind='synthetic_damage_state'))
        counts=Counter();termination=None;step=None
        for _ in range(args.max_requests):
            t=time.process_time();quotes=fp.quotes_for(g,snapshot);phase['quotes']+=time.process_time()-t
            t=time.process_time();ops=env.public_review_opportunities(snapshot);before=policy.snapshot()
            decision=policy.choose(snapshot,quotes,snapshot['review_state'],ops);phase['choose']+=time.process_time()-t
            del quotes,ops
            if decision['status']=='blocked':raise RuntimeError('blocked public decision: '+str(decision.get('reason')))
            if decision['status']!='chosen':termination=decision;break
            request={'action_id':decision['action_id']}
            if decision.get('review_target_track_id') is not None:request['review_target_track_id']=decision['review_target_track_id']
            t=time.process_time();step=env.step(request);phase['step']+=time.process_time()-t
            t=time.process_time();after=policy.observe(step,decision);phase['policy_observe']+=time.process_time()-t
            t=time.process_time();writer.append(step,decision,before,after);phase['write']+=time.process_time()-t
            counts[step['execution']['task_id']]+=1;snapshot=step['snapshot']
            if step['end_reason']=='analysis_blocked':raise RuntimeError('execution analysis blocked')
            if step['ended']:
                termination=dict(status='executor_ended',reason=step['end_reason'],full_task_complete=False);break
        if termination is None:termination=dict(status='request_protection_limit',max_requests=args.max_requests,full_task_complete=False)
        t=time.process_time();end=env.finish();events=env.external_events()
        writer.finish(end,events,episode_id=args.episode_id,termination=termination,initial=initial,final=policy.snapshot())
        for name,value in [('private',env.private_snapshot()),('facts',env.ledger.audit()),('typed_audit',env.typed_state.audit()),('numerical',env.numerical_audit()),('review_audit',env.candidate_review_audit())]:
            fp.save(output/(name+'.json.gz'),value);del value
        phase['finish_archive']+=time.process_time()-t
        actions=writer.count;simulated=end['simulated_s'];del env,policy,snapshot,end,step;env=None;gc.collect()
        t=time.process_time();evaluation=archive.evaluate_streamed(output,g,args.episode_id,actions,events,termination);phase['evaluate']+=time.process_time()-t
        changed=[rel for rel,h in frozen.items() if sha(ROOT/rel)!=h];assert not changed,'sources changed during execution: '+str(changed)
        result=dict(status='PASS',episode_id=args.episode_id,arm=args.arm,scheduler_mode=args.scheduler,private_condition=args.private_condition,seed=args.seed,
            execution_role=args.execution_role,actions=actions,time_budget_s=args.budget,max_actions=args.max_requests,
            simulated_s=simulated,termination=termination,task_action_counts=dict(counts),cpu_by_phase_s=dict(phase),
            cpu_s=time.process_time()-cpu0,wall_s=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_vmsize_kib=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmPeak:'))),
            output_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),evaluation=evaluation,
            source_binding_unchanged=True,formal_effectiveness_claim=False,grade_contract=dict(enabled=False,status='NOT_ASSESSED'))
        fp.save(output/'result.json',result);g.clear_route_cache();return result
    except Exception:
        failure=dict(status='FAIL',episode_id=args.episode_id,traceback=traceback.format_exc(),cpu_s=time.process_time()-cpu0,
            cpu_by_phase_s=dict(phase),partial_steps_retained=True,no_seed_retry_performed=True)
        if env is not None:
            try:fp.save(output/'private_partial.json.gz',env.private_snapshot())
            except Exception:pass
        fp.save(output/'failure.json',failure);print(json.dumps(failure,ensure_ascii=False),file=sys.stderr,flush=True);raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--scheduler',choices=SCHEDULERS,default='rail_block4')
    p.add_argument('--private-condition',choices=('aligned','uniform','reversed'),required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--episode-id',required=True);p.add_argument('--execution-role',choices=('main','fixture','probe'),required=True)
    p.add_argument('--budget',type=float,default=6332);p.add_argument('--max-requests',type=int,default=2263)
    p.add_argument('--output-limit-bytes',type=int,default=4*1024**3)
    p.add_argument('--source-manifest',type=Path);p.add_argument('--gate',type=Path);a=p.parse_args();r=run(a)
    print(json.dumps({k:r[k] for k in ('status','actions','simulated_s','cpu_s','cpu_by_phase_s','peak_rss_kib','output_bytes')},ensure_ascii=False))
if __name__=='__main__':main()
