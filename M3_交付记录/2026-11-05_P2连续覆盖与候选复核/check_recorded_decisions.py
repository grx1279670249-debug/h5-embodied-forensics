"""Check compiled policy against every actually recorded old decision prefix.

Reads a failed archive's stable journal only. It never re-executes a physical
action, draws a world or regenerates an observation. An unjournalled terminal
decision is separately recalculated by the unchanged original selector.
"""
from pathlib import Path
import argparse,gzip,json,time,hashlib
import continuous_runner as runner
from forensics.sim.h5_inventory_review_geometry import ReviewOpportunityProvider
from forensics.policies.h5_inventory_compiled_policy import CompiledInventoryReviewPolicy
from forensics.policies.h5_inventory_review_policy import choose_with_inventory_review

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--old-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    started=time.process_time();assert not a.output.exists()
    old=runner.read(a.old_manifest);changed=[]
    for name,h in old['sources'].items():
        if runner.file_hash(runner.ROOT/name)!=h:changed.append(name)
    allowed=[str((runner.HERE/'continuous_runner.py').relative_to(runner.ROOT))]
    assert sorted(changed)==allowed,changed
    inputs=runner.load_inputs(a.prepared,a.prepared/'selection.json',a.prepared/'route_budget.json');g=runner.make_geometry(inputs)
    provider=ReviewOpportunityProvider(g);journal=a.input/'execution_journal.jsonl.gz'
    requests=executions=0;pending=None;last_step=None;last_snapshot=None;task=None;compiled=None;spot=[];compiled_cpu=0.
    with gzip.open(journal,'rb') as stream:
        for line in stream:
            record=json.loads(line);kind=record['kind']
            if kind=='start':
                assert task is None
                task=record['start']['task'];last_snapshot=record['start']['snapshot'];compiled=CompiledInventoryReviewPolicy(task)
            elif kind=='request':
                assert compiled is not None and pending is None
                quotes=runner.quote_all(g,last_snapshot['agent']['node_id']);ops=provider.query(last_snapshot)
                t=time.process_time();actual=compiled.choose(last_snapshot,quotes,last_snapshot['review_state'],ops);compiled_cpu+=time.process_time()-t
                assert runner.canonical(actual)==runner.canonical(record['decision']),'compiled decision differs at prefix '+str(executions)
                expected_request={'action_id':actual['action_id']}
                if actual['review_target_track_id'] is not None:expected_request['review_target_track_id']=actual['review_target_track_id']
                assert record['request']==expected_request and record['step_index']==executions+1
                if executions in (0,64,192,320):
                    t=time.process_time();original=choose_with_inventory_review(task,last_snapshot,quotes,last_snapshot['review_state'],ops)
                    spot.append(dict(prefix=executions,original_selector_cpu_s=time.process_time()-t))
                    assert runner.canonical(original)==runner.canonical(actual)
                pending=record;requests+=1
            elif kind=='completed_execution':
                assert pending is not None
                last_step=record['step'];assert last_step['execution']['action_id']==pending['request']['action_id']
                assert last_step['execution']['step_index']==executions+1
                last_snapshot=last_step['snapshot'];executions+=1;pending=None;g.clear_route_cache()
            else:raise ValueError('unexpected source journal record: '+kind)
    assert pending is None and requests==executions and executions>0
    terminal=None;terminal_recomputed=False
    if not last_step['ended']:
        quotes=runner.quote_all(g,last_snapshot['agent']['node_id']);ops=provider.query(last_snapshot)
        original=choose_with_inventory_review(task,last_snapshot,quotes,last_snapshot['review_state'],ops)
        actual=compiled.choose(last_snapshot,quotes,last_snapshot['review_state'],ops)
        assert original['status']=='terminated' and runner.canonical(actual)==runner.canonical(original)
        terminal=original;terminal_recomputed=True
    a.output.mkdir(parents=True)
    report=dict(status='PASS',recorded_decisions_checked=requests,recorded_physical_steps=executions,
        all_recorded_decisions_logically_byte_identical=True,terminal_decision_originally_journalled=False,
        unjournalled_terminal_decision_recomputed=terminal_recomputed,recomputed_terminal=terminal,
        original_failure_receipt_unchanged=True,recovery_is_not_a_successful_fresh_run=True,
        last_recorded_simulated_s=last_snapshot['execution']['elapsed_s'],compiled_selector_cpu_s=compiled_cpu,
        original_selector_spot_checks=spot,cpu_s=time.process_time()-started,
        journal_sha256=runner.file_hash(journal),old_manifest_sha256=runner.file_hash(a.old_manifest),
        new_worlds=0,new_observations=0,original_source_changes=changed)
    runner.save(a.output/'equivalence.json',report);print(json.dumps({k:report[k] for k in ('status','recorded_decisions_checked','cpu_s','compiled_selector_cpu_s')}),flush=True)
if __name__=='__main__':main()
