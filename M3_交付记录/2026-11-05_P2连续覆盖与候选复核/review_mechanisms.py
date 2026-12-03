"""Normalize only mechanism indexes, then audit the untouched source artifacts."""
from pathlib import Path
import argparse,gzip,hashlib,json,time
import continuous_runner as runner
import review_delivery as audit

def descriptor(path):
    data=path.read_bytes();raw=gzip.decompress(data)
    return dict(path=str(path.relative_to(runner.HERE)),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
        uncompressed_sha256=hashlib.sha256(raw).hexdigest())
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();started=time.process_time()
    a.input=a.input.resolve();a.output=a.output.resolve()
    assert a.input.is_relative_to(runner.HERE) and a.output.is_relative_to(runner.HERE) and not a.output.exists()
    complete=runner.read(a.input/'completion.json');assert complete['status']=='PASS' and complete['expected_cases']==complete['completed_cases']==10
    runner.assert_hashes(complete['source_hashes']);runner.check_old_protections()
    inputs=runner.load_inputs(a.prepared,a.prepared/'selection.json',a.prepared/'route_budget.json');g=runner.make_geometry(inputs)
    a.output.mkdir(parents=True);rows=[]
    for original in complete['cases']:
        name=original['case_id'];directory=a.output/name;directory.mkdir()
        assert runner.read(a.input/name/'result.json')==original
        public=audit.load_artifact(original['artifacts']['public']);scores=audit.load_artifact(original['artifacts']['scores'])
        sidecar=audit.load_artifact(original['artifacts']['review_audit']);task=public['start']['task']
        spec=dict(episode_id=name,global_seed=2026110450,role='controlled_mechanism_not_natural_world',
            budget=dict(time_budget_s=task['time_budget_s'],max_actions=task['max_actions']))
        index=dict(status='PASS',spec=spec,mode='mechanisms',actions=original['actions'],total_cost_s=original['total_cost_s'],
            artifacts=original['artifacts'],initial_private_artifact=descriptor(a.input/name/'initial_private.json.gz'),
            terminal=scores['terminal'],cost_by_stage_s=scores['cost_by_stage_s'],task_action_counts=scores['task_action_counts'],
            end_reason=public['end']['end_reason'],actual_review_attempts=len(sidecar['events']),
            review_outcomes={kind:sum(e['outcome']==kind for e in sidecar['events']) for kind in ('support','refutation','unknown')},
            engineering_completion_assessed=False,formal_effectiveness_claim=False,
            index_normalization_only=True,source_result_path=str((a.input/name/'result.json').relative_to(runner.HERE)),
            source_result_sha256=runner.file_hash(a.input/name/'result.json'))
        runner.save(directory/'result.json',index)
        rows.append(audit.review_result(directory/'result.json',g,spec,mode='mechanisms'))
    runner.assert_hashes(complete['source_hashes']);runner.check_old_protections()
    runner.save(a.output/'review.json',dict(status='PASS',controlled_cases=rows,count=10,new_worlds=0,new_observations=0,
        old_scientific_artifacts_modified=False,index_normalization_only=True,cpu_s=time.process_time()-started))
    print(json.dumps(dict(status='PASS',cases=len(rows),cpu_s=time.process_time()-started)),flush=True)
if __name__=='__main__':main()
