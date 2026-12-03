"""Compare fresh successful execution with the old failed archive's real prefix."""
from pathlib import Path
import argparse,gzip,json,time
import continuous_runner as runner

def main():
    p=argparse.ArgumentParser();p.add_argument('--failed',type=Path,required=True);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();started=time.process_time();assert not a.output.exists()
    old_failure=runner.read(a.failed/'failure.json');new=runner.read(a.fresh/'result.json')
    assert new['status']=='PASS' and 'MemoryError' in old_failure['traceback']
    old_journal=a.failed/'execution_journal.jsonl.gz';fresh_journal=a.fresh/'execution_journal.jsonl.gz'
    records=steps=0
    with gzip.open(old_journal,'rb') as old,gzip.open(fresh_journal,'rb') as fresh:
        for raw in old:
            assert fresh.readline()==raw,'actual recorded prefix changed at record '+str(records)
            row=json.loads(raw);steps+=row['kind']=='completed_execution';records+=1
        final=fresh.readline();assert final and json.loads(final)['kind']=='end'
        assert not fresh.read(),'extra fresh actions after the original actual execution prefix'
    same={}
    for name,original in old_failure['partial_artifacts'].items():
        logical=name.removesuffix('_partial')
        logical={'review':'review_audit','typed':'typed_audit'}.get(logical,logical)
        same[logical]=original['uncompressed_sha256']==new['artifacts'][logical]['uncompressed_sha256']
    assert same and all(same.values()),same
    a.output.mkdir(parents=True)
    report=dict(status='PASS',actual_prefix_records_identical=records,actual_physical_steps_identical=steps,
        partial_scientific_logical_hashes_equal=same,new_end_record_present=True,
        old_failure_stays_failed=True,new_run_completed_successfully=True,
        old_failure_sha256=runner.file_hash(a.failed/'failure.json'),old_journal_sha256=runner.file_hash(old_journal),
        fresh_result_sha256=runner.file_hash(a.fresh/'result.json'),cpu_s=time.process_time()-started,
        new_worlds_generated=0,new_observations_generated=0)
    runner.save(a.output/'comparison.json',report);print(json.dumps({'status':'PASS','actual_steps':steps,'cpu_s':report['cpu_s']}),flush=True)
if __name__=='__main__':main()
