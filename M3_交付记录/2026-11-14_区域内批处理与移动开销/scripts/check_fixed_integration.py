"""Compare actual unchanged-mode execution to accepted fixed 24-request data.

Only explicitly additive scheduler metadata is removed from decision/sidecar
records. Observations, costs, numerical probabilities and scores compare whole.
"""
import argparse,gzip,hashlib,json,time
from pathlib import Path
HERE=Path(__file__).resolve();ROOT=HERE.parents[3];PKG=HERE.parents[1]
FIELDS={'scheduler_version','scheduler_mode','scheduler_state','scheduler_trace',
        'scheduler_sidecar_sha256','scheduler_decision_sha256'}
def load(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def strip(row):return {k:v for k,v in row.items() if k not in FIELDS}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--integration',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();t=time.process_time()
    assert not a.output.exists();rows=[]
    old=ROOT/'M3_交付记录/2026-11-14_合成损伤与位置先验归因/integration_v1'
    for arm in ('N-S','P-S','M-S'):
        before=old/('new_'+arm);after=a.integration/('baseline_'+arm);files=[]
        for original in sorted(before.rglob('*.json.gz')):
            relative=original.relative_to(before)
            if relative.name=='priority_table.json.gz':continue
            new=after/relative;x=load(original);y=load(new)
            if relative.name.endswith('.decision.json.gz'):y=strip(y)
            elif relative.name.endswith('.policy.json.gz'):y={k:strip(v) for k,v in y.items()}
            assert x==y,f'unchanged-mode science differs: {arm}/{relative}'
            files.append(dict(path=str(relative),old_sha256=sha(original),new_sha256=sha(new)))
        x=load(before/'episode_meta.json');y=load(after/'episode_meta.json')
        for key in ('policy_initial','policy_final'):y[key]=strip(y[key])
        if y['controller_termination'].get('scheduler_version'):y['controller_termination']=strip(y['controller_termination'])
        assert x==y,f'episode metadata differs: {arm}'
        assert load(after/'result.json')['status']=='PASS'
        batch=a.integration/('batch_'+arm);result=load(batch/'result.json')
        assert result['status']=='PASS' and result['actions']==24 and result['scheduler_mode']=='rail_block4'
        audit=load(a.integration/('audit_'+arm+'.json'));analysis=load(a.integration/('analysis_'+arm+'.json'))
        assert audit['status']==analysis['status']=='PASS'
        rows.append(dict(arm=arm,status='PASS',whole_scientific_records_equal=len(files),record_hashes=files,
            batch_requests=result['actions'],batch_result_sha256=sha(batch/'result.json'),
            complete_audit_sha256=sha(a.integration/('audit_'+arm+'.json')),
            analysis_sha256=sha(a.integration/('analysis_'+arm+'.json'))))
    receipts={str(p.relative_to(a.integration)):load(p) for p in a.integration.glob('*.receipt.json')}
    assert len(receipts)==12 and all(v['status']=='PASS' for v in receipts.values())
    r=dict(status='PASS',fixed_seed=2026110702,condition='uniform',main_worlds_generated=0,
        new_independent_worlds=0,baseline_cases=3,batch_cases=3,requests_per_case=24,
        full_audits=3,analyses=3,cases=rows,job_cpu_s=sum(v['cpu_s']+v['wrapper_cpu_s'] for v in receipts.values()),
        check_cpu_s=time.process_time()-t,script_sha256=sha(HERE),
        producer_manifest_sha256=sha(PKG/'freeze_integration_v1/source_manifest.json'),
        difference_allowed='only explicit additive scheduler decision and sidecar metadata; all raw scientific data equal')
    a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='cases'},ensure_ascii=False))
if __name__=='__main__':main()
