"""Read-only completion checks over two independently generated deliveries."""
from pathlib import Path
from decimal import Decimal
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
TIMING={'wall_s','cpu_s','used_cpu_s'}


def normalized(value):
    if isinstance(value,dict):
        return {key:normalized(child) for key,child in value.items() if key not in TIMING}
    if isinstance(value,list):
        return [normalized(child) for child in value]
    return value


def check(numerical=True):
    first,second=HERE/'执行结果_最终',HERE/'独立复跑'
    protected=json.loads((HERE/'protected_files.json').read_text())
    for path,expected in protected.items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    before=(HERE/'修订前/具身主动取证研究里程碑计划清单.md').read_text()
    after=(ROOT/'具身主动取证研究里程碑计划清单.md').read_text()
    boxes=lambda s:re.findall(r'^.*\[[ xX]\].*$',s,re.M)
    assert boxes(before)==boxes(after)
    for folder in (first,second):
        summary=json.loads((folder/'execution_summary.json').read_text())
        assert summary['complete'] and summary['completed']==128
        assert len(summary['rows'])==128
        assert len({r['id'] for r in summary['rows']})==128
        if numerical:
            complete=json.loads((folder/'numerical_completion.json').read_text())
            assert complete['complete'] and complete['all_passed']
            index=json.loads((folder/'numerical_checks/index.json').read_text())
            assert index['passed'] and all(row['status']=='PASS' for row in index['rows'])
            assert index['used_cpu_s']<=index['cpu_budget_s']
            assert json.loads((folder/'kernel_summary.json').read_text())['passed']
            assert not (folder/'numerical_checks/inflight.json').exists()
    def paths(folder):
        return {p.relative_to(folder) for p in folder.rglob('*.json')
                if not any(x.startswith('failure_') for x in p.parts)
                and (numerical or not any(x in p.parts for x in ('numerical_checks','kernel_checks'))
                     and p.name not in {'numerical_completion.json','kernel_summary.json'})}
    a,b=paths(first),paths(second)
    assert a==b,{'only_first':list(map(str,a-b)),'only_second':list(map(str,b-a))}
    equal,normalized_equal=0,0
    compared={}
    for relative in sorted(a):
        x,y=(first/relative).read_bytes(),(second/relative).read_bytes()
        if x==y: equal+=1
        else:
            assert normalized(json.loads(x))==normalized(json.loads(y)),str(relative)
            normalized_equal+=1
        compared[str(relative)]=hashlib.sha256(x).hexdigest()
    tree=ET.parse(HERE/'tests_final.xml')
    suites=tree.getroot().findall('testsuite')
    tests={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    assert tests['failures']==tests['errors']==tests['skipped']==0
    result={'status':'PASS','scope':'complete_delivery' if numerical else 'execution_only',
            'protected_original_files':len(protected),'milestone_checkboxes_unchanged':True,
            'tests':tests,'json_files_compared':len(a),'byte_identical':equal,
            'identical_after_declared_timing_normalization':normalized_equal,
            'excluded_keys':sorted(TIMING),'first_run_sha256':compared}
    if numerical:
        cpu=sum(json.loads((p/'numerical_completion.json').read_text())['used_cpu_s'] for p in (first,second))
        ledger_path=HERE/'数值资源总账.json'
        historical=json.loads(ledger_path.read_text())['prior_cpu_s'] if ledger_path.exists() else 0
        assert cpu+historical<=8*3600,'all numerical attempts exceed declared 8 CPU hours'
        result['combined_numerical_cpu_s']=cpu
        result['previous_attempts_cpu_s']=historical
        result['all_numerical_attempts_cpu_s']=cpu+historical
        maxima={}
        for row in json.loads((first/'numerical_checks/index.json').read_text())['rows']:
            for name,data in row.get('checks',{}).items():
                for field in ('max_probability_absolute_difference','log_evidence_absolute_difference'):
                    key=name+'/'+field
                    maxima[key]=max(maxima.get(key,Decimal(0)),Decimal(data[field]))
        result['maximum_numerical_differences']={k:str(v) for k,v in maxima.items()}
    (HERE/('verification.json' if numerical else 'verification_execution.json')).write_text(
        json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='first_run_sha256'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--execution-only',action='store_true')
    args=parser.parse_args()
    check(not args.execution_only)
