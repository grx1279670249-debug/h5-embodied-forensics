"""Compare all finite-diagnostic artifacts, excluding declared clock fields."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
LEFT,RIGHT=ROOT/'执行结果_最终',ROOT/'独立复跑'


def normalize(value,filename,path=()):
    if isinstance(value,dict):
        return {k:normalize(v,filename,path+(k,)) for k,v in value.items()
                if k!='wall_time_s' and not (filename=='environment.json' and path==() and k=='recorded_at_utc')}
    if isinstance(value,list):return [normalize(v,filename,path+(str(i),)) for i,v in enumerate(value)]
    return value


def check():
    left={str(p.relative_to(LEFT)):p for p in LEFT.rglob('*.json')}
    right={str(p.relative_to(RIGHT)):p for p in RIGHT.rglob('*.json')}
    assert left and right
    missing=sorted(set(left)^set(right));differences=[];input_differences=[];exact=0;inputs=0
    for rel in sorted(set(left)&set(right)):
        a,b=left[rel].read_bytes(),right[rel].read_bytes()
        exact+=a==b
        if rel.startswith('inputs/'):
            inputs+=1
            if a!=b:input_differences.append(rel)
        if normalize(json.loads(a),rel)!=normalize(json.loads(b),rel):differences.append(rel)
    a=json.loads((LEFT/'summary.json').read_text());b=json.loads((RIGHT/'summary.json').read_text())
    result={'status':'passed' if not missing and not differences and not input_differences
            and inputs==1251 and a['status']==b['status']=='passed' else 'failed',
            'compared_json_files':len(set(left)&set(right)),'byte_identical_json_files':exact,
            'mathematical_input_files':inputs,'input_byte_differences':input_differences,
            'normalized_differences':differences,'missing_files':missing,
            'allowed_normalizations':['numerical route wall_time_s','environment.json top-level recorded_at_utc'],
            'summary_byte_identical':(LEFT/'summary.json').read_bytes()==(RIGHT/'summary.json').read_bytes(),
            'summary_sha256':hashlib.sha256((LEFT/'summary.json').read_bytes()).hexdigest()}
    (ROOT/'复现核对.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    assert result['status']=='passed'


if __name__=='__main__':check()
