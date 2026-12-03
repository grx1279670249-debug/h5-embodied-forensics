"""Re-read artifacts and independently replay/re-evaluate every final episode."""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from forensics.evidence.buckling_contract import replay
from forensics.evidence.bridge_state_contract import read_jsonl
from forensics.evaluation.buckling_eval import evaluate,aggregate
from forensics.scripts.bridge_state import code_hash,split_for_base


def verify():
    base=Path(__file__).resolve().parent
    checks=[]; rows=[]; checksum_count=0
    for batch in ('fixed_cases','smoke'):
        directory=base/batch
        manifest=json.loads((directory/'private_manifest.json').read_text())
        all_metrics=[]
        for row in manifest:
            episode=directory/row['public_id']
            def read(name): return json.loads((episode/name).read_text())
            start=read('public/start.json'); records=read_jsonl(episode/'public/executions.jsonl')
            end=read('public/end.json'); private=read('private/truth.json')
            saved=read('private/evaluation.json'); metadata=read('private/run_metadata.json')
            tape=replay(start,records); actual=evaluate(start,records,private,end)
            assert actual==saved,(episode,'independent evaluation mismatch')
            assert metadata['code_hash']==code_hash(),(episode,'source hash mismatch')
            assert metadata['split']==split_for_base(metadata['base_scene_id'])
            for name,digest in read('private/artifact_sha256.json').items():
                assert hashlib.sha256((episode/name).read_bytes()).hexdigest()==digest,(episode,name)
                checksum_count+=1
            inputs=read_jsonl(episode/'public/model_inputs.jsonl')
            assert len(inputs)==len(records)
            past=set()
            for model_input,result in zip(inputs,records):
                assert len(model_input['state']['evidence_reading_ids'])==len(past)
                assert set(model_input['state']['evidence_reading_ids'])==past
                past.update(r['id'] for o in result['observations'] for r in o['readings'])
            assert all(r['component_id']=='P2_C1' for r in start['task']['regions'])
            assert len(start['task']['regions'])==16 and start['task']['allow_negative_declaration'] is False
            rows.append(dict(batch=batch,episode=row['public_id'],executions=tape['executions'],
                             end_reason=end['end_reason'],erroneous_declaration=actual['erroneous_declaration']))
            all_metrics.append(actual)
        summary=json.loads((directory/'aggregate.json').read_text())
        if batch=='fixed_cases': summary.pop('sampling')
        assert summary==aggregate(all_metrics)
        checks.append(batch+' replay, evaluation, aggregate, boundaries and hashes')
    assert len(rows)==34
    result=dict(passed=True,episodes=len(rows),file_hash_checks=checksum_count,
                checks=checks,source_hash=code_hash(),episodes_detail=rows,
                scope='software and protocol verification; not H5/H6 validation')
    (base/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='episodes_detail'},ensure_ascii=False))


if __name__=='__main__': verify()
