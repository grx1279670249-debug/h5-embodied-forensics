"""Verify completed preparation outputs, protected inputs and append-only records."""
from pathlib import Path
import hashlib
import json
import re
import xml.etree.ElementTree as ET

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protected = json.loads((folder / 'protected_before.json').read_text())
for rel, digest in protected.items():
    assert sha(root / rel) == digest, rel
first, second = folder / '执行结果_初次', folder / '独立复跑'
names = sorted(p.name for p in first.glob('*.json'))
assert names == sorted(p.name for p in second.glob('*.json')) and len(names) == 5
for name in names:
    assert (first / name).read_bytes() == (second / name).read_bytes(), name
summary = json.loads((first / 'summary.json').read_text())
assert summary['status'] == 'PASS'
assert summary['world_generated'] is False and summary['posterior_computed'] is False
assert summary['new_environment_integrated'] is False
for rel, digest in json.loads((first / 'source_hashes.json').read_text()).items():
    assert sha(root / rel) == digest, rel
tree = ET.parse(folder / 'tests.xml')
suites = list(tree.getroot().iter('testsuite'))
stats = {key: sum(int(s.attrib[key]) for s in suites) for key in ('tests','failures','errors','skipped')}
assert stats == {'tests':1303,'failures':0,'errors':0,'skipped':0}, stats
plan = '具身主动取证研究里程碑计划清单.md'
boxes = lambda text: re.findall(r'^- \[[ xX]\].*$', text, re.M)
assert boxes((root / plan).read_text()) == boxes((folder / '修订前' / plan).read_text())
decisions = '方案调整决策记录.md'
assert (root / decisions).read_bytes().startswith((folder / '修订前' / decisions).read_bytes())
docs = [folder / '交付与验收报告.md', root / '任务协议/实验规则与参数表_首批准备接口_v0.1.md',
        root / 'code/forensics/docs/experiment_preparation.md']
for document in docs:
    for target in re.findall(r'\]\(([^)]+)\)', document.read_text()):
        if not target.startswith(('http://','https://')):
            assert (document.parent / target.split('#')[0]).exists(), (document,target)
new_files = [
    'code/forensics/sim/motion_protocol.py', 'code/forensics/evidence/observation_conditions.py',
    'code/forensics/evidence/experiment_contract.py', 'code/forensics/scripts/preparation_delivery.py',
    'code/forensics/configs/experiment_contract/p2_c1_preparation_v1.json',
    'code/forensics/tests/test_motion_protocol.py', 'code/forensics/tests/test_observation_conditions.py',
    'code/forensics/tests/test_experiment_contract.py', 'code/forensics/tests/test_preparation_delivery.py',
    'code/forensics/docs/experiment_preparation.md',
    '任务协议/实验规则与参数表_首批准备接口_v0.1.md',
]
result = {'status':'PASS','scope':'preparation_delivery_not_full_environment_or_M3',
    'tests':stats,'protected_files':len(protected),'byte_identical_json_outputs':len(names),
    'milestone_checkboxes_unchanged':True,'decision_history_preserved':True,
    'output_sha256':{name:sha(first / name) for name in names},
    'new_artifact_sha256':{name:sha(root / name) for name in new_files}}
with (folder / 'verification.json').open('x',encoding='utf-8') as stream:
    json.dump(result,stream,ensure_ascii=False,sort_keys=True,indent=2)
    stream.write('\n')
print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')},ensure_ascii=False))
