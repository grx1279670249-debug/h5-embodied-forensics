"""Independent acceptance of public candidate artifacts and retained scope."""
from pathlib import Path
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
first,second=folder/'执行结果_初次',folder/'独立复跑'
files=sorted(p.name for p in first.iterdir() if p.is_file())
assert len(files)==8 and sum(n.endswith('.json') for n in files)==7
assert files==sorted(p.name for p in second.iterdir() if p.is_file())
for name in files:assert (first/name).read_bytes()==(second/name).read_bytes(),name
protected=json.loads((folder/'protected_before.json').read_text())
for rel,digest in protected.items():assert sha(root/rel)==digest,rel
for rel,digest in json.loads((first/'source_hashes.json').read_text()).items():
    assert sha(root/rel)==digest,rel
rows=json.loads((first/'action_rows.json').read_text())
areas={r['patch_id']:r['area_m2'] for r in rows['scope']}
assert len(areas)==144
summary=json.loads((first/'summary.json').read_text())
independent={}
for name,actions in [('baseline',rows['baseline']),('new',rows['new_candidates']),
                     ('combined',rows['baseline']+rows['new_candidates'])]:
    supported=set()
    for action in actions:
        assert action['counts_as_acquired_evidence'] is False
        assert {r['patch_id'] for r in action['rows']}==set(areas)
        for row in action['rows']:
            if row['geometry_status']=='observed' and row['q_geometry']>=0.8:
                supported.add(row['patch_id'])
    independent[name]={'positions':len(supported),
        'area_fraction':math.fsum(areas[p] for p in sorted(supported))/math.fsum(areas.values())}
    key={'baseline':'baseline_coverage','new':'new_candidate_coverage','combined':'combined_coverage'}[name]
    assert len(supported)==summary[key]['reference_supported_patch_count']
    assert math.isclose(independent[name]['area_fraction'],summary[key]['reference_supported_area_fraction'],abs_tol=1e-12)
assert independent['baseline']['positions']==14 and independent['combined']['positions']==132
gaps=json.loads((folder/'gap_geometry.json').read_text())['rows']
assert len(gaps)==12
assert {r['patch_id'] for r in gaps}==set(summary['combined_coverage']['unsupported_patch_ids'])
assert all(any(s['component_id']=='P2_TIE2' for s in row['other_public_solids_containing_sample']) for row in gaps)
tree=ET.parse(folder/'tests.xml');suites=list(tree.getroot().iter('testsuite'))
stats={k:sum(int(s.attrib[k]) for s in suites) for k in ('tests','failures','errors','skipped')}
assert stats=={'tests':1413,'failures':0,'errors':0,'skipped':0},stats
ET.parse(first/'机会分布.svg')
plan='具身主动取证研究里程碑计划清单.md'
boxes=lambda s:re.findall(r'^- \[[ xX]\].*$',s,re.M)
assert boxes((root/plan).read_text())==boxes((folder/'修订前'/plan).read_text())
decisions='方案调整决策记录.md'
assert (root/decisions).read_bytes().startswith((folder/'修订前'/decisions).read_bytes())
documents=[folder/'交付与验收报告.md',root/'code/forensics/docs/view_opportunity.md',
    root/'任务协议/观察模型与候选视角设计_执行边界_v0.1.md',
    root/'任务协议/低质量与光照联合观察模型_讨论稿_v0.1.md']
for document in documents:
    for target in re.findall(r'\]\(([^)]+)\)',document.read_text()):
        if not target.startswith(('https://','http://')):
            assert (document.parent/target.split('#')[0]).exists(),(document,target)
result={'status':'PASS','scope':'nominal_opportunity_design_not_detection_or_execution',
    'tests':stats,'original_files_verified':len(protected),'identical_outputs':len(files),
    'independent_coverage':independent,'milestone_checkboxes_unchanged':True,
    'decision_history_preserved':True,
    'output_sha256':{name:sha(first/name) for name in files},
    'gap_audit_sha256':sha(folder/'gap_geometry.json'),
    'document_sha256':{str(p.relative_to(root)):sha(p) for p in documents}}
with (folder/'verification.json').open('x',encoding='utf-8') as stream:
    json.dump(result,stream,ensure_ascii=False,sort_keys=True,indent=2);stream.write('\n')
print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')},ensure_ascii=False))
