"""Snapshot the actual execution tree before any new main worlds are sampled."""
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path
HERE=Path(__file__).resolve();ROOT=HERE.parents[3];PKG=HERE.parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 dest=a.output.resolve();dest.mkdir(parents=True,exist_ok=False);tree=dest/'project';tree.mkdir()
 files=[]
 for f in (ROOT/'code/forensics').rglob('*.py'):
  if not any(x.startswith('.') or x=='__pycache__' for x in f.relative_to(ROOT/'code/forensics').parts):files.append(f)
 files+=list((ROOT/'code/forensics/configs').rglob('*.json'))
 files.append(ROOT/'code/forensics/fixtures/h5_offline_v1/public/case_0001.json')
 for rel in ['2026-11-07_全桥基础环境与范围合同/scripts','2026-11-08_全桥预算档位与参考策略/scripts',
             '2026-11-08_全桥预算档位与参考策略/正式核查_2026-11-11/scripts']:
  files+=list((ROOT/'M3_交付记录'/rel).glob('*.py'))
 files+=[ROOT/'M3_交付记录/2026-11-04_P2三轨混合任务/review_delivery.py']
 files+=list((ROOT/'M3_交付记录/2026-11-07_全桥基础环境与范围合同/public_preflight_v2').glob('*.json'))
 old=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略'
 files+=[old/'public_route_budget_v1/budget_tiers.json',old/'public_route_budget_v1/route_C-pier.json']
 proposal=json.loads((PKG/'proposal.json').read_text());files.append(ROOT/proposal['base_declared_plan']['path'])
 files += [ROOT/rel for rel in proposal['old_source_protection']]
 files+=list((PKG/'scripts').glob('*.py'))
 files+=list((PKG/'tests').rglob('*.py'))
 files+=[p for p in (PKG/'baseline_evidence').rglob('*') if p.is_file() and p.name!='index_before_start_binding.json']
 files+=[p for p in (PKG/'diagnosis').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
 legacy=ROOT/proposal['legacy_np_equivalence_path'];files+=[legacy,legacy.parent/'legacy_np_equivalence_pytest.log',legacy.parent/'public_location_controls.json.gz']
 for receipt in (legacy,PKG/'preparation_evidence/rail_batch_equivalence.json'):
  evidence=json.loads(receipt.read_text())
  for group in ('source_sha256','public_fixture_input_sha256'):
   files += [ROOT/rel for rel in evidence.get(group,{})]
 files += [p for p in (PKG/'analysis_validation_v1').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
 files+=list((ROOT/'M3_交付记录/2026-11-14_合成损伤与位置先验归因/scripts').glob('*.py'))
 files+=[PKG/n for n in ('proposal.json','授权记录.json','实施规格.md','执行前核对.json')]
 files+=[p for p in (PKG/'preparation_evidence').iterdir() if p.is_file()]
 hashes={};sizes={};t=time.process_time()
 for path in sorted(set(files)):
  rel=str(path.relative_to(ROOT));data=path.read_bytes();h=hashlib.sha256(data).hexdigest()
  target=tree/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
  assert hashlib.sha256(path.read_bytes()).hexdigest()==h,'source changed during freeze: '+rel
  hashes[rel]=h;sizes[rel]=len(data)
 result=dict(schema='rail_batch_frozen_execution.v1',files=hashes,bytes=sizes,file_count=len(hashes),
             root_is_manifest_parent_project=True,proposal_sha256=hashes[str((PKG/'proposal.json').relative_to(ROOT))],
             cpu_s=time.process_time()-t)
 (dest/'source_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(status='PASS',files=len(hashes),bytes=sum(sizes.values()),cpu_s=result['cpu_s'],execution_root=str(tree)),ensure_ascii=False))
if __name__=='__main__':main()
