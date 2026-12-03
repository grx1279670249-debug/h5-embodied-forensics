"""Copy existing frozen dependencies plus this package; never mutate old files."""
import argparse,json,time
from pathlib import Path
from contracts import load,file_sha,save,need

def freeze(package,dest,expected=None):
    package=Path(package).resolve();project=package.parents[1];dest=Path(dest).resolve()
    proposal=load(package/'proposal.json');auth=load(package/'授权记录.json')
    need(auth['approved_proposal_sha256']==file_sha(package/'proposal.json'),'authorization changed')
    if expected:
        manifest=load(expected);base=Path(expected).parent/'project'
        for rel,h in manifest['files'].items():need(file_sha(base/rel)==h,'bootstrap source changed: '+rel)
        for f in (package/'scripts').glob('*.py'):
            rel=str(f.relative_to(project));need(manifest['files'][rel]==file_sha(f),'mutable script changed after bootstrap freeze')
    old_manifest=project/proposal['base_execution_manifest']['path']
    need(file_sha(old_manifest)==proposal['base_execution_manifest']['sha256'],'base manifest changed')
    sources={rel:(old_manifest.parent/'project'/rel,h) for rel,h in load(old_manifest)['files'].items()}
    for folder in ('scripts','tests','input_specs','preparation_evidence','diagnosis'):
        for f in (package/folder).rglob('*'):
            if f.is_file() and not f.is_symlink() and '__pycache__' not in f.parts:
                sources[str(f.relative_to(project))]=(f,file_sha(f))
    for f in (package/'proposal.json',package/'授权记录.json'):
        sources[str(f.relative_to(project))]=(f,file_sha(f))
    for rel in (proposal['approved_input_spec']['path'],'任务协议/下一包_质量与预算可辨识性诊断_展开待审批_v0.2.md'):
        sources[rel]=(project/rel,file_sha(project/rel))
    dest.mkdir(exist_ok=False);tree=dest/'project';tree.mkdir();files={};sizes={};start=time.process_time()
    for rel,(src,h) in sorted(sources.items()):
        path=Path(rel);need(not path.is_absolute() and '..' not in path.parts and path.parts[0] in ('code','M3_交付记录','任务协议'),'disallowed export path')
        need(file_sha(src)==h,'freeze source changed: '+rel);target=tree/path;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(src.read_bytes());need(file_sha(target)==h and file_sha(src)==h,'freeze copy mismatch')
        files[rel]=h;sizes[rel]=target.stat().st_size
    save(dest/'source_manifest.json',dict(schema='quality_budget.frozen_execution.v1',files=files,bytes=sizes,file_count=len(files),
        proposal_sha256=file_sha(package/'proposal.json'),cpu_s=time.process_time()-start,credentials_and_local_skills_excluded=True))
    return dict(status='PASS',file_count=len(files),bytes=sum(sizes.values()),manifest_sha256=file_sha(dest/'source_manifest.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package-root',required=True);p.add_argument('--output',required=True);p.add_argument('--expected-bootstrap-manifest');a=p.parse_args()
    print(json.dumps(freeze(a.package_root,a.output,a.expected_bootstrap_manifest),ensure_ascii=False))
