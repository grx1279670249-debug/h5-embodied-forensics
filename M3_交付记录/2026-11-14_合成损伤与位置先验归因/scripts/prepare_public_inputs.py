"""Prepare all prior variants without creating a private world."""
import gzip,hashlib,json,resource,shutil,sys,time
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve();ROOT=HERE.parents[3];PKG=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code'))
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.sim.h5_column_prior_env import ColumnPriorEnv,WholeBridgeConfig
from forensics.sim.h5_bridge_world import MixedWorldConfig
from forensics.inference.h5_column_location_controls import location_controls_from_geometry,validate_location_controls

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')

def main():
    t=time.process_time();p=json.loads((PKG/'proposal.json').read_text());a=json.loads((PKG/'授权记录.json').read_text())
    assert a['approved_proposal_sha256']==sha(PKG/'proposal.json') and a['spec_sha256']==sha(PKG/'实施规格.md')
    out=PKG/'preparation_evidence';out.mkdir(exist_ok=True)
    errors=[]
    for rel,h in p['old_source_protection'].items():
        f=ROOT/rel
        if not f.is_file() or sha(f)!=h:errors.append(rel)
    assert not errors,errors
    save(out/'baseline_protection.json',dict(status='PASS',checked_files=len(p['old_source_protection']),
        changed=[],missing=[],failures=[],source_manifest=p['old_source_protection'],
        scope='pre-existing authoritative source modules, previous package scripts and signed delivery references'))
    for key,name in [('summary','x_summary.json'),('review','x_review.json'),('signoff','x_signoff.json')]:
        ref=p['x_reuse'][key];f=ROOT/ref['path'];assert sha(f)==ref['sha256'];shutil.copyfile(f,out/name)
    seeds={r['seed'] for r in p['runs']};checked=0;collisions=[]
    for f in (ROOT/'M3_交付记录').rglob('declared_plan.json'):
        if f.is_relative_to(PKG):continue
        d=json.loads(f.read_text());checked+=1
        if d.get('seed') in seeds:collisions.append(str(f.relative_to(ROOT)))
    assert not collisions,collisions
    save(out/'seed_collision_check.json',dict(status='PASS',historical_declared_plans_checked=checked,
        proposed_seeds=sorted(seeds),collisions=[],main_worlds_generated=0,
        scope='all locally available previous declared_plan.json records; current package excluded'))
    g=WholeBridgeGeometry(WholeBridgeGeometryConfig(**p['base_geometry_config']))
    env=ColumnPriorEnv(condition='uniform',geometry=g,config=WholeBridgeConfig(6332,2263),world_config=MixedWorldConfig(**p['base_world_config']))
    task=env.public_task();controls=location_controls_from_geometry(task,g);validate_location_controls(task,controls)
    raw=(json.dumps(controls,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    f=ROOT/p['public_controls_path']
    with f.open('xb') as handle:handle.write(gzip.compress(raw,mtime=0))
    variants={}
    for v in 'NPM':
        values={tid:{pid:r['pi_'+v] for pid,r in d['patches'].items()} for tid,d in controls['tasks'].items()}
        variants[v+'-S']=hashlib.sha256((json.dumps(values,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
    save(out/'public_prior_creation.json',dict(status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),
        execution_script_sha256=sha(HERE),proposal_sha256=sha(PKG/'proposal.json'),
        controls_sha256=controls.get('controls_sha256',controls['priority_sha256']),controls_file_sha256=sha(f),
        all_variant_sha256=variants,geometry_catalog_sha256=task['geometry_catalog_sha256'],
        world_reset_called=False,main_worlds_generated=0,observations_generated=0,
        cpu_s=time.process_time()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(json.dumps(dict(status='PASS',all_variants=list(variants),main_worlds_generated=0,cpu_s=time.process_time()-t)))

if __name__=='__main__':main()
