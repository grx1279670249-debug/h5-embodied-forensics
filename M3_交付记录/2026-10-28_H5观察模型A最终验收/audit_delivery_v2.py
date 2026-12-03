#!/usr/bin/env python3
"""Independent read-only artifact acceptance; new reports only, no inference."""
from pathlib import Path
from decimal import Decimal
from collections import Counter
import argparse, datetime, hashlib, importlib.util, json, math, os, resource, sys
import xml.etree.ElementTree as ET
import re

HERE=Path(__file__).resolve().parent
TIMING={'wall_s','cpu_s','used_cpu_s'}

def load(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists(), 'refuse to overwrite '+str(p)
    p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
def module(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def norm(x):
    if isinstance(x,dict):return {k:norm(v) for k,v in x.items() if k not in TIMING}
    if isinstance(x,list):return [norm(v) for v in x]
    return x
def need(x,msg):
    if not x:raise AssertionError(msg)
def match_number(a,b,msg):
    need(abs(Decimal(str(a))-Decimal(str(b)))<=Decimal('0.000001'),msg)
def file_hashes(folder):
    return {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
def summary_scores(scored):
    groups={}
    for e in scored['episodes']:
        if e['kind']!='natural_development':continue
        key=(e['illumination'],e['noise'])
        cp=[p for p in e['checkpoints'] if p['status']=='ok'][-1]
        groups.setdefault(key,[]).append((e,cp))
    result=[]
    for (light,noise),rows in sorted(groups.items()):
        need(len(rows)==len({e['base_scene_id'] for e,_ in rows})==8,'eight independent base groups per arm required')
        result.append({'illumination':light,'noise':noise,'base_scene_count':8,
            'full_scope_mean_brier':{v:math.fsum(cp['scores']['full_scope'][v]['area_weighted'] for e,cp in rows)/8
                                     for v in ('event','eligible','mimic')},
            'mean_simulated_s':math.fsum(e['simulated_s'] for e,cp in rows)/8})
    return {'interpretation':'paired descriptive development only; no efficacy/calibration claim','arms':result}

def reproduce(first,second,entries_by_id,out):
    a={p.relative_to(first) for p in first.rglob('*') if p.is_file()}
    b={p.relative_to(second) for p in second.rglob('*') if p.is_file()}
    need(a==b,'lineage file sets differ')
    counts=Counter(); differences=[]
    for rel in sorted(a):
        x,y=(first/rel).read_bytes(),(second/rel).read_bytes()
        if x==y:counts['byte_identical']+=1;continue
        need(rel.suffix=='.json','non-JSON deterministic file differs: '+str(rel))
        left,right=json.loads(x),json.loads(y)
        if str(rel)=='numerical_checks/index.json':
            def project(index):
                value=norm(index)
                for row in value['rows']:row.pop('cache_hit',None)
                return value
            need(project(left)==project(right),'numeric index scientific fields differ')
            counts['index_timing_and_audited_cache_metadata']+=1
            differences.append({'path':str(rel),'excluded':['wall_s','cpu_s','used_cpu_s','rows[].cache_hit']})
        elif rel.parts[0]=='numerical_checks' and rel.name=='check.json':
            ident=rel.parts[1]
            for value in (left,right):
                need(value['name'] in entries_by_id[ident],'unbound computation alias')
                need(value.get('reference_reused') is False,'unexpected partial-reference reuse')
            def project(value):
                result=norm(value);result.pop('name',None);result.pop('cache_hit',None);return result
            need(project(left)==project(right),'numeric check scientific values differ: '+str(rel))
            counts['check_timing_and_validated_alias_metadata']+=1
            differences.append({'path':str(rel),'excluded':['wall_s','cpu_s','used_cpu_s','name','cache_hit']})
        else:
            need(norm(left)==norm(right),'deterministic scientific JSON differs: '+str(rel))
            counts['declared_timing_only']+=1
    result={'passed':True,'file_count':len(a),'counts':dict(counts),
            'normalization_note':'Only declared computational timing keys globally; index cache flags and check aliases separately verified by same-lineage provenance.',
            'metadata_only_differences':differences}
    write(out/'reproducibility.json',result);return result

def resource_audit(root,run,trees):
    old=root/'同步交付/2026-10-26_AutoDL六进程接续'
    mig=root/'同步交付/2026-10-26_AutoDL计算接续'
    base=root/'M3_交付记录/2026-10-25_H5观察模型A与多视角接入'
    p,l=load(run/'plan.json'),load(run/'launch.json')
    op,ol=load(old/'plan.json'),load(old/'launch.json')
    migration,ml=load(mig/'migration.json'),load(mig/'launch.json')
    ledger=load(base/'数值资源总账.json')
    need(sha(base/'数值资源总账.json')==migration['old_resource_ledger_sha256'],'migration ledger hash')
    need(sha(mig/'local_source_hashes.json')==p['source_manifest_sha256'],'source manifest hash')
    startup=load(run/'启动单次确认.json')
    need(startup['plan_sha256']==sha(run/'plan.json') and startup['startup_confirmed'],'startup plan binding')
    need((p['worker_hard_cpu_s'],p['worker_numeric_budget_s'],p['memory_bytes'],p['input_timeout_s'])==(14900,14870,2*1024**3,300),'authorized resource settings')
    wanted={(i,j) for i in range(2) for j in range(3)}
    need({(w['lineage'],w['shard']) for w in l['workers']}==wanted,'worker coordinates')
    need({(w['lineage'],w['shard']) for w in startup['workers']}==wanted,'startup coordinates')
    for w in startup['workers']:
        need(w['alive'] and w['command_matches'],'startup process mismatch')
        need(any('Max cpu time' in s and '14900' in s for s in w['limits']),'startup CPU hard limit')
        need(any('Max address space' in s and '2147483648' in s for s in w['limits']),'startup address-space limit')
    local=sum(x['accounted_cpu_s'] for x in ledger['prior_numerical_runs'])+sum(x['accounted_cpu_upper_s'] for x in ledger['paused_runs'])
    match_number(local,ledger['accounted_total_upper_s'],'local prior ledger sum')
    match_number(local,migration['prior_accounted_upper_cpu_s'],'migration carries local history')
    match_number(local+sum(w['cpu_s'] for w in ml['workers']),ml['accounted_total_cpu_upper_s'],'migration worker ledger')
    match_number(ml['accounted_total_cpu_upper_s'],op['prior_accounted_cpu_upper_s'],'40h prior carries migration')
    need(sha(mig/'launch.json')==op['old_launch_sha256'],'migration final snapshot hash')
    old_snapshot=op['prepare_cpu_s']+ol['supervisor_cpu_s']
    old_total=op['prior_accounted_cpu_upper_s']+old_snapshot+sum(w['cpu_s'] for w in ol['workers'])
    match_number(old_total,ol['accounted_cpu_upper_s'],'40h completed account')
    need(sha(old/'launch.json')==p['old_launch_sha256']==sha(run/'previous_launch_snapshot.json'),'40h final snapshot binding')
    need(sha(old/'plan.json')==p['old_plan_sha256']==sha(run/'previous_plan_snapshot.json'),'40h plan snapshot binding')
    need(sha(old/'sharded_run.py')==p['scheduler_sha256'],'old scheduling source')
    need(sha(run/'resume_run.py')==p['continuation_sha256'],'new scheduling source')
    need(sha(run/'preflight.json')==p['preflight_sha256'],'preflight signature')
    match_number(old_total+p['preflight_cpu_s'],p['prior_accounted_cpu_upper_s'],'65h prior includes preflight')
    need(l['status']=='NUMERICS_COMPLETE_PENDING_INDEPENDENT_AUDIT' and not l['startup_error'],'final state')
    need(len(l['workers'])==6 and len(ol['workers'])==6,'worker cardinality')
    need(l['progress_polling'] is False and l['automatic_retry'] is False,'no monitoring/retry')
    need(not (Path('/proc')/str(l['supervisor_pid'])).exists(),'supervisor still exists')
    indexed=0.;worker_details=[]
    for w in l['workers']:
        need(w['status']=='EXITED' and w['returncode']==0,'unsuccessful worker')
        need(not (Path('/proc')/str(w['pid'])).exists(),'worker PID still exists')
        need(w['cpu_s']<=p['worker_hard_cpu_s']+1,'worker hard CPU exceeded')
        need(w['max_rss_kib']*1024<=p['memory_bytes'],'worker memory exceeded')
        folder=Path(w['output'])
        need(folder==run/f"lineage_{w['lineage']}"/f"shard_{w['shard']}",'worker output path')
        index=load(folder/'numerical_checks/index.json');completion=load(folder/'completion.json')
        need(index['cpu_budget_s']==p['worker_numeric_budget_s'] and index['input_timeout_s']==300,'worker numerical limits')
        need(0<=index['used_cpu_s']<=index['cpu_budget_s'],'worker numerical CPU')
        need(completion['complete'] and completion['all_passed'] and completion['rows']==w['expected_rows'],'worker completion')
        need(len(index['rows'])==w['expected_rows'] and all(r['status']=='PASS' for r in index['rows']),'worker item completeness')
        need(not (folder/'numerical_checks/inflight.json').exists(),'inflight worker')
        indexed+=index['used_cpu_s'];worker_details.append({k:w[k] for k in ('lineage','shard','cpu_s','max_rss_kib')})
    match_number(indexed,sum(load(t/'numerical_checks/index.json')['used_cpu_s'] for t in trees),'assembled CPU must equal shard indices')
    wait4=load(run/'prepare_wait4.json')
    match_number(wait4['prepare_actual_cpu_s'],p['prepare_cpu_s'],'prepare actual wait4 accounting')
    workers=sum(w['cpu_s'] for w in l['workers'])
    observed=p['prior_accounted_cpu_upper_s']+p['prepare_cpu_s']+l['supervisor_cpu_s']+workers
    upper=p['prior_accounted_cpu_upper_s']+p['auxiliary_reserved_cpu_s']+workers
    match_number(observed,l['observed_accounted_cpu_s'],'observed final accounting')
    match_number(upper,l['accounted_cpu_upper_s'],'conservative final accounting')
    need(p['prepare_cpu_s']+p.get('prepare_launcher_cpu_s',0)+600+10<p['auxiliary_reserved_cpu_s'],'new auxiliary reserve covers tails')
    old_aux_adjustment=op['auxiliary_reserved_cpu_s']-old_snapshot
    need(old_aux_adjustment>=0,'old auxiliary overrun')
    # This old parent used only single-threaded stdlib waiting/writing. Charge
    # its complete elapsed span, rather than inventing a CPU measurement.
    parent_wall=(datetime.datetime.fromisoformat(ml['finished_at'])-datetime.datetime.fromisoformat(ml['started_at'])).total_seconds()
    need(parent_wall>=0,'negative migration time')
    corrected=upper+old_aux_adjustment+parent_wall+2
    need(corrected<234000==p['total_budget_cpu_s']==l['total_budget_cpu_s'],'global65h budget')
    return {'passed':True,'scope':'recorded numerical attempts plus declared conservative auxiliary allowances; not host billing',
        'historical_local_cpu_upper_s':local,'migration_worker_cpu_s':sum(w['cpu_s'] for w in ml['workers']),
        '40h_worker_cpu_s':sum(w['cpu_s'] for w in ol['workers']),'65h_worker_cpu_s':workers,
        'recorded_final_observed_s':observed,'recorded_final_upper_s':upper,
        'old40h_auxiliary_topup_s':old_aux_adjustment,
        'migration_supervisor_single_thread_elapsed_allowance_s':parent_wall+2,
        'corrected_pre_audit_accounted_upper_s':corrected,'approved_cpu_s':234000,
        'notes':['Cached per-row cpu_s is not summed as fresh cost.',
                 'Local interruption costs include declared conservative estimates.',
                 'Old migration preparation/environment setup was not a numerical inference run and is not falsely presented as a measured CPU total.',
                 'Current acceptance/test/archive CPU is appended from wait4 records.'],
        'workers':worker_details}

def provenance(root,run,trees,audit_reports,independent_entries,out):
    old=root/'同步交付/2026-10-26_AutoDL六进程接续';plan=load(run/'plan.json')
    details=[]
    for lineage,tree in enumerate(trees):
        manifest=load(run/f'manifest_{lineage}.json');entries=manifest['entries']
        expected={e['name']:e for e in entries};allids={e['computation_id'] for e in entries}
        independent={e['name']:e for e in independent_entries[lineage]}
        need(set(expected)==set(independent),'manifest names differ from independent reconstruction')
        for name,row in expected.items():
            need(all(row[k]==independent[name][k] for k in ('name','computation_id','input_sha256','analytic')),'manifest entry differs from independent input')
        identities=sorted({e['computation_id'] for e in independent.values()})
        need(manifest['assignment']=={ident:i%3 for i,ident in enumerate(identities)},'assignment differs from independent identities')
        need(len(expected)==2060 and len(allids)==1666,'manifest cardinality')
        need(manifest['independent_expected_manifest_sha256']==audit_reports[lineage]['expected_manifest_sha256'],'independent enumeration binding')
        need(manifest['previous_manifest_sha256']==sha(old/f'manifest_{lineage}.json'),'previous manifest binding')
        need(load(tree/'numerical_completion.json')['continuation_plan_sha256']==sha(run/'plan.json'),'completion/plan hash')
        for idx_record in plan['trees'][lineage]['old_indices']:
            path=old/f'lineage_{lineage}'/f"shard_{idx_record['shard']}"/'numerical_checks/index.json'
            need(sha(path)==idx_record['sha256'],'old failed index modified')
        reused=load(run/f'reuse_{lineage}.json');ids=set()
        for rec in reused:
            ident=rec['computation_id'];source=Path(rec['source'])
            shard=manifest['assignment'][ident]
            need(source==old/f'lineage_{lineage}'/f'shard_{shard}'/'numerical_checks'/ident,'cross-lineage cache source')
            need(ident not in ids,'duplicate reused identity');ids.add(ident)
            copies=[source,run/f'lineage_{lineage}'/f'shard_{shard}'/'numerical_checks'/ident,tree/'numerical_checks'/ident]
            for folder in copies:
                need({p.name:sha(p) for p in folder.iterdir() if p.is_file()}==rec['files'],'cache source/destination bytes differ')
        need(len(ids)==plan['trees'][lineage]['reused_unique_computations'],'reuse count mismatch')
        final_rows=load(tree/'numerical_checks/index.json')['rows']
        aliases={}
        for e in independent.values():aliases.setdefault(e['computation_id'],set()).add(e['name'])
        by_id={ident:[] for ident in allids}
        for row in final_rows:
            need(type(row.get('cache_hit')) is bool,'cache flag must be boolean')
            by_id[row['computation_id']].append(row)
            if row['computation_id'] in ids:need(row['cache_hit'] is True,'reused computation not marked cached')
        fresh=allids-ids
        need({r['computation_id'] for r in final_rows if r.get('cache_hit') is False}==fresh,'fresh computation identities differ')
        for ident,group in by_id.items():
            artifact=load(tree/'numerical_checks'/ident/'check.json')
            need(artifact['name'] in aliases[ident] and artifact['cache_hit'] is False,'stored computation alias/cache flag')
            misses=[r for r in group if r['cache_hit'] is False]
            if ident in fresh:
                need(len(misses)==1 and misses[0]['name']==artifact['name'],'new computation first alias mismatch')
            else:need(not misses,'reused artifact marked newly computed')
        failures=load(run/f'preserved_failures_{lineage}.json')
        need(len(failures)==3,'preserved failure cardinality')
        actual_failures=set()
        for shard in range(3):
            previous=old/f'lineage_{lineage}'/f'shard_{shard}'
            for row in load(previous/'numerical_checks/index.json')['rows']:
                if row['status']!='PASS':actual_failures.add((row['name'],row['computation_id'],row['status'],str(previous/'numerical_checks'/row['computation_id'])))
        need({(f['name'],f['computation_id'],f['status'],f['source']) for f in failures}==actual_failures and len(actual_failures)==3,'preserved failures do not match all original failed inputs')
        for failure in failures:
            source=Path(failure['source']);oldcheck=load(source/'check.json')
            need(oldcheck['status']==failure['status'] and oldcheck['status'] in {'resource_limit','total_resource_limit','input_resource_limit'},'failure history changed')
            need(failure['computation_id'] in fresh,'interrupted input improperly reused')
            need(load(tree/'numerical_checks'/failure['computation_id']/'check.json')['status']=='PASS','interrupted input not completed')
        older_reuse=load(old/f'reuse_{lineage}.json')
        older_manifest=load(old/f'manifest_{lineage}.json')
        for rec in older_reuse:
            ident=rec['computation_id'];source=Path(rec['source']);shard=older_manifest['assignment'][ident]
            need(source.parent.parent==Path(older_manifest['source']),'earlier cache crosses lineage')
            for folder in [source,old/f'lineage_{lineage}'/f'shard_{shard}'/'numerical_checks'/ident,tree/'numerical_checks'/ident]:
                need({p.name:sha(p) for p in folder.iterdir() if p.is_file()}==rec['files'],'earlier remote reuse hash mismatch')
        source=Path(manifest['source'])
        execution_dirs=['execution_fixtures','mechanisms','natural','private','public','frozen_source']
        execution_files=['execution_summary.json','source_hashes.json','environment.json','kernel_summary.json']
        for name in execution_dirs+['kernel_checks']:
            need(file_hashes(source/name)==file_hashes(tree/name),'assembled execution/kernel copy differs')
        for name in execution_files:need(sha(source/name)==sha(tree/name),'assembled metadata copy differs')
        details.append({'lineage':lineage,'passed':True,'expected_named':2060,'unique_total':1666,
                        'verified_reused_unique':len(ids),'newly_computed_unique':len(fresh),
                        'earlier_remote_cache_unique':len(older_reuse),'preserved_resource_failures':len(failures),
                        'remote_full_simulation_reexecuted':False})
    write(out/'cache_provenance.json',{'passed':True,'lineages':details})
    return details

def inventory(root,run,out):
    old=root/'同步交付/2026-10-26_AutoDL六进程接续';mig=root/'同步交付/2026-10-26_AutoDL计算接续'
    base=root/'M3_交付记录/2026-10-25_H5观察模型A与多视角接入'
    selected=[run,old,mig,base/'执行结果_远程20261026',base/'独立复跑_远程20261026']
    selected+=sorted(p for p in base.iterdir() if p.is_file())
    selected+=[root/rel for rel in load(run/'lineage_0/assembled/source_hashes.json')]
    # Older numerical archives already exist locally; retain exact referenced
    # checkpoint/partial-input evidence without recopying unrelated history.
    for name in ('执行结果_最终','独立复跑'):
        t=base/name
        for rel in ('暂停检查点.json','numerical_checks/inflight.json','numerical_checks/index.json'):
            if (t/rel).exists():selected.append(t/rel)
        infl=load(t/'numerical_checks/inflight.json')
        selected.append(t/'numerical_checks'/infl['computation_id'])
    files={}
    for p in selected:
        for f in ([p] if p.is_file() else p.rglob('*')):
            if not f.is_file():continue
            need(not f.is_symlink(),'unexpected symlink in selected artifact archive')
            rel=str(f.relative_to(root))
            if rel not in files:files[rel]={'bytes':f.stat().st_size,'sha256':sha(f)}
    result={'schema_version':'forensics.archive_manifest.v1','source_root':str(root),
            'scope':'final assembled artifacts, shards, own-lineage cache ancestry, copied execution sources and delivery metadata; earlier local archives retained separately',
            'files':files,'file_count':len(files),'bytes':sum(v['bytes'] for v in files.values())}
    write(out/'artifact_manifest.json',result)
    return {'file_count':result['file_count'],'bytes':result['bytes'],'manifest_sha256':sha(out/'artifact_manifest.json')}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.root).resolve();out=Path(args.output).resolve()
    need(not out.exists(),'new output directory required');out.mkdir(parents=True)
    resource.setrlimit(resource.RLIMIT_CPU,(900,900));resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    run=root/'同步交付/2026-10-27_AutoDL65CPU小时接续';base=root/'M3_交付记录/2026-10-25_H5观察模型A与多视角接入'
    trees=[run/f'lineage_{i}'/'assembled' for i in range(2)]
    num=module('num','independent_numerics_65h.py')
    exe=module('exe','independent_execution.py')
    scorer=module('scorer','independent_scores.py')
    result={'schema_version':'forensics.model_a.acceptance.v1','started_at':datetime.datetime.now().astimezone().isoformat(),
            'scope':'model-A/multiview first-batch artifact acceptance, not M3 or H5 scientific effectiveness',
            'new_worlds_generated':False,'inference_or_quadrature_rerun':False,'trees':[]}
    plan=load(run/'plan.json')
    independent_entries=[]
    try:
        protected=load(base/'protected_files.json')
        for rel,expected in protected.items():need(sha(root/rel)==expected,'protected source changed: '+rel)
        need(len(protected)==255,'protected cardinality')
        adaptation=load(HERE/'审计适配来源.json')
        for row in adaptation['adaptations']:
            need(sha(base/row['source'])==row['original_sha256'],'original auditor changed')
            need(sha(HERE/row['output'])==row['adapted_sha256'],'adapted auditor changed')
        result['protected_originals']=255
        before=(base/'修订前/具身主动取证研究里程碑计划清单.md').read_text()
        after=(root/'具身主动取证研究里程碑计划清单.md').read_text()
        need(re.findall(r'^.*\[[ xX]\].*$',before,re.M)==re.findall(r'^.*\[[ xX]\].*$',after,re.M),'milestone checkboxes changed')
        result['milestone_checkboxes_unchanged']=True
        for i,tree in enumerate(trees):
            report=num.audit_tree(tree,root,allocated_tree_cpu_s=3*plan['worker_numeric_budget_s'])
            write(out/f'numerics_{i}.json',report)
            need(report['passed'],'numerical artifact audit failed: '+repr(report['errors'][:6]))
            independent_entries.append(report['expected_inputs'])
            sources=load(tree/'source_hashes.json')
            frozen={str(f.relative_to(tree/'frozen_source')):sha(f) for f in (tree/'frozen_source').rglob('*') if f.is_file()}
            declared={rel:h for rel,h in sources.items() if 'h5_model_a' in rel}
            need(frozen==declared,'declared model-A source snapshot differs')
            execution=exe.audit(tree);write(out/f'execution_{i}.json',execution)
            scores=scorer.evaluate(tree,out/f'descriptive_scores_{i}.json')
            write(out/f'descriptive_summary_{i}.json',summary_scores(scores))
            result['trees'].append({k:v for k,v in report.items() if k!='expected_inputs'})
            print(json.dumps({'stage':'tree_artifacts_passed','lineage':i,'inputs':report['index_rows'],'unique':report['unique_computations_checked']}),flush=True)
        need(result['trees'][0]['expected_manifest_sha256']==result['trees'][1]['expected_manifest_sha256'],'lineage input manifests differ')
        aliases={}
        for e in independent_entries[0]:aliases.setdefault(e['computation_id'],set()).add(e['name'])
        result['reproducibility']=reproduce(trees[0],trees[1],aliases,out)
        need(load(out/'descriptive_scores_0.json')==load(out/'descriptive_scores_1.json'),'independent descriptive scores differ')
        result['cache_provenance']=provenance(root,run,trees,result['trees'],independent_entries,out)
        result['resource_accounting']=resource_audit(root,run,trees)
        xml=ET.parse(base/'tests_final.xml');suites=xml.getroot().findall('testsuite')
        result['historical_tests']={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
        need(result['historical_tests']=={'tests':1644,'failures':0,'errors':0,'skipped':0},'historical test report differs')
        result['historical_tests']['sha256']=sha(base/'tests_final.xml')
        result['archive']=inventory(root,run,out)
        result['artifact_verdict']='PASS'
        result['overall_delivery_verdict']='PENDING_TEST_RERUN_AND_LOCAL_ARCHIVE'
    except BaseException as exc:
        import traceback
        result['artifact_verdict']='FAIL';result['error']=repr(exc);result['traceback']=traceback.format_exc()
        raise
    finally:
        result['finished_at']=datetime.datetime.now().astimezone().isoformat()
        usage=resource.getrusage(resource.RUSAGE_SELF);result['audit_cpu_snapshot_s']=usage.ru_utime+usage.ru_stime
        write(out/'artifact_acceptance.json',result)
    print(json.dumps({'artifact_verdict':result['artifact_verdict'],'archive':result['archive'],
        'corrected_pre_audit_cpu_h':result['resource_accounting']['corrected_pre_audit_accounted_upper_s']/3600}),flush=True)

if __name__=='__main__':main()
