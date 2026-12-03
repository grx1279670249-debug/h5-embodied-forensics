#!/usr/bin/env python3
"""Post-run completeness audit, NOT a purported pre-run manifest.

Standard-library only. Independently reconstructs the approved public input
enumerations and executed-history prefixes, verifies numerical artifacts and
their tolerances, and never imports/runs a world, updater or quadrature model.
The only write is the explicitly requested audit JSON. Frozen code is read
and hashed, never changed. --plan-only checks reconstruction without asserting
that unfinished numerical work has passed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from decimal import Decimal, localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

NOISES = {
    'center': ['0.50', '0.05', '0.40', '0.05'],
    'eta25': ['0.25', '0.075', '0.60', '0.075'],
    'eta75': ['0.75', '0.025', '0.20', '0.025'],
    'uniform': ['0.25', '0.25', '0.25', '0.25'],
}
LIGHTS = ('1', '0.60', '0.20')
OUTCOMES = ((False, 'indeterminate'), (True, 'buckling_cue'),
            (True, 'suspected'), (True, 'local_no_detection'))
SOURCE_SHA = '4b837e8459248b7d70cb3e51c1cade0e740eef474dd5cb4d57470f230670c297'
GLOBAL_NAMES = {'any_event', 'branch_structural', 'source_degraded', 'branch_source'}
BRANCH_NAMES = {'S_normal', 'S_degraded', 'F_normal', 'F_degraded'}
REPORT_FIELDS = ('patch_id','source_group','repeat_group','modality','quality','qualification','outcome')


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(condition, errors, message):
    if not condition:
        errors.append(message)
    return bool(condition)


def decimal(value):
    if isinstance(value,bool) or not isinstance(value,(str,int,float)):
        raise ValueError('invalid numeric output type')
    result=Decimal.from_float(value) if isinstance(value,float) else Decimal(value)
    if not result.is_finite():
        raise ValueError('nonfinite numeric output')
    return result


def result_view(value, pids):
    if not isinstance(value,dict) or value.get('status')!='ok':
        raise ValueError('result is not status=ok')
    if set(value.get('global',{}))!=GLOBAL_NAMES or set(value.get('patches',{}))!=set(pids):
        raise ValueError('global fields or all 144 position IDs differ')
    if set(value['global']['branch_source'])!=BRANCH_NAMES:
        raise ValueError('branch-source joint fields differ')
    values={}
    for key,item in value['global'].items():
        if key=='branch_source':
            values.update({f'global/branch_source/{k}':decimal(v) for k,v in item.items()})
        else:
            values['global/'+key]=decimal(item)
    for pid,row in value['patches'].items():
        if set(row)!={'event','eligible','mimic'}:
            raise ValueError('position posterior fields differ')
        values.update({f'patches/{pid}/{k}':decimal(v) for k,v in row.items()})
    if any(not 0<=v<=1 for v in values.values()):
        raise ValueError('posterior outside [0,1]; audit never clips')
    return values,decimal(value['log_evidence'])


def compare(left,right,pids,tolerance):
    a,la=result_view(left,pids)
    b,lb=result_view(right,pids)
    if set(a)!=set(b):
        raise ValueError('posterior leaves differ')
    with localcontext() as ctx:
        # Match the declared comparison's 110-digit arithmetic exactly when
        # checking its stored decimal differences; no inference is performed.
        ctx.prec=110
        difference=max(abs(a[key]-b[key]) for key in a)
        log_difference=abs(la-lb)
    return {'passed':difference<=Decimal(tolerance) and log_difference<=Decimal(tolerance),
            'max_probability_absolute_difference':str(difference),
            'log_evidence_absolute_difference':str(log_difference),
            'threshold':tolerance,'leaf_count':len(a)}


def base(source,light='1',noise='center'):
    payload=copy.deepcopy(source)
    payload['schema_version']='h5.model_a.v1'
    payload['reports']=[]
    payload['observation_model']={'schema_version':'h5.observation_a.v1','illumination':light,
                                  'noise_distribution':copy.deepcopy(NOISES[noise])}
    return payload


def report(pid,index,category,quality,prefix='math'):
    admitted,outcome=OUTCOMES[category]
    return {'id':f'{prefix}:{index}:{pid}','patch_id':pid,'source_group':'visual_0',
            'repeat_group':'visual_0:'+pid,'modality':'visual','quality':quality,
            'qualification':admitted,'outcome':outcome}


def independent_inputs(source,fixture_dir):
    """Independent explicit enumeration; no import of the delivery generator."""
    ids=sorted(row['id'] for row in source['scope']['patches'])
    for noise in NOISES:
        payload=base(source,'0',noise)
        yield 'kernel','math_zero_'+noise+'_empty',copy.deepcopy(payload),True,None
        payload['reports']=[report(ids[i%2],i,i,'0.55','zero') for i in range(4)]
        yield 'kernel','math_zero_'+noise+'_four_reports',payload,True,None
    for noise in NOISES:
        payload=base(source,'1',noise)
        payload['reports']=[report(ids[0],0,1,'0.80','informative'),report(ids[1],1,3,'0.55','informative')]
        yield 'kernel','math_informative_'+noise,payload,True,None
    for light,noise in product(LIGHTS,NOISES):
        payload=base(source,light,noise)
        tag=f'g{light}_{noise}'
        yield 'analytic_empty','empty_'+tag,copy.deepcopy(payload),True,None
        for locations,length,phase in product((1,2,4),(1,2,8),range(4)):
            item=copy.deepcopy(payload)
            for step in range(length):
                for position,pid in enumerate(ids[:locations]):
                    item['reports'].append(report(pid,step,(position+step+phase)%4,
                                            ('0.80','0.55','0.300001')[(position+step)%3]))
            yield 'analytic',f'analytic_{tag}_k{locations}_t{length}_p{phase}',item,True,None
    files=sorted(fixture_dir.glob('case_*.json'))
    if len(files)!=15:
        raise ValueError('the frozen legacy case set does not contain 15 files')
    for path in files:
        original=load(path)
        for size in range(len(original['reports'])+1):
            old=copy.deepcopy(original)
            old['reports']=old['reports'][:size]
            adapted=copy.deepcopy(old)
            adapted['schema_version']='h5.model_a.v1'
            adapted['observation_model']=base(source)['observation_model']
            yield 'legacy',f'legacy_{path.stem}_prefix{size:03d}',adapted,True,old
    for light,length,mode in product(LIGHTS,(8,32),('positive','conflict','cycle')):
        payload=base(source,light)
        tag=f'long_g{light}_t{length}_{mode}'
        yield 'long',tag+'_prefix000',copy.deepcopy(payload),False,None
        for step in range(length):
            for position,pid in enumerate(ids):
                category=(1 if mode=='positive' else (1 if step%2==0 else 3)
                          if mode=='conflict' else (position+step)%4)
                payload['reports'].append(report(pid,step,category,('0.80','0.55')[step%2]))
            yield 'long',f'{tag}_prefix{step+1:03d}',copy.deepcopy(payload),False,None


def frozen_episode_paths(tree,errors):
    plan=load(tree/'private/frozen_plan.json')
    check(plan.get('source_sha256')==SOURCE_SHA,errors,'frozen plan source hash differs')
    expected=[]
    for group,count in (('natural',96),('mechanisms',16),('execution_fixtures',16)):
        rows=plan.get(group,[])
        check(len(rows)==count,errors,f'{group}: expected {count} frozen plans')
        for item in rows:
            parent=tree/group/item['id']
            expected.append(parent/'public/episode.json')
            for child in item.get('subcases',[]):
                expected.append(parent/'subcases'/child['id']/'public/episode.json')
    found=sorted(tree.rglob('public/episode.json'))
    check(len(expected)==137,errors,f'expected frozen episode count is {len(expected)}, not 137')
    check(set(expected)==set(found),errors,'public episode file set differs from frozen top-level and subcase plans')
    check(len(set(expected))==len(expected),errors,'duplicate frozen episode path')
    return sorted(expected)


def report_content(rows):
    return Counter(tuple(row[key] for key in REPORT_FIELDS) for row in rows)


def execution_inputs(tree,episode_paths,errors,blocks,posteriors):
    for path in episode_paths:
        if not path.exists():
            errors.append('missing public episode: '+str(path.relative_to(tree)))
            continue
        public=load(path)
        cumulative=[]
        checkpoints=[public['start'],*public['actions'],public['end']]
        for i,checkpoint in enumerate(checkpoints):
            if 1<=i<=len(public['actions']):
                cumulative.extend(checkpoint['reports'])
            snapshot=checkpoint['provenance_snapshot']
            projection=snapshot['projection']
            label=path.parents[1].name+f'_prefix{i:03d}'
            if snapshot['current']:
                check(projection['status']=='ready',errors,label+': current posterior with non-ready projection')
                check(not snapshot.get('execution_gate'),errors,label+': current posterior despite execution gate')
                payload=projection['payload']
                check(report_content(payload['reports'])==report_content(cumulative),errors,
                      label+': projected history omits/adds/changes actual report content')
                check(len({row['id'] for row in payload['reports']})==len(payload['reports']),errors,
                      label+': duplicate projected report identity')
                posteriors[label]=snapshot['posterior']
                yield 'executed',label,payload,False,None
            else:
                gate=snapshot.get('execution_gate')
                issues=projection.get('issues',[])
                reason_codes=sorted({str(issue.get('code')) for issue in issues if issue.get('code')})
                meaningful_gate=isinstance(gate,dict) and bool(gate.get('status'))
                explicit_issue=projection['status']!='ready' and bool(reason_codes)
                check(meaningful_gate or explicit_issue,errors,label+': skipped legal/ready prefix lacks explicit blocking reason')
                check(snapshot.get('posterior') is None,errors,label+': blocked prefix publishes a current posterior')
                blocks.append({'name':label,'episode':str(path.relative_to(tree)),
                               'snapshot_status':snapshot['status'],'projection_status':projection['status'],
                               'execution_gate':gate,'issue_codes':reason_codes,
                               'posterior_is_none':snapshot.get('posterior') is None})


def expected_manifest(tree,project,signature,errors):
    fixture_dir=project/'code/forensics/fixtures/h5_offline_v1/public'
    source_path=fixture_dir/'case_0001.json'
    check(sha_file(source_path)==SOURCE_SHA,errors,'frozen base prior bytes differ')
    source=load(source_path)
    pids=sorted(row['id'] for row in source['scope']['patches'])
    check(len(pids)==len(set(pids))==144,errors,'frozen full scope is not 144 unique positions')
    paths=frozen_episode_paths(tree,errors)
    entries={}
    blocks=[]
    posteriors={}
    family_counts=Counter()
    def add(family,name,payload,analytic,legacy):
        if name in entries:
            errors.append('duplicate reconstructed numerical name: '+name)
        entry={'name':name,'family':family,'input_sha256':digest(payload),'analytic':analytic,
               'report_count':len(payload['reports']),
               'computation_id':digest({'payload':payload,'analytic':analytic,'legacy':legacy,
                                        'implementation_signature':signature}),
               'legacy_input_sha256':digest(legacy) if legacy is not None else None}
        entries[name]=entry
        family_counts[family]+=1
        if family=='kernel':
            stored=tree/'kernel_checks/inputs'/(name.removeprefix('math_')+'.json')
            if stored.exists():
                check(digest(load(stored))==entry['input_sha256'],errors,name+': kernel frozen input differs')
    for item in independent_inputs(source,fixture_dir):
        add(*item)
    for item in execution_inputs(tree,paths,errors,blocks,posteriors):
        add(*item)
    for family,count in (('kernel',12),('analytic',432),('analytic_empty',12),('long',378)):
        check(family_counts[family]==count,errors,f'{family}: reconstructed count differs from {count}')
    return entries,blocks,posteriors,pids,dict(family_counts),paths


def verify_frozen_sources(tree,project,errors):
    recorded=load(tree/'source_hashes.json')
    checked=0
    for name,sha in recorded.items():
        path=(project/name).resolve()
        check(path.is_relative_to(project),errors,'source hash path escapes project: '+name)
        if not path.is_file() or sha_file(path)!=sha:
            errors.append('frozen source/config differs: '+name)
        checked+=1
    required={'code/forensics/scripts/h5_model_a_design.py',
              'code/forensics/scripts/h5_model_a_delivery.py',
              'code/forensics/scripts/h5_model_a_checks.py',
              'code/forensics/inference/h5_model_a.py',
              'code/forensics/inference/h5_model_a_reference.py'}
    check(required<=set(recorded),errors,'frozen source manifest lacks required implementations')
    return {'recorded_count':checked,'manifest_sha256':sha_file(tree/'source_hashes.json')}


def required_checks(entry):
    comparisons={
        'main_refined':('main','refined','1e-9'),
        'main_80':('main','precision80','1e-8'),
        'refined_80':('refined','precision80','1e-8'),
        '60_80':('precision60','precision80','1e-30'),
        '80_subdivided':('precision80','subdivided80','1e-30'),
    }
    if entry['analytic']:
        comparisons['analytic_80']=('analytic80','precision80','1e-30')
    if entry['legacy_input_sha256'] is not None:
        comparisons.update({'legacy_main':('main','old_main','1e-9'),
                            'legacy_refined':('refined','old_refined','1e-9'),
                            'legacy_precision60':('precision60','old_precision60','1e-30'),
                            'legacy_precision80':('precision80','old_precision80','1e-30')})
    return comparisons


def verify_reference_reuse(tree,entry,reference,stored,errors):
    """Check own-run historical provenance without trusting a reused flag."""
    ident=entry['computation_id']
    folder=tree/'numerical_checks'/ident
    metadata_path=folder/'reference_reuse.json'
    if not stored.get('reference_reused',False):
        check(not metadata_path.exists(),errors,ident+': unexpected reference-reuse metadata')
        return None
    metadata=load(metadata_path)
    check(metadata.get('reused') is True and metadata.get('kind')=='verified_same_input_historical_reference',
          errors,ident+': reuse declaration invalid')
    mapping={'执行结果_最终':'执行结果_浮点归一化修复前','独立复跑':'独立复跑_浮点归一化修复前'}
    if tree.name not in mapping:
        raise ValueError('reference reuse needs an explicitly recognized own-run predecessor')
    archive=tree.parent/mapping[tree.name]
    old_id=metadata['old_computation_id']
    if not isinstance(old_id,str) or len(old_id)!=64 or any(c not in '0123456789abcdef' for c in old_id):
        raise ValueError('invalid historical computation identity')
    old_folder=archive/'numerical_checks'/old_id
    historical_input=load(old_folder/'input.json')
    check(digest(historical_input)==entry['input_sha256']==metadata.get('input_sha256'),errors,
          ident+': reused reference has another input')
    historical=load(old_folder/'reference.json')
    check(historical.get('complete') is True and 'error' not in historical and 'traceback' not in historical,
          errors,ident+': reused reference archive incomplete')
    check(digest(historical)==digest(reference),errors,ident+': reused reference object differs from own archive')
    wanted=['precision60','precision80','subdivided80']+(['analytic80'] if entry['analytic'] else [])
    check(metadata.get('validated_routes')==wanted and metadata.get('threshold')=='1e-30',errors,
          ident+': reuse routes or threshold differ')
    actual_digest=digest({name:historical['routes'][name]['result'] for name in wanted})
    check(actual_digest==metadata.get('reference_results_sha256'),errors,ident+': reused result digest differs')
    rel='code/forensics/inference/h5_model_a_reference.py'
    old_sources=load(archive/'source_hashes.json')
    new_sources=load(tree/'source_hashes.json')
    frozen_hash=sha_file(archive/'frozen_source'/rel)
    check(frozen_hash==old_sources.get(rel)==new_sources.get(rel)==metadata.get('reference_source_sha256'),
          errors,ident+': independent reference implementation changed across reuse')
    old_env,new_env=load(archive/'environment.json'),load(tree/'environment.json')
    environment={key:new_env[key] for key in ('python','mpmath')}
    check(all(old_env[key]==value for key,value in environment.items()),errors,ident+': reused reference environment differs')
    check(metadata.get('reference_environment_sha256')==digest(environment),errors,ident+': reuse environment digest differs')
    old_rows=load(archive/'numerical_checks/index.json')['rows']
    check(any(row.get('computation_id')==old_id and row.get('input_sha256')==entry['input_sha256'] for row in old_rows),
          errors,ident+': reused reference is not in its own archive index')
    check(metadata.get('historical_cpu_recounted') is False,errors,ident+': historical CPU is counted again')
    return {'archive':archive.name,'old_computation_id':old_id,
            'reference_results_sha256':actual_digest,'reference_source_sha256':frozen_hash}


def verify_computation(tree,entry,pids,errors):
    ident=entry['computation_id']
    folder=tree/'numerical_checks'/ident
    try:
        payload=load(folder/'input.json')
        check(digest(payload)==entry['input_sha256'],errors,ident+': stored input digest differs')
        primary=load(folder/'float.json')
        reference=load(folder/'reference.json')
        stored=load(folder/'check.json')
        check(stored.get('status')=='PASS' and stored.get('reference_complete') is True,errors,ident+': stored check not complete PASS')
        check(stored.get('computation_id')==ident and stored.get('input_sha256')==entry['input_sha256'],errors,
              ident+': stored check identity differs')
        check(reference.get('complete') is True,errors,ident+': reference routes incomplete')
        check(0<=decimal(reference['wall_s'])<=300,errors,ident+': independent reference wall allowance exceeded')
        expected_routes={'precision60','precision80','subdivided80'}|({'analytic80'} if entry['analytic'] else set())
        actual_routes=set(reference['routes'])
        allowed_routes=expected_routes|({'analytic80'} if stored.get('reference_reused') else set())
        check(expected_routes<=actual_routes<=allowed_routes,errors,ident+': independent route set differs')
        reused=verify_reference_reuse(tree,entry,reference,stored,errors)
        routes={'main':primary['main'],'refined':primary['refined']}
        routes.update({name:value['result'] for name,value in reference['routes'].items()})
        for name,item in reference['routes'].items():
            diagnostics=item['result'].get('diagnostics',{})
            expected_precision=60 if name=='precision60' else 80
            expected_method=('independent_model_a_laplace' if name=='analytic80'
                             else 'independent_model_a_positive_tanh_sinh')
            check(diagnostics.get('precision')==expected_precision
                  and diagnostics.get('subdivided') is (name=='subdivided80')
                  and diagnostics.get('method')==expected_method,errors,
                  ident+'/'+name+': reference route precision/method/subdivision identity differs')
        if entry['legacy_input_sha256'] is not None:
            old=load(folder/'legacy.json')
            check(set(old)=={'main','refined','precision60','precision80'},errors,ident+': legacy route set differs')
            routes.update({'old_'+name:value for name,value in old.items()})
        for name,result in routes.items():
            try:
                result_view(result,pids)
            except ValueError as exc:
                errors.append(ident+'/'+name+': '+str(exc))
        comparisons=required_checks(entry)
        check(set(stored.get('checks',{}))==set(comparisons),errors,ident+': saved comparison names differ')
        independently_recomputed={}
        for name,(left,right,tolerance) in comparisons.items():
            actual=compare(routes[left],routes[right],pids,tolerance)
            independently_recomputed[name]=actual
            check(actual['passed'],errors,ident+'/'+name+': independent decimal comparison failed')
            saved=stored.get('checks',{}).get(name,{})
            check(saved.get('passed') is True and saved.get('threshold')==tolerance,errors,
                  ident+'/'+name+': stored status/threshold differs')
            if 'max_probability_absolute_difference' in saved:
                check(decimal(saved['max_probability_absolute_difference'])==decimal(actual['max_probability_absolute_difference']),
                      errors,ident+'/'+name+': saved max posterior difference differs from recomputation')
            if 'log_evidence_absolute_difference' in saved:
                check(decimal(saved['log_evidence_absolute_difference'])==decimal(actual['log_evidence_absolute_difference']),
                      errors,ident+'/'+name+': saved log difference differs from recomputation')
        if 'analytic80' in routes and not entry['analytic']:
            extra=compare(routes['analytic80'],routes['precision80'],pids,'1e-30')
            check(extra['passed'],errors,ident+': extra archived analytic route fails cross-check')
        return {'routes':routes,'checks':independently_recomputed,'stored':stored,
                'route_count':len(routes),'reference_wall_s':reference['wall_s'],
                'historical_reference_provenance':reused}
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
        errors.append(ident+': cannot audit complete computation: '+repr(exc))
        return None


def verify_kernel(tree,errors):
    folder=tree/'kernel_checks'
    manifest=load(folder/'manifest.json')
    kernels=load(folder/'kernel_results.json')
    summary=load(folder/'summary.json')
    expected_settings=[]
    for noise,light,q,bits in product(NOISES,('0','0.20','0.60','1'),
                                    ('0.300001','0.40','0.55','0.70','0.80','0.90'),product((0,1),repeat=4)):
        expected_settings.append({'id':f'kernel_{len(expected_settings):04d}','noise':noise,'illumination':light,
                                  'quality':q,'b':bits[0],'e':bits[1],'m':bits[2],'c':bits[3]})
    check(manifest.get('kernel_cases')==expected_settings,errors,'kernel manifest does not contain the exact 1536 settings')
    check(manifest.get('noise_distributions')==NOISES,errors,'kernel noise parameters differ')
    check(len(kernels)==1536 and {row['id'] for row in kernels}=={row['id'] for row in expected_settings},errors,
          'kernel result IDs/count differ')
    settings={row['id']:row for row in expected_settings}
    for row in kernels:
        try:
            a=list(map(decimal,row['main']))
            b=list(map(decimal,row['independent_reference']))
            with localcontext() as ctx:
                ctx.prec=120
                passed=(len(a)==len(b)==4 and all(0<=x<=1 for x in a+b)
                        and abs(sum(a)-1)<=Decimal('1e-14') and abs(sum(b)-1)<=Decimal('1e-70')
                        and max(abs(x-y) for x,y in zip(a,b))<=Decimal('1e-14'))
            check(passed and row.get('passed') is True and row.get('support_preserved') is True,errors,
                  row['id']+': kernel probability/normalization/support audit failed')
            setting=settings[row['id']]
            if setting['illumination']=='0':
                check(b==list(map(Decimal,NOISES[setting['noise']])),errors,row['id']+': g=0 depends on latent state')
        except (ValueError,KeyError,ArithmeticError) as exc:
            errors.append('invalid kernel row '+repr(exc))
    invalid=load(folder/'quality_rejections.json')
    declared=manifest['invalid_quality_cases']
    check(len(invalid)==len(declared)==9,errors,'invalid-quality case count differs')
    expected_status={item['id']:item['status'] for item in declared}
    for item in invalid:
        expected=expected_status.get(item['id'])
        check(item.get('passed') is True and item['main']['status']==item['independent']['status']==expected,
              errors,item['id']+': invalid-quality rejection mismatch')
    identities=load(folder/'zero_information_identities.json')
    check(len(identities)==20 and len({r['id'] for r in identities})==20,errors,'g=0 identity count differs')
    for item in identities:
        tolerance=Decimal(item.get('threshold','1e-30'))
        check(item.get('passed') is True and decimal(item['max_posterior_error'])<=tolerance
              and decimal(item['log_evidence_error'])<=tolerance,errors,item['id']+': g=0 identity failed')
        if item['id'].startswith('constant_block_after_informative_'):
            check(item.get('episode_illumination_changed') is False,errors,item['id']+': algebra changed execution illumination')
    check(summary.get('passed') is True and summary.get('positive_integral_checks_requested') is True
          and summary.get('positive_integral_check_count')==12,errors,'kernel summary lacks required independent numerical checks')
    check(summary.get('manifest_sha256')==digest(manifest),errors,'kernel manifest digest mismatch')
    check(load(tree/'kernel_summary.json')==summary,errors,'duplicate kernel summaries differ')
    return {'kernel_settings':len(kernels),'invalid_quality':len(invalid),'g0_identities':len(identities)}


def audit_tree(tree,project,plan_only=False):
    errors=[]
    source_check=verify_frozen_sources(tree,project,errors)
    index=load(tree/'numerical_checks/index.json')
    signature=index['implementation_signature']
    frozen=load(tree/'source_hashes.json')
    environment=load(tree/'environment.json')
    prefix='code/forensics/'
    signature_files={name.removeprefix(prefix):sha for name,sha in frozen.items()
                     if name.endswith('.py') and (name.startswith(prefix+'inference/h5_model_a')
                                                   or name.startswith(prefix+'scripts/h5_model_a'))}
    independent_signature=digest({'files':signature_files,'python':environment['python'],
                                  'numpy':environment['numpy'],'scipy':environment['scipy'],
                                  'mpmath':environment['mpmath']})
    check(signature==independent_signature,errors,'implementation signature differs from frozen code/environment')
    entries,blocks,snapshots,pids,counts,episodes=expected_manifest(tree,project,signature,errors)
    result={'tree':str(tree),'audit_role':'post_run_completeness_audit_not_a_pre_run_manifest',
            'count_note':'computation_id counts are numerical cases, not statistically independent scenes; cached rows are not new calculations',
            'plan_only':plan_only,'source_check':source_check,'implementation_signature':signature,
            'expected_family_counts':counts,'expected_total':len(entries),
            'expected_unique_computations':len({r['computation_id'] for r in entries.values()}),
            'public_episode_count':len(episodes),'expected_blocked_prefixes':blocks,
            'expected_manifest_sha256':digest(list(entries.values())),
            'expected_inputs':list(entries.values())}
    if plan_only:
        result.update(passed=not errors,errors=errors,note='Only public plan reconstruction checked; no assertion of numerical completion.')
        return result
    check(not (tree/'numerical_checks/inflight.json').exists(),errors,'numerical input is still inflight or unreconciled')
    result['kernel_checks']=verify_kernel(tree,errors)
    rows=index.get('rows',[])
    row_keys=[(row.get('name'),row.get('computation_id')) for row in rows]
    check(len(row_keys)==len(set(row_keys)),errors,'duplicate numerical index name/computation pairs')
    expected_keys={(name,row['computation_id']) for name,row in entries.items()}
    actual_keys=set(row_keys)
    result['missing_index_items']=[list(x) for x in sorted(expected_keys-actual_keys)]
    result['unexpected_index_items']=[list(x) for x in sorted(actual_keys-expected_keys)]
    check(expected_keys==actual_keys,errors,'numerical index does not match independently reconstructed inputs')
    by_key={(row['name'],row['computation_id']):row for row in rows}
    checked={}
    route_count=0
    maxima={}
    for name,entry in entries.items():
        row=by_key.get((name,entry['computation_id']))
        if row is None:
            continue
        check(row.get('status')=='PASS' and row.get('reference_complete') is True,errors,name+': index not complete PASS')
        check(row.get('input_sha256')==entry['input_sha256'] and row.get('analytic')==entry['analytic'],errors,
              name+': index input digest or reference method differs')
        ident=entry['computation_id']
        if ident not in checked:
            checked[ident]=verify_computation(tree,entry,pids,errors)
            if checked[ident] is not None:
                route_count+=checked[ident]['route_count']
                for label,value in checked[ident]['checks'].items():
                    score=max(decimal(value['max_probability_absolute_difference']),decimal(value['log_evidence_absolute_difference']))
                    maxima[label]=max(maxima.get(label,Decimal(0)),score)
        actual=checked[ident]
        if actual is None:
            continue
        check(row.get('checks')==actual['stored'].get('checks'),errors,name+': cached/index comparisons differ from computation artifact')
        if name in snapshots:
            try:
                comparison=compare(snapshots[name],actual['routes']['main'],pids,'1e-9')
                check(comparison['passed'],errors,name+': executed posterior differs from recomputed numerical artifact')
            except (ValueError,KeyError,ArithmeticError) as exc:
                errors.append(name+': invalid executed posterior '+str(exc))
    completion=load(tree/'numerical_completion.json')
    check(completion.get('complete') is True and completion.get('all_passed') is True,errors,'completion fields are not true')
    check(completion.get('input_rows')==len(rows)==len(entries),errors,'completion/index/independent counts differ')
    check(index.get('passed') is True and all(row.get('status')=='PASS' for row in rows),errors,'index aggregate status differs')
    used=decimal(index['used_cpu_s']); cap=decimal(index['cpu_budget_s'])
    check(0<=used<=cap<=Decimal(8*3600),errors,'recorded CPU exceeds allocated/protocol cap')
    check(0<decimal(index['input_timeout_s'])<=300,errors,'input wall cap exceeds 300s')
    result.update(index_rows=len(rows),cache_hit_rows=sum(row.get('cache_hit') is True for row in rows),
                  noncache_rows=sum(row.get('cache_hit') is False for row in rows),
                  reference_reused_rows=sum(row.get('reference_reused') is True for row in rows),
                  unique_computations_checked=len(checked),numerical_route_outputs_checked=route_count,
                  historical_reference_computations=sum(value is not None and value['historical_reference_provenance'] is not None
                                                        for value in checked.values()),
                  freshly_computed_reference_computations=sum(value is not None and value['historical_reference_provenance'] is None
                                                              for value in checked.values()),
                  distinct_historical_reference_sources=len({(value['historical_reference_provenance']['archive'],
                                                               value['historical_reference_provenance']['old_computation_id'])
                                                              for value in checked.values()
                                                              if value is not None and value['historical_reference_provenance'] is not None}),
                  leaf_count_per_result=3*144+7,
                  maximum_comparison_errors={k:str(v) for k,v in sorted(maxima.items())},
                  recorded_cpu_s=str(used),allocated_cpu_s=str(cap),
                  completion_sha256=sha_file(tree/'numerical_completion.json'),
                  index_sha256=sha_file(tree/'numerical_checks/index.json'),
                  passed=not errors,errors=errors)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree',action='append',help='Run tree; repeat for both final execution and independent rerun.')
    parser.add_argument('--output',required=True)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    script=Path(__file__).resolve()
    delivery=script.parent
    project=delivery.parents[1]
    trees=[Path(p).resolve() for p in args.tree] if args.tree else [delivery/'执行结果_最终',delivery/'独立复跑']
    reports=[]
    for tree in trees:
        try:
            reports.append(audit_tree(tree,project,args.plan_only))
        except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
            reports.append({'tree':str(tree),'passed':False,'errors':['audit could not complete: '+repr(exc)]})
    result={'schema_version':'h5.model_a.post_run_completeness_audit.v1',
            'audit_role':'post_run_completeness_audit_not_a_pre_run_manifest',
            'script_sha256':sha_file(script),'standard_library_only':True,
            'world_generated':False,'inference_or_quadrature_run':False,'plan_only':args.plan_only,
            'trees':reports,'passed':all(row['passed'] for row in reports)}
    if len(reports)==2 and all('expected_manifest_sha256' in row for row in reports):
        result['both_expected_input_manifests_identical']=reports[0]['expected_manifest_sha256']==reports[1]['expected_manifest_sha256']
        result['passed'] &= result['both_expected_input_manifests_identical']
    if not args.plan_only and all('recorded_cpu_s' in row for row in reports):
        ledger_path=delivery/'数值资源总账.json'
        ledger=load(ledger_path)
        prior=sum((Decimal(str(row['accounted_cpu_s'])) for row in ledger['prior_numerical_runs']),Decimal(0))
        used=sum((Decimal(row['recorded_cpu_s']) for row in reports),Decimal(0))
        total=prior+used
        cap=Decimal(str(ledger['total_budget_cpu_s']))
        agrees=abs(prior-Decimal(str(ledger['prior_cpu_s'])))<=Decimal('1e-9')
        budget_ok=agrees and total<=cap<=Decimal(28800)
        result['cpu_accounting']={'resource_ledger_sha256':sha_file(ledger_path),
                                  'prior_attempt_cpu_s':str(prior),'final_tree_ledger_cpu_s':str(used),
                                  'accounted_total_cpu_s':str(total),'approved_total_cpu_s':str(cap),
                                  'within_budget':budget_ok,
                                  'basis':'persistent used_cpu_s ledgers plus recorded prior attempts; never sum cached row cpu_s'}
        result['passed'] &= budget_ok
    destination=Path(args.output)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_bytes(canonical(result))
    print(json.dumps({'passed':result['passed'],'plan_only':args.plan_only,
                      'trees':[{'tree':row['tree'],'expected_total':row.get('expected_total'),
                                'family_counts':row.get('expected_family_counts'),
                                'index_rows':row.get('index_rows'),'error_count':len(row.get('errors',[])),
                                'first_errors':row.get('errors',[])[:4]} for row in reports]},ensure_ascii=False))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
