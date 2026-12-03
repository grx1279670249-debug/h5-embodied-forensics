"""Frozen reliable-channel capability checks, not a policy-performance trial.

Preparation uses public geometry only. Execution preserves all declared noisy
outcomes and costs. Private labels are used solely by diagnostic fixtures and
evaluation, never to choose the public coverage route. Prepare once, run once;
technical failures retain artifacts and stop rather than changing inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from decimal import Decimal, localcontext
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

from forensics.inference.h5_model_a import infer, joint_report_probability
from forensics.sim.h5_feedback_driver import (
    _compare_probabilities, _ready, _timed, _verify_snapshot, canonical, digest,
)
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_reliable_core_env import (
    ReliableCoreConfig, ReliableCoreEnv, ReliableCoreGeometry,
)
from forensics.sim.h5_reliable_core_world import (
    ReliableCoreWorld, JOINT_OUTCOMES, joint_probabilities, make_reliable_payload,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = 'h5.reliable_channel_capability.v1'
D = Decimal
EXACT_KERNEL = {
    False: tuple(map(D, ('.10', '.018', '.045', '.837'))),
    True: tuple(map(D, ('.10', '.810', '.045', '.045'))),
}
REQUEST_COST_WITHOUT_MOVEMENT = 3.2
MAX_ATTEMPTS_PER_PLANNED_ACTION = 3
TOLERANCE = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value, *, exclusive=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb' if exclusive else 'wb') as stream:
        stream.write(canonical(value))


def save_gzip(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    logical = canonical(value)
    with path.open('xb') as stream:
        with gzip.GzipFile(fileobj=stream, filename='', mode='wb', mtime=0, compresslevel=1) as z:
            z.write(logical)
    return dict(file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                logical_sha256=hashlib.sha256(logical).hexdigest(),
                file_bytes=path.stat().st_size, logical_bytes=len(logical))


def source_hashes():
    result = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((ROOT/'code/forensics').rglob('*.py'))
              if not any(x in p.parts for x in ('.venv', '__pycache__', '.pytest_cache'))}
    result[str(Path(__file__).resolve().relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


def public_design(geometry):
    """No world, label, seed, inference or observed-report input is accepted."""
    patches = geometry.patches
    require(len(patches) == 144 and len(geometry.actions) == 402, 'full old task geometry required')
    support, quality = {}, {}
    for aid in sorted(geometry.actions):
        rows = geometry.quality_rows(aid)
        require(len(rows) == 144 and {r['patch_id'] for r in rows} == set(patches), 'quality scope differs')
        support[aid] = {r['patch_id'] for r in rows if r['model_scope_supported']}
        quality[aid] = {r['patch_id']: float(r['quality_proxy']) for r in rows
                        if r['model_scope_supported']}
        require(all(q >= .8 for q in quality[aid].values()), 'core support below reference quality')
    supported = sorted(set().union(*support.values()))
    unsupported = sorted(set(patches)-set(supported))
    require(len(supported) == 132 and len(unsupported) == 12, 'approved geometry support changed')
    best = {}
    for pid in supported:
        options = [aid for aid in support if pid in support[aid]]
        best[pid] = min(options, key=lambda aid: (-quality[aid][pid],
            geometry.nominal_action_costs(aid, geometry.start)['total'], aid))

    # A coverage certificate, not an optimal planner. Count first avoids a
    # cost-ratio preference for one-position actions when a 3-position action
    # exists; ties retain area then actual public route cost then stable ID.
    remaining = set(supported)
    node = geometry.start
    plan = []
    while remaining:
        options = [aid for aid in support if support[aid] & remaining
                   and geometry.nominal_action_costs(aid, node) is not None]
        require(options, 'supported positions have no constructive public route')
        def rank(aid):
            new = support[aid] & remaining
            area = math.fsum(float(patches[p]['area_m2']) for p in new)
            return (-len(new), -area, geometry.nominal_action_costs(aid, node)['total'], aid)
        aid = min(options, key=rank)
        quote = geometry.nominal_action_costs(aid, node)
        new = sorted(support[aid] & remaining)
        plan.append(dict(action_id=aid, from_node=node, to_node=geometry.actions[aid]['node_id'],
            new_supported_patch_ids=new, supported_patch_ids=sorted(support[aid]),
            nominal_first_attempt_cost_s=quote['total'],
            nominal_distance_m=quote['distance_m'],
            at_most_three_attempts_cost_bound_s=quote['total']+2*REQUEST_COST_WITHOUT_MOVEMENT))
        remaining -= set(new)
        node = geometry.actions[aid]['node_id']
    request_cap = len(plan)*MAX_ATTEMPTS_PER_PLANNED_ACTION
    cost_bound = math.fsum(r['at_most_three_attempts_cost_bound_s'] for r in plan)
    budget = math.ceil(cost_bound)+1
    require(request_cap <= 3*len(patches) and budget <= 7200, f'public coverage plan exceeds core envelope: actions={len(plan)}, requests={request_cap}, budget={budget}')
    # Every position can be reported at most this many times if every planned
    # action has three attempts. This bound must fit the old SH report contract.
    count_bounds = {p: 3*sum(p in support[r['action_id']] for r in plan) for p in patches}
    require(max(count_bounds.values()) <= 32, 'coverage plan may exceed per-position inference support')
    chosen_indices = [i*(len(supported)-1)//11 for i in range(12)]
    targets = [supported[i] for i in chosen_indices]
    require(len(set(targets)) == 12, 'twelve distinct public target positions required')
    area_groups = {}
    for pid in supported:
        area_groups.setdefault(D(str(patches[pid]['area_m2'])), []).append(pid)
    # Two different public area classes if present; no outcome selection.
    area_keys = sorted(area_groups)
    bayes_targets = list(dict.fromkeys((sorted(area_groups[area_keys[0]])[0],
                                      sorted(area_groups[area_keys[-1]])[0])))
    old = get_geometry()
    low_quality = []
    for aid in sorted(geometry.actions):
        old_rows = old.quality_rows(aid)
        if not support[aid] and any(r['model_scope_supported'] for r in old_rows):
            low_quality.append(aid)
    require(low_quality, 'a real low-quality public fixture action is required')
    return dict(schema_version=VERSION+'.public_design', complete_patch_ids=sorted(patches),
        action_ids=sorted(geometry.actions), supported_patch_ids=supported,
        unsupported_patch_ids=unsupported, best_action_by_patch=best,
        targets_rule='12 floor(i*(132-1)/11) indices of lexicographically sorted public supported patches',
        channel_targets=targets, bayes_targets=bayes_targets,
        low_quality_action_id=low_quality[0], support_by_action={a: sorted(v) for a,v in support.items()},
        coverage_plan=plan, coverage_request_cap=request_cap,
        coverage_cost_upper_bound_s=cost_bound, coverage_budget_s=budget,
        coverage_max_reports_per_patch_bound=max(count_bounds.values()),
        coverage_plan_rule='max new high-q count, max new area, min public nominal cost, lexical action id',
        no_private_world_or_future_observation_used=True,
        coverage_is_not_optimality_or_engineering_completion=True)


def prepare(output):
    require(not output.exists(), 'prepare into a new directory')
    output.mkdir(parents=True)
    geometry = ReliableCoreGeometry()
    design = public_design(geometry)
    payload = make_reliable_payload()
    cases = []
    for index,pid in enumerate(design['channel_targets']):
        aid = design['best_action_by_patch'][pid]
        first = geometry.nominal_action_costs(aid, geometry.start)['total']
        for truth in (False, True):
            cases.append(dict(case_id=f'channel_{len(cases):03d}', target_patch_id=pid,
                target_B=truth, private_seed=731000+index, action_id=aid,
                requests=3, budget_s=math.ceil(first+2*REQUEST_COST_WITHOUT_MOVEMENT)+1,
                other_B=False, fixture_role='paired prescribed channel check, not natural world performance'))
    require(len(cases) == 24, 'fixed balanced channel fixture count differs')
    high=cases[0]['action_id']
    high_cost=geometry.nominal_action_costs(high,geometry.start)['total']
    low_cost=geometry.nominal_action_costs(design['low_quality_action_id'],geometry.start)['total']
    functional_cases=[
        dict(case_id='low_quality',action_id=design['low_quality_action_id'],
             budget_s=math.ceil(low_cost)+1,requests=1,private_capture_uniform=.99),
        dict(case_id='no_path',action_id=high,budget_s=math.ceil(high_cost)+1,
             requests=1,private_no_path_action_ids=[high]),
        dict(case_id='acquisition_failure',action_id=high,budget_s=math.ceil(high_cost)+1,
             requests=1,private_capture_uniform=0.),
        dict(case_id='pending',action_id=high,budget_s=high_cost-.2,
             requests=1,private_capture_uniform=.99),
        dict(case_id='handoff',action_id=high,budget_s=math.ceil(high_cost)+1,
             requests=2,private_capture_uniform=.99),
    ]
    for index,case in enumerate(functional_cases):case['private_seed']=733000+index
    manifest = dict(schema_version=VERSION+'.private_manifest', source_hashes=source_hashes(),
        effective_payload=payload, effective_payload_sha256=digest(payload),
        public_design=design, public_design_sha256=digest(design),
        channel_cases=cases,
        exact_bayes=dict(target_patch_ids=design['bayes_targets'], max_history_length=3,
            input_count=len(design['bayes_targets'])*sum(4**n for n in range(4)),
            target_posterior_absolute_tolerance=str(TOLERANCE),
            prior_formula='pi*pS+(1-pi)*w/(1+w); Gamma shape=rate=1',
            joint_kernel={str(int(b)): [str(v) for v in values] for b,values in EXACT_KERNEL.items()}),
        coverage_case=dict(private_seed=732000, requests=design['coverage_request_cap'],
            budget_s=design['coverage_budget_s'], max_attempts_per_action=3,
            retry_only='modeled acquisition_failure; counts/cost paid; no world rerun',
            truth_fixture='all B=false; static E1/M0/Cnormal; full scope retained'),
        functional_fixtures=functional_cases,
        contract=dict(core='known E1 M0 Cnormal g1, reference quality gate, original noisy normal report table',
            use_main_refined_check_all_439_probabilities=True, probability_tolerance='1e-9',
            requires_no_api_or_network=True, independent_world_performance_claim=False,
            no_hard_detection_or_completion_threshold=True,
            no_automatic_retry_of_a_failed_validation=True,
            global_formal_cpu_limit_s=600, memory_limit_bytes=2*1024**3))
    save(output/'manifest.json',manifest)
    (output/'manifest.sha256').write_text(digest(manifest)+'\n')
    save(output/'public_design.json',design)
    save(output/'preparation.json',dict(status='PREPARED', worlds_executed=0, posteriors_computed=0,
        channel_cases=24, exact_bayes_inputs=manifest['exact_bayes']['input_count'],
        coverage_actions=len(design['coverage_plan']), coverage_request_cap=design['coverage_request_cap'],
        coverage_budget_s=design['coverage_budget_s'],python=sys.version,platform=platform.platform()))
    return manifest


def literal_kernel_checks(payload):
    """Independent interval-area enumeration and literal statistical reference."""
    output=[]
    pid=sorted(r['id'] for r in payload['scope']['patches'])[0]
    for truth in (False,True):
        expected=EXACT_KERNEL[truth]
        require(tuple(joint_probabilities(payload['model'],b=truth)) == expected,
                'world analytic kernel differs from the declared independent literal table')
        world=ReliableCoreWorld(payload,730000,cell_overrides={pid:{'b':truth}})
        # Integrate the sampler by exact rectangle areas. Interval choices are
        # defined independently from the world code's implementation.
        q_intervals=((D('0'),D('.10')),(D('.10'),D('1')))
        c_edges=(D('0'),D('.90'),D('.95'),D('1')) if truth else (D('0'),D('.02'),D('.07'),D('1'))
        accumulated=[D(0)]*4
        slot=0
        for qa,qb in q_intervals:
            for ca,cb in zip(c_edges,c_edges[1:]):
                slot+=1
                report=world.observe(f'literal_{int(truth)}_{slot}',pid,'.80',slot_index=slot,
                    uniform_overrides={'qualification':str((qa+qb)/2),'classification':str((ca+cb)/2)})
                category=JOINT_OUTCOMES.index((report['qualification'],report['outcome']))
                accumulated[category]+=(qb-qa)*(cb-ca)
        require(tuple(accumulated)==expected,'independent sampling path areas differ from literal kernel')
        sh=[]
        for qualification,outcome in JOINT_OUTCOMES:
            value=joint_report_probability(payload['model'],b=truth,e=True,m=False,c=False,
                qualification=qualification,outcome=outcome,quality='.80',illumination='1',
                noise=payload['observation_model']['noise_distribution'])
            sh.append(value)
        require(max(abs(float(a)-b) for a,b in zip(expected,sh))<1e-14,
                'SH likelihood kernel differs from independent literal/world path enumeration')
        output.append(dict(B=truth,expected=[str(v) for v in expected],
            sampled_interval_areas=[str(v) for v in accumulated],SH_kernel=sh))
    return dict(status='PASS',rows=output,
        likelihood_ratios_B1_over_B0=[str(a/b) for a,b in zip(EXACT_KERNEL[True],EXACT_KERNEL[False])],
        interpretation='exact synthetic conditional report law; not empirical detection accuracy')


def exact_bayes_checks(payload, target_ids, output):
    rows=[];risk_rows=[];max_error=0.;full_comparisons=0
    with localcontext() as context:
        context.prec=180
        areas={r['id']:D(str(r['area_m2'])) for r in payload['scope']['patches']}
        total=sum(areas.values());pi=D(str(payload['prior']['mixture_weight']))
        for pid in target_ids:
            w=areas[pid]/total
            prior=pi*D(str(payload['prior']['structural_probabilities'][pid]))+(1-pi)*w/(1+w)
            previous_risk=None
            for length in range(4):
                mean_p={False:D(0),True:D(0)}
                conditional_brier={False:D(0),True:D(0)}
                likelihood_sums={False:D(0),True:D(0)}
                for history in product(range(4),repeat=length):
                    likelihood={False:D(1),True:D(1)}
                    for index in history:
                        for truth in (False,True):likelihood[truth]*=EXACT_KERNEL[truth][index]
                    posterior=prior*likelihood[True]/(prior*likelihood[True]+(1-prior)*likelihood[False])
                    probe=copy.deepcopy(payload)
                    probe['reports']=[dict(id=f'exact_{i:02d}',patch_id=pid,source_group='visual_0',
                        repeat_group='visual_0:'+pid,modality='visual',quality='.80',
                        qualification=JOINT_OUTCOMES[index][0],outcome=JOINT_OUTCOMES[index][1])
                        for i,index in enumerate(history)]
                    main=infer(copy.deepcopy(probe))
                    refined=infer(copy.deepcopy(probe),refined=True)
                    require(main.get('status')==refined.get('status')=='ok','exact-Bayes SH input failed')
                    errors=[abs(float(posterior)-r['patches'][pid]['event']) for r in (main,refined)]
                    require(max(errors)<=TOLERANCE,'SH target posterior differs from independent exact Bayes')
                    comparison=_compare_probabilities(main,refined,set(areas))
                    require(comparison['passed'],'exact-input full 439 main/refined comparison failed')
                    full_comparisons+=1;max_error=max(max_error,*errors)
                    rows.append(dict(target_patch_id=pid,history=list(history),prior=str(prior),
                        exact_posterior=str(posterior),main_B=main['patches'][pid]['event'],
                        refined_B=refined['patches'][pid]['event'],absolute_errors=errors,
                        full_probability_comparison=comparison,input_sha256=digest(probe)))
                    for truth in (False,True):
                        likelihood_sums[truth]+=likelihood[truth]
                        mean_p[truth]+=likelihood[truth]*posterior
                        conditional_brier[truth]+=likelihood[truth]*(posterior-int(truth))**2
                require(all(abs(v-1)<D('1e-100') for v in likelihood_sums.values()),'enumerated likelihoods do not normalize')
                risk=prior*conditional_brier[True]+(1-prior)*conditional_brier[False]
                if previous_risk is not None:
                    require(risk<=previous_risk+D('1e-100'),'prior-weighted expected Bayes risk increased')
                previous_risk=risk
                risk_rows.append(dict(target_patch_id=pid,history_length=length,prior=str(prior),
                    conditional_mean_posterior_B1=str(mean_p[True]),conditional_mean_posterior_B0=str(mean_p[False]),
                    conditional_Brier_B1=str(conditional_brier[True]),conditional_Brier_B0=str(conditional_brier[False]),
                    prior_weighted_expected_Brier=str(risk),histories=4**length))
    artifact=dict(status='PASS',scope='single-position exact Bayes from declared marginal prior and literal report table',
        inputs=len(rows),full_439_main_refined_comparisons=full_comparisons,max_exact_posterior_error=max_error,
        target_posterior_tolerance=TOLERANCE,rows=rows,expected_risk_by_history_length=risk_rows,
        not_a_natural_world_or_methods_performance_sample=True)
    save_gzip(output/'exact_bayes_checks.json.gz',artifact)
    return {k:v for k,v in artifact.items() if k!='rows'}


def observe_target(snapshot, target):
    if not _ready(snapshot):
        return dict(current=False,posterior_B=None,report_count=None,report_outcomes=None)
    reports=[r for r in snapshot['projection']['payload']['reports'] if r['patch_id']==target]
    return dict(current=True,posterior_B=snapshot['posterior']['patches'][target]['event'],
        report_count=len(reports),report_outcomes=dict(Counter(r['outcome'] for r in reports)),
        qualification_reports=sum(r['qualification'] for r in reports))


def summarize_case(public, case, mode):
    """Validate terminal boundary semantics before any PASS receipt is saved."""
    snapshot=public['end']['provenance_snapshot']
    reports=snapshot['projection']['payload']['reports']
    seen={r['patch_id'] for r in reports}
    qualified={r['patch_id'] for r in reports if r['qualification']}
    informative={r['patch_id'] for r in reports if r['qualification']
                 and r['outcome'] in ('buckling_cue','local_no_detection')}
    result=dict(case_id=case['case_id'],status='PASS',kind=mode,requests=len(public['actions']),
        reports=len(reports),seen_positions=len(seen),seen_patch_ids=sorted(seen),
        qualified_positions=len(qualified),qualified_patch_ids=sorted(qualified),
        likelihood_informative_positions=len(informative),
        likelihood_informative_patch_ids=sorted(informative),
        informative_report_interpretation='B0/B1 likelihoods differ; not a guarantee the particular report is correct',
        cumulative_simulated_s=public['end']['simulated_s'],end_reason=public['end']['end_reason'],
        scope_status=public['end'].get('scope_status'))
    if mode=='low_quality':
        require(not reports and all(not r['model_scope_supported'] for r in public['actions'][0]['quality_rows']),
                'low-quality action leaked a report')
    if mode=='acquisition_failure':
        require(not reports and public['actions'][0]['execution']['failure_reason']=='acquisition_failure',
                'failed capture became evidence')
    if mode=='no_path':
        require(not reports and public['actions'][0]['execution']['failure_reason']=='no_known_path',
                'no-path fixture produced evidence')
    if mode=='pending':
        require(not _ready(snapshot) and not reports,'pending processing became a current belief or report')
    if mode in ('coverage','handoff'):
        last=public['actions'][-1]
        require(digest(last['provenance_snapshot']['projection']['payload'])==digest(snapshot['projection']['payload']),
                'administrative handoff manufactured evidence')
        require(abs(public['end']['simulated_s']-last['execution']['cumulative_s'])<1e-9,
                'administrative handoff altered paid cost')
        require(public['end']['handoff']['status']=='requested_not_executed',
                'handoff request incorrectly claims an external measurement')
    return result


def execute_case(payload, geometry, case, directory, *, mode='channel'):
    directory.mkdir(parents=True,exist_ok=False)
    runtime=dict(calls=[]);validation=dict(checkpoints=[],refined_by_input={},passed=False)
    cache={};public=dict(start=None,actions=[],end=None,deliveries=[]);private=None
    target=case.get('target_patch_id');trace=[];env=None;failure=None;ended=False;result=None
    started,cpu=time.monotonic(),time.process_time()
    try:
        overrides={pid:{'b':False} for pid in geometry.patches}
        if target is not None:overrides[target]['b']=case['target_B']
        env=ReliableCoreEnv(world_base_payload=payload,agent_base_payload=payload,
            config=ReliableCoreConfig(max_actions=case['requests'],time_budget_s=case['budget_s']),geometry=geometry)
        controls={}
        if 'private_capture_uniform' in case:
            controls['execution_uniform_overrides']={1:{'acquisition':case['private_capture_uniform']}}
        if 'private_no_path_action_ids' in case:
            controls['no_path_action_ids']=list(case['private_no_path_action_ids'])
        public['start']=_timed(runtime,'engine_reset',env.reset,case['private_seed'],
            episode_id='channel_probe',cell_overrides=overrides,**controls)
        snapshot=public['start']['provenance_snapshot']
        check=_verify_snapshot(snapshot,'start',validation,cache,runtime,set(geometry.patches))
        require(check['status']=='PASS','initial snapshot blocked')
        if target is not None:trace.append(dict(step=0,**observe_target(snapshot,target)))
        if mode=='coverage':
            planned=case['plan'];attempt_index=0
            for item in planned:
                for attempt in range(1,4):
                    attempt_index+=1
                    step=_timed(runtime,'engine_step',env.step,{'action_id':item['action_id']})
                    public['actions'].append(step)
                    check=_verify_snapshot(step['provenance_snapshot'],f'action_{attempt_index:03d}',
                        validation,cache,runtime,set(geometry.patches))
                    require(check['status']=='PASS','coverage posterior blocked')
                    require(step['execution']['failure_reason'] in (None,'acquisition_failure'),
                            'unexpected failure in publicly cost-bounded coverage route')
                    if step['ended'] and (item != planned[-1] or attempt<3 and not step['execution']['acquisition_success']):
                        raise ValueError('coverage ended before planned continuation')
                    if step['execution']['acquisition_success']:
                        require(step['execution']['processing_completed'],'successful capture not processed')
                        break
            public['end']=_timed(runtime,'handoff',env.request_handoff,reason='unsupported_visual_scope')
            ended=True
        else:
            repetitions=case['requests'] if mode=='channel' else 1
            for index in range(repetitions):
                step=_timed(runtime,'engine_step',env.step,{'action_id':case['action_id']})
                public['actions'].append(step)
                snapshot=step['provenance_snapshot']
                check=_verify_snapshot(snapshot,f'action_{index+1:03d}',validation,cache,runtime,set(geometry.patches))
                if mode=='pending':
                    require(check['status']=='BLOCKED' and step['end_reason']=='processing_pending',
                            'processing-budget fixture did not block its snapshot')
                else:require(check['status']=='PASS','actual execution posterior blocked')
                if target is not None:trace.append(dict(step=index+1,**observe_target(snapshot,target)))
                if step['ended']:break
            if mode=='handoff':
                public['end']=_timed(runtime,'handoff',env.request_handoff,reason='unsupported_visual_scope')
                ended=True
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    finally:
        if env is not None and public['start'] is not None:
            try:
                if not ended:public['end']=_timed(runtime,'engine_finish',env.finish)
                public['deliveries']=env.deliveries();private=env.private_snapshot()
                snapshot=public['end']['provenance_snapshot']
                endcheck=_verify_snapshot(snapshot,'end',validation,cache,runtime,set(geometry.patches))
                if failure is None and mode!='pending':
                    require(endcheck['status']=='PASS' and not endcheck['refined_recomputed'],
                            'end introduced a new or invalid posterior')
                require(public['end'].get('full_task_complete') is False,'no engineering completion allowed')
                cells=private['world']['cells']
                require(set(cells)==set(overrides) and all(cells[p]['b']==r['b']
                    and cells[p]['e'] is True and cells[p]['m'] is False
                    for p,r in overrides.items()) and private['world']['source_degraded'] is False,
                    'effective private world differs from the declared paired fixture/core condition')
                if failure is None:result=summarize_case(public,case,mode)
            except BaseException as exc:
                if failure is None:failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        status='FAIL' if failure else 'PASS'
        public['status']=status;validation['passed']=failure is None
        validation['expected_pending_fixture'] = mode == 'pending'
        validation['checkpoint_status_counts'] = dict(Counter(r['status'] for r in validation['checkpoints']))
        runtime.update(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-started,
            scope='engine includes inference; extra refined checks separate; simulated costs are not CPU')
        artifacts=dict(public=public,private=dict(case=case,environment=private,failure=failure),
            validation=validation,runtime=runtime,target_trace=trace)
        hashes={name:save_gzip(directory/(name+'.json.gz'),value) for name,value in artifacts.items()}
        save(directory/'receipt.json',dict(status=status,files=hashes,
            actual_requests=len(public['actions']),cpu_s=runtime['cpu_s'],failure=failure))
    require(failure is None,'execution fixture failed: '+str(failure))
    result['cpu_s']=runtime['cpu_s']
    if target is not None:
        result.update(target_patch_id=target,target_B=case['target_B'],trace=trace)
    return result


def run(output):
    manifest=json.loads((output/'manifest.json').read_text())
    require(digest(manifest)==(output/'manifest.sha256').read_text().strip(),'manifest changed')
    require(source_hashes()==manifest['source_hashes'],'sources changed after prepare')
    require(not (output/'run_started.json').exists(),'started batch cannot be automatically resumed/retried')
    save(output/'run_started.json',dict(status='RUNNING',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        python=sys.version,executable=sys.executable,manifest_sha256=digest(manifest)))
    payload=manifest['effective_payload'];design=manifest['public_design'];geometry=ReliableCoreGeometry()
    require(digest(payload)==manifest['effective_payload_sha256'],'payload changed')
    require(public_design(geometry)==design,'public geometry/coverage design changed')
    began,cpu=time.monotonic(),time.process_time();finished=[]
    try:
        kernel=literal_kernel_checks(payload);save(output/'literal_kernel_checks.json',kernel);finished.append('kernel')
        exact=exact_bayes_checks(payload,manifest['exact_bayes']['target_patch_ids'],output)
        require(exact['inputs']==manifest['exact_bayes']['input_count'],'exact enumeration scope changed')
        finished.append('exact_bayes');print(json.dumps({'phase':'exact_bayes','status':'PASS','inputs':exact['inputs']}),flush=True)
        channel=[]
        for case in manifest['channel_cases']:
            row=execute_case(payload,geometry,case,output/'channel'/case['case_id'])
            channel.append(row)
            save(output/'channel_completed.json',channel,exclusive=False)
            print(json.dumps({'phase':'channel','case':case['case_id'],'status':'PASS'}),flush=True)
        finished.append('channel_24')
        fixtures=[]
        for case in manifest['functional_fixtures']:
            fixtures.append(execute_case(payload,geometry,case,output/'fixtures'/case['case_id'],mode=case['case_id']))
        finished.append('functional_5')
        coverage_case=dict(case_id='coverage',plan=design['coverage_plan'],**manifest['coverage_case'])
        coverage=execute_case(payload,geometry,coverage_case,output/'coverage',mode='coverage')
        coverage['supported_positions_received']=len(set(coverage['seen_patch_ids'])&set(design['supported_patch_ids']))
        coverage['unsupported_positions_received']=len(set(coverage['seen_patch_ids'])&set(design['unsupported_patch_ids']))
        coverage['all_supported_received']=set(coverage['seen_patch_ids'])==set(design['supported_patch_ids'])
        coverage['supported_positions_with_qualified_report']=len(set(coverage['qualified_patch_ids'])&set(design['supported_patch_ids']))
        coverage['supported_positions_with_likelihood_informative_report']=len(
            set(coverage['likelihood_informative_patch_ids'])&set(design['supported_patch_ids']))
        coverage['all_supported_have_qualified_report']=set(coverage['qualified_patch_ids'])==set(design['supported_patch_ids'])
        coverage['coverage_obtained_reports_is_not_engineering_completion']=True
        require(coverage['unsupported_positions_received']==0,'unsupported scope acquired phantom evidence')
        require(coverage['cumulative_simulated_s']<=design['coverage_budget_s']+1e-9,'public cost bound failed')
        finished.append('coverage')
        require(source_hashes()==manifest['source_hashes'],'sources changed during validation')
        channel_groups=[]
        for truth in (False,True):
            cases=[r for r in channel if r['target_B'] is truth]
            require(len(cases)==12,'paired class support changed')
            channel_groups.append(dict(target_B=truth,scripted_cases=12,
                mean_initial_target_probability=math.fsum(r['trace'][0]['posterior_B'] for r in cases)/12,
                mean_terminal_target_probability=math.fsum(r['trace'][-1]['posterior_B'] for r in cases)/12,
                target_report_count=sum(r['trace'][-1]['report_count'] for r in cases),
                mean_simulated_cost_s=math.fsum(r['cumulative_simulated_s'] for r in cases)/12,
                terminal_target_Brier=math.fsum((r['trace'][-1]['posterior_B']-int(truth))**2 for r in cases)/12,
                empirical_probability_calibration_or_field_accuracy_estimate=False))
        summary=dict(status='PASS',schema_version=VERSION+'.summary',kernel=kernel,exact_bayes=exact,
            channel_cases=channel,channel_groups=channel_groups,functional_fixtures=fixtures,coverage=coverage,
            public_supported_positions=132,public_unsupported_positions=12,
            sample_role='prescribed channel capability probes plus public coverage certificate; not methods performance',
            old_model_modified=False,worlds_selected_by_method_outcomes=False,
            evidence_reliability_is_synthetic_contract_not_field_calibration=True,
            cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-began)
        save(output/'summary.json',summary)
        save(output/'completion.json',dict(status='PASS',finished_phases=finished,
            summary_sha256=digest(summary),source_files_unchanged=True))
        return 0
    except BaseException as exc:
        save(output/'completion.json',dict(status='FAIL',finished_phases=finished,
            error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),
            no_automatic_retry=True,cpu_s=time.process_time()-cpu))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.prepare_only:
        m=prepare(args.output.resolve())
        print(json.dumps(dict(status='PREPARED',channel_cases=24,
            exact_inputs=m['exact_bayes']['input_count'],coverage_actions=len(m['public_design']['coverage_plan']),
            coverage_request_cap=m['public_design']['coverage_request_cap'],coverage_budget_s=m['public_design']['coverage_budget_s'])),flush=True)
    else:
        raise SystemExit(run(args.output.resolve()))
