"""Frozen model-A delivery: public execution, independent replay and checks."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import traceback

from .h5_model_a_design import (base_payload, development_plan, analytic_inputs,
                              long_inputs, legacy_inputs, digest, json_bytes)
from .h5_model_a_checks import NumericalChecks, write_json

ROOT = Path(__file__).resolve().parents[3]
PROTECTION = ROOT/'M3_交付记录/2026-10-25_H5观察模型A与多视角接入/protected_files.json'


def verify_originals():
    hashes = json.loads(PROTECTION.read_text())
    changed = [p for p, sha in hashes.items()
               if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest() != sha]
    if changed:
        raise ValueError('protected original changed: '+repr(changed))
    return len(hashes)


def source_hashes():
    root = ROOT/'code/forensics'
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()
            and not any(x in p.parts for x in ('.venv', '__pycache__', '.pytest_cache'))
            and p.suffix in ('.py', '.json', '.txt', '.toml')}


def restore_controls(reset):
    result = copy.deepcopy(reset)
    for key in ('execution_uniform_overrides', 'observation_uniform_overrides'):
        if key in result:
            result[key] = {int(i): row for i, row in result[key].items()}
    return result


def fixture_plan(geometry):
    """Public geometry determines all fault positions/budgets before worlds."""
    from forensics.sim.h5_model_a_geometry import AxisAlignedBox, first_obstacle_stop
    action = 'visual_action_0004'
    candidate = geometry.actions[action]
    route = geometry.route(geometry.start, action)
    costs = geometry.nominal_action_costs(action)
    movement = costs['movement']
    # Longest public route segment; choice has no relation to world labels.
    j = max(range(len(route.segment_lengths_m)), key=lambda i: route.segment_lengths_m[i])
    midpoint = tuple((a+b)/2 for a, b in zip(route.points[j], route.points[j+1]))
    box = {'lower_m': [x-.05 for x in midpoint], 'upper_m': [x+.05 for x in midpoint]}
    stop = first_obstacle_stop(route, (AxisAlignedBox(**box),), geometry.agent.radius_m)
    if stop is None or stop <= 0:
        raise ValueError('declared geometry cannot provide a valid obstacle fixture')
    target = 'P2_C1:shell:r00:s1_1'
    p = geometry.surface.point(*geometry.patches[target]['uv_m'])
    camera = candidate['camera_position_m']
    optical = tuple(.15*a+.85*b for a,b in zip(camera,p))
    optical_box = {'lower_m':[x-.01 for x in optical], 'upper_m':[x+.01 for x in optical]}
    zero = next(aid for aid in sorted(geometry.actions)
                if not any(r['model_scope_supported'] for r in geometry.quality_rows(aid)))
    collision = geometry.surface.point(*geometry.patches[target]['uv_m'])
    detour = [list(route.points[0]), list(collision), list(route.points[-1])]
    success = {'1': {'acquisition': .99}, '2': {'acquisition': .99}}
    scenarios = [
        ('request_short', .25, {}, [action]),
        ('no_path', 600., {'no_path_action_ids':[action]}, [action]),
        ('at_goal', 600., {'start_node':candidate['node_id']}, [action]),
        ('movement_short', .5+movement/2, {}, [action]),
        ('public_collision', 600., {'route_overrides':{action:detour}}, [action]),
        ('unknown_motion', 600., {'obstacles':[box]}, [action]),
        ('obstacle_budget_tie', .5+stop, {'obstacles':[box]}, [action]),
        ('optical_only', 600., {'start_node':candidate['node_id'], 'obstacles':[optical_box]}, [action]),
        ('preparation_short', .5+movement+.15, {}, [action]),
        ('acquisition_short', .5+movement+.3+1., {}, [action]),
        ('capture_failure', 600., {'execution_uniform_overrides':{'1':{'acquisition':0.}}}, [action]),
        ('processing_pending', .5+movement+.3+2.+.2, {}, [action]),
        ('zero_targets', 600., {}, [zero]),
        ('batch_gate', 600., {}, [action]),
        ('provenance_variants', 600., {}, [action]),
        ('new_old_roundtrip', 600., {}, [action, next(a for a in sorted(geometry.actions) if a not in geometry._old_task_action_ids()), action]),
    ]
    plans = []
    for i, (kind, budget, reset, actions) in enumerate(scenarios):
        reset.setdefault('execution_uniform_overrides', success)
        if len(actions)>2:
            reset['execution_uniform_overrides'] = {str(t):{'acquisition':.99} for t in range(1,len(actions)+1)}
        plans.append(dict(id=f'execution_{i:04d}', seed=43000+i, kind='directed_execution_fixture',
                          fixture=kind, illumination='1', noise='center', actions=actions,
                          config={'max_actions':min(8,len(actions)), 'time_budget_s':budget}, reset=reset))
    boundaries = [(0, 'request_checks', .5), (8, 'preparation', .5+movement+.3),
                  (9, 'acquisition', .5+movement+.3+2.),
                  (11, 'processing', .5+movement+.3+2.+.4)]
    for index, stage, total in boundaries:
        plans[index]['subcases'] = []
        for tag, delta in [('exact',0.), ('short',-1e-6)]:
            child = copy.deepcopy(plans[index]); child.pop('subcases',None)
            child.update(id=child['id']+'_'+tag, fixture='phase_boundary',
                         boundary={'stage':stage,'tag':tag},
                         config={'max_actions':1,'time_budget_s':total+delta}, reset={'execution_uniform_overrides':success})
            plans[index]['subcases'].append(child)
    child = copy.deepcopy(plans[12])
    child.update(id=child['id']+'_pending',fixture='zero_targets_pending',
                 config={'max_actions':1, 'time_budget_s':geometry.nominal_action_costs(zero)['total']-.2})
    plans[12]['subcases']=[child]
    return plans


def assert_public(value, path='public'):
    private = {'seed','seeds','pair_seed','true_b','true_e','true_m','true_c','private','private_world',
               'world','world_draw_audit','observation_audits','cell_overrides','fixture_overrides',
               'source_degraded_override','uniform','uniform_overrides','lambda','b','e','m','c',
               'mixture_branch','direct_support','rng_namespace','private_sampling_key'}
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in private:
                raise AssertionError('private field at '+path+'/'+key)
            if key == 'source_degraded' and isinstance(child, bool):
                raise AssertionError('private source truth at '+path)
            assert_public(child, path+'/'+key)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            assert_public(child, path+'/'+str(i))


def execute(plan, geometry, dest):
    from forensics.sim.h5_model_a_env import ModelAEnv, ModelAConfig
    from forensics.evidence.h5_model_a_provenance import ModelALedger
    base = base_payload(plan['illumination'], plan['noise'])
    env = ModelAEnv(base, config=ModelAConfig(**plan.get('config', {})), geometry=geometry)
    start = env.reset(plan['seed'], episode_id=plan['id'], **restore_controls(plan.get('reset', {})))
    steps = []
    for action in plan['actions']:
        row = env.step({'action_id':action})
        steps.append(row)
        if row['ended']:
            break
    end = env.finish()
    tape = env.deliveries()
    public = {'start':start, 'actions':steps, 'end':end, 'deliveries':tape}
    assert_public(public)
    private = env.private_snapshot()
    write_json(dest/'public/episode.json', public)
    write_json(dest/'private/audit.json', private)
    replay = ModelALedger(base)
    cursor, checks = 0, []
    for label, checkpoint in [('start',start)] + [(f'action_{i:02d}', r) for i,r in enumerate(steps)] + [('end',end)]:
        snap = checkpoint['provenance_snapshot']
        count = snap['projection']['counts']['deliveries']
        for delivery in tape[cursor:count]:
            replay.receive(delivery['message_id'], delivery['record'])
        cursor = count
        projection = replay.project()
        if projection != snap['projection']:
            raise AssertionError('public replay differs at '+label)
        checks.append({'checkpoint':label, 'projection_equal':True,
                       'current':snap['current'], 'status':snap['status']})
        if snap['current']:
            actual = replay.infer_snapshot()
            if actual['posterior'] != snap['posterior']:
                raise AssertionError('same public history changed posterior')
    source_reports = [r for row in steps for r in row['reports']]
    observed = sorted({r['patch_id'] for r in source_reports})
    cells = private['world']['cells']
    support = {key:sum(bool(cells[p][key]) for p in observed) for key in ('b','e','m')}
    output = dict(id=plan['id'], kind=plan['kind'], action_count=len(steps),
                  acquisition_count=sum(r['execution']['acquisition_success'] for r in steps),
                  report_count=len(source_reports), observed_positions=len(observed),
                  simulated_s=end['simulated_s'], end_reason=end['end_reason'],
                  current=end['provenance_snapshot']['current'], private_support=support,
                  replay_checks=checks, full_task_complete=False)
    if 'fixture' in plan:
        output['fixture'] = plan['fixture']
    write_json(dest/'private_evaluation/summary.json', output)
    return public, output


def provenance_fixtures(public, base):
    from forensics.evidence.h5_model_a_provenance import ModelALedger
    original = public['deliveries']
    def project(rows):
        ledger = ModelALedger(base)
        for i, r in enumerate(rows):
            ledger.receive('fixture-message-'+str(i), r)
        return ledger.project()
    records = [copy.deepcopy(r['record']) for r in original]
    ready = project(records)
    assert ready['status'] == 'ready'
    reports = [r for r in records if r['kind']=='report']
    if len(reports)<2:
        raise AssertionError('batch fixture needs at least two reports')
    missing = project([r for r in records if not(r['kind']=='report' and r['id']==reports[-1]['id'])])
    assert missing['status']=='pending'
    reordered = [r for r in records if r['kind']!='report'] + list(reversed(reports))
    alternative = project(reordered)
    assert alternative['status']=='ready'
    left = sorted(ready['payload']['reports'], key=lambda r:(r['patch_id'],r['id']))
    right = sorted(alternative['payload']['reports'], key=lambda r:(r['patch_id'],r['id']))
    assert left == right
    retransmitted = project(records+copy.deepcopy(records))
    assert retransmitted['payload']==ready['payload']
    alias = copy.deepcopy(reports[0]); alias['id']='alias-report'
    aliased = project(records+[alias])
    assert aliased['payload']==ready['payload']
    conflict = copy.deepcopy(reports[0])
    conflict['qualification']=True
    conflict['outcome']='local_no_detection' if conflict['outcome']!='local_no_detection' else 'buckling_cue'
    disputed = project(records+[conflict])
    assert disputed['status']=='conflict'
    request = next(r for r in records if r['kind']=='processing_request')
    completion = next(r for r in records if r['kind']=='processing_result')
    reprocess = copy.deepcopy(request); reprocess['id']='reprocess'
    reend = copy.deepcopy(completion); reend.update(id='reprocess-completed',processing_id='reprocess')
    rereports = []
    for i, row in enumerate(reports):
        again=copy.deepcopy(row); again.update(id=f'reprocess-report{i}',processing_id='reprocess')
        rereports.append(again)
    reprocessed=project(records+[reprocess,reend]+rereports)
    assert reprocessed['status']=='ready' and reprocessed['payload']==ready['payload']
    second_selections=[]
    for i,r in enumerate(records):
        if r['kind']=='selection':
            again=copy.deepcopy(r); again.update(id=f'second-selection{i}',processing_id='reprocess')
            second_selections.append(again)
    double_main=project(records+[reprocess]+second_selections+[reend]+rereports)
    assert double_main['status']=='conflict'
    return {'missing_report_blocks':True,'reordered_complete_batch_same_input':True,
            'retransmission_same_input':True,'alias_same_input':True,
            'immutable_conflict_blocks':True,'same_data_reprocess_not_new_evidence':True,
            'second_main_selection_blocks':True,'replay_is_not_new_acquisition':True}


def verify_fixture(plan, public, geometry):
    kind = plan['fixture']; first=public['actions'][0]; ex=first['execution']; end=public['end']
    expected = {
        'request_short':'budget_exhausted', 'no_path':'no_known_path',
        'movement_short':'budget_exhausted','public_collision':'analysis_blocked',
        'unknown_motion':'obstacle_blocked','obstacle_budget_tie':'obstacle_blocked',
        'preparation_short':'budget_exhausted','acquisition_short':'budget_exhausted',
        'processing_pending':'processing_pending',
    }
    if kind in expected:
        assert end['end_reason']==expected[kind], (kind,end['end_reason'])
    if kind=='request_short': assert ex['elapsed_s']==0
    if kind=='no_path': assert ex['elapsed_s']==.5
    if kind=='at_goal': assert ex['cost_s']['movement']==0
    if kind=='capture_failure': assert ex['failure_reason']=='acquisition_failure' and not first['reports']
    if kind=='processing_pending':
        assert ex['acquisition_success'] and not first['reports'] and not first['provenance_snapshot']['current']
    if kind=='zero_targets': assert not first['target_ids'] and ex['cost_s']['processing']==.4
    if kind=='zero_targets_pending':
        assert not first['target_ids'] and ex['cost_s']['processing']==0
        assert end['end_reason']=='processing_pending'
        assert ex['failure_subtype']=='no_target_check' and first['provenance_snapshot']['posterior'] is None
        assert not any(r['record']['kind']=='processing_request' for r in public['deliveries'])
    if kind=='phase_boundary':
        stage=plan['boundary']['stage']; paid={'request_checks':.5,'preparation':.3,'acquisition':2.,'processing':.4}[stage]
        assert ex['cost_s'][stage] == (paid if plan['boundary']['tag']=='exact' else 0.)
        assert ex['cumulative_s'] <= plan['config']['time_budget_s']+1e-9
    if kind=='optical_only':
        assert ex['cost_s']['movement']==0
        target='P2_C1:shell:r00:s1_1'
        baseline=next(r for r in geometry.quality_rows(plan['actions'][0]) if r['patch_id']==target)
        actual=next(r for r in first['quality_rows'] if r['patch_id']==target)
        assert baseline['model_scope_supported'] and actual['geometric_status']=='occluded'
        assert target not in first['target_ids']
        assert ex['acquisition_success'] and ex['processing_completed']
    if kind in ('batch_gate','provenance_variants'):
        return provenance_fixtures(public, base_payload())
    if kind=='new_old_roundtrip':
        from forensics.sim.motion_protocol import Polyline, quote_route, advance_with_budget
        assert len(public['actions'])==3
        assert all(row['execution']['acquisition_success'] for row in public['actions'])
        at=geometry.start
        rows=[]
        for row in public['actions']:
            action=row['execution']['action_id']; route=geometry.route(at,action)
            expected=geometry.nominal_action_costs(action,at)
            assert math.isclose(row['execution']['elapsed_s'],expected['total'],abs_tol=1e-9)
            assert row['execution']['actual_position_m']==list(route.points[-1])
            points=[route.points[0]]
            for a,b in zip(route.points,route.points[1:]):
                points += [tuple(x+(y-x)*fraction for x,y in zip(a,b)) for fraction in (1/3,2/3,1)]
            subdivided=Polyline(tuple(points))
            kwargs=dict(speed_m_s=1.5,time_multiplier=1.5,request_cost_s=.5)
            q1,q2=quote_route(route,**kwargs),quote_route(subdivided,**kwargs)
            assert math.isclose(q1.total_cost_s,q2.total_cost_s,abs_tol=1e-9)
            budget=.5+q1.movement_cost_s*.37
            a,b=advance_with_budget(route,budget_s=budget,**kwargs),advance_with_budget(subdivided,budget_s=budget,**kwargs)
            assert math.dist(a.position_m,b.position_m)<1e-9
            rows.append({'action_id':action,'route_length_m':route.length_m,'subdivision_same_cost_stop':True})
            at=geometry.actions[action]['node_id']
        assert public['actions'][0]['execution']['actual_position_m']==public['actions'][-1]['execution']['actual_position_m']
        return {'passed':True,'roundtrip':True,'subdivision_checks':rows}
    return {'passed':True, 'fixture':kind}


def run_execution(output):
    from forensics.sim.h5_model_a_geometry import get_geometry
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('refuse to overwrite '+str(output))
    protected = verify_originals()
    geometry = get_geometry()
    actions = geometry.fixed_sequence()
    plans = development_plan(actions)
    plans['execution_fixtures'] = fixture_plan(geometry)
    output.mkdir(parents=True)
    write_json(output/'private/frozen_plan.json', plans)
    write_json(output/'public/frozen_actions.json', {'actions':actions,'catalog':geometry.public_task_geometry()})
    write_json(output/'source_hashes.json', source_hashes())
    for relative in source_hashes():
        if 'h5_model_a' in relative:
            destination=output/'frozen_source'/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes((ROOT/relative).read_bytes())
    import numpy, scipy, mpmath
    write_json(output/'environment.json', {'python':sys.version, 'platform':platform.platform(),
               'numpy':numpy.__version__, 'scipy':scipy.__version__, 'mpmath':mpmath.__version__,
               'protected_originals':protected, 'protocol':'H5观察模型A与多视角接入_首批实施与验收协议_确认版_v0.1.md'})
    rows=[]
    for group in ('natural','mechanisms','execution_fixtures'):
        for plan in plans[group]:
            dest=output/group/plan['id']
            public, summary=execute(plan,geometry,dest)
            if group=='execution_fixtures':
                summary['fixture_checks']=verify_fixture(plan,public,geometry)
                summary['subcases']=[]
                for child in plan.get('subcases',[]):
                    child_public,child_summary=execute(child,geometry,dest/'subcases'/child['id'])
                    child_summary['fixture_checks']=verify_fixture(child,child_public,geometry)
                    summary['subcases'].append(child_summary)
                write_json(dest/'checks/fixture.json',summary['fixture_checks'])
                write_json(dest/'checks/subcases.json',summary['subcases'])
            elif summary['end_reason'] not in {'sequence_exhausted','action_cap_reached'}:
                write_json(dest/'checks/unexpected_execution.json',summary)
                raise AssertionError('unexpected development execution ending: '+repr(summary))
            rows.append(summary)
            write_json(output/'execution_summary.json', {'completed':len(rows),'rows':rows,
                        'complete':False,'all_public_replays_equal':True})
            print(f'{group} {plan["id"]}: {summary["action_count"]} actions, {summary["report_count"]} reports',flush=True)
    verify_originals()
    write_json(output/'execution_summary.json', {'completed':len(rows),'rows':rows,
                'complete':len(rows)==128,'all_public_replays_equal':True})


def run_numerics(output, cpu_budget_s=8*3600, reference_cache_from=None):
    output=Path(output).resolve()
    if source_hashes()!=json.loads((output/'source_hashes.json').read_text()):
        raise ValueError('source/config changed since the frozen execution')
    checks=NumericalChecks(output/'numerical_checks', cpu_budget_s=cpu_budget_s,
                           reference_cache_from=reference_cache_from)
    execution=json.loads((output/'execution_summary.json').read_text())
    if not execution.get('complete') or execution.get('completed')!=128:
        raise ValueError('numerical completion requires all 128 frozen execution/fixture groups')
    from .h5_model_a_math_delivery import run_kernel_checks
    kernel = run_kernel_checks(output/'kernel_checks', numerical_checks=checks)
    write_json(output/'kernel_summary.json',kernel)
    if not kernel.get('passed'):
        raise RuntimeError('kernel checks incomplete or failed')
    for name, payload in analytic_inputs():
        row=checks.check(name,payload,analytic=True)
        print(name,row['status'],flush=True)
        if row['status']!='PASS': raise RuntimeError('numerical failure: '+name)
    for name,old,payload in legacy_inputs():
        row=checks.check('legacy_'+name,payload,analytic=True,legacy=old)
        print('legacy_'+name,row['status'],flush=True)
        if row['status']!='PASS': raise RuntimeError('legacy numerical failure: '+name)
    for name,payload in long_inputs():
        row=checks.check(name,payload)
        print(name,row['status'],flush=True)
        if row['status']!='PASS': raise RuntimeError('long-sequence numerical failure: '+name)
    for path in sorted(output.rglob('public/episode.json')):
        public=json.loads(path.read_text())
        for i, checkpoint in enumerate([public['start'],*public['actions'],public['end']]):
            snap=checkpoint['provenance_snapshot']
            if not snap['current']:
                expected_block=snap['projection']['status']!='ready' or bool(snap.get('execution_gate'))
                if expected_block:
                    assert snap['posterior'] is None
                    continue
                row=checks.check(path.parents[1].name+f'_failed_prefix{i:03d}',snap['projection']['payload'])
                raise RuntimeError('complete legal prefix had no current posterior: '+str(path))
            row=checks.check(path.parents[1].name+f'_prefix{i:03d}',snap['projection']['payload'])
            print(row['name'],row['status'],flush=True)
            if row['status']!='PASS': raise RuntimeError('executed-prefix numerical failure: '+row['name'])
    write_json(output/'numerical_completion.json', {'complete':True,'input_rows':len(checks.rows),
                'used_cpu_s':checks.used_cpu_s,'all_passed':all(r['status']=='PASS' for r in checks.rows)})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--phase',choices=('execution','numerics'),required=True)
    parser.add_argument('--cpu-budget-s',type=float,default=8*3600)
    parser.add_argument('--reference-cache-from')
    args=parser.parse_args()
    try:
        if args.phase=='execution':
            run_execution(args.output)
        else:
            run_numerics(args.output,args.cpu_budget_s,args.reference_cache_from)
    except BaseException as exc:
        destination=Path(args.output)
        if destination.exists():
            write_json(destination/('failure_'+args.phase+'.json'),
                       {'phase':args.phase,'status':'INCOMPLETE','error':repr(exc),
                        'traceback':traceback.format_exc()})
        raise
