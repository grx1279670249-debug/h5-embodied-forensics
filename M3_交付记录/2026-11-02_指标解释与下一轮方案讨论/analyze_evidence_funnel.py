"""Read-only true-damage acquisition funnel for the completed center-prior trial."""
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import resource
import time

resource.setrlimit(resource.RLIMIT_CPU,(40,40))
resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
START_CPU=time.process_time();START_WALL=time.monotonic()
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'M3_交付记录/2026-11-01_可靠核心先验与决策对照/结果核对_2026-11-01/recovered'

def readgz(path):
    with gzip.open(path,'rt') as f:return json.load(f)

manifest=json.loads((BASE/'prepared_v3/manifest.json').read_text())
catalog=json.loads((BASE/'prepared_v3/catalog.json').read_text())
support=set(manifest['supported_patch_ids'])
nominal={a['action_id']:{p['patch_id'] for p in a['support']} for a in catalog['actions']}
policies=manifest['contract']['policies']
rows=[];episodes=[];worlds={};patch_info=None
for spec in manifest['episodes']:
    if spec['prior_variant']!='center':continue
    path=BASE/'main_v1'/spec['output']
    public=readgz(path/'public/episode.json.gz')
    wi=spec['world_index']
    if wi not in worlds:
        private=readgz(path/'private/audit.json.gz')
        worlds[wi]=private['environment']['world']
    truth=worlds[wi]
    positive=sorted(p for p,c in truth['cells'].items() if c['b'])
    if patch_info is None:patch_info={p['id']:p for p in public['task']['patches']}
    actual_reports=[];chosen_counts=Counter();actual_support_counts=Counter();report_by_patch=defaultdict(list)
    chosen_events=defaultdict(list);qualified=set();informative=set()
    for step in public['actions']:
        ex=step['execution'];aid=ex['action_id'];n=ex['step_index'];cost=ex['cumulative_s']
        intended=nominal[aid]
        chosen_counts.update(intended)
        for pid in intended:
            chosen_events[pid].append(dict(prefix=n,action_id=aid,cost_s=cost,
                acquisition_success=ex['acquisition_success'],processing_completed=ex['processing_completed'],
                failure_reason=ex['failure_reason']))
        actual={r['patch_id'] for r in step['quality_rows'] if r['model_scope_supported']}
        actual_support_counts.update(actual)
        if ex['acquisition_success'] and ex['processing_completed']:
            assert actual==intended,(spec['episode_id'],'actual/nominal geometry differ')
        assert set(step['target_ids'])==actual
        for report in step['reports']:
            actual_reports.append(report)
            event=dict(prefix=n,cost_s=cost,qualification=report['qualification'],outcome=report['outcome'],
                quality=float(report['quality']))
            report_by_patch[report['patch_id']].append(event)
            if report['qualification']:qualified.add(report['patch_id'])
            if report['qualification'] and report['outcome'] in ('buckling_cue','local_no_detection'):
                informative.add(report['patch_id'])
    seen=set(report_by_patch)
    area_total=math.fsum(p['area_m2'] for p in patch_info.values())
    end=public['end'];assert len(public['actions'])==32
    episodes.append(dict(world_index=wi,episode_id=spec['episode_id'],policy=spec['policy_id'],
        true_B_positions=len(positive),requests=32,nominal_selected_positions=len(chosen_counts),
        reported_positions=len(seen),qualified_positions=len(qualified),informative_positions=len(informative),
        reported_area_fraction=math.fsum(patch_info[p]['area_m2'] for p in seen)/area_total,
        informative_area_fraction=math.fsum(patch_info[p]['area_m2'] for p in informative)/area_total,
        cost_s=end['simulated_s'],unused_budget_s=600-end['simulated_s'],
        termination=end['end_reason'],
        acquisition_failure_requests=sum(s['execution']['failure_reason']=='acquisition_failure' for s in public['actions']),
        distinct_actions=len({s['execution']['action_id'] for s in public['actions']})))
    for pid in positive:
        selected=chosen_events[pid];reports=report_by_patch[pid]
        info=[r for r in reports if r['qualification'] and r['outcome'] in ('buckling_cue','local_no_detection')]
        if pid not in support:category='no_visual_opportunity'
        elif not selected:category='never_selected_by_qualified_action'
        elif not reports:category='selected_but_no_report'
        elif not info:category='reports_only_noninformative'
        else:category='informative_report_obtained'
        p=patch_info[pid]
        rows.append(dict(world_index=wi,base_scene_id=spec['base_scene_id'],branch=truth['branch'],
            episode_id=spec['episode_id'],policy=spec['policy_id'],patch_id=pid,region_id=p['region_id'],
            uv_m=p['uv_m'],height_above_column_base_m=p['uv_m'][1],area_m2=p['area_m2'],
            area_group=format(p['area_m2'],'.9f'),priority_overlap=p['priority_overlap'],
            public_visual_opportunity=pid in support,category=category,
            chosen_qualified_action_requests=len(selected),actual_geometry_coverage_requests=actual_support_counts[pid],
            selected_capture_failures=sum(r['failure_reason']=='acquisition_failure' for r in selected),
            report_count=len(reports),qualified_report_count=sum(r['qualification'] for r in reports),
            informative_report_count=len(info),report_outcomes=dict(Counter(r['outcome'] for r in reports)),
            first_selected_cost_s=selected[0]['cost_s'] if selected else None,
            first_report_cost_s=reports[0]['cost_s'] if reports else None,
            first_informative_cost_s=info[0]['cost_s'] if info else None,
            initial_p_B=public['start']['provenance_snapshot']['posterior']['patches'][pid]['event'],
            final_p_B=end['provenance_snapshot']['posterior']['patches'][pid]['event'],
            selected_events=selected,report_events=reports))

funnel={};area_tables=[]
unique_truth=[r for r in rows if r['policy']==policies[0]]
assert len(unique_truth)==16 and sum(r['public_visual_opportunity'] for r in unique_truth)==12
for policy in policies:
    group=[r for r in rows if r['policy']==policy];e=[r for r in episodes if r['policy']==policy]
    counts=Counter(r['category'] for r in group)
    funnel[policy]=dict(true_B_positions=len(group),public_supported_true_B=sum(r['public_visual_opportunity'] for r in group),
        mutually_exclusive_categories={k:counts[k] for k in ('no_visual_opportunity','never_selected_by_qualified_action',
            'selected_but_no_report','reports_only_noninformative','informative_report_obtained')},
        nominally_selected_true_B=sum(bool(r['chosen_qualified_action_requests']) for r in group),
        any_report_true_B=sum(bool(r['report_count']) for r in group),
        total_true_B_reports=sum(r['report_count'] for r in group),
        total_true_B_qualified_reports=sum(r['qualified_report_count'] for r in group),
        total_true_B_informative_reports=sum(r['informative_report_count'] for r in group),
        true_B_report_outcomes=dict(sum((Counter(r['report_outcomes']) for r in group),Counter())),
        average={k:math.fsum(r[k] for r in e)/len(e) for k in ('nominal_selected_positions','reported_positions',
            'qualified_positions','informative_positions','reported_area_fraction','informative_area_fraction',
            'cost_s','unused_budget_s','distinct_actions')},
        terminations=dict(Counter(r['termination'] for r in e)))
for area in sorted({r['area_group'] for r in unique_truth}):
    rr=[r for r in unique_truth if r['area_group']==area]
    table=dict(area_group=area,all_scope_positions_per_world=sum(format(p['area_m2'],'.9f')==area for p in patch_info.values()),
        true_B_positions=len(rr),supported_true_B=sum(r['public_visual_opportunity'] for r in rr),
        unsupported_true_B=sum(not r['public_visual_opportunity'] for r in rr),
        locations=[dict(world_index=r['world_index'],patch_id=r['patch_id'],height_m=r['height_above_column_base_m'],
                        priority_overlap=r['priority_overlap']) for r in rr],policies={})
    for policy in policies:
        gg=[r for r in rows if r['policy']==policy and r['area_group']==area]
        table['policies'][policy]=dict(selected_true_B=sum(bool(r['chosen_qualified_action_requests']) for r in gg),
            reported_true_B=sum(bool(r['report_count']) for r in gg),informative_true_B=sum(bool(r['informative_report_count']) for r in gg))
    area_tables.append(table)
result=dict(status='PASS',source='archived completed center-prior trajectories only',
    scientific_worlds_generated=0,inference_calls=0,scope=dict(worlds=24,policies=3,episodes=72,true_B=16,supported_true_B=12),
    selection_definition='executed action has patch in frozen public q>=0.8 nominal support; capture failure still counts selection',
    geometry_check='successful fully processed actions have actual qualified support identical to nominal selected support',
    informative_definition='qualification true and outcome buckling_cue or local_no_detection; can be wrong',
    funnel=funnel,true_damage_by_area=area_tables,positive_position_rows=rows,episode_rows=episodes)
resource_result=dict(cpu_s=time.process_time()-START_CPU,wall_s=time.monotonic()-START_WALL,
    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu_hard_limit_s=40,memory_limit_bytes=1024**3,
    no_new_scientific_run=True)
HERE.mkdir(parents=True,exist_ok=True)
for name,data in [('证据获取漏斗_逐位置.json',result),('证据获取漏斗_资源.json',resource_result)]:
    with (HERE/name).open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(funnel=funnel,true_damage_by_area=area_tables,resources=resource_result),ensure_ascii=False,indent=2))
