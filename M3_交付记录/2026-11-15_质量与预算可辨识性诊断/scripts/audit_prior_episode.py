#!/usr/bin/env python3
"""Archive-only full audit for the paired rail-batching scheduler comparison.

Policy replay uses the production selector; coverage masks, request accounting,
priority arithmetic and source bindings receive separate checks. No simulator,
world sampling or posterior integration is called by this script.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter,defaultdict
from copy import deepcopy
import gc
import importlib.util
import inspect
import json
import math
from pathlib import Path
import resource
import sys
import time
import traceback
import textwrap

HERE=Path(__file__).resolve(); ROOT=HERE.parents[3]; PACKAGE=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from contracts import need,load,file_sha,digest,reject_private,verify_episode_contract,ARMS


def old_audit_module():
    directory=ROOT/'M3_交付记录/2026-11-08_全桥预算档位与参考策略/正式核查_2026-11-11/scripts'
    sys.path[:0]=[str(ROOT/'code'),str(directory)]
    spec=importlib.util.spec_from_file_location('prior_pilot_frozen_archive_audit',directory/'audit_episode_science.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def verify_priority_table(task, table, classifications=None):
    """Independent N/P arithmetic and exact-area M donor permutation checks."""
    need(table['schema_version']=='h5.column_location_controls.v1','controls schema differs')
    reject_private(table)
    need(table['priority_sha256']==digest({k:v for k,v in table.items() if k!='priority_sha256'}),'priority SHA differs')
    need(table['categories']==['crack','spall'] and table['categories_share_one_area'] is True
         and table['calibrated_probability'] is False and table['nonexternal_obligations_retained'] is True,
         'priority scientific scope changed')
    need(table['bottom_width_m']==1 and table['top_width_m']==.5 and table['mid_connection_band_included'] is False
         and table['engineering_ratio']==[3,1] and table['neutral_ratio']==[1,1], 'hotspot rule changed')
    need(table['geometry_catalog_sha256']==task['geometry_catalog_sha256'], 'priority geometry differs')
    entries={tid:e for tid,e in task['registry'].items() if e['task_kind']=='inventory'
             and e['component_id'] in task['column_component_ids']}
    need(len(entries)==6 and set(table['tasks'])==set(entries),'priority used outside six column inventory tasks')
    control=table['location_control_contract']
    need(control['variants']==['N','P','M'] and control['all_maps_built_together'] is True
         and control['N_P_values_preserved_from_legacy'] is True
         and control['world_seed_or_truth_input'] is False
         and control['observation_or_candidate_opportunity_input'] is False,
         'control construction uses unapproved/private inputs')
    class_rows={};points=0;group_count=changed_total=0
    for tid,entry in entries.items():
        row=table['tasks'][tid];patches=entry['patches'];height=task['surfaces'][entry['surface_id']]['height_m']
        need(set(row['patches'])==set(patches)==set(entry['full_scope_patch_ids']),'priority scope dropped positions')
        need(row['component_id']==entry['component_id'] and row['surface_id']==entry['surface_id']
             and row['height_m']==height,'priority ownership differs')
        class_rows[tid]={};raw={}
        for pid,p in patches.items():
            rec=row['patches'][pid];cls=rec['classification'];z=p['uv_m'][1]
            need(cls in ('external','solid_contact_or_covered','boundary_unknown'),'unknown public classification')
            if classifications is not None:need(cls==classifications[tid][pid],'prior class differs from actual public geometry')
            hot=(0<=z<=min(1.,height)) or (max(0.,height-.5)<=z<=height)
            need(rec['area_m2']==p['area_m2'] and rec['uv_m']==p['uv_m'] and rec['hotspot'] is hot,
                 'prior changes coordinates/areas/hotspot')
            need(rec['location_weight_neutral']==1 and rec['location_weight_engineering']==(3 if hot else 1)
                 and rec['scoring_domain'] is (cls=='external'), 'prior raw weight differs')
            raw[pid]=(p['area_m2'] if cls=='external' else 0.,3 if hot else 1)
            class_rows[tid][pid]=cls;points+=1
        area=math.fsum(a for a,w in raw.values());weighted=math.fsum(a*w for a,w in raw.values())
        need(area>0 and weighted>0, 'no public external scoring domain')
        need(math.isclose(row['external_area_m2'],area,rel_tol=1e-12,abs_tol=1e-12)
             and math.isclose(row['weighted_external_area_m2'],weighted,rel_tol=1e-12,abs_tol=1e-12), 'priority area normalization differs')
        for pid,(a,w) in raw.items():
            rec=row['patches'][pid]
            need(math.isclose(rec['pi_N'],a/area,rel_tol=1e-12,abs_tol=1e-14)
                 and math.isclose(rec['pi_P'],a*w/weighted,rel_tol=1e-12,abs_tol=1e-14),'normalized priority differs')
        external={pid for pid,rec in row['patches'].items() if rec['scoring_domain']}
        groups=defaultdict(list)
        for pid in external:groups[float(patches[pid]['area_m2']).hex()].append(pid)
        donor_map={pid:pid for pid in set(patches)-external};group_records=[]
        for area_hex,ids in sorted(groups.items()):
            targets=sorted(ids,key=lambda pid:(row['patches'][pid]['location_weight_engineering'],pid))
            donors=list(reversed(targets));donor_map.update(zip(targets,donors))
            group_records.append((area_hex,targets,donors))
        permutation=row['permutation']
        need(permutation['donor_map']==donor_map,'M differs from fixed public equal-area weight-rank reversal')
        need(permutation['candidate_support_used'] is False and permutation['world_or_seed_used'] is False
             and permutation['rigid_geometric_translation'] is False,'M claims unsupported inputs or rigid shift')
        records=permutation['groups'];need(len(records)==len(groups),'area-group records missing or duplicated')
        for rec,(area_hex,targets,donors) in zip(records,group_records):
            need(rec['area_hex']==area_hex and rec['area_m2']==float.fromhex(area_hex)
                 and rec['ordered_target_ids']==targets and rec['donor_ids']==donors,'recorded area-group permutation differs')
            need(set(targets)==set(donors) and len(targets)==len(set(donors)),'area-group mapping is not a bijection')
            left=[row['patches'][pid]['location_weight_engineering'] for pid in targets]
            right=[row['patches'][pid]['location_weight_permuted'] for pid in targets]
            need(Counter(left)==Counter(right),'M raw weight multiset changed within an exact-area group')
            need(Counter(row['patches'][pid]['pi_P'] for pid in targets)==Counter(row['patches'][pid]['pi_M'] for pid in targets),
                 'M normalized mass multiset changed within area group')
            need(rec['weight_multiset_P']==dict(sorted(Counter(str(x) for x in left).items())),'recorded P weight multiset differs')
        changed=[]
        for pid,rec in row['patches'].items():
            donor=donor_map[pid];source=row['patches'][donor]
            need(rec['donor_patch_id']==donor and rec['location_weight_permuted']==source['location_weight_engineering'],
                 'M donor identity/raw weight differs')
            need(rec['pi_M']==(source['pi_P'] if pid in external else 0.),'M changed old P values while copying donors')
            need(patches[pid]['area_m2']==patches[donor]['area_m2'],'M donor crosses area groups')
            if pid in external and rec['pi_M']!=rec['pi_P']:changed.append(pid)
        diag=permutation['diagnostics']
        need(diag['changed_patch_ids']==sorted(changed) and diag['changed_weight_points']==len(changed)
             and diag['M_equals_P'] is (not bool(changed)), 'M nonidentity diagnostics differ')
        need(diag['external_points']==len(external) and diag['equal_area_groups']==len(groups), 'M point/group denominator differs')
        need(diag['normalized_mass_multiset_preserved'] is True and diag['raw_weight_multiset_preserved'] is True,
             'M conservation declaration missing')
        for variant in ('N','P','M'):
            total=math.fsum(rec['pi_'+variant] for rec in row['patches'].values())
            need(math.isclose(total,1.,rel_tol=0,abs_tol=1e-12) and diag['total_mass'][variant]==total,
                 'normalized variant mass or diagnostics differ')
        group_count+=len(groups);changed_total+=len(changed)
    need(table['scope_classification_sha256']==digest(class_rows),'classification binding differs')
    from forensics.inference.h5_column_inventory_priority import build_priority_table
    legacy=build_priority_table(task,class_rows)
    need(table['legacy_schema_version']==legacy['schema_version']
         and table['legacy_priority_sha256']==legacy['priority_sha256'],'old N/P baseline identity changed')
    for tid,oldrow in legacy['tasks'].items():
        for pid,record in oldrow['patches'].items():
            need(all(table['tasks'][tid]['patches'][pid][k]==v for k,v in record.items()),'old N/P row changed')
    variants=variant_hashes(table)
    need(table['variant_sha256s']==variants and len(set(variants.values()))==3 and changed_total>0,
         'three prior controls are not distinct or their hashes differ')
    return dict(status='PASS',column_tasks=6,registered_points=points,
                independent_weight_arithmetic=True,public_geometry_classification_checked=classifications is not None,
                calibrated_probability=False,area_group_permutation_conserved=True,area_groups_checked=group_count,
                changed_weight_points=changed_total,misaligned_nonidentity=True,legacy_NP_weights_identical=True,
                all_variant_sha256={v+'-S':h for v,h in variants.items()})


def variant_hashes(table):
    return {v:digest({tid:{pid:r['pi_'+v] for pid,r in e['patches'].items()}
                     for tid,e in table['tasks'].items()}) for v in ('N','P','M')}


LOCATION_FIELDS=frozenset(('location_policy_version','location_control','location_decision_sha256','location_sidecar_sha256'))
SCHEDULER_FIELDS=frozenset(('scheduler_version','scheduler_mode','scheduler_state','scheduler_trace',
                          'scheduler_decision_sha256','scheduler_sidecar_sha256'))


def location_record(record):
    return {k:deepcopy(v) for k,v in record.items() if k not in SCHEDULER_FIELDS}


def core_record(record):
    return {k:deepcopy(v) for k,v in record.items() if k not in LOCATION_FIELDS|SCHEDULER_FIELDS}


def verify_location_record(record,table,arm,kind):
    record=location_record(record)
    need(kind in ('decision','sidecar'),'unknown location record kind')
    need(record['location_policy_version']=='h5.column_location_policy.v1','location policy version differs')
    other='location_'+('sidecar' if kind=='decision' else 'decision')+'_sha256'
    need(other not in record,'location record contains both decision and sidecar bindings')
    reject_private(record)
    key='location_'+kind+'_sha256'
    need(record[key]==digest({k:v for k,v in record.items() if k!=key}), 'location record outer SHA differs')
    binding=record['location_control'];variant=arm[0]
    need(binding['schema_version']=='h5.column_location_policy.v1.control_binding'
         and binding['inherited_policy_version']=='h5.column_inventory_bounded_prior_policy.v1',
         'location binding/core version differs')
    need(record['arm']==binding['arm']==arm and binding['variant']==variant and arm in ARMS,
         'location record arm differs')
    need(binding['controls_sha256']==table['priority_sha256']
         and binding['legacy_priority_sha256']==table['legacy_priority_sha256']==record['priority_sha256']
         and binding['variant_sha256']==table['variant_sha256s'][variant], 'location control binding differs')
    need(binding['coverage_mode']=='requested_nominal_plan' and binding['world_or_seed_inputs'] is False
         and binding['inventory_bayes_posterior_used'] is False, 'location metadata changed scientific scope')
    return core_record(record)


def independent_zones(task):
    stations=('A0','P1','P2','P3','A4');zones=[];x=[0.]
    for length in task['bridge_config']['spans_m']:x.append(x[-1]+length)
    for i,st in enumerate(stations):
        members=[tid for tid in task['scheduler_task_order'] if not task['registry'][tid]['component_id'].startswith('RAIL_')
                 and task['registry'][tid]['component_id'].startswith(st+'_')]
        need(members,'empty public station')
        zones.append(dict(zone_id='station:'+st,task_ids=members,rail_x_range=None))
        if i<4:zones.append(dict(zone_id=f'rail_span:{i}',task_ids=[tid for tid in task['scheduler_task_order']
            if task['registry'][tid]['component_id'].startswith('RAIL_')],rail_x_range=[x[i],x[i+1]]))
    return zones


def verify_sidecar_hash(state):
    state=core_record(state)
    need(state['sidecar_sha256']==digest({k:v for k,v in state.items() if k!='sidecar_sha256'}),'sidecar SHA differs')
    need(state['max_accepted_requests_per_visit']==8 and state['inventory_probability_assessed'] is False
         and state['engineering_completion_assessed'] is False,'sidecar scope differs')
    for ids in state['search_covered_patch_ids_by_task'].values():need(ids==sorted(set(ids)), 'duplicate or unsorted mask entries')


def verify_sidecar_transition(before, decision, step, after, task, arm):
    """Independent request count, persistent pointer and fixed-S mask equations."""
    need(arm in ARMS,'only N-S/P-S/M-S are part of this package')
    verify_sidecar_hash(before);verify_sidecar_hash(after)
    before,decision,after=map(core_record,(before,decision,after))
    need(before['arm']==after['arm']==decision['arm']==arm,'arm changed during execution')
    need(before['priority_sha256']==after['priority_sha256']==decision['priority_sha256'],'priority changed during execution')
    need(decision['choose_input_sidecar_sha256']==before['sidecar_sha256'],'choose used another caller sidecar')
    ex=step['execution'];index=ex['step_index'];zones=independent_zones(task)
    zone=zones[decision['zone_index']];tid=ex['task_id'];aid=ex['action_id']
    need(tid==decision['task_id'] and aid==decision['action_id'] and tid in zone['task_ids'],'chosen task outside bounded region')
    need(after['zone_index']==decision['zone_index'] and after['visit_index']==decision['visit_index'], 'observe changed active visit')
    orders={z['zone_id']:z['task_ids'] for z in zones}
    need(before['region_task_order_by_zone']==after['region_task_order_by_zone']==orders,'within-region task order changed')
    history=before['zone_transitions'];transitions=after['zone_transitions']
    need(transitions[:len(history)]==history,'past region transitions rewritten')
    zi,vi,n=before['zone_index'],before['visit_index'],before['accepted_requests_in_visit']
    for row in transitions[len(history):]:
        need(row['from_zone']==zi and row['visit_index']==vi and row['accepted_requests']==n
             and row['after_step']==before['last_accepted_step'],'region transition accounting differs')
        need(row['reason'] in ('accepted_request_visit_cap','no_legal_affordable_positive_search_or_review_action'),
             'unregistered region transition cause')
        if row['reason']=='accepted_request_visit_cap':need(n==8,'region request cap asserted prematurely')
        zi=(zi+1)%len(zones);vi+=1;n=0
    need((zi,vi,n)==(decision['zone_index'],decision['visit_index'],decision['accepted_requests_before']),
         'selected region/visit differs from transition history')
    need(after['last_accepted_step']==before['last_accepted_step']+1==index
         and after['accepted_requests_total']==before['accepted_requests_total']+1==index,'accepted request counter changed')
    need(0<=decision['accepted_requests_before']<8 and after['accepted_requests_in_visit']==decision['accepted_requests_before']+1<=8,
         'eight-request visit cap violated')
    need(decision['region_pointer_before']==before['next_task_index_by_zone'][zone['zone_id']], 'region pointer did not persist')
    pointers=dict(before['next_task_index_by_zone']);pointers[zone['zone_id']]=(zone['task_ids'].index(tid)+1)%len(zone['task_ids'])
    need(after['next_task_index_by_zone']==pointers,'unselected region pointer changed or selected pointer wrong')
    need(after['episode_id']==ex['episode_id']==step['snapshot']['episode_id'],'sidecar episode differs')
    need(before['episode_id'] in (None,after['episode_id']),'sidecar crosses episodes')
    covered={k:set(v) for k,v in before['search_covered_patch_ids_by_task'].items()}
    columns={k for k,e in task['registry'].items() if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    need(set(covered)==columns and set(after['search_covered_patch_ids_by_task'])==columns,'mask scope differs')
    if tid in covered and decision['request_mode']=='search':
        covered[tid].update(task['actions'][aid]['qualified_patch_ids'])
    need(after['search_covered_patch_ids_by_task']=={k:sorted(v) for k,v in covered.items()},'nominal/actual mask evolution differs')
    return dict(mask_update_checked=True,visit_request_cap_checked=True,persistent_region_pointer_checked=True)


def independent_rail_scan(members, pointer, visit_index, last_visit, last_task,
                          consecutive_run, best_by_task):
    """Public-only two-side rule, independent of production scheduler code.

    Four is a preferred block boundary, never a quota that strands remaining
    requests when the other side has no legal affordable positive action.
    """
    need(len(members)==2 and len(set(members))==2, 'rail zone must have exactly two sides')
    need(type(pointer) is int and 0<=pointer<2, 'invalid inherited rail pointer')
    need(type(consecutive_run) is int and consecutive_run>=0, 'invalid real rail consecutive count')
    need(set(best_by_task)==set(members), 'rail availability must cover both sides')
    continuing=last_visit==visit_index
    if continuing:
        need(last_task in members and consecutive_run>=1, 'continuing rail visit lacks real accepted history')
        preferred=last_task if consecutive_run<4 else next(t for t in members if t!=last_task)
    else:
        preferred=members[pointer]
    scan=[preferred,next(t for t in members if t!=preferred)]
    selected=next((t for t in scan if best_by_task[t] is not None),None)
    fallback=selected is not None and selected!=preferred
    next_run=(consecutive_run+1 if continuing and selected==last_task else 1) if selected else consecutive_run
    return dict(scan_order=scan,preferred_task_id=preferred,selected_task_id=selected,
                fallback=fallback,consecutive_run_after=next_run,
                continuing_visit=continuing)


def verify_scheduler_record(record, table, arm, mode, kind):
    need(kind in ('decision','sidecar') and mode in ('baseline','rail_block4'), 'unknown scheduler record')
    need(record['scheduler_version']=='h5.rail_batch_policy.v1' and record['scheduler_mode']==mode,
         'scheduler mode/version differs')
    key='scheduler_'+kind+'_sha256'
    expected={'scheduler_version','scheduler_mode',key,'scheduler_state' if kind=='sidecar' else 'scheduler_trace'}
    need(set(record)&SCHEDULER_FIELDS==expected, 'scheduler envelope fields differ')
    need(record[key]==digest({k:v for k,v in record.items() if k!=key}), 'scheduler outer hash differs')
    reject_private(record);verify_location_record(record,table,arm,kind)
    if kind=='sidecar':
        state=record['scheduler_state']
        if mode=='baseline':
            need(state==dict(rail_batching_applied=False,last_accepted_rail_visit=None), 'baseline unexpectedly holds new rail state')
        else:
            need({k:v for k,v in state.items() if k!='last_accepted_rail_visit'}==dict(
                rail_batching_applied=True,preference_threshold=4,hard_per_side_quota=False,region_request_cap=8,
                counter_basis='environment-accepted rail task, not achieved physical pose'), 'rail scheduler scope differs')
            h=state['last_accepted_rail_visit'];counts=h['accepted_by_task']
            need(set(h)=={'visit_index','zone_id','last_task_id','consecutive_run','accepted_by_task'}
                 and set(counts)=={'inventory:RAIL_L','inventory:RAIL_R'}
                 and all(type(n) is int and n>=0 for n in counts.values()) and sum(counts.values())<=8,
                 'rail history task set/counts differ')
            if h['visit_index'] is None:
                need(h['zone_id'] is None and h['last_task_id'] is None and h['consecutive_run']==0
                     and sum(counts.values())==0, 'initial rail history not empty')
            else:
                need(type(h['visit_index']) is int and h['visit_index']>=0
                     and h['zone_id'] in {f'rail_span:{i}' for i in range(4)} and h['last_task_id'] in counts
                     and type(h['consecutive_run']) is int and 1<=h['consecutive_run']<=counts[h['last_task_id']],
                     'rail last accepted run is inconsistent with counts')


def verify_core_choice_preservation():
    """Mechanically preserve the old scoring/review/region code, except scan."""
    from forensics.policies.h5_column_prior_policy import ColumnPriorPolicy
    from forensics.policies.h5_rail_batch_policy import _RailBlockCore
    old=ast.parse(textwrap.dedent(inspect.getsource(ColumnPriorPolicy.choose)))
    new=ast.parse(textwrap.dedent(inspect.getsource(_RailBlockCore.choose)))
    class Normalize(ast.NodeTransformer):
        scans=0;traces=0
        def visit_Assign(self,node):
            if (len(node.targets)==1 and ast.dump(node.targets[0],include_attributes=False)==
                ast.dump(ast.parse("base['scan_order']=0").body[0].targets[0],include_attributes=False)
                and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute)
                and node.value.func.attr=='_scan'):
                need(ast.dump(node.value.func.value)==ast.dump(ast.Name(id='self',ctx=ast.Load()))
                     and len(node.value.args)==2 and not node.value.keywords
                     and ast.dump(node.value.args[0])==ast.dump(ast.Name(id='zone',ctx=ast.Load())),
                     'scan hook signature changed')
                node.value=node.value.args[1];self.scans+=1
            return self.generic_visit(node)
        def visit_Expr(self,node):
            expected=ast.parse('self._record_choice(decision)').body[0]
            if ast.dump(node,include_attributes=False)==ast.dump(expected,include_attributes=False):
                self.traces+=1;return None
            return self.generic_visit(node)
    transform=Normalize();new=transform.visit(new)
    need(transform.scans==transform.traces==1 and ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False),
         'new core altered old choose beyond the approved scan hook and trace')
    for name in ('snapshot','_advance','_in_zone'):
        need(getattr(_RailBlockCore,name) is getattr(ColumnPriorPolicy,name), 'shared core method was overridden: '+name)
    for name in ('_reject_private','need','deepcopy','search_best','_review_decision','digest','VERSION'):
        left=ColumnPriorPolicy.choose.__globals__[name];right=_RailBlockCore.choose.__globals__[name]
        need(left is right or type(left) is str and left==right, 'copied choose uses a different scientific dependency: '+name)
    observer=ast.parse(textwrap.dedent(inspect.getsource(_RailBlockCore.observe)))
    calls=[n for n in ast.walk(observer) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='observe']
    need(len(calls)==1 and ast.dump(calls[0],include_attributes=False)==
         ast.dump(ast.parse('super().observe(step,decision)').body[0].value,include_attributes=False),
         'new observer does not delegate accepted evidence/masks/quota to unchanged old core')
    for node in ast.walk(observer):
        targets=node.targets if isinstance(node,ast.Assign) else [node.target] if isinstance(node,(ast.AugAssign,ast.AnnAssign)) else []
        for target in targets:
            if isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=='self':
                need(target.attr=='_rail_history','new observer writes scientific core state directly')
    return dict(status='PASS',choose_ast_equal_after_exact_two_allowed_changes=True,
                scoring_review_dependencies_identical=True,core_state_transition_delegated=True,
                source_sha256=file_sha(Path(inspect.getsourcefile(_RailBlockCore))))


def verify_scheduler_transition(before, decision, step, after, task, mode):
    """Derive scan, availability fallback and real accepted counters separately."""
    trace=decision['scheduler_trace'];zones=independent_zones(task);zone=zones[decision['zone_index']]
    members=zone['task_ids'];pointer=decision['region_pointer_before'];base=members[pointer:]+members[:pointer]
    need(trace['input_scheduler_sidecar_sha256']==before['scheduler_sidecar_sha256'], 'scheduler caller state binding differs')
    summaries={r['task_id']:r for r in decision['task_summaries']}
    need(len(summaries)==len(decision['task_summaries']) and set(members)<=set(summaries), 'task summaries missing/duplicated')
    state=before['scheduler_state'];next_state=deepcopy(state)
    rail=zone['rail_x_range'] is not None
    if mode=='baseline':
        need(trace.get('reason')=='unchanged_location_policy_delegation' and trace['applies_to_rail'] is False,
             'baseline wrapper changed scheduling')
        scan=base
    else:
        need(trace['applies_to_rail'] is rail and trace['zone_id']==zone['zone_id']
             and trace['visit_index']==decision['visit_index'] and trace['base_scan_order']==base
             and trace['region_accepted_requests_before']==decision['accepted_requests_before'], 'scheduler region/scan trace differs')
        if not rail:
            scan=base
            need(all(trace[k] is None for k in ('preferred_task_id','other_task_id','effective_last_task_id',
                 'effective_consecutive_before','preferred_feasible','other_feasible','fallback_reason'))
                 and trace['preference_rule']=='station_original_scan', 'station acquired a rail heuristic')
        else:
            h=state['last_accepted_rail_visit'];same=h['visit_index']==decision['visit_index']
            need(not same or h['zone_id']==zone['zone_id'], 'rail history visit identifies another zone')
            need(decision['accepted_requests_before']==(sum(h['accepted_by_task'].values()) if same else 0),
                 'rail history omitted accepted failed/successful requests')
            best={tid:summaries[tid]['best'] for tid in members}
            expected=independent_rail_scan(members,pointer,decision['visit_index'],h['visit_index'],
                                           h['last_task_id'],h['consecutive_run'],best)
            scan=expected['scan_order'];pref,other=scan
            reason=('start_from_persistent_region_pointer' if not same else
                    'prefer_last_accepted_side_before_four' if h['consecutive_run']<4 else 'prefer_other_side_after_four')
            fallback=('preferred_side_unavailable_other_selected' if expected['fallback'] else
                      'both_sides_unavailable' if expected['selected_task_id'] is None else None)
            need(trace['preferred_task_id']==pref and trace['other_task_id']==other
                 and trace['effective_last_task_id']==(h['last_task_id'] if same else None)
                 and trace['effective_consecutive_before']==(h['consecutive_run'] if same else 0)
                 and trace['preference_rule']==reason and trace['fallback_reason']==fallback
                 and trace['preferred_feasible'] is (best[pref] is not None)
                 and trace['other_feasible'] is (best[other] is not None), 'rail preference/fallback trace differs from independent arithmetic')
            counts=dict(h['accepted_by_task']) if same else dict.fromkeys(members,0)
            counts[decision['task_id']]+=1
            next_state['last_accepted_rail_visit']=dict(visit_index=decision['visit_index'],zone_id=zone['zone_id'],
                last_task_id=decision['task_id'],consecutive_run=expected['consecutive_run_after'],accepted_by_task=counts)
        need(trace['applied_scan_order']==scan, 'recorded applied scan differs')
    selected=next((tid for tid in scan if summaries[tid]['best'] is not None),None)
    need(decision['scan_order']==scan and decision['task_id']==trace['selected_task_id']==selected,
         'decision did not select first executable task in independently computed scan')
    need(after['scheduler_state']==next_state,'accepted scheduler counters changed, reset or omitted a failed request')
    # Reconstruct the state immediately after choose, before this accepted step.
    chosen=core_record(after)
    for field in ('episode_id','next_task_index_by_zone','search_covered_patch_ids_by_task',
                  'last_accepted_step','accepted_requests_total'):
        chosen[field]=deepcopy(before[field])
    chosen['accepted_requests_in_visit']=decision['accepted_requests_before']
    chosen['sidecar_sha256']=digest({k:v for k,v in chosen.items() if k!='sidecar_sha256'})
    need(chosen['sidecar_sha256']==decision['sidecar_before_sha256'], 'post-choose core state binding differs')
    chosen.update({k:deepcopy(before[k]) for k in ('location_policy_version','location_control')})
    chosen['location_sidecar_sha256']=digest(chosen)
    chosen.update(scheduler_version=before['scheduler_version'],scheduler_mode=mode,scheduler_state=deepcopy(state))
    need(trace['post_choose_scheduler_sidecar_sha256']==digest(chosen), 'post-choose scheduler trace state differs')
    return dict(rail=rail,station=not rail,fallback=bool(trace.get('fallback_reason')),
                accepted_failure=not(step['execution']['acquisition_success'] and step['execution']['processing_completed']))


def verify_generation(private,task,condition,geometry,role):
    """Check recorded accepted draws, not resample private worlds or RNGs."""
    from forensics.sim.h5_bridge_surface_scope import classify_surface_point
    contract=private['mixed_world']['position_generation_contract']
    need(contract['condition']==condition and contract['condition_exposed_to_policy'] is False
         and contract['calibrated_engineering_probability'] is False,'private generation contract differs')
    ratios={'aligned':(3.,1.),'uniform':(1.,1.),'reversed':(1.,3.)}
    inside,outside=ratios[condition];columns=task['column_component_ids'];count=points=0
    for cid in columns:
        data=private['inventory'][cid];generation=data['generation'];instances=data['instances']
        if generation.get('mode')!='hurdle_count_with_constrained_continuous_position_density':
            need(role=='fixture','main/probe world replaced by arbitrary explicit inventory fixtures')
            continue
        count+=1
        need(generation['private_condition']==condition and generation['inside_outside_ratio']==list(ratios[condition])
             and generation['priority_band']==dict(bottom_m=1.,top_m=.5,azimuth_bias=False), 'private spatial condition changed')
        need(generation['catalogue_support_used'] is False and generation['private_truth_labels_used'] is False
             and generation['declared_count']==len(instances), 'generation selected worlds by opportunity/truth')
        audits=generation['placement_audits'];need(len(audits)==len(instances),'private placement audit missing')
        surface=geometry.geometry.surface(data['surface_id']);height=surface.height
        previous=[]
        for i,(instance,audit) in enumerate(zip(instances,audits)):
            uv=instance['uv_m'];hot=(0<=uv[1]<=min(1.,height)) or max(0.,height-.5)<=uv[1]<=height
            category=instance['category'];weight=(inside if hot else outside) if category in ('crack','spall') else 1.
            maximum=max(inside,outside) if category in ('crack','spall') else 1.;probability=weight/maximum
            need(audit['instance_index']==i and audit['category']==category and audit['in_priority_band'] is hot
                 and audit['accepted_weight']==weight and audit['acceptance_probability']==probability,
                 'accepted class/centre spatial weight differs')
            draw=audit['acceptance_uniform']
            need(draw is None if probability==1 else type(draw) in (int,float) and 0<=draw<probability,
                 'density rejection acceptance invalid')
            need(1<=audit['proposal_count']<=1024 and all(type(v) is int and v>=0 for v in audit['rejections'].values())
                 and sum(audit['rejections'].values())==audit['proposal_count']-1,'proposal/rejection accounting differs')
            actual=classify_surface_point(geometry.geometry,surface,uv,tolerance_m=generation['tolerance_m'])
            need(actual['classification']=='external' and actual==audit['accepted_external_scope'],
                 'accepted centre outside public external domain or classification altered')
            need(all(surface.distance_uv(uv,p)>=task['observation_contract']['inventory_min_centroid_separation_m']
                     for p in previous),'accepted centres violate common sequential spacing')
            previous.append(uv);points+=1
    if role in ('main','probe'):need(count==6,'natural six-column generator audit incomplete')
    return dict(status='PASS',natural_column_generators=count,accepted_instances_checked=points,
                accepted_density_and_scope_arithmetic_checked=True,rejection_history_rng_replayed=False,
                rust_uniform_proposals_with_shared_spacing_coupling=True)


def verify_runtime_sources(directory,plan,*,explicit_root=None,explicit_manifest=None):
    """Verify the actually recorded execution tree, not today's working tree."""
    path=directory/'source_binding.json';need(file_sha(path)==plan['source_binding_sha256'],'source binding file changed')
    binding=load(path);need(binding['before_world_generation'] is True,'run source binding was not before world generation')
    actual=Path(binding['environment']['execution_root']).resolve()
    anchor=next((p for p in (ROOT,*ROOT.parents) if p.name=='final_embodied_AI'),ROOT).resolve()
    if explicit_root is not None:
        need(actual==Path(explicit_root).resolve(),'explicit execution root differs from recorded run root')
    else:
        need(actual==anchor or anchor in actual.parents,'recorded execution tree is outside the trusted project')
    need(actual.is_dir(),'recorded execution tree is unavailable; supply its explicitly verified local root')
    def checked_file(rel,expected):
        relative=Path(rel);need(not relative.is_absolute() and '..' not in relative.parts,'unsafe source relative path')
        target=(actual/relative).resolve();need(actual in target.parents,'source symlink escapes execution tree')
        need(target.is_file() and file_sha(target)==expected,'run source differs: '+rel)
    for rel,expected in binding['files'].items():checked_file(rel,expected)
    necessary=('code/forensics/sim/h5_column_prior_world.py','code/forensics/sim/h5_column_prior_env.py',
               'code/forensics/policies/h5_column_prior_policy.py','code/forensics/inference/h5_column_inventory_priority.py',
               'code/forensics/policies/h5_column_location_policy.py','code/forensics/inference/h5_column_location_controls.py',
               'code/forensics/policies/h5_rail_batch_policy.py')
    need(all(rel in binding['files'] for rel in necessary),'essential new production source missing from binding')
    need(Path(binding['new_env_source']).resolve()==(actual/necessary[1]).resolve(),'actually imported environment path differs')
    manifest_sha=binding.get('source_manifest_sha256');manifest_count=0;manifest_path=None
    if manifest_sha is not None:
        mp=Path(explicit_manifest) if explicit_manifest is not None else Path(binding.get('source_manifest_path',actual.parent/'source_manifest.json'))
        need(mp.is_file() and file_sha(mp)==manifest_sha,'original complete execution source manifest unavailable or changed')
        manifest_path=str(mp.resolve())
        manifest=load(mp)
        for rel,expected in manifest['files'].items():checked_file(rel,expected)
        manifest_count=len(manifest['files'])
        need(manifest['file_count']==manifest_count,'complete execution manifest file count differs')
        need(all(manifest['files'].get(rel)==expected for rel,expected in binding['files'].items()),
             'run-time production source set differs from complete frozen manifest')
    else:need(plan['execution_role']!='main','main run missing complete source manifest')
    return dict(status='PASS',execution_root=str(actual),production_files_checked=len(binding['files']),
        complete_manifest_files_checked=manifest_count,source_binding_sha256=file_sha(path),
        complete_manifest_sha256=manifest_sha,complete_manifest_path=manifest_path,recorded_environment=binding['environment'],
        before_world_source_identity_verified=True,current_worktree_substituted_for_execution_root=False)


def verify_replay_source_identity(runtime):
    """Current production modules used for replay must match the frozen run."""
    runroot=Path(runtime['execution_root']);checked=[]
    for name,module in sorted(sys.modules.items()):
        if not name.startswith('forensics.') or not getattr(module,'__file__',None):continue
        path=Path(module.__file__).resolve()
        if path.suffix!='.py':continue
        try:rel=path.relative_to(ROOT)
        except ValueError:raise ValueError('forensics replay import outside current audit tree: '+str(path))
        target=runroot/rel
        need(target.is_file() and file_sha(path)==file_sha(target),'replay production import differs from recorded run: '+str(rel))
        checked.append(str(rel))
    return dict(status='PASS',production_imports_checked=len(checked),paths=checked,
                new_auditor_is_separately_versioned=True)


def verify_prior_generation_order(directory,plan,table,proposal,runtime):
    """Bound the complete N/P/M archive to a recorded pre-reset stage."""
    freeze=load(directory/'prior_freeze.json');generation=load(directory/'world_generation_receipt.json')
    need(freeze['schema_version']=='h5.column_location_prior_freeze.v1' and freeze['stage_index']==1
         and freeze['world_reset_started'] is False,'all priors must be frozen before reset begins')
    need(generation['schema_version']=='h5.column_location_world_generation.v1'
         and generation['stage_index']==2 and generation['world_kind']=='synthetic_damage_state',
         'world-generation stage or model scope differs')
    stamps=[freeze['freeze_monotonic_ns'],generation['reset_start_monotonic_ns'],generation['reset_end_monotonic_ns']]
    need(all(type(v) is int and v>0 for v in stamps) and stamps==sorted(stamps),'pre-freeze/reset monotonic chronology differs')
    expected={v+'-S':h for v,h in variant_hashes(table).items()}
    need(freeze['all_variants']==list(ARMS) and freeze['all_variant_sha256']==plan['all_variant_sha256']==expected,
         'not all three public prior maps were frozen together')
    need(freeze['controls_sha256']==generation['controls_sha256']==plan['controls_sha256']==table['priority_sha256'],
         'generation references another control table')
    need(freeze['controls_file_sha256']==plan['priority_file_sha256']==file_sha(directory/'priority_table.json.gz'),
         'per-episode control archive changed')
    need(generation['prior_freeze_sha256']==plan['prior_freeze_sha256']==file_sha(directory/'prior_freeze.json'),
         'pre-reset receipt not bound to generation')
    need(generation['initial_private_sha256']==file_sha(directory/'initial_private.json.gz'), 'initial private state not bound after reset')
    execution=Path(runtime['execution_root']);relative=Path(proposal['public_controls_path'])
    need(not relative.is_absolute() and '..' not in relative.parts,'unsafe global public-control path')
    global_file=(execution/relative).resolve()
    need(execution in global_file.parents and Path(freeze['global_controls_path']).resolve()==global_file,
         'global controls source is outside recorded execution tree')
    need(global_file.is_file() and file_sha(global_file)==freeze['global_controls_file_sha256']
         and load(global_file)==table,'global frozen public table and episode table differ')
    # The shared source manifest was checked in verify_runtime_sources.
    need(runtime.get('complete_manifest_path'), 'all-prior freeze requires the complete source manifest')
    manifest=load(Path(runtime['complete_manifest_path']))
    need(manifest['files'].get(str(relative))==file_sha(global_file),'public controls missing from complete pre-execution freeze')
    reject_private(freeze,tuple(r['seed'] for r in proposal['runs']))
    return dict(status='PASS',all_priors_frozen_before_reset=True,all_variant_sha256=expected,
                global_public_control_source_bound=True,chronology=stamps,
                ordering_basis='frozen runner order plus stage receipts, monotonic stamps and content hashes; not an external timestamp authority')


def verify_preparation_equivalence(runtime,table,proposal):
    """Bind fixed N/P equivalence evidence, without rerunning the old selector."""
    execution=Path(runtime['execution_root']);manifest=load(Path(runtime['complete_manifest_path']))
    relative=Path(proposal.get('legacy_np_equivalence_path', 'M3_交付记录/2026-11-14_合成损伤与位置先验归因/preparation_evidence/legacy_np_equivalence.json'))
    def bound_file(rel,expected=None):
        rel=Path(rel);need(not rel.is_absolute() and '..' not in rel.parts,'unsafe compatibility evidence path')
        path=(execution/rel).resolve();need(execution in path.parents and path.is_file(),'compatibility evidence missing or outside execution tree')
        actual=file_sha(path)
        need(manifest['files'].get(str(rel))==actual,'compatibility evidence was not part of frozen manifest')
        if expected is not None:need(actual==expected,'compatibility evidence SHA differs')
        return path
    path=bound_file(relative);record=load(path)
    need(record['schema_version']=='h5.column_location_legacy_np_equivalence.v1' and record['status']=='PASS',
         'fixed N/P preparation equivalence did not pass')
    checks=record['checks']
    for name in ('legacy_np_full_decision_equal','legacy_np_post_observe_sidecar_equal','np_weights_preserved',
                 'm_public_choice_differs_from_p','all_three_maps_built_without_world'):
        need(checks.get(name) is True,'missing preparation equivalence check: '+name)
    scientific=record['scientific_scope']
    need(all(scientific[k]==0 for k in ('new_worlds','new_observations','new_posteriors'))
         and scientific['main_seeds_used']==[],'fixed equivalence used new scientific/main samples')
    run=record['execution'];need(run['pytest_exit_code']==0 and run['passed_tests']>=9,'recorded equivalence tests did not pass')
    bound_file(run['log_path'],run['log_sha256'])
    sources=record['source_sha256'];need(sources,'equivalence source identity absent')
    for rel,expected in sources.items():bound_file(rel,expected)
    binding=record['public_controls_binding']
    old_controls=bound_file(binding['path'],binding['sha256'])
    new_controls=bound_file(proposal['public_controls_path'])
    need(file_sha(old_controls)==file_sha(new_controls) and load(old_controls)==table,
         'legacy and new control files are not byte-identical public controls')
    need(binding['priority_sha256']==table['priority_sha256'] and binding['variant_sha256s']==table['variant_sha256s'],
         'equivalence controls differ from executed controls')
    return dict(status='PASS',path=str(relative),sha256=file_sha(path),frozen_sources_checked=len(sources),
                actual_preparation_log_sha256=run['log_sha256'],legacy_NP_decision_and_observe_equivalence=True,
                worlds_generated_here=0,tests_rerun_here=False)


def verify_scheduler_preparation(runtime):
    """Bind actual fixed public API tests and public-only development diagnosis."""
    root=Path(runtime['execution_root']);manifest=load(runtime['complete_manifest_path'])['files']
    def bound(rel,expected=None):
        rel=Path(rel);need(not rel.is_absolute() and '..' not in rel.parts,'unsafe rail preparation path')
        path=(root/rel).resolve();need(root in path.parents and path.is_file(),'rail preparation reference missing')
        sha=file_sha(path);need(manifest.get(str(rel))==sha,'rail preparation reference absent from complete freeze')
        if expected is not None:need(sha==expected,'rail preparation reference SHA differs')
        return path
    relative=PACKAGE.relative_to(ROOT)/'preparation_evidence/rail_batch_equivalence.json'
    path=bound(relative);record=load(path)
    need(record['schema_version']=='h5.rail_batch_equivalence.v1' and record['status']=='PASS','rail fixed compatibility tests not passed')
    required=('accepted_failures_counted','baseline_full_decision_sidecar_strip_equivalent_all_three_arms',
        'both_sides_available_four_then_four','core_choose_ast_only_scan_hook_and_trace','core_snapshot_function_unchanged',
        'factual_snapshot_not_modified_by_choose','original_search_review_functions_identical','original_start_pointer_preserved',
        'outer_decision_hash_bound','region_request_cap_eight_preserved','rejected_requests_not_counted',
        'station_same_input_full_location_output_equal_all_three_arms','unavailable_other_side_allows_real_run_five_to_eight',
        'unexecuted_switch_does_not_reset_counter')
    need(all(record['checks'].get(k) is True for k in required),'mandatory fixed rail compatibility check missing')
    scope=record['scientific_scope']
    need(scope['new_worlds']==scope['new_posteriors']==0 and scope['main_seeds_used']==[]
         and scope['new_counterfactual_results_claimed'] is False,'fixed rail tests used new science/main worlds')
    run=record['execution']
    need(run['exit_code']==0 and run['passed_tests']>=12 and len(run['passed_test_ids'])==run['passed_tests'],
         'rail compatibility test execution did not complete')
    bound(run['log_path'],run['log_sha256']);bound(run['test_receipt_path'],run['test_receipt_sha256'])
    need(record['source_sha256'],'rail test production identity missing')
    for rel,sha in record['source_sha256'].items():bound(rel,sha)
    need(len(record['public_fixture_input_sha256'])>=2,'fixed rail public inputs are not bound')
    for rel,sha in record['public_fixture_input_sha256'].items():bound(rel,sha)
    diagnosis=record['diagnosis']
    need(diagnosis['public_only'] is True and diagnosis['private_or_evaluation_truth_used'] is False
         and diagnosis['episodes']==36,'development diagnosis did not stay on registered public histories')
    bound(diagnosis['path'],diagnosis['sha256']);bound(diagnosis['script_path'],diagnosis['script_sha256'])
    return dict(status='PASS',path=str(relative),sha256=file_sha(path),frozen_sources_checked=len(record['source_sha256']),
                passed_fixed_tests=run['passed_tests'],tests_rerun_here=False,new_worlds_generated_here=0,
                public_diagnosis_bound=True,actual_test_log_sha256=run['log_sha256'])


def _sidecar_file(directory,index):
    return directory/'steps'/f'{index:04d}.policy.json.gz'


def verify_baseline_pair(plan, task, truth, table, proposal, runtime, *, directory):
    """Evaluation-only comparison to the signed old episode, never policy input."""
    pairing_path=Path(directory)/'baseline_pairing_receipt.json';pairing=load(pairing_path)
    need(pairing['before_first_action'] is True, 'baseline pairing was not checked before actions')
    if plan['execution_role'] != 'main':
        need(pairing['status']=='NOT_APPLICABLE', 'preparation falsely claims registered main pairing')
        return dict(status='NOT_APPLICABLE', reason='preparation is not a registered paired main episode',
                    baseline_private_state_exposed_to_policy=False,pairing_receipt_sha256=file_sha(pairing_path))
    from baseline_evidence_reader import load_baseline_evidence
    spec=proposal['baseline_reuse']['index']
    relative=Path(spec['path'])
    # Proposal uses a project-relative path; a package-relative spelling is also
    # explicit and remains restricted to this package's frozen evidence tree.
    root=Path(runtime['execution_root'])
    need(not relative.is_absolute() and '..' not in relative.parts, 'unsafe baseline index path')
    index_path=(root/relative if relative.parts[0]=='M3_交付记录' else root/PACKAGE.relative_to(ROOT)/relative).resolve()
    need(root in index_path.parents, 'baseline index is outside executed tree')
    manifest=load(runtime['complete_manifest_path'])['files']
    index_rel=str(index_path.relative_to(root))
    need(manifest.get(index_rel)==spec['sha256']==file_sha(index_path)==plan['baseline_evidence_sha256'],
         'baseline evidence index differs from pre-execution frozen plan')
    key=(plan['private_condition'],plan['seed'],plan['arm'])
    bundle=load_baseline_evidence(index_path, expected_index_sha256=spec['sha256'],
                                  project_root=root, selected_key=key)
    record=bundle['entries'][key];entry=record['entry'];oldplan=record['declared_plan']
    need(plan['baseline_episode_id']==entry['episode_id'], 'main plan paired with wrong baseline episode')
    need(pairing==dict(status='PASS',baseline_episode_id=entry['episode_id'],baseline_evidence_sha256=spec['sha256'],
         static_private_sha256=truth['static_private_object_sha256'],public_task_sha256=task['task_sha256'],
         before_first_action=True), 'pre-action pairing receipt differs from independently reconstructed pair')
    need(truth['static_private_object_sha256']==record['static_private_sha256']==entry['static_private_sha256'],
         'new and signed baseline static worlds differ')
    need(task['task_sha256']==digest({k:v for k,v in task.items() if k!='task_sha256'})
         ==record['public_task_sha256']==entry['public_task_sha256'], 'paired complete public tasks differ')
    for field in ('world_config','geometry_config','config'):
        need(plan[field]==oldplan[field], 'paired frozen configuration differs: '+field)
    oldenv=record['runtime_environment'];newenv=runtime['recorded_environment']
    need({k:v for k,v in oldenv.items() if k!='execution_root'}==
         {k:v for k,v in newenv.items() if k!='execution_root'}, 'paired actual numerical environments differ')
    for field in ('priority_sha256','controls_sha256','all_variant_sha256'):
        need(plan[field]==oldplan[field], 'paired prior controls differ: '+field)
    oldfreeze=load(record['paths']['prior_freeze'])
    need(oldfreeze['controls_sha256']==table['priority_sha256'] and
         oldfreeze['all_variant_sha256']=={v+'-S':h for v,h in variant_hashes(table).items()},
         'old pre-reset controls differ from new public prior controls')
    index=load(index_path);shared=index['shared_production_sha256']
    need(shared and all(manifest.get(rel)==sha for rel,sha in shared.items()),
         'a frozen old production source changed in scheduler-only comparison')
    # Every copied baseline artifact is also part of the new execution freeze.
    for path,sha in bundle['receipt']['reference_sha256'].items():
        path=Path(path).resolve();need(root in path.parents, 'baseline artifact escaped frozen execution root')
        need(manifest.get(str(path.relative_to(root)))==sha, 'baseline artifact absent from new freeze: '+str(path))
    return dict(status='PASS',signed_baseline_bound=True,same_static_world=True,same_public_task=True,
                same_world_geometry_observer_config=True,same_numeric_environment=True,same_prior_controls=True,
                shared_production_sources_preserved=True,shared_production_file_count=len(shared),
                baseline_episode_id=entry['episode_id'],baseline_index_sha256=spec['sha256'],
                pairing_receipt_sha256=file_sha(pairing_path),pre_action_pairing_receipt_bound=True,
                static_private_sha256=truth['static_private_object_sha256'],
                baseline_private_state_exposed_to_policy=False,evidence_reader=bundle['receipt'],
                comparison_scope='same twelve previously seen development worlds; total scheduler intervention effect',
                equal_realized_observations_claimed=False,independent_unseen_test_claimed=False)


def stream_checks(old,public,directory,plan,g,priority):
    from policy_adapter import PolicyAdapter,verify_r2_choice,ROUTE
    from forensics.sim.h5_inventory_review_geometry import ReviewOpportunityProvider
    task=public['start']['task'];previous=public['start']['snapshot']
    policy=PolicyAdapter(task,priority,plan['study_policy']);provider=ReviewOpportunityProvider(g) if plan['study_policy']=='A' else None
    refs={};old_components={};executed={cid:[] for cid in previous['components']}
    slim=[];acquisitions=[];last_sidecar=policy.snapshot();checks=Counter()
    scheduler_checks=Counter();is_rail=plan['study_policy']=='A';rules=verify_core_choice_preservation() if is_rail else {'reference':'frozen PublicRouteFollower'};mode=plan['scheduler_mode'];route_steps=load(ROUTE)['steps']
    metadata=load(directory/'episode_meta.json')
    initial=metadata['policy_initial'];need(initial==last_sidecar,'initial policy sidecar differs')
    if is_rail:verify_scheduler_record(initial,priority,plan['arm'],mode,'sidecar')

    def inspect(snapshot):
        for cid,comp in snapshot['components'].items():
            if old_components.get(cid) is comp:continue
            need(comp['current'] is True,'noncurrent severe posterior')
            actual=[old.normalize_report(r) for r in comp['reports']]
            need(actual==executed[cid],'severe posterior uses unexecuted report prefix')
            proof=dict(component_id=cid,posterior_sha256=old.sha(comp['posterior']),reports_sha256=old.sha(actual),
                report_counts=comp['report_counts'],comparison=comp['numerical_validation'],prior_sha256=comp['prior_sha256'])
            ref=comp['numerical_ref']
            if ref in refs:need(refs[ref]==proof,'numerical reference reused with changed content')
            else:refs[ref]=proof
            old_components[cid]=comp

    inspect(previous);reject_private(public['start'],(plan['seed'],));reject_private(priority,(plan['seed'],))
    for index,step in enumerate(public['actions'],1):
        decision=load(directory/'steps'/f'{index:04d}.decision.json.gz');side=load(_sidecar_file(directory,index))
        need(set(side)=={'before','after'},'explicit before/after policy archive required')
        need(side['before']==last_sidecar==policy.snapshot(),'sidecar chronology differs')
        if is_rail:verify_scheduler_record(side['before'],priority,plan['arm'],mode,'sidecar')
        before_factual_last=previous['execution'].get('last_task_id')
        quotes=old.quotes_for(g,previous) if is_rail else old.LazyQuotes(g,previous);ops=provider.query(previous) if provider else []
        again=policy.choose(previous,quotes,previous['review_state'],ops)
        need(again==decision and decision['status']=='chosen','public prior-policy decision replay differs at '+str(index))
        if is_rail:verify_scheduler_record(decision,priority,plan['arm'],mode,'decision')
        need(previous['execution'].get('last_task_id')==before_factual_last,'planner altered factual task history')
        need(decision['action_id']==step['execution']['action_id'],'decision/execution action mismatch')
        intent=step.get('request_intent')
        need((intent is None)==(decision.get('review_target_track_id') is None),'review/search intent differs')
        if intent is not None:
            need(intent['target_track_id']==decision['review_target_track_id']
                 and intent['target_snapshot_id']==decision['review_target_snapshot_id']
                 and intent['nominal_opportunity']==decision['nominal_review_opportunity'],'review target/source differs')
        after=policy.observe(step,decision);need(after==side['after'],'post-observation sidecar replay differs')
        if is_rail:verify_scheduler_record(after,priority,plan['arm'],mode,'sidecar')
        if is_rail:
            verify_sidecar_transition(side['before'],decision,step,after,task,plan['arm'])
            sc=verify_scheduler_transition(side['before'],decision,step,after,task,mode)
        else:
            verify_r2_choice(side['before'],decision,after,previous,quotes,route_steps,task);sc={'route':1}
        scheduler_checks.update({k:int(v) for k,v in sc.items()})
        reject_private(decision,(plan['seed'],));reject_private(step,(plan['seed'],));reject_private(after,(plan['seed'],))
        ex=step['execution']
        if ex['task_kind']=='severe':executed[ex['component_id']].extend(old.normalize_report(r) for r in step['reports'])
        slim.append(dict(execution=ex,observations=step['observations']))
        if step['acquisition'] is not None:acquisitions.append(step['acquisition'])
        inspect(step['snapshot']);previous=step['snapshot'];last_sidecar=after
        checks['decisions_replayed']+=1;checks['independent_sidecar_transitions']+=1
        del quotes,ops,again,side
    termination=public['controller_termination']
    if termination['status']=='terminated':
        quotes=old.quotes_for(g,previous) if is_rail else old.LazyQuotes(g,previous);ops=provider.query(previous) if provider else []
        terminal_before=policy.snapshot();again=policy.choose(previous,quotes,previous['review_state'],ops)
        if not is_rail:verify_r2_choice(terminal_before,again,policy.snapshot(),previous,quotes,route_steps,task)
        need(again==termination,'terminal policy decision replay differs');checks['terminal_replayed']+=1
        if is_rail:verify_scheduler_record(again,priority,plan['arm'],mode,'decision')
    else:
        need(termination['status'] in ('executor_ended','request_protection_limit'),'unexpected termination')
        if termination['status']=='request_protection_limit':need(len(slim)==task['max_actions'],'premature request-cap termination')
    need(policy.snapshot()==metadata['policy_final'],'final policy state differs')
    if is_rail:verify_scheduler_record(metadata['policy_final'],priority,plan['arm'],mode,'sidecar')
    if is_rail:need(metadata['policy_final']['scheduler_state']==last_sidecar['scheduler_state'],
         'terminal choose changed accepted-only rail history')
    inspect(public['end']['snapshot']);facts=load(directory/'facts.json.gz');typed=load(directory/'typed_audit.json.gz')
    expected=[dict(s['execution'],frozen_observation_sha256=old.sha(s['observations'][0]) if s['observations'] else None) for s in slim]
    need(facts['executions']==expected and facts['acquisitions']==acquisitions,'physical/factual chain differs')
    need(facts['projection']==public['end']['snapshot']['factual_projection'],'terminal factual projection differs')
    source=old.legacy.check_source_chains(dict(actions=slim,external_events=public['external_events']),facts,typed)
    del facts,typed,expected,slim,acquisitions,policy,provider,previous,executed,old_components
    g.clear_route_cache();gc.collect()
    scheduler=dict(status='PASS',mode=mode,rail_block_rule_independently_checked=is_rail,reference_route_pointer_skip_independently_checked=not is_rail,
                   station_same_input_rule_preserved=is_rail,accepted_request_failures_counted=True,
                   per_task_scoring_review_rules_preserved=is_rail,complete_scheduler_metadata_binding_checked=True,
                   independent_accepted_steps_checked=sum(scheduler_checks[k] for k in ('rail','station','route')),
                   counts=dict(scheduler_checks),frozen_core_rules=rules,
                   same_station_trajectory_as_historical_run_claimed=False,
                   equal_actual_observations_as_historical_run_claimed=False)
    return refs,dict(status='PASS',**checks,exact_production_selector_replay=True,
                     independent_mask_and_quota_arithmetic=is_rail,independent_route_pointer_and_skip=not is_rail,private_condition_seed_fields_absent=True,
                     complete_location_metadata_binding_checked=is_rail,
                     legacy_NP_policy_replayed=False,
                     legacy_NP_compatibility_basis='frozen rail core and new fixed checks' if is_rail else 'not applicable to R2',
                     inherited_core_source_sha256=file_sha(ROOT/'code/forensics/policies/h5_column_prior_policy.py'),
                     independently_implemented_selector=False),source,scheduler


def audit(directory,*,execution_root=None,source_manifest=None):
    old=old_audit_module();directory=Path(directory).resolve()
    proposal=load(PACKAGE/'proposal.json');plan=load(directory/'declared_plan.json')
    result=load(directory/'result.json');meta=load(directory/'episode_meta.json')
    need(result['status']=='PASS' and result['actions']==meta['steps'],'episode is incomplete')
    need(result['scheduler_mode']==plan['scheduler_mode'], 'result names another scheduler mode')
    runtime=verify_runtime_sources(directory,plan,explicit_root=execution_root,explicit_manifest=source_manifest)
    count=meta['steps']
    for suffix in ('decision','policy','delta'):
        need(len(list((directory/'steps').glob('*.'+suffix+'.json.gz')))==count,'extra/missing '+suffix+' files')
    public=old.lazy_public(directory,episode_id=result['episode_id'],count=count,
        external_events=meta['external_events'],termination=meta['controller_termination'])
    need(not public['external_events'],'main pilot does not support external fixture deliveries')
    private=load(directory/'private.json.gz');initial=load(directory/'initial_private.json.gz')
    contract=verify_episode_contract(plan,public['start']['task'],private,proposal)
    contract.update(arm=plan['arm'],seed=plan['seed'],private_condition=plan['private_condition'])
    t=time.process_time();truth=old.audit_truth_records(initial,private,plan['seed']);del initial
    phases={'truth_initial_final':time.process_time()-t};t=time.process_time()
    g=old.AuditGeometry(old.WholeBridgeGeometryConfig(**plan['geometry_config']))
    task=public['start']['task'];need(g.public_catalog()['catalog_sha256']==task['geometry_catalog_sha256'],'public geometry differs')
    from forensics.inference.h5_component_core import ComponentBinding,build_component_priors
    from forensics.sim.h5_reliable_core_world import make_reliable_payload
    severe={cid:build_component_priors(ComponentBinding(entry))['public_priors']['structural']
            for cid,entry in g.components.items()}
    need(task['severe_priors']==severe,'severe reporting prior changed across inventory arms')
    core=make_reliable_payload()
    channel=dict(model=core['model'],observation_model=core['observation_model'],eligibility='E1',
                 mimic='M0',source='known_normal',illumination=1.,quality_min=.8)
    need(task['severe_observation_contract']==channel,'severe likelihood contract changed')
    contract['severe_reporting_prior_and_likelihood_preserved']=True
    from forensics.sim.h5_bridge_surface_scope import classify_surface_point
    classes={tid:{pid:classify_surface_point(g.geometry,g.geometry.surface(e['surface_id']),p['uv_m'])['classification']
                  for pid,p in e['patches'].items()} for tid,e in task['registry'].items()
             if e['task_kind']=='inventory' and e['component_id'] in task['column_component_ids']}
    priority=load(directory/'priority_table.json.gz');prior_check=verify_priority_table(task,priority,classes)
    need(plan['priority_sha256']==priority['priority_sha256'],'declared priority SHA differs')
    order=verify_prior_generation_order(directory,plan,priority,proposal,runtime)
    prior_check['all_priors_frozen_before_reset']=order['all_priors_frozen_before_reset']
    ready=Path(runtime['execution_root'])/PACKAGE.relative_to(ROOT)/'preparation_evidence/preparation_checks.json'
    compatibility=load(ready);need(compatibility['status']=='PASS','fixed checks did not pass')
    need(load(runtime['complete_manifest_path'])['files'][str(ready.relative_to(runtime['execution_root']))]==file_sha(ready),'preparation receipt not frozen')
    scheduler_preparation=dict(status='PASS',preparation_receipt_sha256=file_sha(ready))
    pair=load(directory/'pairing_identity.json')
    need(pair['before_first_action'] is True and pair['initial_private_sha256']==file_sha(directory/'initial_private.json.gz'),'pre-action identity differs')
    need(pair['public_task_sha256']==contract['public_task_sha256'] and pair['normalized_public_task_sha256']==contract['normalized_public_task_sha256'],'public task pairing identity differs')
    baseline=dict(status='NOT_APPLICABLE',reason='new four-cell paired development study; complete pairing checked across all audits')
    generation=verify_generation(private,task,plan['private_condition'],g,plan['execution_role'])
    phases['public_geometry_prior']=time.process_time()-t;t=time.process_time()
    catalog=old.load(old.OLD/'public_preflight_v2/catalog.json')
    physical=old.execution_audit.audit_episode(public,catalog)
    phases['physical_execution']=time.process_time()-t;t=time.process_time()
    refs,policy,sources,scheduler=stream_checks(old,public,directory,plan,g,priority)
    scheduler['preparation_binding']=scheduler_preparation
    policy['preparation_equivalence_binding']=compatibility
    phases['policy_sidecars_sources']=time.process_time()-t;t=time.process_time()
    numerical=old.numerical_checks(directory,refs,task)
    phases['numerical_archive']=time.process_time()-t;t=time.process_time()
    reviewed=old.score_review_episode(public,load(directory/'review_audit.json.gz'),geometry=g,
                                      geometry_audits=private['review_geometry_audits'])
    need(reviewed==load(directory/'review_scores.json.gz'),'review evaluator differs')
    scored,cache=old.score_episode_cached(public,private)
    need(scored==load(directory/'scores.json.gz'),'all-prefix evaluator differs')
    phases['truth_review_evaluation']=time.process_time()-t
    replay_sources=verify_replay_source_identity(runtime)
    runtime_after=verify_runtime_sources(directory,plan,explicit_root=execution_root,explicit_manifest=source_manifest)
    need(runtime_after==runtime,'execution source binding changed during audit')
    return dict(status='PASS',episode_id=result['episode_id'],directory=str(directory),contract=contract,
        physical_execution=physical,priority=prior_check,policy=policy,source_chains=sources,numerical=numerical,
        truth=truth,generation=generation,generation_order=order,preparation_equivalence=compatibility,baseline=baseline,scheduler=scheduler,
        review=dict(status='PASS',frozen_evaluator_replayed=True),
        scoring=dict(status='PASS',all_archived_checkpoints_replayed=True,frozen_production_evaluator_replay=True,
                     independent_evaluator_implementation=False,exact_value_cache=cache),
        runtime_sources=runtime,replay_sources=replay_sources,phases_cpu_s=phases,worlds_generated=0,
        observations_generated=0,new_numerical_integrations=0,missing_required_checks=[],
        complete_output_artifact_manifest_binding_assessed_separately=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-limit-s',type=int,default=8000)
    p.add_argument('--memory-gib',type=float,default=12);p.add_argument('--execution-root',type=Path)
    p.add_argument('--source-manifest',type=Path);a=p.parse_args()
    need(not a.output.exists(),'output already exists')
    need(0<a.cpu_limit_s<=8000 and 0<a.memory_gib<=12,'audit hard limits exceed approval')
    for kind,n in ((resource.RLIMIT_CPU,a.cpu_limit_s),(resource.RLIMIT_AS,int(a.memory_gib*1024**3))):
        soft,hard=resource.getrlimit(kind);n=min([n]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY])
        resource.setrlimit(kind,(n,hard))
    t=time.process_time();wall=time.monotonic()
    try:receipt=audit(a.episode,execution_root=a.execution_root,source_manifest=a.source_manifest)
    except Exception:receipt=dict(status='FAIL',episode=str(a.episode),traceback=traceback.format_exc())
    receipt.update(cpu_s=time.process_time()-t,wall_s=time.monotonic()-wall,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_vmsize_kib=peak_vmsize_kib(),audit_script_sha256=file_sha(HERE))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:receipt.get(k) for k in ('status','cpu_s','peak_rss_kib','traceback')},ensure_ascii=False))
    return 0 if receipt['status']=='PASS' else 1


def peak_vmsize_kib():
    try:
        return int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines()
                        if line.startswith('VmPeak:')))
    except (OSError,StopIteration,ValueError):return None


if __name__=='__main__':raise SystemExit(main())
