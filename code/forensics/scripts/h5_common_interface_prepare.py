"""Bounded offline artifact preparation; no worlds, inference or service calls."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

from forensics.policies.h5_decision_interface import make_state, reduce_catalog, invoke_once
from forensics.sim.h5_feedback_driver import build_public_catalog, public_context, _ready
from forensics.sim.h5_model_a_geometry import get_geometry


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n')


def context_at(episode, index, catalog, geometry):
    start = episode['start']
    snapshot = start['provenance_snapshot'] if index == 0 else episode['actions'][index-1]['provenance_snapshot']
    execution = None if index == 0 else episode['actions'][index-1]['execution']
    lookup = {a['action_id']: a for a in catalog['actions']}
    attempts = Counter(lookup[a['execution']['action_id']]['pose_group_id'] for a in episode['actions'][:index])
    initial = {p: r['event'] for p, r in start['provenance_snapshot']['posterior']['patches'].items()}
    return public_context(initial, snapshot, geometry=geometry, catalog=catalog,
        current_node=start['agent']['node_id'] if execution is None else execution['actual_node'],
        current_position_m=start['agent']['actual_position_m'] if execution is None else execution['actual_position_m'],
        elapsed_s=0. if execution is None else execution['cumulative_s'], requests_used=index,
        time_budget_s=600., illumination=start['base_payload']['observation_model']['illumination'],
        pose_attempts=attempts), snapshot


def prepare(root, output):
    geometry = get_geometry()
    full = build_public_catalog(geometry)
    reduced, design = reduce_catalog(full)
    save(output/'catalog_full.json', full)
    save(output/'catalog_proposal.json', reduced)
    selected = {a['action_id'] for a in reduced['actions']}
    # All original candidate nodes plus start: cheapest supported route for each
    # patch before/after reduction. This catches cost loss despite identical q.
    nodes = sorted({geometry.start} | {a['node_id'] for a in full['actions']})
    quality = {a['action_id']: {r['patch_id']: r['quality'] for r in a['support']} for a in full['actions']}
    patch_rows = []
    cost_rows = []
    for pid in sorted(full['patches']):
        before = [(aid, qs[pid]) for aid, qs in quality.items() if pid in qs and qs[pid] > .30]
        after = [(aid, q) for aid, q in before if aid in selected]
        patch_rows.append(dict(patch_id=pid, full_max_q=max((q for _,q in before), default=0.),
            reduced_max_q=max((q for _,q in after), default=0.), full_opportunities=len(before),
            reduced_opportunities=len(after),
            full_quality_bands=sorted({int(min(q,.999999)*10) for _,q in before}),
            reduced_quality_bands=sorted({int(min(q,.999999)*10) for _,q in after})))
    for node in nodes:
        costs = {aid: geometry.nominal_action_costs(aid,node)['total'] for aid in quality}
        for pid in sorted(full['patches']):
            before = [costs[aid] for aid, qs in quality.items() if qs.get(pid,0.) > .30]
            after = [costs[aid] for aid, qs in quality.items() if aid in selected and qs.get(pid,0.) > .30]
            if before:
                cost_rows.append(dict(node_id=node, patch_id=pid, full_min_s=min(before),
                    reduced_min_s=min(after) if after else None,
                    delta_s=min(after)-min(before) if after else None))
    save(output/'candidate_cost_pairs.json', cost_rows)
    design.update(full_count=len(full['actions']), reduced_count=len(reduced['actions']),
        full_covered_patches=sum(r['full_max_q']>0 for r in patch_rows),
        reduced_covered_patches=sum(r['reduced_max_q']>0 for r in patch_rows),
        max_quality_loss=max(r['full_max_q']-r['reduced_max_q'] for r in patch_rows),
        checked_start_nodes=len(nodes), cost_pairs=len(cost_rows),
        max_min_cost_increase_s=max(r['delta_s'] for r in cost_rows),
        positive_cost_loss_pairs=sum(r['delta_s']>1e-9 for r in cost_rows),
        patches=patch_rows, status='proposal_only_not_installed_in_engine')
    save(output/'candidate_audit.json', design)
    archive = root/'M3_交付记录/2026-10-25_H5观察模型A与多视角接入/执行结果_最终/natural'
    choices = {}
    for path in sorted(archive.glob('*/public/episode.json')):
        episode = json.loads(path.read_text())
        if float(episode['start']['base_payload']['observation_model']['illumination']) not in (1.,.2):
            continue
        if not choices:
            choices['initial'] = (path,episode,0)
        for index, step in enumerate(episode['actions'],1):
            if index >= 8 or not _ready(step['provenance_snapshot']):
                continue
            reports = step['provenance_snapshot']['projection']['payload']['reports']
            if any(r['outcome'] in ('buckling_cue','suspected') for r in reports):
                choices.setdefault('suspicious',(path,episode,index))
            groups = {}
            for r in reports:
                groups.setdefault(r['patch_id'], []).append(r['outcome'])
            if any(len(v)>1 and len(set(v))>1 for v in groups.values()):
                choices.setdefault('repeated_conflicting',(path,episode,index))
        if len(choices)==3:
            break
    if len(choices)!=3:
        raise ValueError('archived public examples unavailable; never fabricate a posterior')
    cases, origins = {}, {}
    for name,(path,episode,index) in choices.items():
        context, snapshot = context_at(episode,index,reduced,geometry)
        cases[name] = make_state(reduced,context,episode['start']['provenance_snapshot'],snapshot)
        origins[name] = dict(source=str(path.relative_to(root)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            prefix_actions=index, kind='historical_public_replay_not_new_separated_run')
    path, episode, _ = choices['initial']
    context, snapshot = context_at(episode,0,reduced,geometry)
    legal_cost = min(r['nominal_cost_s'] for r in cases['initial']['candidates'] if r['eligible'])
    tight = copy.deepcopy(context); tight['remaining_budget_s'] = legal_cost
    cases['tight_budget'] = make_state(reduced,tight,snapshot,snapshot)
    none = copy.deepcopy(context); none['action_costs'] = {a:None for a in none['action_costs']}
    cases['no_legal_action'] = make_state(reduced,none,snapshot,snapshot)
    pending = copy.deepcopy(context); pending['snapshot_ready']=False; pending['current_belief']=None
    blocked = copy.deepcopy(snapshot); blocked['current']=False; blocked['status']='pending'
    cases['pending'] = make_state(reduced,pending,snapshot,blocked)
    for name in ('tight_budget','no_legal_action','pending'):
        origins[name] = dict(base='initial', kind='synthetic_interface_gate_fixture_not_physical_rollout',
                            changed=name, posterior_recomputed=False)
    checks = {}
    for name, state in cases.items():
        save(output/'cases'/f'{name}.json', state)
        def deterministic_stub(public):
            return {'action_id':next(r['action_id'] for r in public['candidates'] if r['eligible'])}
        checks[name] = invoke_once(state,deterministic_stub)
        checks[name]['backend_kind']='deterministic_local_contract_stub_not_model'
        checks[name]['serialized_utf8_bytes']=len(json.dumps(state,ensure_ascii=False).encode())
    save(output/'case_sources_private.json', origins)
    save(output/'offline_adapter_checks.json',checks)
    return design,checks


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    design,checks=prepare(args.root.resolve(),args.output.resolve())
    print(json.dumps({k:v for k,v in design.items() if k not in ('patches','mandatory_action_ids')},ensure_ascii=False))
    print({k:v['status'] for k,v in checks.items()})
