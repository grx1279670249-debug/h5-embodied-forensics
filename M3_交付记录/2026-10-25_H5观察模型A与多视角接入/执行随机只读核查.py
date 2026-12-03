#!/usr/bin/env python3
"""Audit stored execution artifacts without importing or running a world/model.

Input trees are read-only. An optional JSON result can be created beside this
script, never inside either frozen execution tree; existing outputs are refused.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def audit(source):
    source = Path(source).resolve()
    summary = read(source/'execution_summary.json')
    plans = read(source/'private/frozen_plan.json')
    assert summary['complete'] and summary['completed'] == 128
    assert len(summary['rows']) == 128
    rows_by_id = {row['id']: row for row in summary['rows']}
    assert len(rows_by_id) == 128
    grouped = {}
    for name in ('natural_development', 'directed_mechanism_fixture', 'directed_execution_fixture'):
        rows = [r for r in summary['rows'] if r['kind'] == name]
        grouped[name] = dict(top_level_items=len(rows), actions=sum(r['action_count'] for r in rows),
            successful_captures=sum(r['acquisition_count'] for r in rows),
            reports=sum(r['report_count'] for r in rows),
            observed_position_counts=dict(Counter(r['observed_positions'] for r in rows)),
            cost_range_s=[min(r['simulated_s'] for r in rows),max(r['simulated_s'] for r in rows)],
            end_reasons=dict(Counter(r['end_reason'] for r in rows)))
    execution_rows=[r for r in summary['rows'] if r['kind']=='directed_execution_fixture']
    children=[child for row in execution_rows for child in row.get('subcases',[])]
    assert len(children)==9
    for child in children:
        assert child['fixture_checks']['passed'] is True
    fixture_checks={row['id']:read(source/'execution_fixtures'/row['id']/'checks/fixture.json')
                    for row in execution_rows}
    def all_booleans_true(value):
        if type(value) is bool:
            return value
        if isinstance(value,dict):
            return all(all_booleans_true(child) for child in value.values())
        if isinstance(value,list):
            return all(all_booleans_true(child) for child in value)
        return True
    assert all(all_booleans_true(value) for value in fixture_checks.values())
    assert len(plans['natural'])==96 and len(plans['mechanisms'])==16 and len(plans['execution_fixtures'])==16
    unique_draws={}; static_worlds={}; observed_by_group={}; per_base={}
    origins=Counter(); report_classes=Counter(); quality_counts=Counter()
    expected_actions=None; expected_positions=None; independently_verified=0
    noise_and_light={}
    first_public=None
    for row in plans['natural']:
        private=read(source/'natural'/row['id']/'private/audit.json')
        public=read(source/'natural'/row['id']/'public/episode.json')
        if first_public is None:
            first_public=public
        assert not row.get('reset')
        controls=private['fixture_overrides']
        for key in ('execution_uniform_overrides','observation_uniform_overrides','cell_overrides',
                    'obstacles','no_path_action_ids','route_overrides'):
            assert not controls[key], (row['id'],key)
        assert controls['source_degraded_override'] is None
        group=row['pair_group']; world=private['world']
        states={k:world[k] for k in ('branch','lambda','cells','source_degraded','world_draw_audit')}
        if group in static_worlds:
            assert states==static_worlds[group]
        else:
            static_worlds[group]=states
        actions=[step['execution']['action_id'] for step in public['actions']]
        if expected_actions is None: expected_actions=actions
        assert actions==expected_actions and len(actions)==8
        reports=[r for step in public['actions'] for r in step['reports']]
        observed={r['patch_id'] for r in reports}
        if expected_positions is None: expected_positions=observed
        assert observed==expected_positions
        observed_by_group[group]=observed
        noise_and_light.setdefault(group,set()).add((row['illumination'],row['noise']))
        stored=rows_by_id[row['id']]
        assert len(reports)==stored['report_count']==106
        assert len(observed)==stored['observed_positions']==87
        assert stored['simulated_s']==public['end']['simulated_s']
        for report in reports:
            report_classes[report['outcome']]+=1
            quality_counts['reference_q_ge_080' if float(report['quality'])>=.8 else 'lower_030_lt_q_lt_080']+=1
        audits=private['execution_random_audits']
        assert len(audits)==8
        for item in audits:
            assert item['origin']=='rng'
            assert item['probability_failure']==.02
            assert item['failed']==(item['uniform']<.02)
            assert not item['failed']
            assert item['rng_namespace']=='h5_model_a_v1'
            assert item['rng_key']==['execution',item['request_slot'],'acquisition']
            origins[item['origin']]+=1
            key=(private['seed'],item['request_slot'])
            signature={k:item[k] for k in ('uniform','probability_failure','failed','origin','rng_namespace','rng_key')}
            if key in unique_draws:
                assert unique_draws[key]==signature
            else:
                # Independent stdlib reconstruction of the stored key; no
                # project module, environment, observer, or world is imported.
                fullkey=(private['seed'],'h5_model_a_v1','execution',item['request_slot'],'acquisition')
                digest=hashlib.sha256(repr(fullkey).encode()).digest()
                expected=random.Random(int.from_bytes(digest[:16],'big')).random()
                assert expected==item['uniform']
                unique_draws[key]=signature
                independently_verified+=1
        cells=world['cells']
        support={k:sum(bool(cells[pid][k]) for pid in observed) for k in ('b','e','m')}
        assert support==stored['private_support']
        if group not in per_base:
            per_base[group]=dict(base_scene_id=row['base_scene_id'],observed_support=support,
                whole_scope_support={k:sum(bool(cell[k]) for cell in cells.values()) for k in ('b','e','m')},
                source_degraded=world['source_degraded'],
                observed_b_with_e=sum(cells[p]['b'] and cells[p]['e'] for p in observed),
                observed_b_without_e=sum(cells[p]['b'] and not cells[p]['e'] for p in observed))
        else:
            assert per_base[group]['observed_support']==support
    assert len(unique_draws)==64 and independently_verified==64
    assert all(len(settings)==12 for settings in noise_and_light.values())
    areas={p['id']:float(p['area_m2']) for p in first_public['start']['base_payload']['scope']['patches']}
    reference_positions={r['patch_id'] for step in first_public['actions'] for r in step['reports']
                         if float(r['quality'])>=.8}
    public_paths=list(source.rglob('public/episode.json'))
    private_paths=list(source.rglob('private/audit.json'))
    assert len(public_paths)==len(private_paths)==137
    return dict(status='PASS', scope='stored_execution_and_rng_audit_only_not_numerical_delivery_acceptance',
        source_directory=str(source.relative_to(HERE)),
        evidence_files=['execution_summary.json','private/frozen_plan.json',
            'natural/episode_*/public/episode.json','natural/episode_*/private/audit.json',
            'execution_fixtures/execution_*/checks/fixture.json'],
        counts=grouped, subcases=dict(count=len(children),actions=sum(r['action_count'] for r in children),
            successful_captures=sum(r['acquisition_count'] for r in children),reports=sum(r['report_count'] for r in children),
            ids=[r['id'] for r in children],all_checks_passed=True),
        total_including_subcases=dict(actions=sum(r['action_count'] for r in summary['rows']+children),
            successful_captures=sum(r['acquisition_count'] for r in summary['rows']+children),
            reports=sum(r['report_count'] for r in summary['rows']+children),
            public_episode_files=len(public_paths),private_audit_files=len(private_paths)),
        natural=dict(fixed_actions=expected_actions,reported_positions=87,
            reported_area_fraction=math.fsum(areas[p] for p in expected_positions)/math.fsum(areas.values()),
            reference_reported_positions=len(reference_positions),
            reference_reported_area_fraction=math.fsum(areas[p] for p in reference_positions)/math.fsum(areas.values()),
            per_action_report_counts=[len(step['reports']) for step in first_public['actions']],
            report_classes=dict(report_classes),quality_counts=dict(quality_counts),
            same_action_sequence_and_observed_set_all_branches=True,
            same_static_world_within_each_pair_group=True,all_fixture_overrides_absent=True,
            basis_support=per_base),
        randomness=dict(audit_rows=sum(origins.values()),origins=dict(origins),
            unique_seed_slot_draws=len(unique_draws),independently_reconstructed=independently_verified,
            minimum_uniform=min(r['uniform'] for r in unique_draws.values()),
            maximum_uniform=max(r['uniform'] for r in unique_draws.values()),
            failure_probability=.02,all_failure_comparisons_match=True,
            each_seed_slot_shared_by_twelve_derivatives=True,
            all_success_probability_given_declared_64_independent_draws=.98**64),
        fixture_checks=fixture_checks,
        limitations=['128+9 are not independent natural scenes; natural split contains eight base scenes.',
            'No persistent mimic M is present in any of the eight natural full-column worlds.',
            'Reported coverage is not eligibility, detection, valid confirmation, or engineering completion.',
            'This audit does not accept independent numerical checks or the whole milestone.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'独立复跑')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=audit(args.source)
    text=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if args.output:
        output=args.output.resolve()
        if output.parent!=HERE:
            raise ValueError('audit output must be in the delivery root, outside frozen execution trees')
        with output.open('x') as handle:
            handle.write(text)
        print(f'PASS: independent stored-execution/RNG audit saved to {output}')
    else:
        print(text,end='')
