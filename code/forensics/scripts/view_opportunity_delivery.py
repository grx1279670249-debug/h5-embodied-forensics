"""Public column-view design and opportunity acceptance; never acquire evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from html import escape
import json
import math
from pathlib import Path
from unittest.mock import patch

from forensics.evidence.view_opportunity import summarize_opportunities
from forensics.sim.column_view_candidates import build_column_candidates
from forensics.sim.motion_protocol import Polyline, quote_route


CONFIG_REL = 'code/forensics/configs/view_opportunity/column_normal_offsets_v1.json'
DELIVERY_REL = 'M3_交付记录/2026-10-25_观察机会与候选设计'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def forbidden(*args, **kwargs):
    raise AssertionError('view design must not reset, step, sample or infer')


def validate_config(config):
    expected = {
        'schema_version': 'column_public_view_design.v1', 'scope': 'P2_C1_complete_column',
        'geometry_revision': 'mid_tie_column7_2026_10_14', 'mode': 'public_geometry_design_only',
        'normal_offsets_m': [0.5, 1.0, 1.5],
        'offset_basis': 'predeclared_development_sampling_not_camera_calibration_or_optimal_standoff',
        'q_ref': 0.8, 'q_diag': 0.3, 'quality_profile': 'synthetic_rational_q.v1',
        'connection_family': 'all_reachable_legacy_anchors_six_axis_orders',
        'camera_platform_relation': 'coincident_as_existing_abstract_spatial_platform',
        'selection_basis': 'public_geometry_only', 'probability_model_changed': False,
        'hidden_world_access': False, 'execution_enabled': False,
    }
    if json.dumps(config, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError('configuration differs from this declared geometry-design batch')


def compact_summary(scope, actions, config):
    full = summarize_opportunities(scope, actions, q_ref=config['q_ref'], q_diag=config['q_diag'])
    full['action_catalog'] = [{k: v for k, v in row.items() if k != 'rows'} for row in full.pop('actions')]
    return full


def make_svg(env, baseline, combined):
    width, height = env._surface.width, env._surface.height
    regions = {r['id']: r for r in env._task['regions']}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="800" viewBox="0 0 1120 800">',
        '<rect width="1120" height="800" fill="#f8fafc"/>',
        '<g font-family="Noto Sans CJK SC, sans-serif" fill="#172338">',
        '<text x="56" y="42" font-size="24" font-weight="bold">P2_C1 全柱名义观察机会</text>',
        '<text x="56" y="70" font-size="14">q ≥ 0.80；当前合成几何与质量模型。颜色表示观察机会，不表示健康或损伤。</text>']
    colors = {'reference': '#3b82b6', 'low': '#e4b65c', 'none': '#cdd4de'}
    for index, (summary, title) in enumerate(((baseline, '原42个动作'), (combined, '原动作与合法新增候选合并'))):
        x0, y0, w, h = 76 + index * 550, 145, 410, 530
        coverage = summary['coverage']; lookup = {r['patch_id']: r for r in summary['patches']}
        parts.append(f'<text x="{x0}" y="112" font-size="19" font-weight="bold">{title}</text>')
        parts.append(f'<text x="{x0}" y="135" font-size="14">{coverage["reference_supported_patch_count"]}/144位置；面积 {coverage["reference_supported_area_fraction"]*100:.1f}%</text>')
        for p in env._task['patches']:
            r = regions[p['region_id']]; u0, u1, v0, v1 = r['bounds_uv_m']
            du, dv = (u1-u0)/3, (v1-v0)/3
            u, v = p['uv_m']; row = lookup[p['id']]
            kind = 'reference' if row['reference_candidate_count'] else 'low' if row['nominally_visible_candidate_count'] else 'none'
            x, y = x0+(u-du/2)/width*w, y0+(height-v-dv/2)/height*h
            tip = f'{p["id"]}; reference candidates={row["reference_candidate_count"]}; area={p["area_m2"]:.5f} m²'
            parts.append(f'<rect x="{x:.6f}" y="{y:.6f}" width="{du/width*w:.6f}" height="{dv/height*h:.6f}" fill="{colors[kind]}" stroke="white" stroke-width="1"><title>{escape(tip)}</title></rect>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#425269"/>')
        for v in (0, 1, 2.9, 4.1, 7):
            y = y0+(height-v)/height*h
            parts.append(f'<text x="{x0-9}" y="{y+5:.4f}" text-anchor="end" font-size="12">{v:g}</text>')
        for angle in (0,90,180,270,360):
            x = x0+angle/360*w
            parts.append(f'<text x="{x:.4f}" y="{y0+h+23}" text-anchor="middle" font-size="12">{angle}°</text>')
        parts.append(f'<text x="{x0+w/2}" y="{y0+h+45}" text-anchor="middle" font-size="13">柱面展开周向；纵轴为柱底以上高度 m</text>')
    for index, (kind, label) in enumerate((('reference','参考质量机会'),('low','可见但无参考质量机会'),('none','本目录无名义可见机会'))):
        x=76+index*325
        parts.append(f'<rect x="{x}" y="747" width="18" height="18" fill="{colors[kind]}"/><text x="{x+27}" y="761" font-size="14">{label}</text>')
    parts.append('<text x="76" y="788" font-size="12">完整144位置与面积权重保留；无机会不等于物理不可观测，更不等于无损伤。</text></g></svg>')
    return '\n'.join(parts)+'\n'


def run(root, output, config_path=None):
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise FileExistsError('output exists; preserve prior results')
    config_path = Path(config_path) if config_path else root / CONFIG_REL
    config = json.loads(config_path.read_text()); validate_config(config)
    protected = json.loads((root / DELIVERY_REL / 'protected_before.json').read_text())
    for rel, expected in protected.items():
        if sha(root/rel) != expected:
            raise ValueError('protected original file changed: '+rel)
    source_names = sorted(set(protected) | {
        CONFIG_REL, 'code/forensics/sim/column_view_candidates.py',
        'code/forensics/evidence/view_opportunity.py',
        'code/forensics/scripts/view_opportunity_delivery.py',
        '任务协议/观察模型与候选视角设计_执行边界_v0.1.md',
        '任务协议/低质量与光照联合观察模型_讨论稿_v0.1.md',
    })
    source_hashes = {name: sha(root/name) for name in source_names}
    from forensics.sim.buckling_env import BucklingConfig, BucklingEnv
    from forensics.sim.h5_sequential_env import _PublicGeometryQuality

    with patch.object(BucklingEnv,'reset',forbidden), patch.object(BucklingEnv,'step',forbidden):
        env = BucklingEnv(BucklingConfig(ultrasound_enabled=False))
        assert not hasattr(env,'_private')
        assert env._geometry.config.geometry_revision == config['geometry_revision']
        quality = _PublicGeometryQuality(env._geometry)
        public_scope = [{'patch_id':p['id'],'area_m2':p['area_m2'],'region_id':p['region_id']}
                        for p in env._task['patches']]
        assert len(public_scope) == 144

        def action_rows(aid, camera, forward):
            rows=[]
            for p in env._task['patches']:
                status,q=quality.point_quality(tuple(camera),tuple(forward),env._surface,*p['uv_m'],env._agent)
                rows.append({'patch_id':p['id'],'geometry_status':status,'q_geometry':q})
            return {'action_id':aid,'profile':config['quality_profile'],
                'basis':'synthetic_nominal_geometry','evidence_role':'candidate_geometry',
                'counts_as_acquired_evidence':False,'rows':rows}

        old_actions=[action_rows(a['id'],a['camera_position_m'],a['forward']) for a in env._task['actions']]
        baseline=compact_summary(public_scope,old_actions,config)
        assert baseline['candidate_count']==42
        assert list(baseline['category_counts'].values())==[12,18,2,10]
        assert baseline['coverage']['reference_supported_patch_count']==14
        design=build_column_candidates(env._geometry,env._surface,env._task['patches'],env._graph,env._agent,
                                       offsets_m=config['normal_offsets_m'],q_min=config['q_ref'])
        assert design['scope']['patch_count']==144 and design['summary']['proposal_count']==432
        new_actions=[]; cost_rows=[]; baseline_routes={}
        for candidate in design['candidates']:
            connection=candidate['connection']; anchor=connection['anchor_node_id']
            if anchor not in baseline_routes:
                path=env._graph.shortest_path(env._graph.start,anchor)
                assert path is not None
                baseline_routes[anchor]=[env._graph.nodes[env._graph.start].position]+[env._graph.nodes[e.end].position for e in path]
            points=[tuple(p) for p in connection['polyline_m']]
            # Independently check against all exact primitives, bypassing the
            # broadphase index used by the generator's collision adapter.
            for a,b in list(zip(points,points[1:])) or [(points[0],points[0])]:
                assert all(not s.intersects(a,b,margin=env._agent.radius_m,open_ends=False) for s in env._geometry.solids)
            base_points=baseline_routes[anchor]
            for a,b in zip(base_points,base_points[1:]):
                assert all(not s.intersects(a,b,margin=env._agent.radius_m,open_ends=False) for s in env._geometry.solids)
            camera=tuple(candidate['camera_position_m']); target=tuple(candidate['target_position_m'])
            assert all(not s.intersects(camera,target,open_ends=True) for s in env._geometry.solids)
            action=action_rows(candidate['id'],camera,candidate['forward'])
            target_row=next(r for r in action['rows'] if r['patch_id']==candidate['patch_id'])
            assert target_row['geometry_status']=='observed' and target_row['q_geometry']>=config['q_ref']
            assert math.isclose(target_row['q_geometry'],candidate['target_quality_proxy'],abs_tol=1e-12,rel_tol=0.)
            new_actions.append(action)
            full_route=Polyline(tuple(base_points+points[1:]))
            quote=quote_route(full_route,speed_m_s=env._agent.speed_m_s,
                time_multiplier=env._agent.time_multiplier,request_cost_s=0.5)
            cost_rows.append({'action_id':candidate['id'], 'from':env._graph.start,
                'nominal_success_request_and_movement':asdict(quote),
                'nominal_success_visual_total_s':quote.total_cost_s+0.3+2.0+0.4,
                'basis':'single_column_synthetic_stages_and_public_connection_not_actual_execution',
                'globally_shortest_route_assessed':False})
        expanded=compact_summary(public_scope,new_actions,config)
        combined=compact_summary(public_scope,old_actions+new_actions,config)
        for result in (baseline,expanded,combined):
            assert result['coverage']['scope_patch_count']==144
            assert math.isclose(result['coverage']['scope_area_m2'],env._surface.width*env._surface.height,abs_tol=1e-10)
            assert result['counts_as_acquired_evidence'] is False
        image=make_svg(env,baseline,combined)
        region_rows=env._task['regions']
    for rel,expected in source_hashes.items():
        assert sha(root/rel)==expected,rel
    summary={'status':'PASS','scope':'public_candidate_design_and_opportunity_acceptance',
        'legacy_category_counts':baseline['category_counts'],
        'proposals':design['summary'],
        'baseline_coverage':baseline['coverage'], 'new_candidate_coverage':expanded['coverage'],
        'combined_coverage':combined['coverage'],
        'original_files_verified':len(protected), 'all_accepted_connections_independently_checked':True,
        'world_generated':False,'observations_acquired':False,'posterior_computed':False,
        'quality_model_changed':False,'new_lighting_or_low_quality_likelihood_enabled':False,
        'new_execution_environment_integrated':False}
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'design_config.json',config)
    write_json(output/'source_hashes.json',source_hashes)
    write_json(output/'candidate_design.json',design)
    write_json(output/'action_rows.json',{'scope':public_scope,'baseline':old_actions,'new_candidates':new_actions})
    write_json(output/'opportunities.json',{'baseline':baseline,'new_candidates':expanded,'combined':combined})
    write_json(output/'nominal_costs.json',cost_rows)
    write_json(output/'summary.json',summary)
    with (output/'机会分布.svg').open('x',encoding='utf-8') as stream:
        stream.write(image)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument('--config',type=Path)
    args=parser.parse_args(); result=run(args.root,args.output,args.config)
    print(json.dumps({'status':result['status'],'proposals':result['proposals'],
        'baseline_positions':result['baseline_coverage']['reference_supported_patch_count'],
        'combined_positions':result['combined_coverage']['reference_supported_patch_count'],
        'combined_area_fraction':result['combined_coverage']['reference_supported_area_fraction']},ensure_ascii=False))


if __name__=='__main__':
    main()
