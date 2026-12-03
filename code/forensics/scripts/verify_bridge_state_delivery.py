"""Build a source-accounted acceptance report from actual XML and run artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from forensics.evidence.bridge_state_contract import read_jsonl,write_json
from forensics.sim.bridge_geometry import BridgeGeometry,BridgeConfig,Frame,Solid,Surface
from forensics.sim.bridge_agents import AgentConfig
from forensics.sim.bridge_observation import ObservationModel,ObservationConfig
from forensics.scripts.bridge_state import code_hash


def check_fixed(sid,r):
    steps=r['results'];start=r['start'];report=r['end']['report'];private=r['private']
    detections=[d for x in steps for o in x['observations'] for d in o['m2_event']['detections']]
    details=[d for x in steps for o in x['observations'] for d in o['detection_details'].values()]
    if sid=='S01':return not private['defects'] and bool(steps) and not detections and not report['region_gaps']
    if sid=='S02':return len(report['targets'])==1 and report['targets'][0]['attributes']['width_m']['status']=='estimated'
    if sid=='S03':return len(report['targets'])==1 and len(report['targets'][0]['sources'])>=2
    if sid=='S04':return len(report['targets'])==2
    if sid=='S05':return len(report['targets'])==1 and 'exposed_rebar' in report['targets'][0]['attributes']
    if sid=='S06':return any(not d['reference_observed'] and d['attributes'].get('offset_m',{}).get('status')=='not_observable' for d in details)
    if sid=='S07':
        hits=[any(d['coordinate_frame']=='P2_B_R:front:uv' for o in x['observations'] for d in o['m2_event']['detections']) for x in steps]
        return any(hits) and not all(hits)
    if sid=='S08':
        qs=[d['quality_proxy'] for d in detections];return bool(qs) and max(qs)-min(qs)>.1
    if sid=='S09':return any('P2_C' in g for g in report['region_gaps']) and not any('P2_C' in c['component_id'] for c in start['task']['candidates'])
    if sid=='S10':
        agents={d['agent_id'] for d in detections if d['coordinate_frame']=='RAIL_R:inner:uv'}
        return agents=={'ground','spatial'} and len(report['targets'])==1 and all(x['execution']['elapsed_s']>0 for x in steps)
    if sid=='S11':return steps[0]['execution']['failure_reason']=='path_blocked' and steps[0]['execution']['distance_m']>0
    if sid=='S12':return steps[0]['execution']['navigation_success'] and not steps[0]['observations']
    if sid=='S13':return start['prior']['entries'][0]['p_anomaly']<.1 and bool(private['defects'])
    if sid=='S14':return start['prior']['entries'][0]['p_anomaly']>.9 and not private['defects'] and not detections
    if sid=='S15':return bool(report['region_gaps']) and r['end']['end_reason']!='declared_complete'
    if sid=='S16':return r['end']['end_reason']=='budget_exhausted' and not steps[0]['observations']
    if sid=='S17':
        locations=[sorted((d['x_est'],d['y_est']) for o in x['observations'] for d in o['m2_event']['detections']) for x in steps]
        return not private['defects'] and len(locations)>1 and bool(locations[0]) and all(x==locations[0] for x in locations)
    if sid=='S18':
        g=start['task']['nominal_graphs']['ground'];seen={g['start']}
        while True:
            enlarged=seen|{e['end'] for e in g['edges'] if e['start'] in seen}
            if enlarged==seen:break
            seen=enlarged
        return 'ground:under0' not in seen and r['end']['end_reason']=='transferred'
    raise ValueError('unregistered functional case')


def sampling_sensitivity():
    surface=Surface('face','object','plane',Frame((-1.,0.,0.),((1.,0.,0.),(0.,0.,1.),(0.,-1.,0.))),2.,2.,('crack',))
    obstacle=Solid('mask','occluder','box',Frame((0.,-1.,.6)),(2.,.02,.3))
    geometry=BridgeGeometry(BridgeConfig(),(obstacle,),(surface,),())
    agent=AgentConfig('ground');model=ObservationModel(geometry,ObservationConfig(),1,(agent,),[])
    rows=[]
    for n in (3,5,9,41):
        visible=sum(model.point_quality((0.,-2.,1.),(0.,1.,0.),surface,(i+.5)*2/n,(j+.5)*2/n,agent)[0]=='observed'
                    for i in range(n) for j in range(n))
        rows.append(dict(samples_per_axis=n,samples=n*n,visible_area_fraction=visible/(n*n)))
    center=model.point_quality((0.,-2.,1.),(0.,1.,0.),surface,1.,1.,agent)[0]
    assert center=='observed' and all(0<r['visible_area_fraction']<1 for r in rows)
    reference=rows[-1]['visible_area_fraction']
    for row in rows:row['absolute_difference_from_41_grid']=abs(row['visible_area_fraction']-reference)
    return dict(rows=rows,center_visible=True,meaning='declared sampled surface approximation; fine grid is a numerical reference, not measured truth')


def main():
    p=argparse.ArgumentParser();p.add_argument('--delivery',type=Path,required=True);args=p.parse_args();out=args.delivery
    root=Path(__file__).resolve().parents[3]
    requirement=root/'数值模拟/第5章_Python状态级仿真_需求交接包_v1.0/ch5_python_state_requirements_v1/acceptance_matrix.json'
    spec=json.loads(requirement.read_text());xml=ET.parse(out/'tests.xml').getroot();tests=list(xml.iter('testcase'))
    failures=[t.attrib['name'] for t in tests if t.find('failure') is not None or t.find('error') is not None or t.find('skipped') is not None]
    by_id={t.attrib['name'].split('_')[1].replace('T','T-'):t for t in tests if t.attrib['name'].startswith('test_T')}
    scenarios=[]
    for item in json.loads((out/'fixed/private_manifest.json').read_text()):
        folder=out/'fixed'/item['public_id']
        r=dict(start=json.loads((folder/'public/start.json').read_text()),results=read_jsonl(folder/'public/executions.jsonl'),
            end=json.loads((folder/'public/end.json').read_text()),private=json.loads((folder/'private/truth.json').read_text()))
        scenarios.append(dict(scenario=item['scenario'],public_id=item['public_id'],passed=bool(check_fixed(item['scenario'],r))))
    smoke=json.loads((out/'smoke/aggregate.json').read_text())
    manifest=json.loads((out/'smoke/private_manifest.json').read_text())
    assert len({i['base_scene'] for i in manifest})==len(manifest)
    all_hashes=set()
    for directory in ('fixed','smoke'):
        for meta in (out/directory).glob('episode_*/private/run_metadata.json'):
            all_hashes.add(json.loads(meta.read_text())['code_hash'])
    assert all_hashes=={code_hash()},'source changed during/after runs; rerun artifacts against final code'
    cases=[]
    for item in spec['tests']:
        row=dict(item)
        if item['test_id']=='T-037':
            row.update(status='不在本轮P0范围',observed_result='P1观测驱动候选扩展未实现，不计为通过')
        else:
            test=by_id.get(item['test_id']);passed=test is not None and test.attrib['name'] not in failures
            if item['test_id']=='T-063':passed=passed and smoke['episodes']>=100 and all(s['passed'] for s in scenarios)
            row.update(status='通过' if passed else '失败或未执行',
                implementation_path=None if test is None else 'code/forensics/tests/bridge_state/test_bridge_state.py::'+test.attrib['name'],
                command='code/forensics/.venv/bin/python -m pytest code/forensics/tests -q -p no:cacheprovider --junitxml='+str(out/'tests.xml'),
                observed_result=dict(junit_case=None if test is None else test.attrib,artifacts=['tests.xml','fixed_scenarios.json','smoke/aggregate.json']))
        cases.append(row)
    sample=sampling_sensitivity();write_json(out/'sampling_sensitivity.json',sample);write_json(out/'fixed_scenarios.json',scenarios)
    passed=sum(c['status']=='通过' for c in cases)
    report=dict(schema_version='bridge_acceptance.v1',approval_date='2026-10-01',execution_date='2026-10-02',
        code_hash=code_hash(),old_tests=147,all_tests=len(tests),new_tests=len(tests)-147,test_failures=failures,
        requirements=spec['requirement_count'],p0_passed=passed,p0_total=63,p1_not_implemented=['T-037'],
        functional_scenarios=scenarios,smoke=smoke,tests=cases,
        scope='infrastructure and uncalibrated reference consumer only; no H5/H6 performance or real bridge validation')
    write_json(out/'acceptance_results.json',report)
    lines=['# 桥梁状态级仿真重建验收','',
        '用户于2026-10-01批准实施，2026-10-02完成本次运行。旧M1/M2勾选保留；本报告不勾选M3。','',
        f'实际测试：{len(tests)}项，新增{len(tests)-147}项，失败/跳过{len(failures)}项。P0验收{passed}/63；T-037为未实施P1条件项，未计为通过。',
        f'固定功能场景：{sum(s["passed"] for s in scenarios)}/18；新环境随机策略：{smoke["episodes"]}回合。','',
        '100回合只检验执行/预算/信息隔离与可复现接口，不证明方法统计效力。随机与覆盖规则均为未校准开发策略。','',
        '## 可复核产物','',
        '- tests.xml与tests.log：完整新旧回归。',
        '- fixed_scenarios.json、fixed/：18种受控场景及中性编号公开事件、私有真值和评价。',
        '- smoke/：100个独立损伤基础场景、稳定划分清单与完整回合输出。',
        '- sampling_sensitivity.json：区域中心可见但部分面积被挡时，3/5/9/41网格的结果。',
        '- acceptance_results.json：逐项验收ID、测试位置和实际状态。',
        '- baseline_manifest.json与baseline/：51份原文件备份，旧Python源码逐字节保护。','',
        '## 随机开发策略结果','',
        f'- 自主正确且证据合格完成率：{smoke["autonomous_success_rate"]:.3f}',
        f'- 错误完成率（全部回合）：{smoke["false_completion_marginal"]:.3f}',
        f'- 声明完成条件错误率：{smoke["false_completion_conditional"]}',
        f'- 结束类型比例：{json.dumps(smoke["end_reason_rates"],ensure_ascii=False)}',
        f'- 全回合平均模拟时间：{smoke["mean_simulated_s"]:.3f} s','',
        '这些结果反映开发策略和合成配置，不能写作H5/H6收益；全部不声明完成时条件错误率为未定义。','',
        '## 版本和限制','',f'源码SHA-256：{code_hash()}','',
        '接口采用bridge_state.v1复合契约及实际m2.v2投影；旧回放行为保留，新执行带使用新回放器。关联、概率与停止阈值尚未校准，当前有效区域/表面归属仍含显式理想几何代理。详见code/forensics/docs/bridge_state/known_limitations.md。','',
        '## 逐项状态','', '| ID | 状态 | 测试 |','|---|---|---|']
    lines += [f'| {c["test_id"]} | {c["status"]} | {c.get("implementation_path") or "P1不适用"} |' for c in cases]
    (out/'交付与验收报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    artifacts={str(x.relative_to(out)):hashlib.sha256(x.read_bytes()).hexdigest() for x in out.rglob('*') if x.is_file() and 'baseline' not in x.relative_to(out).parts and x.name!='artifact_hashes.json'}
    write_json(out/'artifact_hashes.json',artifacts)
    print(json.dumps(dict(tests=len(tests),p0_passed=passed,scenarios_passed=sum(s['passed'] for s in scenarios),smoke_episodes=smoke['episodes']),ensure_ascii=False))
    if failures or passed!=63 or not all(s['passed'] for s in scenarios):raise SystemExit('delivery acceptance has failures')


if __name__=='__main__':main()
