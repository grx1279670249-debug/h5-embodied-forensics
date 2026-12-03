"""Eight deterministic contract examples; no random worlds or sensor model.

The HTML/SVG is review-only and contains answers. Only ``public/`` illustrates
policy-visible fields. These report stubs are hand-authored explanations, not
samples from the previous model-A likelihood and not method-comparison data.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from fractions import Fraction as F
import hashlib
import html
import json
from pathlib import Path

from forensics.sim.buckling_env import BucklingConfig, BucklingEnv
from forensics.sim.p2_c1_event_mapping import (
    ActualFootprint, EstimatedFootprint, PeriodicRectangle, PrivateEvent,
    build_public_partition, evaluate_actual_overlap, map_private_events,
)

TIME = "symbolic_inspection_snapshot_0"
PURPOSE = "symbolic_contract_only_not_sensor_samples_or_engineering_validation"


def serial(value):
    if isinstance(value, F):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               default=serial, allow_nan=False)+"\n", encoding="utf-8")


def cell(partition, suffix):
    return next(c for c in partition.cells if c.id == "P2_C1:shell:"+suffix)


def examples(partition):
    a, b = cell(partition,"r00:s0_0"), cell(partition,"r00:s0_1")
    u0,u1,v0,v1 = a.bounds_uv_m
    du,dv = u1-u0,v1-v0
    L = partition.circumference_m
    # All coordinates below are rational fractions of public cells, chosen only
    # to exercise topology. They do not specify real buckling dimensions.
    inside = PeriodicRectangle(u0+du/4,du/2,v0+dv/4,v0+3*dv/4)
    whole_a = PeriodicRectangle(u0,du,v0,v1)
    whole_b = PeriodicRectangle(u1,du,v0,v1)
    crossing = PeriodicRectangle(u0+du/2,du,v0+dv/4,v0+3*dv/4)
    seam = PeriodicRectangle(L-du/4,du/2,v0+dv/4,v0+3*dv/4)
    touches = PeriodicRectangle(u0,du,v0+dv/4,v0+3*dv/4)
    off_centre = PeriodicRectangle(u0+du/10,du/10,v0+dv/10,v0+dv/5)
    centre_view = PeriodicRectangle(u0+2*du/5,du/5,v0+2*dv/5,v0+3*dv/5)

    def event(support, identity):
        return PrivateEvent(identity, partition.component_id, partition.surface_id,
                            TIME, True, "synthetic_symbolic_label_only", support)

    def capture(i,j,actual,estimate,outcome,eligible):
        common = dict(action_id=f"symbolic_action_{i}_{j}",
                      acquisition_id=f"symbolic_capture_{i}_{j}",
                      source_id="symbolic_camera_A", component_id=partition.component_id,
                      surface_id=partition.surface_id, inspection_time=TIME)
        actual_f = ActualFootprint(**common,support=actual)
        estimate_f = EstimatedFootprint(**common,support=estimate,
                        basis="nominal_public_geometry",
                        error_description="not_a_guaranteed_actual_footprint")
        # No private actual footprint, event ID or E is copied into this stub.
        public = {**common,"report_kind":"hand_authored_symbolic_stub",
                  "outcome":outcome,"estimated_footprint":estimate_f.to_dict(),
                  "cost_basis":"not_modelled_in_mapping_only_fixture"}
        return dict(actual=actual_f,estimated=estimate_f,public=public,
                    private_eligibility=eligible)

    return [
        dict(id="01",title="无损伤也可能误报",events=[],
             captures=[capture(1,1,whole_a,whole_a,"buckling_cue",None)],
             expected_ids=set(),expected_events=0,expected_overlap=[set()],
             note="报告为阳性，私有真值仍无事件；不能由报告反造答案。",draw_cells=[a,b]),
        dict(id="02",title="一处损伤，多次观察",events=[event(inside,"event_02")],
             captures=[capture(2,1,inside,whole_a,"buckling_cue",True),
                       capture(2,2,inside,whole_a,"suspected",True)],
             expected_ids={a.id},expected_events=1,expected_overlap=[{"event_02"},{"event_02"}],
             note="两次采集可以有不同报告；事件仍为一处，也不默认两次证据独立。",draw_cells=[a,b]),
        dict(id="03",title="一处损伤跨两个格子",events=[event(crossing,"event_03")],
             captures=[capture(3,1,whole_a,whole_a,"buckling_cue",True)],
             expected_ids={a.id,b.id},expected_events=1,expected_overlap=[{"event_03"}],
             note="两个格子含损伤，实际事件计数仍为一；本次只检查左侧部分。",draw_cells=[a,b]),
        dict(id="04",title="柱面接缝不切断事件",events=[event(seam,"event_04")],
             captures=[capture(4,1,whole_a,whole_a,"suspected",True)],
             expected_ids={a.id,"P2_C1:shell:r12:s0_2"},expected_events=1,
             expected_overlap=[{"event_04"}],
             note="展开图两端属于同一柱面；同一事件在接缝两侧仍共用一个私有身份。",
             draw_cells=[a,cell(partition,"r12:s0_2")]),
        dict(id="05",title="两处损伤落在同一格",events=[event(inside,"event_05a"),event(inside,"event_05b")],
             captures=[capture(5,1,inside,whole_a,"buckling_cue",True)],
             expected_ids={a.id},expected_events=2,expected_overlap=[{"event_05a","event_05b"}],
             note="示意投影完全重叠：评价保留两个实例；一条报告不足以要求机器人分辨数量。",draw_cells=[a,b]),
        dict(id="06",title="只碰边界不算邻格有损伤",events=[event(touches,"event_06")],
             captures=[capture(6,1,whole_b,whole_b,"local_no_detection",True)],
             expected_ids={a.id},expected_events=1,expected_overlap=[set()],
             note="事件止于格子分界；邻格仅接触边界，面积交叠为零。",draw_cells=[a,b]),
        dict(id="07",title="看见格子中心，仍可能漏看损伤",events=[event(off_centre,"event_07")],
             captures=[capture(7,1,centre_view,whole_a,"local_no_detection",True)],
             expected_ids={a.id},expected_events=1,expected_overlap=[set()],
             note="实际只拍到中心附近；角落事件未进入实际足迹，真值仍保留。",draw_cells=[a,b]),
        dict(id="08",title="拍到了，仍可能无法判读",events=[event(inside,"event_08")],
             captures=[capture(8,1,inside,whole_b,"indeterminate",False)],
             expected_ids={a.id},expected_events=1,expected_overlap=[{"event_08"}],
             note="实际交叠但E为假；名义覆盖还有误差，不能据它反推无真实线索。",draw_cells=[a,b]),
    ]


def assert_public_only(value):
    prohibited = {"event_id","bar_id","label_basis","cell_labels","event_overlaps",
                  "private_eligibility","actual_footprint","column_has_event"}
    if isinstance(value,dict):
        assert not prohibited.intersection(value), "private field leaked to public examples"
        for item in value.values(): assert_public_only(item)
    elif isinstance(value,(list,tuple)):
        for item in value: assert_public_only(item)


def diagram(example, partition, x, y):
    """Review-only normalized UV diagrams; includes private truth by design."""
    width,height = 450,148
    L = partition.circumference_m
    a = example["draw_cells"][0]
    a0,a1,v0,v1 = a.bounds_uv_m
    du = a1-a0
    # Display both sides of the periodic seam next to one another, unwrapped.
    lo = -du if example["id"] == "04" else a0
    hi = du if example["id"] == "04" else a0+2*du
    def point(u,v):
        return x+float((u-lo)/(hi-lo))*width,y+height-float((v-v0)/(v1-v0))*height
    def rectangles(r,style):
        elements=[]
        for turn in (-1,0,1):
            start=r.u_start_m+turn*L
            end=start+r.u_extent_m
            left,right=max(start,lo),min(end,hi)
            bottom,top=max(r.v_min_m,v0),min(r.v_max_m,v1)
            if left>=right or bottom>=top: continue
            px,py=point(left,top);qx,qy=point(right,bottom)
            elements.append(f'<rect x="{px:.3f}" y="{py:.3f}" width="{qx-px:.3f}" height="{qy-py:.3f}" {style}/>')
        return ''.join(elements)
    out=[f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="#f8fafc" stroke="#94a3b8"/>']
    mid=x+width/2
    out.append(f'<line x1="{mid}" y1="{y}" x2="{mid}" y2="{y+height}" stroke="#64748b" stroke-dasharray="5 3"/>')
    for e in example["events"]:
        out.append(rectangles(e.support,'fill="#fca5a5" fill-opacity="0.65" stroke="#be123c" stroke-width="2"'))
    cap=example["captures"][0]
    out.append(rectangles(cap['estimated'].support,'fill="none" stroke="#2563eb" stroke-width="2" stroke-dasharray="7 4"'))
    out.append(rectangles(cap['actual'].support,'fill="#a7f3d0" fill-opacity="0.25" stroke="#047857" stroke-width="3"'))
    for offset in (width/4,3*width/4):
        out.append(f'<circle cx="{x+offset}" cy="{y+height/2}" r="3" fill="#334155"/>')
    if example["id"] == "04":
        out.append(f'<text x="{mid+5}" y="{y+16}" font-size="12" fill="#475569">periodic seam</text>')
    return ''.join(out)


def render_review(items, partition):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1230" viewBox="0 0 1100 1230">',
         '<rect width="1100" height="1230" fill="white"/>',
         '<g font-family="Noto Sans CJK SC, sans-serif" fill="#0f172a">',
         '<text x="35" y="35" font-size="23">八个符号例：检查事件、格子与报告的关系</text>',
         '<text x="35" y="62" font-size="15">红：私有事件范围　绿：实际采集范围　蓝虚线：公开估计范围　点：格子中心</text>',
         '<text x="35" y="85" font-size="14" fill="#b45309">仅供审阅，含私有答案；图形为归一化示意，不是实际屈曲尺度或相机成像。</text>']
    for index,ex in enumerate(items):
        col,row=index%2,index//2
        x,y=35+col*540,125+row*275
        svg.append(f'<text x="{x}" y="{y}" font-size="19">{ex["id"]}　{html.escape(ex["title"])}</text>')
        svg.append(diagram(ex,partition,x,y+16))
        svg.append(f'<text x="{x}" y="{y+188}" font-size="14">真实事件 {ex["expected_events"]} 处；含损伤格子 {len(ex["expected_ids"])} 个；采集示意 {len(ex["captures"])} 次</text>')
        # Fixed wrapping for the brief Chinese explanatory captions.
        note=ex['note']
        lines=[note[start:start+30] for start in range(0,len(note),30)]
        if len(lines)>1 and lines[-1] in {"。","；","，"}:
            punctuation=lines.pop()
            lines[-1]+=punctuation
        for line,content in enumerate(lines):
            svg.append(f'<text x="{x}" y="{y+212+line*20}" font-size="14">{html.escape(content)}</text>')
    svg.extend(['</g>','</svg>'])
    svg=''.join(svg)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>事件映射八例</title><style>body{margin:24px;background:#e2e8f0;font-family:sans-serif}svg{display:block;max-width:100%;height:auto;margin:auto}p{max-width:1050px;margin:12px auto;line-height:1.7}</style>'+svg+'<p>这是确定性数据契约图例。报告是手工指定的示意，未执行机器人采集，也未调用旧观察模型。第2例图中绘第一轮足迹，两轮共用同一物理事件；第5例两个实例投影重合。图例及 private/ 目录仅供评价与审阅，不是策略输入。</p></html>'
    return svg,page


def build_delivery(out):
    env=BucklingEnv(BucklingConfig(ultrasound_enabled=False))
    task=env._task
    partition=build_public_partition(task,inspection_time=TIME)
    public_partition=partition.to_dict()
    items=examples(partition)
    public_examples=[];private_examples=[];checks=[]
    for ex in items:
        mapping=map_private_events(partition,ex['events']).to_dict()
        positive={key for key,value in mapping['cell_labels'].items() if value}
        assert positive == ex['expected_ids'],ex['id']
        assert mapping['event_count'] == ex['expected_events'],ex['id']
        assert mapping['column_has_event'] == mapping['cell_or'] == bool(ex['expected_events'])
        captures=[]
        for cap,expected in zip(ex['captures'],ex['expected_overlap'],strict=True):
            overlap=evaluate_actual_overlap(partition,ex['events'],cap['actual'])
            assert set(overlap['overlapping_active_event_ids']) == expected,ex['id']
            assert not overlap['establishes_eligibility'] and not overlap['establishes_detection']
            captures.append(dict(actual_footprint=asdict(cap['actual']),
                            private_eligibility=cap['private_eligibility'],overlap=overlap))
        public_examples.append(dict(id=ex['id'],purpose=PURPOSE,
                                    captures=[cap['public'] for cap in ex['captures']]))
        private_examples.append(dict(id=ex['id'],purpose=PURPOSE,events=ex['events'],
                                     mapping=mapping,captures=captures))
        checks.append(dict(id=ex['id'],title=ex['title'],status='PASS',
                        event_count=ex['expected_events'],positive_cell_count=len(positive),
                        capture_stub_count=len(ex['captures']),note=ex['note']))
    assert_public_only(public_partition)
    assert_public_only(public_examples)
    assert partition.to_dict() == public_partition
    out=Path(out)
    write_json(out/'public/partition.json',public_partition)
    write_json(out/'public/coordinate_basis.json',dict(purpose=PURPOSE,surface=task['surfaces'][0],
                                  local_v_origin='column_base',world_base_z_m=.8))
    write_json(out/'public/examples.json',public_examples)
    write_json(out/'private/examples.json',private_examples)
    summary=dict(schema_version='p2_c1.mapping_delivery.v1',purpose=PURPOSE,status='PASS',
                 patch_count=144,region_count=16,example_count=len(items),
                 capture_stub_count=sum(len(ex['captures']) for ex in items),
                 changed_old_generator=False,changed_old_inference=False,
                 random_worlds_generated=0,sensor_model_executed=False,
                 checks=checks)
    write_json(out/'review_only/checks.json',summary)
    svg,page=render_review(items,partition)
    (out/'review_only/eight_examples.svg').write_text(svg,encoding='utf-8')
    (out/'review_only/eight_examples.html').write_text(page,encoding='utf-8')
    files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'}
    write_json(out/'artifact_hashes.json',files)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    summary=build_delivery(args.output)
    print(json.dumps({key:summary[key] for key in ('status','example_count','patch_count','capture_stub_count')},ensure_ascii=False))


if __name__ == '__main__':
    main()
